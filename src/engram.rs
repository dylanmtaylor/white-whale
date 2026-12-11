//! Text n-gram hashing and row-wise int4 lookup for the two Engram layers.
use crate::{
    model::DIM,
    runtime::{Dev, Runtime},
    weights::Weights,
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use tokenizers::{normalizers::NormalizerWrapper, NormalizedString, Normalizer, Tokenizer};

// PCG64(10007 * layer).integers(0, floor(i64::MAX / 99092 / 2), size=4) * 2 + 1.
const MULT: [[u64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];
const HEADS: usize = 24;
const EMBED_DIM: usize = 256;
const ROW_BYTES: usize = EMBED_DIM / 2 + 8 * 2;
type PackedRow = [u8; ROW_BYTES];

unsafe extern "C" {
    fn ds_engram_unpack(
        device: i32,
        host: *const u8,
        packed: *mut u8,
        out: *mut f32,
        rows: i32,
    ) -> i32;
    fn ds_engram_apply_b(
        device: i32,
        h: *mut std::ffi::c_void,
        kv: *const f32,
        q: *const f32,
        k: *const f32,
        batch: i32,
    ) -> i32;
    fn ds_engram_apply(
        device: i32,
        h: *mut f32,
        kv: *const f32,
        q: *const f32,
        k: *const f32,
        batch: i32,
    ) -> i32;
}

pub struct EngramRows {
    prefix: String,
    records: Vec<[PackedRow; HEADS]>,
}

/// Source IDs and immutable mmap data determine both gathers. CUDA work stays
/// on the caller's thread. Join the worker even if the forward exits early.
pub(crate) fn with_prefetched_engrams<T>(
    mut gather: impl FnMut(usize) -> Result<EngramRows> + Send,
    forward: impl FnOnce(std::sync::mpsc::Receiver<Result<EngramRows>>) -> Result<T>,
) -> Result<T> {
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(2);
        let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
            for layer in [1, 14] {
                let rows = gather(layer);
                let failed = rows.is_err();
                if send.send(rows).is_err() || failed {
                    break;
                }
            }
        })?;
        let result = forward(receive);
        let joined = worker
            .join()
            .map_err(|_| anyhow::anyhow!("prefill Engram worker panicked"));
        let output = result?;
        joined?;
        Ok(output)
    })
}

impl EngramRows {
    /// Split the rows of a gathered range into the first `n` tokens and the rest.
    pub(crate) fn split_at(mut self, n: usize) -> (Self, Self) {
        let rest = self.records.split_off(n.min(self.records.len()));
        let tail = Self {
            prefix: self.prefix.clone(),
            records: rest,
        };
        (self, tail)
    }

    pub(crate) fn append(&mut self, mut other: Self) {
        debug_assert_eq!(self.prefix, other.prefix);
        self.records.append(&mut other.records);
    }

    pub fn apply(&self, rt: &mut Runtime, h: &mut Dev) -> Result<()> {
        let batch = self.records.len();
        // BF16 residual streams (`WW_H_BF16`) occupy half the f32 slots.
        let bf16_h = h.len() * 2 == batch * 4 * DIM;
        ensure!(
            h.len() == batch * 4 * DIM || bf16_h,
            "invalid Engram hidden size"
        );
        let rows = batch * HEADS;
        let mut packed = rt.buffer(rows * ROW_BYTES / 4)?;
        let mut embeddings = rt.buffer(rows * EMBED_DIM)?;
        // A synchronous pageable copy of the gathered rows inside.
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::EngramUnpack)?;
        let status = unsafe {
            ds_engram_unpack(
                rt.device,
                self.records.as_ptr().cast(),
                packed.as_mut_ptr().cast(),
                embeddings.as_mut_ptr(),
                rows.try_into()?,
            )
        };
        ensure!(status == 0, "CUDA Engram unpack failed ({status})");
        drop(packed);
        // `WW_ENGRAM_RETURN_SLICED=1`: the peer's half of the projection
        // comes back in token slices and each slice's rows are applied as
        // soon as they landed. `apply` is row-local (one block per token and
        // stream), so a launch over rows [t0, t1) computes exactly those rows
        // of the full launch. Flag off: the calls below, in today's order.
        if crate::prompt_rebalance::engram_sliced() && self.apply_sliced(rt, h, &embeddings, batch, bf16_h)? {
            return Ok(());
        }
        let kv = rt.linear_dev(
            &format!("{}.wkv.weight", self.prefix),
            &embeddings,
            batch,
            1,
        )?;
        ensure!(kv.len() == batch * 5 * DIM, "Engram projection mismatch");
        let q = rt.vector_ptr(&format!("{}.q_weight", self.prefix), 4 * DIM)?;
        let k = rt.vector_ptr(&format!("{}.k_weight", self.prefix), 4 * DIM)?;
        let status = unsafe {
            if bf16_h {
                ds_engram_apply_b(
                    rt.device,
                    h.as_mut_ptr().cast(),
                    kv.as_ptr(),
                    q,
                    k,
                    batch.try_into()?,
                )
            } else {
                ds_engram_apply(
                    rt.device,
                    h.as_mut_ptr(),
                    kv.as_ptr(),
                    q,
                    k,
                    batch.try_into()?,
                )
            }
        };
        ensure!(status == 0, "CUDA Engram update failed ({status})");
        Ok(())
    }

    /// The sliced form of the projection + update (`apply`). `Ok(false)`
    /// with nothing launched when the call is not eligible.
    fn apply_sliced(&self, rt: &mut Runtime, h: &mut Dev, embeddings: &Dev, batch: usize, bf16_h: bool) -> Result<bool> {
        let q = rt.vector_ptr(&format!("{}.q_weight", self.prefix), 4 * DIM)?;
        let k = rt.vector_ptr(&format!("{}.k_weight", self.prefix), 4 * DIM)?;
        let device = rt.device;
        let h_ptr = h.as_mut_ptr();
        let kv = rt.linear_dev_tp_sliced(
            &format!("{}.wkv.weight", self.prefix),
            embeddings,
            batch,
            5 * DIM,
            crate::prompt_rebalance::engram_slices(),
            |kv, t0, t1| {
                let rows: i32 = (t1 - t0).try_into()?;
                let kv = unsafe { kv.add(t0 * 5 * DIM) }.cast_const();
                let status = unsafe {
                    if bf16_h {
                        // BF16 streams: 4 * DIM halves per token.
                        let hb = h_ptr.cast::<u16>().add(t0 * 4 * DIM);
                        ds_engram_apply_b(device, hb.cast(), kv, q, k, rows)
                    } else {
                        ds_engram_apply(device, h_ptr.add(t0 * 4 * DIM), kv, q, k, rows)
                    }
                };
                ensure!(status == 0, "CUDA Engram update failed ({status})");
                Ok(())
            },
        )?;
        // The projection output drops here, after every slice's update was
        // queued (its pool return is fenced behind them).
        Ok(kv.is_some())
    }
}

pub struct Engram {
    map: Vec<u32>,
    primes: [[usize; 24]; 2],
}
impl Engram {
    pub fn new(tok: &Tokenizer) -> Result<Self> {
        let normalizer: NormalizerWrapper =
            serde_json::from_value(serde_json::json!({"type":"Sequence","normalizers":[
          {"type":"NFKC"},{"type":"NFD"},{"type":"StripAccents"},{"type":"Lowercase"},
          {"type":"Replace","pattern":{"Regex":"[ \\t\\r\\n]+"},"content":" "},
          {"type":"Replace","pattern":{"Regex":"^ $"},"content":"\u{e000}"},
          {"type":"Strip","strip_left":true,"strip_right":true},
          {"type":"Replace","pattern":{"String":"\u{e000}"},"content":" "}] }))?;
        ensure!(
            tok.get_vocab_size(true) == 129280,
            "unexpected checkpoint tokenizer size"
        );
        let mut ids = HashMap::new();
        let mut map = Vec::new();
        for i in 0..tok.get_vocab_size(true) as u32 {
            ensure!(tok.id_to_token(i).is_some(), "missing token ID {i}");
            let s = tok
                .decode(&[i], false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let key = if s.contains('\u{fffd}') {
                tok.id_to_token(i).context("missing byte token")?
            } else {
                let mut n = NormalizedString::from(s.as_str());
                normalizer
                    .normalize(&mut n)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if n.get().is_empty() {
                    s
                } else {
                    n.get().to_owned()
                }
            };
            let next = ids.len() as u32;
            map.push(*ids.entry(key).or_insert(next));
        }
        ensure!(
            ids.len() == 99092,
            "Engram tokenizer normalization has {} entries, expected 99092",
            ids.len()
        );
        let mut primes = [[0; 24]; 2];
        let mut n: usize = 15999999;
        for p in primes.iter_mut().flatten() {
            loop {
                n += 1;
                if n % 2 == 1 && (3..=n.isqrt()).step_by(2).all(|d| !n.is_multiple_of(d)) {
                    break;
                }
            }
            *p = n;
        }
        ensure!(
            primes[0].iter().sum::<usize>() == 384006168
                && primes[1].iter().sum::<usize>() == 384016682,
            "Engram bucket mismatch"
        );
        Ok(Self { map, primes })
    }
    pub fn gather(
        &self,
        weights: &Weights,
        layer: usize,
        history: &[u32],
        pos: usize,
        batch: usize,
    ) -> Result<EngramRows> {
        self.gather_at(weights, layer, history, pos, batch, |i, back| (pos + i).checked_sub(back))
    }

    /// `WW_TREE_LOWCONF`: `gather` for a tree verification block, whose
    /// `history[pos + r]` is row r's token in physical order. Each row's
    /// n-gram is its own path: tokens at levels above the anchor come from
    /// the row's branch (`Layout::ancestor`), the anchor and earlier ones from
    /// the committed history. `None` = `gather`.
    pub(crate) fn gather_tree(
        &self,
        weights: &Weights,
        layer: usize,
        history: &[u32],
        pos: usize,
        batch: usize,
        tree: Option<&crate::model::spec_tree::Layout>,
    ) -> Result<EngramRows> {
        let Some(tree) = tree else {
            return self.gather(weights, layer, history, pos, batch);
        };
        ensure!(tree.rows() == batch, "Engram tree block size mismatch");
        self.gather_at(weights, layer, history, pos, batch, |i, back| {
            let level = tree.level_of(i);
            if back <= level {
                Some(pos + tree.ancestor(i, level - back))
            } else {
                (pos + level).checked_sub(back)
            }
        })
    }

    /// The gather over `at(row, back)`: the history index of the token `back`
    /// positions before row `row`'s own (`None` = before the sequence).
    fn gather_at(
        &self,
        weights: &Weights,
        layer: usize,
        history: &[u32],
        pos: usize,
        batch: usize,
        at: impl Fn(usize, usize) -> Option<usize> + Sync,
    ) -> Result<EngramRows> {
        ensure!(
            [1, 14].contains(&layer)
                && batch > 0
                && pos
                    .checked_add(batch)
                    .is_some_and(|end| end <= history.len()),
            "invalid Engram positions"
        );
        ensure!(
            history[pos.saturating_sub(3)..pos + batch]
                .iter()
                .all(|&id| (id as usize) < self.map.len()),
            "invalid Engram token id"
        );
        let li = usize::from(layer == 14);
        let prefix = format!("layers.{layer}.engram");
        let packed = weights.tensor(&format!("{prefix}.embed.weight"))?;
        let scales = weights.tensor(&format!("{prefix}.embed.scale"))?;
        let rows = self.primes[li].iter().sum::<usize>();
        ensure!(
            packed.dtype == "U8"
                && scales.dtype == "F16"
                && packed.shape == [rows, 128]
                && scales.shape == [rows, 8],
            "Engram layout mismatch"
        );
        let mut records = vec![[[0; ROW_BYTES]; HEADS]; batch];
        records.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut rolling = 0;
            let mut offset = 0;
            for (shift, &multiplier) in MULT[li].iter().enumerate() {
                let id = at(i, shift).map(|at| history[at]).unwrap_or(2);
                rolling ^= self.map[id as usize] as u64 * multiplier;
                if shift == 0 {
                    continue;
                }
                let first = (shift - 1) * 8;
                for (j, record) in out[first..first + 8].iter_mut().enumerate() {
                    let prime = self.primes[li][first + j];
                    let row = offset + (rolling % prime as u64) as usize;
                    offset += prime;
                    record[..128].copy_from_slice(&packed.data[row * 128..(row + 1) * 128]);
                    record[128..].copy_from_slice(&scales.data[row * 16..(row + 1) * 16]);
                }
            }
        });
        Ok(EngramRows { prefix, records })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::bf;
    use std::ffi::c_void;

    unsafe extern "C" {
        fn ds_alloc_f32(dev: i32, out: *mut *mut f32, n: usize) -> i32;
        fn ds_copy_f32(dev: i32, dst: *mut f32, src: *const f32, n: usize, kind: i32) -> i32;
        fn ds_free(dev: i32, p: *mut c_void);
    }

    #[test]
    fn overlapping_engram_gathers_preserve_order_and_join_on_failures() -> Result<()> {
        let gather = |layer: usize| {
            Ok(EngramRows {
                prefix: layer.to_string(),
                records: vec![],
            })
        };
        with_prefetched_engrams(gather, |source| {
            assert_eq!(source.recv()??.prefix, "1");
            assert_eq!(source.recv()??.prefix, "14");
            Ok(())
        })?;
        let error: Result<()> = with_prefetched_engrams(
            |_| panic!("injected gather failure"),
            |_source| anyhow::bail!("injected forward failure"),
        );
        assert_eq!(error.unwrap_err().to_string(), "injected forward failure");
        let error = with_prefetched_engrams(|_| panic!("injected gather failure"), |_| Ok(()));
        assert_eq!(
            error.unwrap_err().to_string(),
            "prefill Engram worker panicked"
        );
        let error = with_prefetched_engrams(
            |_| anyhow::bail!("bad gather"),
            |source| {
                source.recv()??;
                Ok(())
            },
        );
        assert_eq!(error.unwrap_err().to_string(), "bad gather");
        Ok(())
    }

    struct Fixture {
        device: i32,
        ptr: *mut f32,
    }

    impl Fixture {
        fn upload(device: i32, x: &[f32]) -> Self {
            let mut ptr = std::ptr::null_mut();
            assert_eq!(unsafe { ds_alloc_f32(device, &mut ptr, x.len()) }, 0);
            let b = Self { device, ptr };
            assert_eq!(
                unsafe { ds_copy_f32(device, b.ptr, x.as_ptr(), x.len(), 0) },
                0
            );
            b
        }
        fn read(&self, n: usize) -> Vec<f32> {
            let mut x = vec![0.; n];
            assert_eq!(
                unsafe { ds_copy_f32(self.device, x.as_mut_ptr(), self.ptr, n, 1) },
                0
            );
            x
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            unsafe { ds_free(self.device, self.ptr.cast()) };
        }
    }

    #[test]
    #[ignore = "set WW_TEST_DEVICE to an inference GPU ordinal"]
    fn cuda_engram_matches_signed_nibbles_scales_and_scalar_update() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let batch = 3;
        let records = batch * HEADS;
        let mut bytes = vec![[0u8; ROW_BYTES]; records];
        let mut expected = Vec::new();
        for (i, row) in bytes.iter_mut().enumerate() {
            for (d, b) in row[..128].iter_mut().enumerate() {
                *b = (i * 7 + d * 31) as u8;
            }
            for g in 0..8 {
                let scale = half::f16::from_f32((i as f32 - 17.) / (3. + g as f32));
                row[128 + 2 * g..130 + 2 * g].copy_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    let byte = row[g * 16 + j / 2];
                    let nibble = ((byte >> ((j % 2) * 4)) & 15) as i32;
                    expected.push(bf((nibble - 8) as f32 * scale.to_f32()));
                }
            }
        }
        let packed = Fixture::upload(device, &vec![0.; records * ROW_BYTES / 4]);
        let out = Fixture::upload(device, &vec![0.; records * EMBED_DIM]);
        assert_eq!(
            unsafe {
                ds_engram_unpack(
                    device,
                    bytes.as_ptr().cast(),
                    packed.ptr.cast(),
                    out.ptr,
                    records as i32,
                )
            },
            0
        );
        assert_eq!(out.read(expected.len()), expected);
        let values = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| bf(((i * seed % 3931) as f32 - 1701.) / 917.))
                .collect()
        };
        let mut hidden = values(batch * 4 * DIM, 193);
        let kv = values(batch * 5 * DIM, 231);
        let mut q = values(4 * DIM, 511);
        q[..DIM].fill(0.);
        let k = values(4 * DIM, 643);
        let h_dev = Fixture::upload(device, &hidden);
        let kv_dev = Fixture::upload(device, &kv);
        let q_dev = Fixture::upload(device, &q);
        let k_dev = Fixture::upload(device, &k);
        assert_eq!(
            unsafe {
                ds_engram_apply(
                    device,
                    h_dev.ptr,
                    kv_dev.ptr,
                    q_dev.ptr,
                    k_dev.ptr,
                    batch as i32,
                )
            },
            0
        );
        for (h, kv) in hidden
            .as_chunks_mut::<{ 4 * DIM }>()
            .0
            .iter_mut()
            .zip(kv.as_chunks::<{ 5 * DIM }>().0)
        {
            for c in 0..4 {
                let start = c * DIM;
                let (mut hh, mut kk, mut dot) = (0., 0., 0.);
                for j in start..start + DIM {
                    hh += h[j] * h[j];
                    kk += kv[j] * kv[j];
                    dot += h[j] * (q[j] * k[j]) * kv[j];
                }
                dot /= ((hh / DIM as f32 + 1e-20) * (kk / DIM as f32 + 1e-20) * DIM as f32).sqrt();
                let gate = 1. / (1. + (-dot.abs().max(1e-6).sqrt().copysign(dot)).exp());
                for d in 0..DIM {
                    h[start + d] = bf(h[start + d] + gate * kv[4 * DIM + d]);
                }
            }
        }
        assert_eq!(h_dev.read(hidden.len()), hidden);
        Ok(())
    }
}
