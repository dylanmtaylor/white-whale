//! `WW_SPEC_SAMPLING_DEVICE` (runtime-switchable, default off): the sampled
//! draft ids of `WW_SPEC_SAMPLING` stay on the device until the host itself
//! needs them (docs/notes/planning-gap-ledger-2026-12-12.md, "Built").
//!
//! Off (today): `Runtime::markov_sample_batch` reads the drawn ids back with
//! a blocking copy right after the draw kernels. The host then waits for the
//! whole draw (L positions x three launches, each over the 66 MB Markov head)
//! before it can issue the verify forward, whose token ids it uploads from the
//! host: the GPUs idle while the host issues layer 0.
//!
//! On: the same kernels draw the same ids into the same device buffer, then
//! - an async D2H into a pinned ring slot is enqueued behind them, with an
//!   event, and the host goes on (`Pending::publish`): the proposal holds
//!   placeholder tokens of the chosen length L (the length never depends on
//!   the drawn tokens);
//! - the verify forward's embedding uploads the host ids as before and a small
//!   kernel overwrites the drafted rows from the device ids
//!   (`residual::embed_fed`; the layer-0 device waits for the drafter's stream
//!   and peer-copies them);
//! - the host waits for the event where it first needs the tokens: the
//!   layer-0 Engram gather (n-gram hashes of the drafted tokens, computed on
//!   the host), after the layer's attention has been issued
//!   (`Pending::feed_tokens`);
//! - after the forward, `resolve` patches the session's history and the
//!   stored chain with the drawn tokens before the verification
//!   (`Model::finish_decode` sees exactly the read-back path's state), and
//!   the verification reads the draft ids from the device buffer instead of
//!   uploading them.
//!
//! Exactness: no arithmetic changes. The draws are the same kernels with the
//! same Philox keys (the session rng is consumed in `draft_sampling`, before
//! and independently of this choice), the embedding reads the same ids, the
//! Engram gather hashes the same tokens, and `ds4_spec_verify` gets the same
//! float ids. Only when the host learns the ids moves.
//!
//! Where the forward cannot take device ids (two homes, the pipelined decode
//! lanes, the host embedding path `WW_GPU_EMBED=0`, a decode-graph capture in
//! progress) the step resolves before the forward (`device_feed_eager`): the
//! same blocking wait as today, one step later.
//!
//! The flag is read once per step, at the draw (`draft::sample_chains`); the
//! verification follows what the round stored, never the flag.
use crate::runtime::Dev;
use anyhow::{ensure, Result};
use std::sync::{Arc, Mutex, OnceLock};

unsafe extern "C" {
    fn ds_spec_feed_read(device: i32, src: *const f32, n: i32, slot: *mut i32) -> i32;
    fn ds_spec_feed_ready(device: i32, slot: i32) -> i32;
    fn ds_spec_feed_wait(device: i32, slot: i32, out: *mut f32, n: i32) -> i32;
    fn ds_spec_feed_fence(dst_device: i32, fence: i32) -> i32;
}

/// Vocabulary size (ids are in [0, VOCAB)).
const VOCAB: usize = 129280;
/// Floats per session slot in the draw's id buffer (`MARKOV_SAMPLE_STRIDE`).
pub(crate) const STRIDE: usize = 16;
/// Floats one pinned ring slot holds (`SPEC_FEED_FLOATS`).
const RING_FLOATS: usize = 1024;
/// Pairs one scatter launch takes (`SPEC_FEED_PAIRS`).
pub(crate) const MAX_PAIRS: usize = 256;

pub(crate) fn parse_on(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("WW_SPEC_SAMPLING_DEVICE must be 0 or 1, got {other:?}")),
    }
}

fn boot() -> bool {
    static BOOT: OnceLock<bool> = OnceLock::new();
    // `validate_env` failed the boot on a bad value; the tests read here.
    *BOOT.get_or_init(|| parse_on(crate::env::var("WW_SPEC_SAMPLING_DEVICE").ok().as_deref()).unwrap_or(false))
}

/// Fail the boot on a malformed value (`Model::open`).
pub(crate) fn validate_env() -> Result<()> {
    parse_on(crate::env::var("WW_SPEC_SAMPLING_DEVICE").ok().as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The value in effect: a runtime override wins over the boot environment.
/// Read once per step by `draft::sample_chains`.
pub(crate) fn enabled() -> bool {
    crate::runtime_flags::SPEC_SAMPLING_DEVICE.flag().unwrap_or_else(boot)
}

/// The boot line, only with the flag on at boot.
pub(crate) fn boot_line() -> Option<&'static str> {
    boot().then_some("spec sampling device feed: on (sampled draft ids stay on the device until the layer-0 Engram gather)")
}

/// The drawn ids of one `ds4_markov_sample_batch` call (up to 16 sessions)
/// on their way to the host: the device buffer (`count` x 16 ids, then
/// `count` x 16 adaptive flags), its pinned ring slot and, once waited for,
/// the host copy.
pub(crate) struct Pending {
    device: i32,
    ids: Dev,
    floats: usize,
    slot: i32,
    host: Mutex<Option<Vec<f32>>>,
    /// (destination device, fence) of every scatter that read `ids`: waited
    /// for before `ids` is freed (its free is ordered on `device` only).
    fences: Mutex<Vec<(i32, i32)>>,
}

// SAFETY: shared only through `&Pending` (an `Arc` per fed session of one
// draw): `ids` is only read through `as_ptr` / `len` / `device` (plain fields;
// the buffer is freed in `drop`, which needs the last `Arc`), and the host copy
// and the fences are behind mutexes. Everything runs on the inference thread.
unsafe impl Sync for Pending {}

impl Pending {
    /// Enqueue the read-back of `ids` (`count` sessions: `count` x 32 floats)
    /// on the current stream of `ids`' device, behind the draw kernels.
    pub(crate) fn publish(ids: Dev, count: usize) -> Result<Arc<Self>> {
        let floats = count * 2 * STRIDE;
        ensure!(
            count > 0 && floats <= RING_FLOATS && ids.len() >= floats,
            "invalid device feed of {count} sessions"
        );
        let device = ids.device();
        let mut slot = -1;
        let e = unsafe { ds_spec_feed_read(device, ids.as_ptr(), floats as i32, &mut slot) };
        ensure!(e == 0, "spec sampling device feed: read-back enqueue failed ({e})");
        Ok(Arc::new(Self { device, ids, floats, slot, host: Mutex::new(None), fences: Mutex::new(Vec::new()) }))
    }
    pub(crate) fn device(&self) -> i32 {
        self.device
    }
    /// The draw's id buffer (session k's ids at `k * STRIDE`).
    pub(crate) fn ids(&self) -> &Dev {
        &self.ids
    }
    /// Session `k`'s first drawn id on the device (`ds4_spec_verify`'s draft).
    pub(crate) fn device_ids(&self, k: usize) -> *const f32 {
        debug_assert!(k < self.floats / (2 * STRIDE));
        unsafe { self.ids.as_ptr().add(k * STRIDE) }
    }
    pub(crate) fn note_fence(&self, dst_device: i32, fence: i32) {
        self.fences.lock().unwrap_or_else(|e| e.into_inner()).push((dst_device, fence));
    }
    /// The host copy, waiting for it the first time (counted as a stall when
    /// the copy had not landed yet).
    fn host(&self) -> Result<std::sync::MutexGuard<'_, Option<Vec<f32>>>> {
        let mut host = self.host.lock().unwrap_or_else(|e| e.into_inner());
        if host.is_none() {
            let ready = unsafe { ds_spec_feed_ready(self.device, self.slot) };
            ensure!(ready >= 0, "spec sampling device feed: event query failed ({})", -ready);
            if ready == 0 {
                record(crate::model::spec_sampling::Counts { device_feed_stalls: 1, ..Default::default() });
            }
            let mut out = vec![0f32; self.floats];
            let e = unsafe { ds_spec_feed_wait(self.device, self.slot, out.as_mut_ptr(), self.floats as i32) };
            ensure!(e == 0, "spec sampling device feed: read-back failed ({e})");
            *host = Some(out);
        }
        Ok(host)
    }
    /// Session `k`'s `rows` drawn tokens, checked as the read-back path checks
    /// them (`ids_from_host`: a failed chain is an error).
    pub(crate) fn tokens(&self, k: usize, rows: usize) -> Result<Vec<u32>> {
        let guard = self.host()?;
        let host = guard.as_deref().expect("read back above");
        let at = k * STRIDE;
        ensure!(rows <= STRIDE && at + rows <= host.len() / 2, "device feed slot out of range");
        crate::draft::confidence::ids_from_host(&host[at..at + rows])
    }
    /// The tokens the forward embedded for session `k` (`spec_feed_scatter`'s
    /// mapping: an id outside the vocabulary became 0). Equal to `tokens`
    /// whenever that succeeds; a failed chain fails in `resolve`.
    pub(crate) fn feed_tokens(&self, k: usize, rows: usize) -> Result<Vec<u32>> {
        let guard = self.host()?;
        let host = guard.as_deref().expect("read back above");
        let at = k * STRIDE;
        ensure!(rows <= STRIDE && at + rows <= host.len() / 2, "device feed slot out of range");
        Ok(host[at..at + rows].iter().map(|&f| feed_id(f)).collect())
    }
    /// How many of session `k`'s positions took the argmax
    /// (`WW_SPEC_SAMPLING_ADAPTIVE_TAU`; the flag plane after the ids).
    pub(crate) fn argmax(&self, k: usize, rows: usize) -> Result<usize> {
        let guard = self.host()?;
        let host = guard.as_deref().expect("read back above");
        let at = host.len() / 2 + k * STRIDE;
        ensure!(rows <= STRIDE && at + rows <= host.len(), "device feed slot out of range");
        Ok(host[at..at + rows].iter().filter(|&&f| f != 0.).count())
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // The scatters' peer copies read `ids` on their own streams; the free
        // below is ordered on `device` only. Normally long complete (the
        // verification read-back on the owner follows the whole forward).
        for &(dst, fence) in self.fences.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let e = unsafe { ds_spec_feed_fence(dst, fence) };
            if e != 0 {
                eprintln!("spec sampling device feed: fence wait failed ({e})");
            }
        }
    }
}

/// `spec_feed_scatter`'s id for a drawn float: the id when it is one, else 0.
pub(crate) fn feed_id(f: f32) -> u32 {
    if f >= 0. && f < VOCAB as f32 && f == f.floor() {
        f as u32
    } else {
        0
    }
}

/// One session's drawn chain on the device.
#[derive(Clone)]
pub(crate) struct Slot {
    pub pending: Arc<Pending>,
    /// The session's slot in the draw (ids at `index * STRIDE`).
    pub index: usize,
    /// Drawn positions (L).
    pub rows: usize,
}

/// The scatter pairs (destination row in the step's token-id vector, source
/// float in the draw's buffer) of the forward's fed items, given per item
/// (first row in the step, its slot): row 0 of an item is its anchor (a host
/// token), rows 1..=L the drawn ones. Grouped per draw buffer, in item order.
pub(crate) fn pairs<'a>(items: impl IntoIterator<Item = (usize, Option<&'a Slot>)>) -> Vec<(Arc<Pending>, Vec<i32>, Vec<i32>)> {
    let mut buffers: Vec<Arc<Pending>> = Vec::new();
    let mut rows = Vec::new();
    for (offset, slot) in items {
        let slot = slot.map(|s| {
            let key = match buffers.iter().position(|p| Arc::ptr_eq(p, &s.pending)) {
                Some(key) => key,
                None => {
                    buffers.push(s.pending.clone());
                    buffers.len() - 1
                }
            };
            (key, s.index, s.rows)
        });
        rows.push((offset, slot));
    }
    pair_rows(&rows).into_iter().map(|(key, dst, from)| (buffers[key].clone(), dst, from)).collect()
}

/// `pairs` on plain values: per item (first row, Some((buffer key, slot
/// index, drawn rows)) or None). Returns (buffer key, destination rows,
/// source floats), buffers in order of first use.
pub(crate) fn pair_rows(items: &[(usize, Option<(usize, usize, usize)>)]) -> Vec<(usize, Vec<i32>, Vec<i32>)> {
    let mut out: Vec<(usize, Vec<i32>, Vec<i32>)> = Vec::new();
    for &(offset, slot) in items {
        let Some((key, index, rows)) = slot else { continue };
        let at = match out.iter().position(|(k, _, _)| *k == key) {
            Some(at) => at,
            None => {
                out.push((key, Vec::new(), Vec::new()));
                out.len() - 1
            }
        };
        for i in 0..rows {
            out[at].1.push((offset + 1 + i) as i32);
            out[at].2.push((index * STRIDE + i) as i32);
        }
    }
    out
}

/// The history window the Engram gather reads for rows [pos, pos + rows)
/// (the three tokens before `pos` and the rows), with the drawn `tokens` at
/// rows 1..=tokens.len(). Returns (window, `pos` within it): `gather` on it
/// hashes exactly what it hashes on the patched history (`at(i, back)` =
/// pos + i - back, `None` before the sequence: the window starts at
/// pos - 3, or at 0 when pos < 3, so "before the sequence" is unchanged).
pub(crate) fn engram_window(history: &[u32], pos: usize, rows: usize, tokens: &[u32]) -> Result<(Vec<u32>, usize)> {
    ensure!(
        rows == tokens.len() + 1 && pos.checked_add(rows).is_some_and(|end| end <= history.len()),
        "invalid device feed window"
    );
    let start = pos.saturating_sub(3);
    let mut window = history[start..pos + rows].to_vec();
    window[pos - start + 1..].copy_from_slice(tokens);
    Ok((window, pos - start))
}

/// Count into `/metrics` `spec_sampling` (server-wide; the fields are
/// documented on `spec_sampling::Counts`).
pub(crate) fn record(c: crate::model::spec_sampling::Counts) {
    crate::model::spec_sampling::record(&c);
}

/// Patch a fed round's placeholders in `history` (rows pos + 1 ..= pos + L)
/// and return the drawn tokens (`Model::resolve_feed`).
pub(crate) fn patch(history: &mut [u32], pos: usize, slot: &Slot) -> Result<Vec<u32>> {
    let tokens = slot.pending.tokens(slot.index, slot.rows)?;
    patch_tokens(history, pos, &tokens)?;
    Ok(tokens)
}

/// `patch` with the tokens given: they replace rows pos + 1 ..= pos + L,
/// which must be the history's last rows.
pub(crate) fn patch_tokens(history: &mut [u32], pos: usize, tokens: &[u32]) -> Result<()> {
    let end = pos + 1 + tokens.len();
    ensure!(history.len() == end, "device feed: the history does not end at the drafted rows");
    history[pos + 1..end].copy_from_slice(tokens);
    Ok(())
}

#[cfg(test)]
#[path = "spec_feed/tests.rs"]
mod tests;
