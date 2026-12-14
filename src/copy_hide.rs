//! `WW_PREFILL_COPY_HIDE=1`: hide the exposed prompt-path copies (prefill
//! lever 1, docs/notes/prefill-copy-hiding-2026-12-08.md). Boot-only, default off;
//! with the flag unset every call site takes its previous path unchanged.
//!
//! Three copies move; none changes a byte or a kernel:
//! - the MoE x staging to the peer (`moe::forward`): issued after the router
//!   read-back instead of before it, in row slices on the link's stage stream
//!   (`ds_moe_peer_stage_sliced`);
//! - the head-parallel attention mirror (`attention::apply_span`): on the
//!   owner's copy stream instead of its legacy stream, and the index picks
//!   only when they changed since the peer's last copy (`PeerPicks`);
//! - the layer-20 hand-off (`Runtime::move_activation`): stream-ordered on the
//!   destination's copy stream, no host wait (`ds_copy_peer_f32_hidden`).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

unsafe extern "C" {
    fn ds_copy_hide_counters(out: *mut u64);
}

fn parse_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(test)]
static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Tests only: `Some(on)` overrides the environment for the A/B/A identity
/// test (`model::batch::tests::cuda_prefill_copy_hide_matches`).
#[cfg(test)]
pub(crate) fn force(value: Option<bool>) {
    FORCED.store(value.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

/// `WW_PREFILL_COPY_HIDE=1` (exactly `1`; anything else is off).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(crate::env::var("WW_PREFILL_COPY_HIDE").ok().as_deref()))
}

pub(crate) const DEFAULT_SLICES: i32 = 8;
pub(crate) const MAX_SLICES: i32 = 16;

/// `WW_PREFILL_COPY_HIDE_SLICES` (1–16, default 8): row slices of the x
/// staging and of the layer-20 hand-off.
pub(crate) fn slices() -> i32 {
    static N: OnceLock<i32> = OnceLock::new();
    *N.get_or_init(|| crate::env::int_or("WW_PREFILL_COPY_HIDE_SLICES", DEFAULT_SLICES as u64) as i32)
}

/// The row ranges the native copies use (`ds_copy_hide_slice`): `n` clamped
/// to [1, 16] and to `rows`, slice `i` = `[rows * i / n, rows * (i + 1) / n)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn slice_plan(rows: usize, slices: i32) -> Vec<(usize, usize)> {
    if rows == 0 {
        return vec![(0, 0)];
    }
    let n = (slices.clamp(1, MAX_SLICES) as usize).min(rows);
    (0..n).map(|i| (rows * i / n, rows * (i + 1) / n)).collect()
}

/// Rows of the hand-off copy: 256-byte granules of `n` floats when they
/// divide it, else one row (a single slice).
pub(crate) fn handoff_rows(n: usize) -> usize {
    if n >= 64 && n.is_multiple_of(64) {
        n / 64
    } else {
        1
    }
}

static PICKS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Any writer of an attention state's picks buffer (an index selection)
/// calls this first; a held peer copy then no longer matches.
pub(crate) fn picks_written() {
    if enabled() {
        PICKS_EPOCH.fetch_add(1, Relaxed);
    }
}

#[cfg_attr(not(feature = "flashinfer-prefill"), allow(dead_code))]
pub(crate) fn picks_epoch() -> u64 {
    PICKS_EPOCH.load(Relaxed)
}

/// What the peer's persistent picks copy was made from: the selection epoch,
/// the attention state, the owner's picks buffer and both devices, and the
/// span shape (position, rows, width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PicksKey {
    pub epoch: u64,
    pub state: usize,
    pub src: usize,
    pub src_dev: i32,
    pub dst_dev: i32,
    pub pos: usize,
    pub batch: usize,
    pub width: usize,
}

/// The picks copy is skipped only when the peer holds a copy with the same
/// key and this layer runs no index selection of its own.
#[cfg_attr(not(feature = "flashinfer-prefill"), allow(dead_code))]
pub(crate) fn picks_copy_needed(held: Option<PicksKey>, want: PicksKey, select_layer: bool) -> bool {
    select_layer || held != Some(want)
}

/// The peer's persistent copy of the owner's index picks (head-parallel
/// prompt attention): one buffer per runtime, written only by the hidden
/// mirror's copy stream and read only by the peer's heads. Kept across
/// layers (a selection layer refreshes it, the next five layers of the group
/// reuse it) and across chunks; released with the other prompt buffers.
#[derive(Default)]
pub(crate) struct PeerPicks {
    key: Option<PicksKey>,
    buffer: Option<crate::runtime::Dev>,
}

#[cfg_attr(not(feature = "flashinfer-prefill"), allow(dead_code))]
impl PeerPicks {
    pub(crate) fn key(&self) -> Option<PicksKey> {
        self.key
    }
    /// Forget the content (after an error, or before the buffer is replaced).
    pub(crate) fn invalidate(&mut self) {
        self.key = None;
    }
    /// The held buffer if it is on `device` and holds at least `len` ints.
    pub(crate) fn buffer(&mut self, device: i32, len: usize) -> Option<*mut i32> {
        match &mut self.buffer {
            Some(b) if b.device() == device && b.len() >= len => Some(b.as_mut_ptr().cast()),
            _ => None,
        }
    }
    /// Replace the buffer (its old content is gone).
    pub(crate) fn replace(&mut self, buffer: crate::runtime::Dev) -> *mut i32 {
        self.key = None;
        let held = self.buffer.insert(buffer);
        held.as_mut_ptr().cast()
    }
    /// The copy for `key` was queued (the peer's heads wait for it).
    pub(crate) fn hold(&mut self, key: PicksKey) {
        self.key = Some(key);
    }
    /// Drop the buffer (between steps, with the other prompt buffers). Its
    /// pool return is fenced like any other peer-read buffer.
    pub(crate) fn release(&mut self) -> usize {
        self.key = None;
        self.buffer.take().map_or(0, |b| b.len() * 4)
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// MoE x stagings issued sliced after the router read-back.
    pub prefill_copy_hide_x_stages: u64,
    /// Their slice copies.
    pub prefill_copy_hide_slices: u64,
    /// Head-parallel mirrors issued on the owner's copy stream.
    pub prefill_copy_hide_mirrors: u64,
    /// Their picks copies.
    pub prefill_copy_hide_picks_copies: u64,
    /// Picks copies skipped (the peer already held the same picks).
    pub prefill_copy_hide_picks_skipped: u64,
    /// Layer-20 hand-off moves without the host wait.
    pub prefill_copy_hide_handoffs: u64,
    /// Their bytes.
    pub prefill_copy_hide_handoff_bytes: u64,
    /// Hand-offs that took the synchronous copy (stream tracking off).
    pub prefill_copy_hide_handoff_sync: u64,
}

fn stats_from(c: [u64; 8]) -> Stats {
    Stats {
        prefill_copy_hide_x_stages: c[0],
        prefill_copy_hide_slices: c[1],
        prefill_copy_hide_mirrors: c[2],
        prefill_copy_hide_picks_copies: c[3],
        prefill_copy_hide_picks_skipped: c[4],
        prefill_copy_hide_handoffs: c[5],
        prefill_copy_hide_handoff_bytes: c[6],
        prefill_copy_hide_handoff_sync: c[7],
    }
}

/// `/metrics` counters (top level); present only when the flag is on.
pub(crate) fn stats() -> Option<Stats> {
    if !enabled() {
        return None;
    }
    let mut c = [0u64; 8];
    unsafe { ds_copy_hide_counters(c.as_mut_ptr()) };
    Some(stats_from(c))
}

/// Tests only: the native counters whatever the flag reads now (the A/B/A
/// identity test compares them across arms whose forced value differs;
/// `stats()` returns `None` while forced off).
#[cfg(test)]
pub(crate) fn raw_stats() -> Stats {
    let mut c = [0u64; 8];
    unsafe { ds_copy_hide_counters(c.as_mut_ptr()) };
    stats_from(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn ds_copy_hide_slices(rows: usize, n: i32) -> i32;
        fn ds_copy_hide_slice(rows: usize, n: i32, i: i32, begin: *mut usize, end: *mut usize);
    }

    #[test]
    fn flag_parsing_is_strict_and_slices_are_bounded() {
        assert!(parse_enabled(Some("1")));
        for off in [None, Some(""), Some("0"), Some("true"), Some("2"), Some(" 1")] {
            assert!(!parse_enabled(off), "{off:?}");
        }
        // The slice count is a strict integer setting (src/env.rs INTS): out of range or garbage
        // fails the boot instead of reading the default (code-review-ops-2026-12-13 H3).
        let spec = crate::env::int_spec("WW_PREFILL_COPY_HIDE_SLICES").unwrap();
        assert_eq!((spec.min, spec.max), (1, MAX_SLICES as u64));
        assert_eq!(spec.parse("4"), Ok(4));
        assert_eq!(spec.parse("16"), Ok(16));
        for bad in ["0", "17", "-1", "x", " 16 "] {
            assert!(spec.parse(bad).is_err(), "{bad}");
        }
    }

    /// Every row lands in exactly one slice, slices are contiguous and in row
    /// order, sizes differ by at most one row, and the plan matches the native
    /// one row for row (the copies use `ds_copy_hide_slice`).
    #[test]
    fn x_slice_plan_partitions_rows_in_order_and_matches_native() {
        for rows in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 128, 10752, 12288, 12320, 32] {
            for slices in [-3, 0, 1, 2, 4, 7, 8, 12, 16, 17, 64] {
                let plan = slice_plan(rows, slices);
                let n = plan.len();
                assert_eq!(n as i32, unsafe { ds_copy_hide_slices(rows, slices) }, "rows {rows} slices {slices}");
                assert!(n >= 1 && n <= 16, "rows {rows} slices {slices}");
                if rows > 0 {
                    assert!(n <= rows);
                    assert_eq!(n, (slices.clamp(1, 16) as usize).min(rows));
                }
                assert_eq!(plan[0].0, 0);
                assert_eq!(plan[n - 1].1, rows);
                for w in plan.windows(2) {
                    assert_eq!(w[0].1, w[1].0, "contiguous");
                }
                let sizes: Vec<usize> = plan.iter().map(|(b, e)| e - b).collect();
                if rows > 0 {
                    assert!(sizes.iter().all(|&s| s > 0));
                    assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
                }
                assert_eq!(sizes.iter().sum::<usize>(), rows);
                for (i, &(b, e)) in plan.iter().enumerate() {
                    let (mut nb, mut ne) = (usize::MAX, usize::MAX);
                    unsafe { ds_copy_hide_slice(rows, slices, i as i32, &mut nb, &mut ne) };
                    assert_eq!((nb, ne), (b, e), "rows {rows} slices {slices} slice {i}");
                }
            }
        }
        // The production x staging: 12288 rows of 5120 halves in 8 slices.
        let plan = slice_plan(12288, 8);
        assert_eq!(plan.len(), 8);
        assert!(plan.iter().all(|(b, e)| e - b == 1536));
        assert_eq!(1536 * 5120 * 2, 15_728_640, "15.7 MB per slice");
    }

    #[test]
    fn handoff_rows_use_256_byte_granules() {
        // The four residual streams of a 12288-row chunk (BF16 in f32 slots).
        let n = 12288 * 4 * 5120 / 2;
        assert_eq!(handoff_rows(n), n / 64);
        assert_eq!(handoff_rows(12288 * 24), 12288 * 24 / 64);
        for n in [0, 1, 63, 65, 1000] {
            assert_eq!(handoff_rows(n), 1, "{n}");
        }
    }

    fn key(epoch: u64) -> PicksKey {
        PicksKey { epoch, state: 0x1000, src: 0x2000, src_dev: 0, dst_dev: 1, pos: 233_472, batch: 12288, width: 512 }
    }

    /// The decision over one chunk: layers 2..=19 in three groups of six that
    /// select at 2, 8 and 14. Only the three selection layers copy; any key
    /// change (another selection anywhere, another state, buffer, device or
    /// span) forces a copy; nothing held forces a copy.
    #[test]
    fn picks_copy_needed_only_after_a_selection_or_a_key_change() {
        let mut held: Option<PicksKey> = None;
        let mut epoch = 7;
        let mut copies = Vec::new();
        for layer in 2..20usize {
            let select = matches!(layer, 2 | 8 | 14);
            if select {
                epoch += 1; // `picks_written` before the selection
            }
            let want = key(epoch);
            if picks_copy_needed(held, want, select) {
                copies.push(layer);
                held = Some(want);
            }
        }
        assert_eq!(copies, [2, 8, 14], "15 of 18 picks copies skipped per chunk");
        let base = key(3);
        assert!(picks_copy_needed(None, base, false));
        assert!(!picks_copy_needed(Some(base), base, false));
        assert!(picks_copy_needed(Some(base), base, true), "a selection layer always copies");
        for changed in [
            PicksKey { epoch: 4, ..base },
            PicksKey { state: 0x1008, ..base },
            PicksKey { src: 0x3000, ..base },
            PicksKey { src_dev: 1, ..base },
            PicksKey { dst_dev: 0, ..base },
            PicksKey { pos: base.pos + 12288, ..base },
            PicksKey { batch: 10752, ..base },
            PicksKey { width: 256, ..base },
        ] {
            assert!(picks_copy_needed(Some(base), changed, false), "{changed:?}");
        }
    }

    #[test]
    fn stats_map_every_native_counter() {
        let s = stats_from([1, 2, 3, 4, 5, 6, 7, 8]);
        let v = serde_json::to_value(&s).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.len(), 8);
        let mut values: Vec<u64> = obj.values().map(|x| x.as_u64().unwrap()).collect();
        values.sort_unstable();
        assert_eq!(values, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(obj["prefill_copy_hide_slices"], 2);
        assert_eq!(obj["prefill_copy_hide_picks_skipped"], 5);
        assert_eq!(obj["prefill_copy_hide_handoff_sync"], 8);
    }

    unsafe extern "C" {
        fn cudaSetDevice(device: i32) -> i32;
        fn cudaMalloc(ptr: *mut *mut std::ffi::c_void, bytes: usize) -> i32;
        fn cudaFree(ptr: *mut std::ffi::c_void) -> i32;
        fn cudaMemcpy(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize, kind: i32) -> i32;
        fn cudaMemcpyAsync(
            dst: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            bytes: usize,
            kind: i32,
            stream: *mut std::ffi::c_void,
        ) -> i32;
        fn cudaMemset(ptr: *mut std::ffi::c_void, value: i32, bytes: usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
        fn ds_hop_debug_spin(device: i32, ns: u64) -> i32;
        fn ds_copy_hide_test_fault(fault: i32);
        fn ds_moe_peer_begin(link: *mut *mut std::ffi::c_void, primary: i32, peer: i32) -> i32;
        fn ds_moe_peer_prepare(
            link: *mut std::ffi::c_void,
            kind: crate::moe::PeerStorage,
            half: *const std::ffi::c_void,
            count: usize,
            rows: usize,
            bytes: *mut usize,
        ) -> i32;
        fn ds_moe_peer_stage_early(link: *mut std::ffi::c_void, input: *const std::ffi::c_void, bytes: usize) -> i32;
        fn ds_moe_peer_stage_sliced(
            link: *mut std::ffi::c_void,
            input: *const std::ffi::c_void,
            bytes: usize,
            rows: usize,
            slices: i32,
        ) -> i32;
        fn ds_moe_peer_stage_bytes(
            link: *mut std::ffi::c_void,
            input: *const std::ffi::c_void,
            bytes: usize,
            rows: usize,
            peer_x: *mut *mut std::ffi::c_void,
            peer_output: *mut *mut f32,
        ) -> i32;
        fn ds_moe_peer_end(link: *mut std::ffi::c_void) -> i32;
        fn ds_moe_peer_free(link: *mut std::ffi::c_void);
        fn ds_copy_peer_f32(dst_dev: i32, dst: *mut f32, src_dev: i32, src: *const f32, n: usize) -> i32;
        fn ds_copy_peer_f32_hidden(
            dst_dev: i32,
            dst: *mut f32,
            src_dev: i32,
            src: *const f32,
            n: usize,
            rows: usize,
            slices: i32,
        ) -> i32;
    }
    #[cfg(feature = "flashinfer-prefill")]
    unsafe extern "C" {
        fn ds4_attn_buffer_new() -> *mut std::ffi::c_void;
        fn ds4_attn_buffer_free(dev: i32, buffer: *mut std::ffi::c_void);
        fn ds4_attn_prepare_buffer(dev: i32, buffer: *mut std::ffi::c_void, capacity: usize, preserve: usize, oom: *mut i32) -> i32;
        fn ds4_attn_data(buffer: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn ds4_attn_flash_bytes_heads(pos: i32, batch: i32, compressed_rows: i32, width: i32, heads: i32) -> usize;
        fn ds4_attn_flash_page_bytes(rows: i32) -> usize;
        #[allow(clippy::too_many_arguments)]
        fn ds4_attn_flash_mirror(
            dst_dev: i32,
            dst_scratch: *mut std::ffi::c_void,
            src_dev: i32,
            src_scratch: *const std::ffi::c_void,
            pos: i32,
            batch: i32,
            compressed_rows: i32,
            width: i32,
            nheads: i32,
            peer_done: *mut std::ffi::c_void,
            dst_picks: *mut i32,
            src_picks: *const i32,
            store: *mut u8,
            mirrored: i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn ds4_attn_flash_mirror_hidden(
            dev: i32,
            scratch: *mut std::ffi::c_void,
            peer: i32,
            peer_scratch: *mut std::ffi::c_void,
            pos: i32,
            batch: i32,
            compressed_rows: i32,
            picks: *const i32,
            peer_picks: *mut i32,
            width: i32,
            nheads: i32,
            store: *mut u8,
            mirrored: i32,
            copy_picks: i32,
        ) -> i32;
        fn ds4_attn_flash_peer_join(dev: i32, scratch: *mut std::ffi::c_void) -> i32;
    }

    fn cu(code: i32, what: &str) -> anyhow::Result<()> {
        anyhow::ensure!(code == 0, "{what}: CUDA error {code}");
        Ok(())
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    const D2D: i32 = 3;
    const SPIN_NS: u64 = 20_000_000;

    /// Device buffers freed on every exit.
    struct Owned(Vec<(i32, *mut std::ffi::c_void)>);
    impl Owned {
        fn alloc(&mut self, device: i32, bytes: usize) -> anyhow::Result<*mut std::ffi::c_void> {
            let mut p = std::ptr::null_mut();
            cu(unsafe { cudaSetDevice(device) }, "set device")?;
            cu(unsafe { cudaMalloc(&mut p, bytes) }, "malloc")?;
            self.0.push((device, p));
            Ok(p)
        }
    }
    impl Drop for Owned {
        fn drop(&mut self) {
            for &(device, p) in &self.0 {
                unsafe {
                    cudaSetDevice(device);
                    cudaDeviceSynchronize();
                    cudaFree(p);
                }
            }
        }
    }
    fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut out = Vec::with_capacity(n + 8);
        while out.len() < n {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.extend_from_slice(&state.to_le_bytes());
        }
        out.truncate(n);
        out
    }
    fn sync_both() -> anyhow::Result<()> {
        for d in [0, 1] {
            cu(unsafe { cudaSetDevice(d) }, "set device")?;
            cu(unsafe { cudaDeviceSynchronize() }, "synchronize")?;
        }
        Ok(())
    }
    fn read(device: i32, src: *const std::ffi::c_void, bytes: usize) -> anyhow::Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        cu(unsafe { cudaSetDevice(device) }, "set device")?;
        cu(unsafe { cudaMemcpy(out.as_mut_ptr().cast(), src, bytes, D2H) }, "read back")?;
        Ok(out)
    }
    /// The producer arrives late: `fresh` is copied over `dst` on `device`'s
    /// legacy stream behind a 20 ms spin. Only stream order makes a consumer
    /// queued right after see `fresh`.
    fn late_write(device: i32, dst: *mut std::ffi::c_void, fresh: *const std::ffi::c_void, bytes: usize) -> anyhow::Result<()> {
        cu(unsafe { ds_hop_debug_spin(device, SPIN_NS) }, "spin")?;
        cu(unsafe { cudaSetDevice(device) }, "set device")?;
        cu(unsafe { cudaMemcpyAsync(dst, fresh, bytes, D2D, std::ptr::null_mut()) }, "late producer")
    }
    /// A reader queued on `device`'s legacy stream right after the copy under
    /// test (where the real consumer runs): what it sees is the landed data.
    fn legacy_reader(device: i32, src: *const std::ffi::c_void, check: *mut std::ffi::c_void, bytes: usize) -> anyhow::Result<()> {
        cu(unsafe { cudaSetDevice(device) }, "set device")?;
        cu(unsafe { cudaMemcpyAsync(check, src, bytes, D2D, std::ptr::null_mut()) }, "consumer read")
    }

    /// `WW_PREFILL_COPY_HIDE` copy identity on the hardware (two peer-capable
    /// GPUs, no weights): for each moved copy the destination bytes equal the
    /// default path's, the producer is waited for (a late producer behind a
    /// 20 ms spin on the source's legacy stream), and a consumer on the
    /// destination's legacy stream queued right after sees the landed data.
    /// - x staging: one 12288-row chunk (125.8 MB of halves), sliced 8 / 3 / 16 /
    ///   1 against `ds_moe_peer_stage_early`; negative control: the same with
    ///   the source wait skipped (fault 2) must miss the late producer.
    /// - layer-20 hand-off: the four residual streams of 12288 rows (503 MB)
    ///   against `ds_copy_peer_f32` (needs `WW_FREE_ALL_DEVICES=1`).
    /// - head-parallel mirror (flashinfer builds): window + compressed pages
    ///   (with and without the persistent page store) and picks of a chunk at
    ///   233,472 against `ds4_attn_flash_mirror`; `copy_picks` 0 leaves the
    ///   peer picks untouched.
    /// Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_FREE_ALL_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_prefill_copy_hide_copies_match -- --ignored --nocapture
    #[test]
    #[ignore = "requires two peer-capable CUDA devices"]
    fn cuda_prefill_copy_hide_copies_match() -> anyhow::Result<()> {
        use anyhow::ensure;
        use std::ffi::c_void;
        use std::ptr;
        let _lock = crate::hop::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (owner, peer) = (0, 1);
        let mut owned = Owned(Vec::new());
        // --- x staging ------------------------------------------------------
        let rows = 12288usize;
        let bytes = rows * 5120 * 2;
        let src = owned.alloc(owner, bytes)?;
        let fresh = owned.alloc(owner, bytes)?;
        let check = owned.alloc(peer, bytes)?;
        let first = random_bytes(bytes, 0x9e37_79b9_7f4a_7c15);
        cu(unsafe { cudaSetDevice(owner) }, "set device")?;
        cu(unsafe { cudaMemcpy(src, first.as_ptr().cast(), bytes, H2D) }, "upload")?;
        let mut link: *mut c_void = ptr::null_mut();
        let mut needed = 0usize;
        let result = (|| -> anyhow::Result<()> {
            cu(unsafe { ds_moe_peer_begin(&mut link, owner, peer) }, "begin")?;
            cu(unsafe { ds_moe_peer_prepare(link, crate::moe::PeerStorage::EarlyInput, ptr::null(), bytes, 0, &mut needed) }, "prepare early")?;
            cu(unsafe { ds_moe_peer_prepare(link, crate::moe::PeerStorage::Staging, src, bytes, 1, &mut needed) }, "prepare staging")?;
            // Reference: the default early staging.
            cu(unsafe { ds_moe_peer_stage_early(link, src, bytes) }, "early stage")?;
            let (mut px, mut out): (*mut c_void, *mut f32) = (ptr::null_mut(), ptr::null_mut());
            cu(unsafe { ds_moe_peer_stage_bytes(link, src, bytes, 1, &mut px, &mut out) }, "stage bytes")?;
            cu(unsafe { ds_moe_peer_end(link) }, "end")?;
            sync_both()?;
            let reference = read(peer, px, bytes)?;
            ensure!(reference == first, "reference staging did not land the source bytes");
            let early = px;
            for (round, slices) in [8, 3, 16, 1, 0].into_iter().enumerate() {
                // `0`: negative control, the hidden staging without its source wait.
                let negative = slices == 0;
                let data = random_bytes(bytes, 0x1234_5678 + round as u64);
                cu(unsafe { cudaSetDevice(owner) }, "set device")?;
                cu(unsafe { cudaMemcpy(fresh, data.as_ptr().cast(), bytes, H2D) }, "upload")?;
                cu(unsafe { cudaSetDevice(peer) }, "set device")?;
                cu(unsafe { cudaMemset(early, 0xff, bytes) }, "poison")?;
                cu(unsafe { cudaMemset(check, 0xff, bytes) }, "poison")?;
                sync_both()?;
                cu(unsafe { ds_moe_peer_begin(&mut link, owner, peer) }, "begin")?;
                late_write(owner, src, fresh, bytes)?;
                if negative {
                    unsafe { ds_copy_hide_test_fault(2) };
                }
                let staged = unsafe { ds_moe_peer_stage_sliced(link, src, bytes, rows, if negative { 8 } else { slices }) };
                unsafe { ds_copy_hide_test_fault(0) };
                cu(staged, "sliced stage")?;
                cu(unsafe { ds_moe_peer_stage_bytes(link, src, bytes, 1, &mut px, &mut out) }, "stage bytes")?;
                ensure!(px == early, "the consumer must get the early buffer");
                legacy_reader(peer, px, check, bytes)?;
                cu(unsafe { ds_moe_peer_end(link) }, "end")?;
                sync_both()?;
                let seen = read(peer, check, bytes)?;
                if negative {
                    ensure!(seen != data, "negative control: the unordered staging saw the late producer");
                    continue;
                }
                ensure!(seen == data, "slices {slices}: the peer's reader saw other bytes than the late producer's");
                ensure!(read(peer, early, bytes)? == data, "slices {slices}: x_early differs");
            }
            Ok(())
        })();
        if !link.is_null() {
            unsafe { ds_moe_peer_free(link) };
        }
        result?;
        // --- layer-20 hand-off ------------------------------------------------
        let n = rows * 4 * 5120 / 2;
        let hb = n * 4;
        let h_src = owned.alloc(owner, hb)?;
        let h_fresh = owned.alloc(owner, hb)?;
        let h_ref = owned.alloc(peer, hb)?;
        let h_dst = owned.alloc(peer, hb)?;
        let h_check = owned.alloc(peer, hb)?;
        let data = random_bytes(hb, 0xabcd_ef01);
        cu(unsafe { cudaSetDevice(owner) }, "set device")?;
        cu(unsafe { cudaMemcpy(h_fresh, data.as_ptr().cast(), hb, H2D) }, "upload")?;
        cu(unsafe { cudaMemset(h_src, 0, hb) }, "clear")?;
        cu(unsafe { cudaSetDevice(peer) }, "set device")?;
        cu(unsafe { cudaMemset(h_dst, 0xff, hb) }, "poison")?;
        cu(unsafe { cudaMemset(h_check, 0xff, hb) }, "poison")?;
        sync_both()?;
        late_write(owner, h_src, h_fresh, hb)?;
        let status = unsafe {
            ds_copy_peer_f32_hidden(peer, h_dst.cast(), owner, h_src.cast(), n, super::handoff_rows(n), super::DEFAULT_SLICES)
        };
        ensure!(status != 1, "the hidden hand-off declined: run with WW_FREE_ALL_DEVICES=1");
        cu(status, "hidden hand-off")?;
        legacy_reader(peer, h_dst, h_check, hb)?;
        sync_both()?;
        cu(unsafe { ds_copy_peer_f32(peer, h_ref.cast(), owner, h_src.cast(), n) }, "reference hand-off")?;
        sync_both()?;
        let reference = read(peer, h_ref, hb)?;
        ensure!(reference == data, "reference hand-off");
        ensure!(read(peer, h_check, hb)? == data, "layer 20's reader saw other bytes than the late producer's");
        ensure!(read(peer, h_dst, hb)? == reference, "hidden hand-off differs from the reference");
        // --- head-parallel mirror ---------------------------------------------
        #[cfg(feature = "flashinfer-prefill")]
        {
            let (pos, batch, width, heads) = (233_472i32, 12288i32, 512i32, 32i32);
            let compressed = (pos + batch) / 2;
            let scratch_bytes = unsafe { ds4_attn_flash_bytes_heads(pos, batch, compressed, width, heads) };
            let store_bytes = unsafe { ds4_attn_flash_page_bytes(compressed) };
            let picks_bytes = (batch * width) as usize * 4;
            struct Buffers(Vec<(i32, *mut c_void)>);
            impl Drop for Buffers {
                fn drop(&mut self) {
                    for &(d, b) in &self.0 {
                        unsafe {
                            cudaSetDevice(d);
                            cudaDeviceSynchronize();
                            ds4_attn_buffer_free(d, b);
                        }
                    }
                }
            }
            let mut buffers = Buffers(Vec::new());
            let mut scratch = |device: i32| -> anyhow::Result<(*mut c_void, *mut c_void)> {
                let b = unsafe { ds4_attn_buffer_new() };
                ensure!(!b.is_null(), "attention buffer");
                buffers.0.push((device, b));
                let mut oom = 0;
                cu(unsafe { ds4_attn_prepare_buffer(device, b, scratch_bytes, 0, &mut oom) }, "prepare scratch")?;
                Ok((b, unsafe { ds4_attn_data(b) }))
            };
            let (own, own_data) = scratch(owner)?;
            let (dst_a, dst_a_data) = scratch(peer)?;
            let (dst_b, dst_b_data) = scratch(peer)?;
            let pages = random_bytes(scratch_bytes, 0x5151_0001);
            let own_fresh = owned.alloc(owner, scratch_bytes)?;
            let picks = owned.alloc(owner, picks_bytes)?;
            let picks_a = owned.alloc(peer, picks_bytes)?;
            let picks_b = owned.alloc(peer, picks_bytes)?;
            let store_a = owned.alloc(peer, store_bytes)?;
            let store_b = owned.alloc(peer, store_bytes)?;
            let pick_data = random_bytes(picks_bytes, 0x5151_0002);
            cu(unsafe { cudaSetDevice(owner) }, "set device")?;
            cu(unsafe { cudaMemcpy(own_fresh, pages.as_ptr().cast(), scratch_bytes, H2D) }, "upload")?;
            cu(unsafe { cudaMemcpy(picks, pick_data.as_ptr().cast(), picks_bytes, H2D) }, "upload")?;
            for (store, mirrored) in [(false, 0), (true, 0), (true, compressed / 2)] {
                for copy_picks in [1, 0] {
                    cu(unsafe { cudaSetDevice(owner) }, "set device")?;
                    cu(unsafe { cudaMemset(own_data, 0, scratch_bytes) }, "clear")?;
                    cu(unsafe { cudaSetDevice(peer) }, "set device")?;
                    for (p, b) in [(dst_a_data, scratch_bytes), (dst_b_data, scratch_bytes), (picks_a, picks_bytes),
                                   (picks_b, picks_bytes), (store_a, store_bytes), (store_b, store_bytes)] {
                        cu(unsafe { cudaMemset(p, 0xff, b) }, "poison")?;
                    }
                    sync_both()?;
                    // Hidden path first, behind the late page producer.
                    late_write(owner, own_data, own_fresh, scratch_bytes)?;
                    cu(unsafe {
                        ds4_attn_flash_mirror_hidden(owner, own, peer, dst_b, pos, batch, compressed, picks.cast(),
                            picks_b.cast(), width, heads, if store { store_b.cast() } else { ptr::null_mut() },
                            mirrored, copy_picks)
                    }, "hidden mirror")?;
                    cu(unsafe { ds4_attn_flash_peer_join(owner, own) }, "join")?;
                    sync_both()?;
                    cu(unsafe {
                        ds4_attn_flash_mirror(peer, dst_a, owner, own, pos, batch, compressed, width, heads,
                            ptr::null_mut(), picks_a.cast(), picks.cast(),
                            if store { store_a.cast() } else { ptr::null_mut() }, mirrored)
                    }, "reference mirror")?;
                    sync_both()?;
                    let what = format!("store {store} mirrored {mirrored} copy_picks {copy_picks}");
                    ensure!(read(peer, dst_b_data, scratch_bytes)? == read(peer, dst_a_data, scratch_bytes)?, "{what}: peer pages differ");
                    ensure!(read(peer, store_b, store_bytes)? == read(peer, store_a, store_bytes)?, "{what}: peer page store differs");
                    let got = read(peer, picks_b, picks_bytes)?;
                    if copy_picks == 1 {
                        ensure!(got == read(peer, picks_a, picks_bytes)? && got == pick_data, "{what}: peer picks differ");
                    } else {
                        ensure!(got.iter().all(|&b| b == 0xff), "{what}: a skipped picks copy wrote the peer picks");
                    }
                }
            }
            drop(buffers);
        }
        Ok(())
    }
}
