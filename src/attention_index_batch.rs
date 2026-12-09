//! Batched decode index selection (`WW_INDEX_SELECT_BATCH=1`, default off;
//! `WW_INDEX_SELECT_RADIX=1` adds the stage 2 radix select). Design and
//! exactness argument: `docs/notes/index-select-batch-2026-12-07.md`.
//!
//! Without the flag every session runs `device_select` at its index layer:
//! per scan tile one `ds4_attn_index_select` call, i.e. causal ids, the
//! scorer, and ~8 small selection launches. With it, grouped decode
//! (`forward_group`) queues each session's tiles as jobs (the same tiles,
//! queries, weights, widths, positions and outputs `device_select` would
//! pass) and runs them after the span loop, before the grouped attention
//! launch that reads the picks: one batched `index_ids`, the unchanged
//! per-job scorer, then one selection sequence over the rows of every job
//! (`native/attention_index_batch.cuh`). Stage 1 batches today's sampled
//! selection (layer 20's candidate blocks stay per job); the radix stage
//! selects the top 512 and layer 20's top 2048 blocks in three launches each.
//! Jobs are grouped so that one group's workspace stays within
//! `WW_INDEX_SELECT_BATCH_MIB` (default 64, the decode arena's slice limit)
//! and 64 jobs.
use super::{
    cuda_ok, IndexTile, CANDIDATE_LAYER, INDEX_DIM, INDEX_HEADS, TOP, TOP_BLOCKS,
};
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Result};
use std::{
    ffi::c_void,
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        OnceLock,
    },
};

unsafe extern "C" {
    fn ds4_attn_index_batch_job_bytes() -> usize;
    fn ds4_attn_index_batch_max_jobs() -> i32;
    fn ds4_attn_index_batch_bytes(jobs: *const Job, count: i32, flags: i32, bytes: *mut usize) -> i32;
    fn ds4_attn_index_batch(dev: i32, work: *mut u8, jobs: *const Job, count: i32, flags: i32) -> i32;
}

/// `flags` bit 0 of the native batch: radix select.
pub(super) const FLAG_RADIX: i32 = 1;
/// `flags` bit 1 (fixtures): ids and scores are already in the workspace.
#[cfg(test)]
pub(super) const FLAG_PREPARED: i32 = 2;
/// Jobs per native batch (`ib_max_jobs`).
pub(super) const MAX_JOBS: usize = 64;

/// `native/attention_index_batch.cuh::IndexBatchJob`: one scan tile.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Job {
    /// Buffer handle of the session's packed index keys.
    pub keys: *const c_void,
    pub queries: *const f32,
    pub weights: *const f32,
    /// Filtered tiles: the rows' candidate blocks (layer 20's output).
    pub candidates: *const i32,
    pub picks: *mut i32,
    /// Layer 20: the rows' candidate blocks to write.
    pub out_blocks: *mut i32,
    pub width: i32,
    pub pos: i32,
    pub ratio: i32,
    pub rows: i32,
    pub score_mode: i32,
    pub pad: i32,
}

fn flag(name: &str) -> bool {
    crate::env::var_os(name).is_some_and(|v| v == "1")
}

/// `WW_INDEX_SELECT_BATCH=1`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(on) = crate::runtime_flags::INDEX_SELECT_BATCH.flag() {
        return on;
    }
    *ON.get_or_init(|| flag("WW_INDEX_SELECT_BATCH"))
}

/// `WW_INDEX_SELECT_RADIX=1` (only read by the batched path).
pub(crate) fn radix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(on) = crate::runtime_flags::INDEX_SELECT_RADIX.flag() {
        return on;
    }
    *ON.get_or_init(|| flag("WW_INDEX_SELECT_RADIX"))
}

pub(crate) fn parse_budget(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(64)
        .saturating_mul(1 << 20)
}

/// `WW_INDEX_SELECT_BATCH_MIB`: workspace bound of one group (default 64).
fn budget() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    if let Some(bytes) = crate::runtime_flags::INDEX_SELECT_BATCH_MIB.get() {
        return bytes as usize;
    }
    *BYTES.get_or_init(|| parse_budget(crate::env::var("WW_INDEX_SELECT_BATCH_MIB").ok().as_deref()))
}

static LAYERS: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static JOBS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static DISCARDED: AtomicU64 = AtomicU64::new(0);
static UNBATCHED: AtomicU64 = AtomicU64::new(0);

/// Counters for `/metrics` (`index_select_batch`), present with the flag.
#[derive(serde::Serialize, Clone, Debug, Default)]
pub(crate) struct Stats {
    /// Index layers that ran a batch.
    layers: u64,
    /// Native batches (one workspace each).
    groups: u64,
    jobs: u64,
    rows: u64,
    /// Jobs dropped because their span failed after queuing.
    discarded: u64,
    /// Sessions that took `device_select` although a batch was offered
    /// (FP8 score mode).
    unbatched: u64,
    radix: bool,
}

pub(crate) fn stats() -> Option<Stats> {
    enabled().then(|| Stats {
        layers: LAYERS.load(Relaxed),
        groups: GROUPS.load(Relaxed),
        jobs: JOBS.load(Relaxed),
        rows: ROWS.load(Relaxed),
        discarded: DISCARDED.load(Relaxed),
        unbatched: UNBATCHED.load(Relaxed),
        radix: radix(),
    })
}

/// The queued selections of one index layer (all sessions).
#[derive(Default)]
pub(crate) struct Batch {
    /// The caller's span whose selection is being queued.
    span: usize,
    /// Index queries and weights, read by the scorer at the flush.
    held: Vec<(usize, Dev, Dev)>,
    jobs: Vec<(usize, Job)>,
}

impl Batch {
    pub(crate) fn new() -> Self {
        Self::default()
    }
    pub(crate) fn set_span(&mut self, span: usize) {
        self.span = span;
    }
    /// A span failed after its jobs were queued; its state (picks, keys,
    /// blocks) is about to be reset.
    pub(crate) fn discard_span(&mut self, span: usize) {
        let before = self.jobs.len();
        self.jobs.retain(|(s, _)| *s != span);
        self.held.retain(|(s, _, _)| *s != span);
        DISCARDED.fetch_add((before - self.jobs.len()) as u64, Relaxed);
    }
}

/// The jobs of one session's selection: `device_select`'s tiles with the
/// pointers it passes to `ds4_attn_index_select` for each.
#[allow(clippy::too_many_arguments)]
pub(super) fn session_jobs(
    tiles: &[IndexTile],
    layer: usize,
    pos: usize,
    ratio: usize,
    keys: *const c_void,
    q: *const f32,
    w: *const f32,
    blocks: *mut i32,
    picks: *mut i32,
) -> Vec<Job> {
    tiles
        .iter()
        .map(|tile| {
            let t = tile.t;
            let b = if blocks.is_null() || !(tile.filtered || layer == CANDIDATE_LAYER) {
                blocks
            } else {
                blocks.wrapping_add(t * TOP_BLOCKS)
            };
            Job {
                keys,
                queries: q.wrapping_add(t * INDEX_HEADS * INDEX_DIM),
                weights: w.wrapping_add(t * INDEX_HEADS),
                candidates: if tile.filtered { b } else { ptr::null() },
                picks: picks.wrapping_add(t * TOP),
                out_blocks: if layer == CANDIDATE_LAYER {
                    b
                } else {
                    ptr::null_mut()
                },
                width: tile.width as i32,
                pos: (pos + t) as i32,
                ratio: ratio as i32,
                rows: tile.rows as i32,
                score_mode: tile.score_mode,
                pad: 0,
            }
        })
        .collect()
}

/// Whether the native batch takes every tile (FP8 scorers need a query
/// staging buffer the batch does not lay out; prompt v2 tiles, modes 8 and
/// 9, have their own select path and are prompt-only anyway).
pub(super) fn batchable(tiles: &[IndexTile]) -> bool {
    !tiles.is_empty() && tiles.iter().all(|t| !matches!(t.score_mode, 3 | 4 | 8 | 9))
}

/// Queue one session's tiles. The queries and weights stay alive until the
/// layer's flush.
pub(super) fn queue(batch: &mut Batch, jobs: Vec<Job>, q: Dev, w: Dev) {
    let span = batch.span;
    batch.jobs.extend(jobs.into_iter().map(|j| (span, j)));
    batch.held.push((span, q, w));
}

pub(super) fn count_unbatched() {
    UNBATCHED.fetch_add(1, Relaxed);
}

/// Contiguous groups of at most `max_jobs` jobs whose workspace (`bytes` of
/// a candidate group) stays within `budget`; a job that alone exceeds the
/// budget forms its own group.
pub(super) fn plan_groups(
    count: usize,
    max_jobs: usize,
    budget: usize,
    mut bytes: impl FnMut(std::ops::Range<usize>) -> Result<usize>,
) -> Result<Vec<std::ops::Range<usize>>> {
    let mut groups = Vec::new();
    let mut start = 0;
    while start < count {
        let mut end = start + 1;
        while end < count && end - start < max_jobs && bytes(start..end + 1)? <= budget {
            end += 1;
        }
        groups.push(start..end);
        start = end;
    }
    Ok(groups)
}

fn native_bytes(jobs: &[Job], flags: i32) -> Result<usize> {
    let mut bytes = 0;
    cuda_ok(
        unsafe { ds4_attn_index_batch_bytes(jobs.as_ptr(), jobs.len() as i32, flags, &mut bytes) },
        "sizing the batched index selection",
    )?;
    Ok(bytes)
}

/// Run the queued selections of one layer. Every launch goes to this
/// device's legacy stream, before the grouped attention that reads the
/// picks; the workspace and the held queries are dropped after the last
/// launch that reads them has been enqueued.
pub(crate) fn run_layer(rt: &mut Runtime, batch: &mut Batch) -> Result<()> {
    if batch.jobs.is_empty() {
        batch.held.clear();
        return Ok(());
    }
    ensure!(layout_matches(), "native IndexBatchJob layout differs from the Rust job");
    let jobs: Vec<Job> = batch.jobs.drain(..).map(|(_, j)| j).collect();
    let flags = if radix() { FLAG_RADIX } else { 0 };
    let groups = plan_groups(jobs.len(), MAX_JOBS, budget(), |r| native_bytes(&jobs[r], flags))?;
    LAYERS.fetch_add(1, Relaxed);
    for group in groups {
        let part = &jobs[group];
        let bytes = native_bytes(part, flags)?;
        let mut work = rt.buffer(bytes.div_ceil(4).max(1))?;
        cuda_ok(
            unsafe {
                ds4_attn_index_batch(
                    rt.device,
                    work.as_mut_ptr().cast(),
                    part.as_ptr(),
                    part.len() as i32,
                    flags,
                )
            },
            "ranking batched index keys on GPU",
        )?;
        GROUPS.fetch_add(1, Relaxed);
        JOBS.fetch_add(part.len() as u64, Relaxed);
        ROWS.fetch_add(part.iter().map(|j| j.rows as u64).sum(), Relaxed);
    }
    batch.held.clear();
    Ok(())
}

/// The native job layout matches `Job`.
pub(super) fn layout_matches() -> bool {
    let bytes = unsafe { ds4_attn_index_batch_job_bytes() };
    let max = unsafe { ds4_attn_index_batch_max_jobs() };
    bytes == size_of::<Job>() && max as usize == MAX_JOBS
}

#[cfg(test)]
pub(super) fn bytes_for(jobs: &[Job], flags: i32) -> Result<usize> {
    native_bytes(jobs, flags)
}

/// Exposed for the GPU fixtures.
#[cfg(test)]
pub(super) unsafe fn run_native(dev: i32, work: *mut u8, jobs: &[Job], flags: i32) -> i32 {
    unsafe { ds4_attn_index_batch(dev, work, jobs.as_ptr(), jobs.len() as i32, flags) }
}

#[cfg(test)]
mod tests {
    use super::super::{index_tiles, IndexTile, BLOCK, CANDIDATE_LAYER, INDEX_CALL_POSITIONS};
    use super::*;

    #[test]
    fn job_layout_matches_native() {
        assert!(layout_matches());
        assert_eq!(size_of::<Job>(), 72);
    }

    /// Fake device addresses: only the offsets matter.
    fn base(at: usize) -> usize {
        at << 32
    }

    #[test]
    fn session_jobs_pack_the_device_select_tiles() {
        let keys = base(1) as *const c_void;
        let q = base(2) as *const f32;
        let w = base(3) as *const f32;
        let blocks = base(4) as *mut i32;
        let picks = base(5) as *mut i32;
        // Layer 20 at a 404k context: 2,097,152 / 404k = 5 rows per tile.
        let (pos, n, ratio) = (404_000, 8, 1);
        let max_len = (pos + n) / ratio;
        let tiles = index_tiles(false, CANDIDATE_LAYER, pos, n, ratio, max_len);
        assert_eq!(
            tiles.iter().map(|t| (t.t, t.rows, t.width, t.filtered)).collect::<Vec<_>>(),
            vec![(0, 5, 404_005, false), (5, 3, 404_008, false)]
        );
        let jobs = session_jobs(&tiles, CANDIDATE_LAYER, pos, ratio, keys, q, w, blocks, picks);
        assert_eq!(jobs.len(), 2);
        for (job, tile) in jobs.iter().zip(&tiles) {
            let t = tile.t;
            assert_eq!(job.keys, keys);
            assert_eq!(job.queries as usize, q as usize + 4 * t * INDEX_HEADS * INDEX_DIM);
            assert_eq!(job.weights as usize, w as usize + 4 * t * INDEX_HEADS);
            assert_eq!(job.picks as usize, picks as usize + 4 * t * TOP);
            assert!(job.candidates.is_null());
            assert_eq!(job.out_blocks as usize, blocks as usize + 4 * t * TOP_BLOCKS);
            assert_eq!((job.width, job.pos, job.ratio, job.rows), (tile.width as i32, (pos + t) as i32, 1, tile.rows as i32));
            assert_eq!(job.score_mode, tile.score_mode);
        }
        // Layer 20 below the block budget: no candidate blocks to write.
        let tiles = index_tiles(false, CANDIDATE_LAYER, 9000, 4, 1, 9004);
        let jobs = session_jobs(&tiles, CANDIDATE_LAYER, 9000, 1, keys, q, w, ptr::null_mut(), picks);
        assert!(jobs.iter().all(|j| j.out_blocks.is_null() && j.candidates.is_null()));
        // A ratio-2 owner layer: one tile, no blocks.
        let tiles = index_tiles(false, 2, 404_000, 9, 2, 202_004);
        assert_eq!(tiles.len(), 1);
        assert_eq!((tiles[0].rows, tiles[0].width), (9, 202_004));
        let jobs = session_jobs(&tiles, 2, 404_000, 2, keys, q, w, blocks, picks);
        assert!(jobs[0].out_blocks.is_null() && jobs[0].candidates.is_null());
        assert_eq!(jobs[0].ratio, 2);
        // Filtered layers read the candidate blocks of their rows.
        let tiles = index_tiles(false, 28, 404_000, 7, 1, 404_007);
        assert_eq!(tiles.len(), 1);
        assert!(tiles[0].filtered);
        assert_eq!((tiles[0].rows, tiles[0].width), (7, TOP_BLOCKS * BLOCK));
        let jobs = session_jobs(&tiles, 28, 404_000, 1, keys, q, w, blocks, picks);
        assert_eq!(jobs[0].candidates as usize, blocks as usize);
        assert!(jobs[0].out_blocks.is_null());
        // The tile bound holds for every tile.
        for tile in index_tiles(false, CANDIDATE_LAYER, 1_000_000, 30, 1, 1_000_030) {
            assert!(tile.rows * tile.width <= INDEX_CALL_POSITIONS + tile.width);
            assert!(tile.rows >= 1);
        }
    }

    #[test]
    fn fp8_scorers_are_not_batched() {
        let tile = |score_mode| IndexTile { t: 0, rows: 4, width: 50_000, filtered: false, score_mode };
        assert!(batchable(&[tile(2), tile(5), tile(0), tile(1)]));
        assert!(!batchable(&[tile(2), tile(3)]));
        assert!(!batchable(&[tile(4)]));
        assert!(!batchable(&[]));
    }

    #[test]
    fn groups_respect_budget_and_job_cap() {
        let sizes = [10usize, 20, 30, 100, 5, 5, 5];
        let bytes = |r: std::ops::Range<usize>| Ok(sizes[r].iter().sum::<usize>());
        let groups = plan_groups(sizes.len(), 64, 60, bytes).unwrap();
        // 10+20+30 = 60 fits; 100 alone exceeds the budget; 5+5+5.
        assert_eq!(groups, vec![0..3, 3..4, 4..7]);
        let groups = plan_groups(sizes.len(), 2, 1000, bytes).unwrap();
        assert_eq!(groups, vec![0..2, 2..4, 4..6, 6..7]);
        assert!(plan_groups(0, 64, 60, bytes).unwrap().is_empty());
        // Every job in exactly one group, in order.
        let groups = plan_groups(70, 64, usize::MAX, |_| Ok(0)).unwrap();
        assert_eq!(groups, vec![0..64, 64..70]);
    }

    #[test]
    fn budget_parses_mib() {
        assert_eq!(parse_budget(None), 64 << 20);
        assert_eq!(parse_budget(Some("128")), 128 << 20);
        assert_eq!(parse_budget(Some("0")), 64 << 20);
        assert_eq!(parse_budget(Some("x")), 64 << 20);
    }

    fn job(width: usize, rows: usize) -> Job {
        Job {
            keys: base(1) as *const c_void,
            queries: ptr::null(),
            weights: ptr::null(),
            candidates: ptr::null(),
            picks: base(5) as *mut i32,
            out_blocks: ptr::null_mut(),
            width: width as i32,
            pos: (width * 2) as i32,
            ratio: 2,
            rows: rows as i32,
            score_mode: 2,
            pad: 0,
        }
    }

    /// Native workspace sizes (host-only planning, no CUDA call without
    /// candidate blocks): the scorer's ids and scores dominate, so the
    /// default 64 MiB group takes four 202k x 8 sessions in stage 1.
    #[test]
    fn workspace_bytes_cover_the_scorer_and_selection() {
        for flags in [0, FLAG_RADIX] {
            let one = bytes_for(&[job(202_004, 8)], flags).unwrap();
            assert!(one >= 202_004 * 8 * 8, "{one}");
            assert!(one <= 202_004 * 8 * 8 * 5 / 4, "{one}");
            let four = bytes_for(&vec![job(202_004, 8); 4], flags).unwrap();
            assert!(four <= 64 << 20, "{four}");
            let groups = plan_groups(6, MAX_JOBS, 64 << 20, |r| bytes_for(&vec![job(202_004, 8); r.len()], flags)).unwrap();
            assert_eq!(groups.len(), 2);
            // Ragged rows and widths: additive within the 256-byte slices.
            let mixed = [job(16_384, 7), job(25_000, 1), job(404_005, 5)];
            let sum: usize = mixed.iter().map(|j| bytes_for(&[*j], flags).unwrap()).sum();
            let all = bytes_for(&mixed, flags).unwrap();
            assert!(all <= sum && all + 3 * 512 >= sum, "{all} {sum}");
        }
        assert!(bytes_for(&[], 0).is_err());
        assert!(bytes_for(&vec![job(100, 1); MAX_JOBS + 1], 0).is_err());
        let mut fp8 = job(20_000, 2);
        fp8.score_mode = 3;
        assert!(bytes_for(&[fp8], 0).is_err());
    }

    // ---------------------------------------------------------------------
    // CPU models of the native selection arithmetic.

    const SORT_TILE: usize = 4096;
    const SAMPLE_SIZE: usize = 2048;

    fn index_order(score: f32, id: i32) -> u64 {
        let mut bits = score.to_bits();
        bits ^= if bits >> 31 != 0 { 0xffff_ffff } else { 0x8000_0000 };
        (u64::from(bits) << 32) | u64::from(!(id as u32))
    }

    fn rank(score: f32, id: i32) -> u64 {
        if id < 0 { 0 } else { index_order(score, id) }
    }

    fn compact(n: usize) -> usize {
        let tiles = n.div_ceil(SORT_TILE);
        (tiles - 1) * TOP + (n - (tiles - 1) * SORT_TILE).min(TOP)
    }

    /// `chronological_ids<k>` of a selected key multiset (at most k).
    fn chrono_k(selected: &[u64], k: usize) -> Vec<i32> {
        let mut out: Vec<u32> = selected.iter().map(|&k| if k != 0 { !(k as u32) } else { u32::MAX }).collect();
        out.resize(k, u32::MAX);
        out.sort_unstable();
        out.into_iter().map(|v| v as i32).collect()
    }
    fn chrono(selected: &[u64]) -> Vec<i32> {
        chrono_k(selected, TOP)
    }

    /// Today's output: the k largest keys, chronologically.
    fn reference_k(keys: &[u64], k: usize) -> Vec<i32> {
        let mut sorted = keys.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.truncate(k);
        chrono_k(&sorted, k)
    }
    fn reference(keys: &[u64]) -> Vec<i32> {
        reference_k(keys, TOP)
    }

    /// The bin holding the `need`-th largest key (`ib_find_bin`).
    fn find_bin(h: &[u32], need: u32) -> (usize, u32) {
        let mut run = 0u32;
        for b in (0..h.len()).rev() {
            if run < need && run + h[b] >= need {
                return (b, run);
            }
            run += h[b];
        }
        (0, run - h[0])
    }

    /// `ib_hist` + `ib_rcollect` + `ib_rfinish` on one row (K = 512).
    fn radix(keys: &[u64]) -> Vec<i32> {
        radix_k(keys, TOP)
    }
    fn radix_k(keys: &[u64], top: usize) -> Vec<i32> {
        let width = keys.len();
        let mut h = vec![0u32; 1 << 12];
        for &k in keys {
            h[(k >> 52) as usize] += 1;
        }
        let (bin, above) = find_bin(&h, top as u32);
        let sure: Vec<u64> = keys.iter().copied().filter(|&k| (k >> 52) as usize > bin).collect();
        let bnd_all: Vec<u64> = keys.iter().copied().filter(|&k| (k >> 52) as usize == bin).collect();
        assert_eq!(sure.len() as u32, above);
        assert!(sure.len() < top);
        // The kernel reads these from shared memory, the global list or the
        // filtered row depending on their count; the set is the same.
        let bnd = bnd_all;
        let selected = width.min(top);
        let need = selected - sure.len();
        let mut cutoff = 0u64;
        if need < bnd.len() {
            let mut prefix = (bin as u64) << 52;
            let mut mask = 0xfffu64 << 52;
            let mut remaining = need as u32;
            for level in 0..5 {
                let shift = if level < 4 { 41 - 11 * level } else { 0 };
                let digit: u64 = if level < 4 { 0x7ff } else { 0xff };
                let mut h = vec![0u32; 1 << 11];
                for &k in &bnd {
                    if k & mask == prefix {
                        h[((k >> shift) & digit) as usize] += 1;
                    }
                }
                let (d, above) = find_bin(&h, remaining);
                remaining -= above;
                prefix |= (d as u64) << shift;
                mask |= digit << shift;
                if h[d] == remaining {
                    break;
                }
            }
            cutoff = prefix;
        }
        // Masked keys are all zero (the only equal keys); they leave -1, the
        // prefilled slot value, so only nonzero winners are written.
        let mut out = sure;
        out.extend(bnd.iter().copied().filter(|&k| k != 0 && k >= cutoff));
        assert!(out.len() <= selected);
        let zeros = keys.iter().filter(|&&k| k == 0).count();
        assert!(out.len() + zeros >= selected);
        chrono_k(&out, top)
    }

    /// Stage 1's per-row chain (`ib_rescue`): tile passes ping-pong between
    /// rows of c1 and c2 slots, then the final selection.
    fn rescue(keys: &[u64]) -> Vec<i32> {
        let width = keys.len();
        let c1 = if width > SORT_TILE { compact(width) } else { 0 };
        let c2 = if c1 > SORT_TILE { compact(c1) } else { 0 };
        let mut temp = vec![0u64; c1];
        let mut temp2 = vec![0u64; c2];
        let (mut n, mut p) = (width, 0usize);
        while n > SORT_TILE {
            let src: Vec<u64> = if p == 0 { keys.to_vec() } else if p % 2 == 1 { temp[..n].to_vec() } else { temp2[..n].to_vec() };
            let dst = if p % 2 == 1 { &mut temp2 } else { &mut temp };
            let tiles = n.div_ceil(SORT_TILE);
            for tile in 0..tiles {
                let first = tile * SORT_TILE;
                let count = SORT_TILE.min(n - first);
                let mut part = src[first..first + count].to_vec();
                part.sort_unstable_by(|a, b| b.cmp(a));
                let keep = count.min(TOP);
                assert!(tile * TOP + keep <= dst.len(), "pass {p} overflows its {} slots", dst.len());
                dst[tile * TOP..tile * TOP + keep].copy_from_slice(&part[..keep]);
            }
            n = compact(n);
            p += 1;
        }
        let src: Vec<u64> = if p == 0 { keys.to_vec() } else if p % 2 == 1 { temp[..n].to_vec() } else { temp2[..n].to_vec() };
        let mut part = src;
        part.sort_unstable_by(|a, b| b.cmp(a));
        part.truncate(TOP.min(width));
        chrono(&part)
    }

    /// The sampled fast path (`ib_sample` .. `ib_finish`): any threshold whose
    /// qualifiers number 512..2048 yields the same set.
    fn sampled(keys: &[u64], threshold: u64) -> Option<Vec<i32>> {
        let above: Vec<u64> = keys.iter().copied().filter(|&k| k >= threshold).collect();
        if above.len() < TOP || above.len() > SAMPLE_SIZE {
            return None;
        }
        let mut sorted = above;
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.truncate(TOP);
        Some(chrono(&sorted))
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    /// Rows with exact ties, both zeros, both NaN signs, infinities, masked
    /// slots, all-equal rows, few valid keys and narrow score ranges.
    fn row(kind: usize, width: usize, rng: &mut Lcg) -> Vec<u64> {
        (0..width)
            .map(|id| {
                let r = rng.next();
                let visible = match kind {
                    5 => id < 300,
                    _ => id + 3 < width,
                };
                let score = match kind {
                    0 => (r >> 8) as f32 / 1024.0 - 4096.0,
                    1 => ((r % 37) as f32 - 18.0) * 0.25,
                    2 => match r % 9 {
                        0 => f32::NAN,
                        1 => -f32::NAN,
                        2 => f32::INFINITY,
                        3 => f32::NEG_INFINITY,
                        4 => 0.0,
                        5 => -0.0,
                        6 => f32::from_bits(r & 0x007f_ffff),
                        _ => (r % 5) as f32,
                    },
                    3 => 1.5,
                    4 => 100.0 + (r % 4096) as f32 * 1e-5,
                    _ => (r % 1000) as f32,
                };
                rank(score, if visible { id as i32 } else { -1 })
            })
            .collect()
    }

    #[test]
    fn radix_model_selects_the_exact_top_512() {
        let mut rng = Lcg(7);
        for width in [300, 512, 513, 4096, 8191, 16_384, 25_000, 70_001] {
            for kind in 0..6 {
                let keys = row(kind, width, &mut rng);
                let expected = reference(&keys);
                assert_eq!(radix(&keys), expected, "width {width} kind {kind}");
                assert_eq!(rescue(&keys), expected, "width {width} kind {kind}");
                let mut sorted = keys.clone();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                if width > SAMPLE_SIZE {
                    if let Some(got) = sampled(&keys, sorted[1000]) {
                        assert_eq!(got, expected);
                    }
                }
            }
        }
    }

    /// `rank_blocks` on the host.
    fn block_keys(scores: &[f32], visible: usize) -> Vec<u64> {
        (0..scores.len().div_ceil(8))
            .map(|id| {
                let first = id * 8;
                let mut peak = f32::NEG_INFINITY;
                for &v in &scores[first..(first + 8).min(visible).max(first)] {
                    // fmaxf: a NaN operand yields the other one.
                    peak = if peak.is_nan() { v } else if v.is_nan() { peak } else { peak.max(v) };
                }
                if first < visible && first + 8 >= visible {
                    peak = f32::INFINITY;
                }
                if first < visible { index_order(peak, id as i32) } else { 0 }
            })
            .collect()
    }

    #[test]
    fn radix_model_selects_the_exact_candidate_blocks() {
        let mut rng = Lcg(13);
        for width in [16_391, 40_000, 70_001] {
            for kind in 0..6 {
                let scores: Vec<f32> = row(kind, width, &mut rng).iter().map(|&k| f32::from_bits((k >> 32) as u32)).collect();
                for visible in [width, width - 5, 9_000] {
                    let keys = block_keys(&scores, visible);
                    assert_eq!(radix_k(&keys, TOP_BLOCKS), reference_k(&keys, TOP_BLOCKS), "width {width} kind {kind} visible {visible}");
                }
            }
        }
    }

    #[test]
    fn rescue_buffers_hold_every_pass() {
        // Widths up to the per-call bound (2,097,152 positions in one row).
        for width in [4097, 8192, 202_004, 404_008, 524_288, 1_048_576, 2_097_152] {
            let c1 = compact(width);
            let c2 = if c1 > SORT_TILE { compact(c1) } else { 0 };
            let mut n = width;
            let mut p = 0;
            while n > SORT_TILE {
                let next = compact(n);
                assert!(next <= if p % 2 == 0 { c1 } else { c2 }, "width {width} pass {p}");
                n = next;
                p += 1;
            }
            assert!(p <= 4);
        }
    }

    #[test]
    fn rank_keys_are_unique_and_nonzero_when_visible() {
        let mut rng = Lcg(11);
        let keys = row(2, 10_000, &mut rng);
        let mut seen: Vec<u64> = keys.iter().copied().filter(|&k| k != 0).collect();
        let n = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), n);
        // Earlier positions win exact ties.
        assert!(index_order(1.0, 3) > index_order(1.0, 4));
        assert!(index_order(f32::NAN, 9) > index_order(f32::INFINITY, 0));
        assert!(index_order(0.0, 5) > index_order(-0.0, 1));
    }
}

/// GPU identity fixtures (`WW_TEST_DEVICE`): the batched selection against
/// today's per-session selection, bit for bit, on crafted scores (ties, NaN,
/// infinities, signed zeros, masked slots, all-equal rows) and end to end
/// with the real scorer (modes 2 and 5).
#[cfg(test)]
mod gpu_tests {
    use super::super::{
        cuda_ok, ds4_attn_index_select, ds4_attn_read, ds4_attn_scan_bytes, GpuBuffer, BLOCK,
        CANDIDATE_LAYER, INDEX_BYTES, INDEX_DIM, INDEX_HEADS, TOP, TOP_BLOCKS,
    };
    use super::*;

    unsafe extern "C" {
        fn ds4_attn_index_select_scored(
            dev: i32,
            work: *mut u8,
            ids: *const i32,
            scores: *const f32,
            width: i32,
            pos: i32,
            ratio: i32,
            rows: i32,
            picks: *mut i32,
            out_blocks: *mut i32,
            score_mode: i32,
        ) -> i32;
        fn ds4_attn_index_batch_offsets(
            jobs: *const Job,
            count: i32,
            flags: i32,
            ids: *mut usize,
            scores: *mut usize,
        ) -> i32;
        fn cudaDeviceSynchronize() -> i32;
    }

    fn upload<T: Copy>(dev: i32, host: &[T]) -> Result<GpuBuffer> {
        let buf = GpuBuffer::new(dev)?;
        buf.write(host)?;
        Ok(buf)
    }
    fn read<T: Copy + Default>(buf: &GpuBuffer, n: usize) -> Result<Vec<T>> {
        let mut host = vec![T::default(); n];
        cuda_ok(
            unsafe { ds4_attn_read(buf.device, buf.data(), host.as_mut_ptr().cast(), size_of_val(&host[..])) },
            "reading test output",
        )?;
        Ok(host)
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    fn score(kind: usize, r: u32) -> f32 {
        match kind {
            0 => (r >> 8) as f32 / 1024.0 - 4096.0,
            1 => ((r % 37) as f32 - 18.0) * 0.25,
            2 => match r % 9 {
                0 => f32::NAN,
                1 => -f32::NAN,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => 0.0,
                5 => -0.0,
                6 => f32::from_bits(r & 0x007f_ffff),
                _ => (r % 5) as f32,
            },
            3 => 1.5,
            4 => 100.0 + (r % 4096) as f32 * 1e-5,
            _ => (r % 1000) as f32,
        }
    }

    /// One session's scan tile: `device_select`'s shapes at six classes.
    struct Case {
        width: usize,
        pos: usize,
        ratio: usize,
        rows: usize,
        candidates: Option<Vec<i32>>,
        blocks: bool,
    }

    fn case(class: usize, rng: &mut Lcg) -> Case {
        let rows = 1 + rng.next() as usize % 9;
        match class % 6 {
            // A 25k-like ratio-2 owner layer.
            0 => Case { width: (50_000 + rows) / 2, pos: 50_000, ratio: 2, rows, candidates: None, blocks: false },
            // 202k keys: a 404k ratio-2 owner layer.
            1 => Case { width: (404_000 + rows) / 2, pos: 404_000, ratio: 2, rows, candidates: None, blocks: false },
            // Layer 20 at 404k: five rows per tile, candidate blocks out.
            2 => {
                let rows = rows.min(5);
                Case { width: 404_000 + rows, pos: 404_000, ratio: 1, rows, candidates: None, blocks: true }
            }
            // A short ratio-2 owner layer below the sampled floor (8,192
            // keys): rows of at most 4,096 keys (final selection only) or
            // 4,097..8,191 (one tile pass first).
            4 => {
                let width = if rows % 2 == 1 { 600 } else { 4_100 } + rng.next() as usize % 3_490;
                let pos = 2 * width - rows;
                Case { width: (pos + rows) / 2, pos, ratio: 2, rows, candidates: None, blocks: false }
            }
            // Just past the 512-key minimum: the first rows see fewer than
            // 512 keys, so their picks end in -1.
            5 => Case { width: 505 + 9, pos: 505, ratio: 1, rows: 9, candidates: None, blocks: false },
            // A filtered layer: 2048 candidate blocks per row (some -1).
            _ => {
                let mut c = Vec::with_capacity(rows * TOP_BLOCKS);
                for t in 0..rows {
                    let mut set: Vec<i32> = (0..TOP_BLOCKS).map(|_| (rng.next() % 50_500) as i32).collect();
                    set.sort_unstable();
                    set.dedup();
                    if t % 3 == 1 {
                        set.truncate(TOP_BLOCKS - 40);
                    }
                    set.resize(TOP_BLOCKS, -1);
                    c.extend(set);
                }
                Case { width: TOP_BLOCKS * BLOCK, pos: 404_000, ratio: 1, rows, candidates: Some(c), blocks: false }
            }
        }
    }

    /// `index_ids` on the host.
    fn ids(c: &Case) -> Vec<i32> {
        let mut out = Vec::with_capacity(c.rows * c.width);
        for t in 0..c.rows {
            let visible = ((c.pos + t + 1) / c.ratio) as i64;
            for col in 0..c.width {
                let k = match &c.candidates {
                    Some(b) => i64::from(b[t * TOP_BLOCKS + col / BLOCK]) * BLOCK as i64 + (col % BLOCK) as i64,
                    None => col as i64,
                };
                out.push(if k < visible { k as i32 } else { -1 });
            }
        }
        out
    }

    fn order(score: f32, id: i32) -> u64 {
        if id < 0 {
            return 0;
        }
        let mut bits = score.to_bits();
        bits ^= if bits >> 31 != 0 { 0xffff_ffff } else { 0x8000_0000 };
        (u64::from(bits) << 32) | u64::from(!(id as u32))
    }

    /// Today's output on the host: the 512 best rank keys in id order.
    fn host_picks(ids: &[i32], scores: &[f32]) -> Vec<i32> {
        let mut keys: Vec<u64> = ids.iter().zip(scores).map(|(&i, &s)| order(s, i)).collect();
        keys.sort_unstable_by(|a, b| b.cmp(a));
        keys.truncate(TOP);
        let mut out: Vec<u32> = keys.iter().map(|&k| if k != 0 { !(k as u32) } else { u32::MAX }).collect();
        out.resize(TOP, u32::MAX);
        out.sort_unstable();
        out.into_iter().map(|v| v as i32).collect()
    }

    fn crafted(flags: i32) -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut rng = Lcg(0x5eed ^ flags as u64);
        for sessions in [1usize, 3, 6] {
            let cases: Vec<Case> = (0..sessions).map(|s| case(s + sessions, &mut rng)).collect();
            let mut host_ids = Vec::new();
            let mut host_scores = Vec::new();
            for (s, c) in cases.iter().enumerate() {
                let ids = ids(c);
                let mut scores = Vec::with_capacity(ids.len());
                for t in 0..c.rows {
                    let kind = (t + s) % 6;
                    scores.extend((0..c.width).map(|_| score(kind, rng.next())));
                }
                host_ids.push(ids);
                host_scores.push(scores);
            }
            // Today's selection, one call per session.
            let mut expected = Vec::new();
            for (s, c) in cases.iter().enumerate() {
                let picks = upload(dev, &vec![-9i32; c.rows * TOP])?;
                let blocks = upload(dev, &vec![-9i32; c.rows * TOP_BLOCKS])?;
                let mut bytes = 0;
                cuda_ok(
                    unsafe { ds4_attn_scan_bytes(c.width as i32, c.rows as i32, 2, c.blocks.into(), &mut bytes) },
                    "sizing the reference selection",
                )?;
                let work = upload(dev, &vec![0u8; bytes])?;
                let ids = upload(dev, &host_ids[s])?;
                let scores = upload(dev, &host_scores[s])?;
                cuda_ok(
                    unsafe {
                        ds4_attn_index_select_scored(
                            dev,
                            work.data(),
                            ids.data(),
                            scores.data(),
                            c.width as i32,
                            c.pos as i32,
                            c.ratio as i32,
                            c.rows as i32,
                            picks.data(),
                            if c.blocks { blocks.data() } else { ptr::null_mut() },
                            2,
                        )
                    },
                    "reference selection",
                )?;
                let got: Vec<i32> = read(&picks, c.rows * TOP)?;
                for t in 0..c.rows {
                    let range = t * c.width..(t + 1) * c.width;
                    assert_eq!(
                        &got[t * TOP..(t + 1) * TOP],
                        &host_picks(&host_ids[s][range.clone()], &host_scores[s][range])[..],
                        "reference sessions={sessions} session={s} row={t}"
                    );
                }
                let got_blocks: Vec<i32> = if c.blocks { read(&blocks, c.rows * TOP_BLOCKS)? } else { Vec::new() };
                expected.push((got, got_blocks));
            }
            // The batch: every session in one call.
            let picks: Vec<GpuBuffer> =
                cases.iter().map(|c| upload(dev, &vec![-7i32; c.rows * TOP])).collect::<Result<_>>()?;
            let blocks: Vec<GpuBuffer> =
                cases.iter().map(|c| upload(dev, &vec![-7i32; c.rows * TOP_BLOCKS])).collect::<Result<_>>()?;
            let jobs: Vec<Job> = cases
                .iter()
                .enumerate()
                .map(|(s, c)| Job {
                    keys: ptr::dangling(),
                    queries: ptr::null(),
                    weights: ptr::null(),
                    candidates: ptr::null(),
                    picks: picks[s].data(),
                    out_blocks: if c.blocks { blocks[s].data() } else { ptr::null_mut() },
                    width: c.width as i32,
                    pos: c.pos as i32,
                    ratio: c.ratio as i32,
                    rows: c.rows as i32,
                    score_mode: 2,
                    pad: 0,
                })
                .collect();
            let bytes = bytes_for(&jobs, flags)?;
            let mut id_at = vec![0usize; jobs.len()];
            let mut score_at = vec![0usize; jobs.len()];
            cuda_ok(
                unsafe {
                    ds4_attn_index_batch_offsets(
                        jobs.as_ptr(),
                        jobs.len() as i32,
                        flags,
                        id_at.as_mut_ptr(),
                        score_at.as_mut_ptr(),
                    )
                },
                "batch offsets",
            )?;
            let mut image = vec![0xa5u8; bytes];
            for s in 0..jobs.len() {
                let ids: &[u8] = unsafe { std::slice::from_raw_parts(host_ids[s].as_ptr().cast(), host_ids[s].len() * 4) };
                let scores: &[u8] =
                    unsafe { std::slice::from_raw_parts(host_scores[s].as_ptr().cast(), host_scores[s].len() * 4) };
                image[id_at[s]..id_at[s] + ids.len()].copy_from_slice(ids);
                image[score_at[s]..score_at[s] + scores.len()].copy_from_slice(scores);
            }
            let work = upload(dev, &image)?;
            cuda_ok(
                unsafe { run_native(dev, work.data(), &jobs, flags | FLAG_PREPARED) },
                "batched selection",
            )?;
            cuda_ok(unsafe { cudaDeviceSynchronize() }, "batched selection")?;
            for (s, c) in cases.iter().enumerate() {
                let got: Vec<i32> = read(&picks[s], c.rows * TOP)?;
                assert!(got == expected[s].0, "picks flags={flags} sessions={sessions} session={s} width={} rows={}", c.width, c.rows);
                if c.blocks {
                    let got: Vec<i32> = read(&blocks[s], c.rows * TOP_BLOCKS)?;
                    assert!(got == expected[s].1, "blocks flags={flags} sessions={sessions} session={s}");
                }
            }
        }
        Ok(())
    }

    /// The real scorer in front of both selections: random packed keys,
    /// queries and weights; dense and filtered tiles; score modes 2 and 5.
    fn end_to_end(flags: i32) -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut rng = Lcg(0xe2e ^ flags as u64);
        const KEYS: usize = 410_000;
        let mut data = vec![0u8; KEYS * INDEX_BYTES];
        for row in data.chunks_exact_mut(INDEX_BYTES) {
            for b in &mut row[..INDEX_DIM] {
                // E4M3 without the NaN codes.
                *b = (rng.next() % 0x7e) as u8 | if rng.next() % 2 == 0 { 0x80 } else { 0 };
            }
            let scale = 1e-3 * (1 + rng.next() % 1000) as f32;
            row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
        }
        let keys = upload(dev, &data)?;
        for mode in [2, 5, 6, 7] {
            for sessions in [1usize, 3, 6] {
                let cases: Vec<Case> = (0..sessions).map(|s| case(s + 2 * sessions, &mut rng)).collect();
                let inputs: Vec<(GpuBuffer, GpuBuffer, Option<GpuBuffer>)> = cases
                    .iter()
                    .map(|c| {
                        let q: Vec<f32> =
                            (0..c.rows * INDEX_HEADS * INDEX_DIM).map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0).collect();
                        let w: Vec<f32> = (0..c.rows * INDEX_HEADS).map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0).collect();
                        Ok((upload(dev, &q)?, upload(dev, &w)?, c.candidates.as_ref().map(|b| upload(dev, b)).transpose()?))
                    })
                    .collect::<Result<_>>()?;
                let job = |s: usize, c: &Case, picks: *mut i32, blocks: *mut i32| Job {
                    keys: keys.ptr.as_ptr(),
                    queries: inputs[s].0.data(),
                    weights: inputs[s].1.data(),
                    candidates: inputs[s].2.as_ref().map_or(ptr::null(), |b| b.data::<i32>()),
                    picks,
                    out_blocks: if c.blocks { blocks } else { ptr::null_mut() },
                    width: c.width as i32,
                    pos: c.pos as i32,
                    ratio: c.ratio as i32,
                    rows: c.rows as i32,
                    score_mode: mode,
                    pad: 0,
                };
                let mut expected = Vec::new();
                for (s, c) in cases.iter().enumerate() {
                    let picks = upload(dev, &vec![-9i32; c.rows * TOP])?;
                    let blocks = upload(dev, &vec![-9i32; c.rows * TOP_BLOCKS])?;
                    let mut bytes = 0;
                    cuda_ok(
                        unsafe { ds4_attn_scan_bytes(c.width as i32, c.rows as i32, mode, c.blocks.into(), &mut bytes) },
                        "sizing the reference selection",
                    )?;
                    let work = upload(dev, &vec![0u8; bytes])?;
                    let j = job(s, c, picks.data(), blocks.data());
                    cuda_ok(
                        unsafe {
                            ds4_attn_index_select(
                                dev,
                                work.data(),
                                j.keys,
                                j.queries,
                                j.weights,
                                j.candidates,
                                j.width,
                                j.pos,
                                j.ratio,
                                j.rows,
                                j.picks,
                                j.out_blocks,
                                mode,
                            )
                        },
                        "reference selection",
                    )?;
                    let got: Vec<i32> = read(&picks, c.rows * TOP)?;
                    let got_blocks: Vec<i32> = if c.blocks { read(&blocks, c.rows * TOP_BLOCKS)? } else { Vec::new() };
                    expected.push((got, got_blocks));
                }
                let picks: Vec<GpuBuffer> =
                    cases.iter().map(|c| upload(dev, &vec![-7i32; c.rows * TOP])).collect::<Result<_>>()?;
                let blocks: Vec<GpuBuffer> =
                    cases.iter().map(|c| upload(dev, &vec![-7i32; c.rows * TOP_BLOCKS])).collect::<Result<_>>()?;
                let jobs: Vec<Job> =
                    cases.iter().enumerate().map(|(s, c)| job(s, c, picks[s].data(), blocks[s].data())).collect();
                let work = upload(dev, &vec![0x5au8; bytes_for(&jobs, flags)?])?;
                cuda_ok(unsafe { run_native(dev, work.data(), &jobs, flags) }, "batched selection")?;
                cuda_ok(unsafe { cudaDeviceSynchronize() }, "batched selection")?;
                for (s, c) in cases.iter().enumerate() {
                    let got: Vec<i32> = read(&picks[s], c.rows * TOP)?;
                    assert!(got == expected[s].0, "picks mode={mode} flags={flags} sessions={sessions} session={s}");
                    if c.blocks {
                        let got: Vec<i32> = read(&blocks[s], c.rows * TOP_BLOCKS)?;
                        assert!(got == expected[s].1, "blocks mode={mode} flags={flags} sessions={sessions} session={s}");
                    }
                }
            }
        }
        let _ = CANDIDATE_LAYER;
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn cuda_index_select_batch_matches() -> Result<()> {
        crafted(0)?;
        end_to_end(0)
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn cuda_index_select_radix_matches() -> Result<()> {
        crafted(FLAG_RADIX)?;
        end_to_end(FLAG_RADIX)
    }
}
