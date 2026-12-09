//! Prompt index v2 (`WW_PROMPT_INDEX_V2`, default off;
//! docs/notes/prompt-indexer-v2-2026-12-08.md, kernels in
//! `native/attention_prompt_index.cuh`).
//!
//! A prompt chunk's dense index tiles (the owner index layers 2, 8 and 14,
//! and the dense rows of the layers after 20; never layer 20 itself, whose
//! tiles also write the candidate blocks, and never candidate-filtered tiles)
//! that would run score mode 3 (`WW_PREFILL_INDEX_FP8=1`) run internal mode
//! 8 instead: the FP8 multi-row scorer with the quad-relay epilogue and the
//! radix top-512, with the causal ids computed in place. Same scores where
//! materialised and the same picks, bit for bit. Without the ids and the
//! sampled path's full-width rank buffers a row needs ~4 B per key plus a
//! fixed ~290 KB, so a tile holds ~3.8x more rows for the same workspace
//! (`WW_PROMPT_INDEX_V2_MIB`, default 48: today's tile at 2,097,152
//! positions needs ~48 MB).
//!
//! `1` = mode 8 (relay with the B column permutation, as
//! `WW_INDEX_SCORE_EPILOGUE=2`), `2` = mode 9 (the relay in place, the
//! fallback if mode 8's column assumption fails on a GPU); anything else is off.
use std::sync::OnceLock;

/// Internal score mode of a v2 tile (`WW_PROMPT_INDEX_V2=1`).
pub(crate) const MODE: i32 = 8;
/// The in-place relay (`WW_PROMPT_INDEX_V2=2`).
pub(crate) const MODE_INPLACE: i32 = 9;
/// Workspace budget of one v2 tile (`WW_PROMPT_INDEX_V2_MIB`).
const DEFAULT_MIB: usize = 48;
/// The peer's mirror and staging share 256 MiB (`attention_peer_index.cuh`);
/// a 1M-position ratio-2 mirror is 66 MB.
const MAX_MIB: usize = 128;
const MIN_MIB: usize = 8;

// Native layout of a v2 tile (`prompt_v2_layout`): 256-byte aligned slices.
const ALIGN: usize = 256;
const RADIX_BINS: usize = 1 << 12;
const COUNTER_WORDS: usize = 4;
const BOUNDARY_CAP: usize = 32_768;
const TOP: usize = super::TOP;
/// `sizeof(IndexFp8Query)`: 32 x 128 E4M3 bytes, 32 scales, the round-trip flag.
const FP8_QUERY_BYTES: usize = 32 * 128 + 32 * 4 + 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub mode: i32,
    pub budget: usize,
}

pub(crate) fn parse_mode(value: Option<&str>) -> Option<i32> {
    match value {
        Some("1") => Some(MODE),
        Some("2") => Some(MODE_INPLACE),
        _ => None,
    }
}

pub(crate) fn parse_budget(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MIB)
        .clamp(MIN_MIB, MAX_MIB)
        << 20
}

/// The boot configuration (`None`: today's prompt tiles).
pub(crate) fn config() -> Option<Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let mode = parse_mode(crate::env::var("WW_PROMPT_INDEX_V2").ok().as_deref())?;
        let budget = parse_budget(crate::env::var("WW_PROMPT_INDEX_V2_MIB").ok().as_deref());
        eprintln!("prompt index v2: score mode {mode}, {} MiB per tile", budget >> 20);
        Some(Config { mode, budget })
    })
}

fn aligned(bytes: usize) -> usize {
    bytes.next_multiple_of(ALIGN)
}

/// Workspace bytes of a v2 tile, exactly as `prompt_v2_layout` lays it out
/// (checked against the native sizing by `tile_bytes_match_native`).
pub(crate) fn tile_bytes(width: usize, rows: usize) -> usize {
    aligned(rows * RADIX_BINS * 4)
        + aligned(rows * COUNTER_WORDS * 4)
        + aligned(rows * width * 4)
        + aligned(rows * (TOP + width.min(BOUNDARY_CAP)) * 8)
        + aligned(rows * FP8_QUERY_BYTES)
}

/// Rows of a v2 tile whose widest row scans `max_len` keys: the most that fit
/// `budget` (at least one), within the native grid and index limits.
pub(crate) fn rows(max_len: usize, budget: usize) -> usize {
    let width = max_len.max(1);
    let per_row = 4 * width + 8 * (TOP + width.min(BOUNDARY_CAP)) + 4 * RADIX_BINS + 4 * COUNTER_WORDS + FP8_QUERY_BYTES;
    let mut rows = (budget / per_row).clamp(1, 65_535).min((1usize << 31) / width).max(1);
    while rows > 1 && tile_bytes(width, rows) > budget {
        rows -= 1;
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::super::{
        cuda_ok, ds4_attn_index_select, ds4_attn_read, ds4_attn_scan_bytes, ds4_attn_scores, e4m3_code,
        plan_index_tiles, GpuBuffer, IndexTile, CANDIDATE_LAYER, INDEX_BYTES, INDEX_CALL_POSITIONS, INDEX_DIM,
        INDEX_HEADS, TOP_BLOCKS,
    };
    use super::*;
    use anyhow::Result;
    use std::ffi::c_void;
    use std::ptr;

    unsafe extern "C" {
        fn ds4_attn_prompt_index_v2_layout(width: i32, rows: i32, scores: *mut usize, bytes: *mut usize) -> i32;
        fn ds4_index_peer_new(owner: i32, peer: i32, out: *mut *mut c_void) -> i32;
        fn ds4_index_peer_begin(cache: *mut c_void, id: u64, keys: *const c_void, bytes: usize, work: usize, rows: i32) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn ds4_index_peer_tile(
            cache: *mut c_void,
            q: *const f32,
            w: *const f32,
            width: i32,
            pos: i32,
            ratio: i32,
            rows: i32,
            picks: *mut i32,
            mode: i32,
        ) -> i32;
        fn ds4_index_peer_finish(cache: *mut c_void) -> i32;
        fn ds4_index_peer_free(cache: *mut c_void);
    }

    /// Today's prompt tiles (mode 3) and the v2 plan of the same span.
    fn plans(layer: usize, pos: usize, n: usize, ratio: usize, v2: Config) -> (Vec<IndexTile>, Vec<IndexTile>) {
        let max_len = (pos + n) / ratio;
        (
            plan_index_tiles(layer, pos, n, ratio, max_len, |_, _, _| 3, None),
            plan_index_tiles(layer, pos, n, ratio, max_len, |_, _, _| 3, Some(v2)),
        )
    }

    #[test]
    fn flag_values() {
        assert_eq!(parse_mode(Some("1")), Some(MODE));
        assert_eq!(parse_mode(Some("2")), Some(MODE_INPLACE));
        for v in [None, Some("0"), Some(""), Some("3"), Some("true")] {
            assert_eq!(parse_mode(v), None, "{v:?}");
        }
        assert_eq!(parse_budget(None), 48 << 20);
        assert_eq!(parse_budget(Some("64")), 64 << 20);
        assert_eq!(parse_budget(Some("1")), 8 << 20);
        assert_eq!(parse_budget(Some("4096")), 128 << 20);
        assert_eq!(parse_budget(Some("x")), 48 << 20);
    }

    /// The Rust sizing is the native layout byte for byte, so a planned tile
    /// never needs more workspace than the budget.
    #[test]
    fn tile_bytes_match_native() {
        for width in [1, 511, 512, 8_191, 16_384, 26_112, 32_767, 32_768, 32_769, 109_000, 190_464, 202_112, 524_288] {
            for rows in [1, 2, 7, 8, 9, 18, 69, 255] {
                let mut bytes = 0;
                let rc = unsafe { ds4_attn_scan_bytes(width as i32, rows as i32, MODE, 0, &mut bytes) };
                assert_eq!(rc, 0);
                assert_eq!(bytes, tile_bytes(width, rows), "{width}x{rows}");
                let (mut scores, mut total) = (0, 0);
                assert_eq!(unsafe { ds4_attn_prompt_index_v2_layout(width as i32, rows as i32, &mut scores, &mut total) }, 0);
                assert_eq!(total, bytes);
                assert_eq!(scores, (rows * RADIX_BINS * 4).next_multiple_of(256) + (rows * 16).next_multiple_of(256));
            }
        }
        // Candidate blocks are not a v2 output; neither are empty shapes.
        let mut bytes = 0;
        assert_ne!(unsafe { ds4_attn_scan_bytes(1024, 4, MODE, 1, &mut bytes) }, 0);
        assert_ne!(unsafe { ds4_attn_scan_bytes(0, 4, MODE_INPLACE, 0, &mut bytes) }, 0);
        assert_ne!(unsafe { ds4_attn_scan_bytes(1024, 0, MODE, 0, &mut bytes) }, 0);
    }

    /// Rows per tile at the prime's positions (ratio-2 owner layers): the
    /// budget holds, one more row would not fit, and the tiles are ~3.8x
    /// today's at the default budget.
    #[test]
    fn rows_fill_the_budget() {
        let budget = parse_budget(None);
        for max_len in [6_144usize, 16_384, 26_112 + 6_144, 109_056 + 6_144, 190_464 + 6_144, 202_112, 524_288] {
            let r = rows(max_len, budget);
            assert!(tile_bytes(max_len, r) <= budget, "{max_len}");
            assert!(tile_bytes(max_len, r + 1) > budget, "{max_len}: {r} rows leave room");
            let today = (INDEX_CALL_POSITIONS / max_len).max(1);
            if max_len >= 65_536 {
                assert!(r * 10 >= today * 35, "{max_len}: {r} rows vs {today}");
            }
            eprintln!("max_len {max_len}: v2 {r} rows ({} MB), today {today}", tile_bytes(max_len, r) >> 20);
        }
        // A single row always fits, however wide.
        assert_eq!(rows(1 << 30, 8 << 20), 1);
    }

    /// The v2 plan covers the same rows in order, only dense non-layer-20
    /// tiles change mode, every tile's width is its last row's visible
    /// count, and filtered tiles and layer 20 keep today's tiles exactly.
    #[test]
    fn plan_switches_only_dense_tiles() {
        let v2 = Config { mode: MODE, budget: parse_budget(None) };
        let block_span = TOP_BLOCKS * super::super::BLOCK;
        for (layer, ratio) in [(2, 2), (8, 2), (14, 2), (20, 1), (24, 1), (36, 1)] {
            for pos in [0usize, 4_096, 52_224, 218_112, 380_928, 391_680] {
                for n in [1usize, 32, 4_097, 10_752, 12_288] {
                    // `select` scans only histories longer than the top-512.
                    if (pos + n) / ratio <= TOP {
                        continue;
                    }
                    let (old, new) = plans(layer, pos, n, ratio, v2);
                    let mut t = 0;
                    for tile in &new {
                        assert_eq!(tile.t, t);
                        assert!(tile.rows >= 1);
                        let max_len = (pos + n) / ratio;
                        let dense = !tile.filtered && layer != CANDIDATE_LAYER;
                        if dense {
                            assert_eq!(tile.score_mode, MODE, "{layer} {pos} {n}");
                            assert_eq!(tile.width, (pos + t + tile.rows) / ratio);
                            assert!(tile_bytes(tile.width, tile.rows) <= v2.budget);
                            assert!(tile.rows <= rows(max_len, v2.budget));
                        } else {
                            assert_eq!(tile.score_mode, 3);
                        }
                        if tile.filtered {
                            assert_eq!(tile.width, block_span);
                        }
                        t += tile.rows;
                    }
                    assert_eq!(t, n);
                    if layer == CANDIDATE_LAYER {
                        assert_eq!(old, new, "layer 20 keeps today's tiles");
                    }
                    let keep = |v: &[IndexTile]| v.iter().filter(|x| x.filtered).copied().collect::<Vec<_>>();
                    assert_eq!(keep(&old), keep(&new), "filtered tiles unchanged");
                    // Each dense v2 tile covers the rows of whole or partial
                    // old tiles and is at least as tall as today's.
                    let old_dense = old.iter().filter(|x| !x.filtered).count();
                    let new_dense = new.iter().filter(|x| !x.filtered).count();
                    assert!(new_dense <= old_dense, "{layer} {pos} {n}");
                }
            }
        }
        // The prime's chunks: tiles per chunk today and with v2, and the
        // owner/peer split (`device_select` alternates tiles).
        for pos in [52_224usize, 218_112, 380_928] {
            let (old, new) = plans(2, pos, 12_288, 2, v2);
            // ~1.9x fewer tiles at 52k (the radix boundary list, 8 B per key
            // up to 32,768 keys, dominates narrow rows), ~3.7x at 218k and
            // ~4.5x at 381k.
            assert!(new.len() * 7 <= old.len() * 4, "{pos}: {} vs {}", new.len(), old.len());
            assert!(new.len() >= 2, "both GPUs keep a share");
            let owner: usize = new.iter().step_by(2).map(|x| x.rows).sum();
            assert!(owner.abs_diff(12_288 - owner) <= new[0].rows, "{pos}");
            eprintln!("pos {pos}: tiles today {} ({} rows), v2 {} ({} rows)", old.len(), old[0].rows, new.len(), new[0].rows);
        }
        // No v2 config: today's plan.
        let max_len = (218_112 + 12_288) / 2;
        assert_eq!(
            plan_index_tiles(2, 218_112, 12_288, 2, max_len, |_, _, _| 3, None),
            plans(2, 218_112, 12_288, 2, v2).0
        );
        // Other base modes (BF16 MMA, batched MQA, scalar) are not replaced.
        for base in [0, 1, 2, 4] {
            let tiles = plan_index_tiles(2, 218_112, 12_288, 2, max_len, |_, _, _| base, Some(v2));
            assert!(tiles.iter().all(|x| x.score_mode == base));
        }
    }

    // GPU identity -------------------------------------------------------

    fn hash(i: u64) -> u64 {
        let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn upload<T: Copy>(device: i32, host: &[T]) -> Result<GpuBuffer> {
        let buf = GpuBuffer::new(device)?;
        buf.write(host)?;
        Ok(buf)
    }

    fn read<T: Copy>(buf: &GpuBuffer, offset: usize, host: &mut [T]) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_attn_read(
                    buf.device,
                    buf.data::<u8>().add(offset).cast(),
                    host.as_mut_ptr().cast(),
                    std::mem::size_of_val(host),
                )
            },
            "reading test output",
        )
    }

    /// Keys: finite E4M3 bytes, positive scales 2^-12..2^3 (half not powers
    /// of two), every 61st key all zero, every 97th a copy of its predecessor
    /// (equal scores: the id breaks the tie).
    fn fixture_keys(count: usize, seed: u64) -> Vec<u8> {
        let mut keys = vec![0u8; count * INDEX_BYTES];
        for k in 0..count {
            let (done, row) = keys.split_at_mut(k * INDEX_BYTES);
            let row = &mut row[..INDEX_BYTES];
            if k % 97 == 50 && k > 0 {
                row.copy_from_slice(&done[(k - 1) * INDEX_BYTES..]);
                continue;
            }
            if k % 61 != 7 {
                for (j, b) in row[..INDEX_DIM].iter_mut().enumerate() {
                    let v = hash((k * INDEX_DIM + j) as u64 ^ seed) as u8;
                    *b = if v & 0x7f == 0x7f { v ^ 1 } else { v };
                }
            }
            let h = hash(!(k as u64) ^ seed);
            let scale = 2f32.powi((h % 16) as i32 - 12) * if h & 16 != 0 { 1.0 + (h >> 40) as f32 / 16_777_216.0 } else { 1.0 };
            row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
        }
        keys
    }

    /// Score plateaus for the radix boundary paths: key k is a copy of key
    /// `k / group` x `group` of `fixture_keys`, so every row's visible scores
    /// take few values, each repeated `group` times (ties broken by the id).
    /// The boundary bin of the 512th best key then holds thousands of keys
    /// (`group` 8,192: `ib_rfinish` refines from the global list, > 3,072)
    /// or every visible key (`group` = count: > 32,768 keys, the row rescan).
    fn fixture_plateau_keys(count: usize, seed: u64, group: usize) -> Vec<u8> {
        let base = fixture_keys(count, seed);
        let mut keys = vec![0u8; count * INDEX_BYTES];
        for k in 0..count {
            let src = k / group * group;
            keys[k * INDEX_BYTES..(k + 1) * INDEX_BYTES].copy_from_slice(&base[src * INDEX_BYTES..(src + 1) * INDEX_BYTES]);
        }
        keys
    }

    /// Queries as the index transform produces them: per head, E4M3 values
    /// times a power of two whose largest magnitude is 448 x that power (so
    /// `prepare_index_fp8` takes the FP8 path). Every 16th row is arbitrary
    /// FP32 (the BF16 fallback), every 41st has an all-zero head.
    fn fixture_queries(rows: usize, seed: u64) -> Vec<f32> {
        let mut q = vec![0f32; rows * INDEX_HEADS * INDEX_DIM];
        for r in 0..rows {
            for h in 0..INDEX_HEADS {
                let base = (r * INDEX_HEADS + h) * INDEX_DIM;
                let hh = hash((r * INDEX_HEADS + h) as u64 ^ seed);
                if r % 41 == 3 && h == 5 {
                    continue;
                }
                let exp = (hh % 9) as i32 - 14;
                for j in 0..INDEX_DIM {
                    let x = hash((base + j) as u64 ^ seed ^ 0x77);
                    q[base + j] = if r % 16 == 9 {
                        let mag = 2f32.powi((x % 9) as i32 - 6) * (1.0 + ((x >> 8) & 0xffff) as f32 / 65_536.0);
                        if x & (1 << 40) != 0 { -mag } else { mag }
                    } else {
                        let v = ((x >> 20) % 897) as f32 / 2.0 - 224.0; // [-224, 224]
                        e4m3_value(e4m3_code(v)) * 2f32.powi(exp)
                    };
                }
                if r % 16 != 9 {
                    let j = (hh >> 32) as usize % INDEX_DIM;
                    q[base + j] = if hh & 1 != 0 { 448. } else { -448. } * 2f32.powi(exp);
                }
            }
        }
        q
    }

    fn e4m3_value(code: u8) -> f32 {
        let (exp, mant) = (i32::from((code >> 3) & 15), f32::from(code & 7));
        let mag = if exp == 0 { mant / 8. * 2f32.powi(-6) } else { (1. + mant / 8.) * 2f32.powi(exp - 7) };
        if code & 128 != 0 { -mag } else { mag }
    }

    fn fixture_weights(rows: usize, seed: u64) -> Vec<f32> {
        (0..rows * INDEX_HEADS)
            .map(|i| {
                let h = hash(i as u64 ^ 0xa13 ^ seed);
                if h.is_multiple_of(13) { 0.0 } else { ((h >> 40) as f32 / 16_777_216.0 - 0.5) * 96.0 }
            })
            .collect()
    }

    /// One prompt chunk (12,288 rows; 10,752 + 32 at the end of a 404k
    /// prompt) of a dense index layer at the prime's positions, ratio 2
    /// (layers 2/8/14) and ratio 1 (the dense rows of layers 24-36): today's
    /// tiles in mode 3 (`WW_PREFILL_SAMPLED_TOPK` as set) against the v2
    /// tiles in modes 8 and 9, on the owner and through the peer-index path
    /// (`device_select`'s odd tiles). Picks are compared for every row in
    /// order; scores (v2 workspace vs `ds4_attn_scores` mode 3 with the
    /// causal ids) for the first, a middle and the last v2 tile of each case,
    /// masked tails included. Devices: `WW_TEST_DEVICES` (owner, peer) or
    /// `WW_TEST_DEVICE` (owner only).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE(S) on RTX PRO 6000s; ~10 GB per GPU"]
    fn cuda_prompt_index_v2_matches() -> Result<()> {
        let devices: Vec<i32> = match crate::env::var("WW_TEST_DEVICES") {
            Ok(list) => list.split(',').map(|d| d.trim().parse()).collect::<Result<_, _>>()?,
            Err(_) => vec![crate::env::var("WW_TEST_DEVICE")?.parse()?],
        };
        let owner = devices[0];
        let peer = devices.get(1).copied();
        let budget = parse_budget(crate::env::var("WW_PROMPT_INDEX_V2_MIB").ok().as_deref());
        let mut compared_picks = 0usize;
        let mut compared_scores = 0usize;
        // (pos, rows, ratio, plateau group: 0 = distinct keys).
        for (case, &(pos, n, ratio, group)) in [
            (0usize, 12_288usize, 2usize, 0usize),
            (52_224, 12_288, 2, 0),
            (218_112, 12_288, 2, 0),
            (380_928, 12_288, 2, 0),
            (391_680 + 1_536, 10_752, 2, 0),
            (403_968, 32, 2, 0),
            (52_224, 12_288, 1, 0),
            // Radix boundary paths at a prompt shape: the global boundary
            // list (plateaus of 8,192 equal keys) and the row rescan (every
            // key equal: the boundary bin holds all ~110k visible keys).
            (218_112, 2_048, 2, 8_192),
            (218_112, 2_048, 2, usize::MAX),
        ]
        .iter()
        .enumerate()
        {
            let seed = 0x9f00 + case as u64;
            let max_len = (pos + n) / ratio;
            let keys = upload(
                owner,
                &if group == 0 { fixture_keys(max_len, seed) } else { fixture_plateau_keys(max_len, seed, group.min(max_len)) },
            )?;
            let q = upload(owner, &fixture_queries(n, seed))?;
            let w = upload(owner, &fixture_weights(n, seed))?;
            let (old, _) = plans(2, pos, n, ratio, Config { mode: MODE, budget });
            type Picked = (Vec<i32>, Vec<(usize, Vec<f32>)>);
            let run = |tiles: &[IndexTile], via_peer: bool, keep: &[usize]| -> Result<Picked> {
                let picks = upload(owner, &vec![-7i32; n * TOP])?;
                let mut work_bytes = 0;
                for t in tiles {
                    let mut b = 0;
                    cuda_ok(unsafe { ds4_attn_scan_bytes(t.width as i32, t.rows as i32, t.score_mode, 0, &mut b) }, "sizing")?;
                    work_bytes = work_bytes.max(b);
                }
                let work = upload(owner, &vec![0u8; work_bytes])?;
                let mut cache = ptr::null_mut();
                if let (true, Some(peer)) = (via_peer, peer) {
                    cuda_ok(unsafe { ds4_index_peer_new(owner, peer, &mut cache) }, "opening peer index")?;
                    let rows = tiles.iter().map(|t| t.rows).max().unwrap() as i32;
                    cuda_ok(
                        unsafe { ds4_index_peer_begin(cache, 1 + case as u64, keys.ptr.as_ptr(), max_len * INDEX_BYTES, work_bytes, rows) },
                        "starting peer index",
                    )?;
                }
                let mut scores = Vec::new();
                for (i, t) in tiles.iter().enumerate() {
                    let qp = unsafe { q.data::<f32>().add(t.t * INDEX_HEADS * INDEX_DIM) };
                    let wp = unsafe { w.data::<f32>().add(t.t * INDEX_HEADS) };
                    let pp = unsafe { picks.data::<i32>().add(t.t * TOP) };
                    if !cache.is_null() && i % 2 == 1 {
                        cuda_ok(
                            unsafe {
                                ds4_index_peer_tile(cache, qp, wp, t.width as i32, (pos + t.t) as i32, ratio as i32, t.rows as i32, pp, t.score_mode)
                            },
                            "peer tile",
                        )?;
                        continue;
                    }
                    cuda_ok(
                        unsafe {
                            ds4_attn_index_select(
                                owner,
                                work.data(),
                                keys.ptr.as_ptr(),
                                qp,
                                wp,
                                ptr::null(),
                                t.width as i32,
                                (pos + t.t) as i32,
                                ratio as i32,
                                t.rows as i32,
                                pp,
                                ptr::null_mut(),
                                t.score_mode,
                            )
                        },
                        "index select",
                    )?;
                    if keep.contains(&i) {
                        let (mut off, mut total) = (0, 0);
                        cuda_ok(unsafe { ds4_attn_prompt_index_v2_layout(t.width as i32, t.rows as i32, &mut off, &mut total) }, "layout")?;
                        let mut host = vec![0f32; t.rows * t.width];
                        read(&work, off, &mut host)?;
                        scores.push((i, host));
                    }
                }
                if !cache.is_null() {
                    cuda_ok(unsafe { ds4_index_peer_finish(cache) }, "joining peer index")?;
                    unsafe { ds4_index_peer_free(cache) };
                }
                let mut host = vec![0i32; n * TOP];
                read(&picks, 0, &mut host)?;
                Ok((host, scores))
            };
            let (want, _) = run(&old, false, &[])?;
            for mode in [MODE, MODE_INPLACE] {
                let (_, new) = plans(2, pos, n, ratio, Config { mode, budget });
                let keep = [0, new.len() / 2, new.len() - 1];
                for via_peer in [false, true] {
                    if via_peer && (peer.is_none() || new.len() < 2) {
                        continue;
                    }
                    let (got, scores) = run(&new, via_peer, if via_peer { &[] } else { &keep })?;
                    for row in 0..n {
                        assert_eq!(
                            got[row * TOP..(row + 1) * TOP],
                            want[row * TOP..(row + 1) * TOP],
                            "mode {mode} peer {via_peer} pos {pos} ratio {ratio}: row {row} picks differ"
                        );
                    }
                    compared_picks += n * TOP;
                    for (i, got) in scores {
                        let t = new[i];
                        // Mode 3 through the host-id entry point, with the
                        // causal ids `index_ids` writes.
                        let ids: Vec<i32> = (0..t.rows * t.width)
                            .map(|x| {
                                let (r, k) = (x / t.width, x % t.width);
                                if k < (pos + t.t + r + 1) / ratio { k as i32 } else { -1 }
                            })
                            .collect();
                        let scratch = GpuBuffer::new(owner)?;
                        let mut expect = vec![0f32; t.rows * t.width];
                        cuda_ok(
                            unsafe {
                                ds4_attn_scores(
                                    owner,
                                    scratch.ptr.as_ptr(),
                                    keys.ptr.as_ptr(),
                                    q.data::<f32>().add(t.t * INDEX_HEADS * INDEX_DIM),
                                    w.data::<f32>().add(t.t * INDEX_HEADS),
                                    ids.as_ptr(),
                                    t.width as i32,
                                    t.rows as i32,
                                    expect.as_mut_ptr(),
                                    3,
                                )
                            },
                            "mode 3 reference scores",
                        )?;
                        let mut masked = 0;
                        for x in 0..expect.len() {
                            assert_eq!(
                                got[x].to_bits(),
                                expect[x].to_bits(),
                                "mode {mode} pos {pos} ratio {ratio} tile {i}: row {} key {}: {} vs {}",
                                t.t + x / t.width,
                                x % t.width,
                                got[x],
                                expect[x]
                            );
                            masked += usize::from(expect[x] == f32::NEG_INFINITY && ids[x] < 0);
                        }
                        let tail: usize = (0..t.rows).map(|r| t.width - (pos + t.t + r + 1) / ratio).sum();
                        assert_eq!(masked, tail, "masked tail");
                        compared_scores += expect.len();
                    }
                }
            }
        }
        eprintln!("prompt index v2: {compared_picks} picks and {compared_scores} scores identical to mode 3");
        Ok(())
    }
}
