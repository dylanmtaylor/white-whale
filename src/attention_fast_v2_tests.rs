// Tests for DS4_FAST_ATTN_V2 (native/attention_fast_v2.cuh), included in
// `attention.rs`'s test module.

unsafe extern "C" {
    fn ds4_attn_fast_v2_mode(v: *const std::ffi::c_char) -> i32;
    fn ds4_attn_fast_group_plan(version: i32, cols: i32, total: i32, nheads: i32, grids: *mut i32, smem: *mut i32) -> i32;
    fn ds4_attn_sparse_group_layout(cols: i32, total: i32, offsets: *mut usize);
    fn ds4_attn_sparse_fast_group_version(
        dev: i32,
        scratch: *mut c_void,
        tok: *const c_void,
        total: i32,
        cols: i32,
        nheads: i32,
        version: i32,
    ) -> i32;
}

/// Only the exact value `1` enables the v2 kernels (as `DS4_BATCH_TOPK`).
#[test]
fn fast_attn_v2_flag_accepts_only_one() {
    let mode = |v: Option<&std::ffi::CStr>| unsafe { ds4_attn_fast_v2_mode(v.map_or(ptr::null(), |c| c.as_ptr())) };
    assert_eq!(mode(Some(c"1")), 1);
    for off in [None, Some(c""), Some(c"0"), Some(c"2"), Some(c"11"), Some(c"true"), Some(c" 1"), Some(c"1 ")] {
        assert_eq!(mode(off), 0, "{off:?}");
    }
}

/// The v2 plan keeps v1's qk / softmax / pv grids, covers every column with
/// the 32-key gather CTAs, rejects shapes v1 would mis-launch, and its shared
/// memory leaves 3 qk and 6 pv CTAs per SM inside sm_120's 100 KB.
#[test]
fn fast_attn_v2_plan_matches_v1_grids_and_fits_sm120() {
    const SM_SMEM: i32 = 100 * 1024;
    const RESERVED: i32 = 1024;
    let plan = |version: i32, cols: usize, total: usize, nheads: usize| {
        let (mut g, mut s) = ([0i32; 12], [0i32; 2]);
        let rc = unsafe {
            ds4_attn_fast_group_plan(version, cols as i32, total as i32, nheads as i32, g.as_mut_ptr(), s.as_mut_ptr())
        };
        (rc, g, s)
    };
    for cols in (64..=1024).step_by(64) {
        for total in [1, 6, 10, 36, 37, 48, 128] {
            for nheads in [16, 32, 64] {
                let (rc1, g1, s1) = plan(1, cols, total, nheads);
                let (rc2, g2, s2) = plan(2, cols, total, nheads);
                assert_eq!((rc1, rc2), (0, 0));
                assert_eq!(g1[0], cols as i32, "v1: one CTA per key");
                assert_eq!(g2[0] * 32, cols as i32, "v2: 32 keys per CTA cover the columns");
                assert_eq!(g1[1..], g2[1..], "qk / softmax / pv grids unchanged");
                assert_eq!(g2[3..6], [(cols / 64) as i32, (nheads / 16) as i32, total as i32]);
                assert_eq!(s1, [0, 0]);
                assert_eq!(s2, [32 * 1024, 10_752]);
                assert!(3 * (s2[0] + RESERVED) <= SM_SMEM, "3 qk CTAs per SM");
                assert!(6 * (s2[1] + RESERVED) <= SM_SMEM, "6 pv CTAs per SM");
            }
        }
    }
    for (cols, total, nheads) in [(0, 1, 64), (96, 1, 64), (640, 0, 64), (640, 1, 0), (640, 1, 8), (640, 1, 80)] {
        assert_ne!(plan(2, cols, total, nheads).0, 0, "{cols} {total} {nheads}");
    }
}

/// The comparison test reads the scratch by slice: keys, scores, probs, tile
/// scales and divisors in order, 256-byte aligned, inside the group size.
#[test]
fn fast_group_scratch_layout_is_ordered() {
    for (cols, total) in [(640usize, 1usize), (640, 37), (640, 128), (64, 3)] {
        let mut o = [0usize; 5];
        unsafe { ds4_attn_sparse_group_layout(cols as i32, total as i32, o.as_mut_ptr()) };
        let tiles = cols / 64;
        let sizes = [total * cols * DIM * 2, total * HEADS * cols * 4, total * HEADS * cols * 2, total * HEADS * tiles * 4, total * HEADS * 4];
        assert_eq!(o[0], 0);
        for i in 0..4 {
            assert_eq!(o[i + 1], o[i] + sizes[i].next_multiple_of(256), "slice {i}");
        }
        assert_eq!(o[4] + sizes[4].next_multiple_of(256), unsafe { ds4_attn_sparse_group_bytes(cols as i32, total as i32) });
    }
}

/// DS4_FAST_ATTN_V2 identity: the stage-A kernels (`fast_keys_g2`,
/// `fast_qk_g2`, `fast_pv_g2`, with v1's `fast_softmax_g`) against v1 on
/// identical inputs and identically pre-filled scratch, for 1, 6, 36, 48 and
/// 128 rows over 404k-like sessions (202,076 ratio-2 compressed rows) at 64
/// and 32 heads. Bit-compared: the whole scratch (gathered keys, scores,
/// BF16 probs, per-tile scales = exp(tile max - final max), divisors, i.e.
/// every softmax/LSE intermediate) and the outputs including a canary tail.
/// Coverage beyond random data:
/// - 1,024 raw compressed rows enumerating every (fp8 code, exponent byte)
///   pair (incl. NaN codes, exponent 0 and 255) and every BF16 rope pattern
///   (incl. NaN payloads), so the gather's conversions are checked exhaustively;
/// - window-fill rows (pos 70: left-padded window), widths 320-512 with -1 picks;
/// - an unaligned `current`, an unaligned q and an unaligned cache base, which
///   take v2's scalar fallbacks.
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an inference GPU"]
fn cuda_fast_attn_v2_matches_v1() -> Result<()> {
    fast_attn_versions_identical([1, 2])
}

/// The identity comparison behind `cuda_fast_attn_v2_matches_v1` (and v3's
/// `cuda_fast_attn_v3_matches_v2`): `versions[0]` is the reference, run
/// through `ds4_attn_sparse_fast_group_version` on the same descriptors and
/// identically pre-filled scratch as `versions[1]`.
fn fast_attn_versions_identical(versions: [i32; 2]) -> Result<()> {
    const CANARY: usize = 4096;
    const SPECIAL: usize = 1024;
    let canary = f32::from_bits(0x7fa5_5a5a);
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        b16(((z >> 16) as f32 - 32768.) / 24491.)
    };
    let n_rows = 202_076usize;
    let mut source = Rows::default();
    {
        let packed = source.packed.for_append();
        let mut row = vec![0f32; DIM];
        for r in 0..n_rows {
            for (j, v) in row.iter_mut().enumerate() {
                *v = sample(r * DIM + j + 341);
            }
            pack_values(&row, packed);
        }
        // Exhaustive rows: group slot s = 7 i + g holds codes 64 (s % 4) ..
        // + 63 under exponent (s / 4) % 256; rope holds patterns 64 i .. + 63.
        for i in 0..SPECIAL {
            let mut raw = [0u8; KV_BYTES];
            for g in 0..NOPE / 64 {
                let slot = i * (NOPE / 64) + g;
                for j in 0..64 {
                    raw[g * 64 + j] = ((slot % 4) * 64 + j) as u8;
                }
                raw[576 + g] = ((slot / 4) % 256) as u8;
            }
            for j in 0..ROPE {
                let bits = (i * ROPE + j) as u16;
                raw[NOPE + 2 * j..NOPE + 2 * j + 2].copy_from_slice(&bits.to_le_bytes());
            }
            packed.extend_from_slice(&raw);
        }
    }
    let cache = source.on(dev, None)?;
    let cache_data: *const c_void = unsafe { ds4_attn_data(cache) };
    let sinks: Vec<f32> = (0..HEADS).map(|h| sample(h + 119) * 4.).collect();
    let sink = upload(dev, &sinks)?;
    let span = WINDOW;
    let words = |toks: &[FastTok]| -> Vec<f32> {
        let bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), toks.len() * size_of::<FastTok>()) };
        bytes.chunks_exact(4).map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))).collect()
    };
    #[derive(Clone, Copy)]
    struct S {
        rows: usize,
        width: usize,
        pos: usize,
        special: bool,
        odd_current: bool,
        odd_q: bool,
        odd_cache: bool,
    }
    let s = |rows, width, pos| S { rows, width, pos, special: false, odd_current: false, odd_q: false, odd_cache: false };
    let six = |rows: usize| -> Vec<S> {
        vec![
            s(rows, 512, 404_150 - rows),
            S { special: true, ..s(rows, 512, 403_990) },
            S { odd_current: true, ..s(rows, 448, 377_002) },
            S { odd_q: true, ..s(rows, 384, 250_111) },
            S { odd_cache: true, ..s(rows, 512, 398_765) },
            s(rows, 320, 70),
        ]
    };
    let cases: Vec<Vec<S>> = vec![
        vec![s(1, 512, 404_150)],
        six(1),
        six(6),
        six(8),
        vec![s(64, 512, 404_087), S { special: true, ..s(64, 448, 377_002) }],
    ];
    let mut compared = 0usize;
    for (case, sessions) in cases.iter().enumerate() {
        let total: usize = sessions.iter().map(|s| s.rows).sum();
        struct Side {
            prior: GpuBuffer,
            current: GpuBuffer,
            ids: GpuBuffer,
            q: GpuBuffer,
        }
        let mut sides = Vec::new();
        for (k, sp) in sessions.iter().enumerate() {
            let seed = 7919 * (case * 8 + k + 1);
            let prior: Vec<u16> = (0..2 * WINDOW * DIM).map(|j| bf16::from_f32(sample(j + seed + 3)).to_bits()).collect();
            let current: Vec<u16> = (0..sp.rows * DIM + 1).map(|j| bf16::from_f32(sample(j + seed + 11)).to_bits()).collect();
            let ids: Vec<i32> = (0..sp.rows * sp.width)
                .map(|i| {
                    let (t, j) = (i / sp.width, i % sp.width);
                    if (t + j + k) % 13 == 0 {
                        -1
                    } else if sp.special {
                        (n_rows + (t * sp.width + j) % SPECIAL) as i32
                    } else {
                        // The unaligned-cache session reads two bytes past each
                        // row: keep its picks off the last regular row.
                        ((j as u64 * 2_654_435_761 + t as u64 * 40_503 + seed as u64) % (n_rows as u64 - 1)) as i32
                    }
                })
                .collect();
            let q: Vec<f32> = (0..sp.rows * HEADS * DIM + 4).map(|j| sample(j + 97 + seed)).collect();
            sides.push(Side { prior: upload(dev, &prior)?, current: upload(dev, &current)?, ids: upload(dev, &ids)?, q: upload(dev, &q)? });
        }
        // DS4_TEST_ATTN_HEADS (comma list of multiples of 16 up to HEADS) adds head counts; default 64 and 32.
        let head_counts: Vec<usize> = match std::env::var("DS4_TEST_ATTN_HEADS") {
            Ok(v) if !v.is_empty() => v.split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<_, _>>()?,
            _ => vec![HEADS, HEADS / 2],
        };
        assert!(head_counts.iter().all(|&h| h > 0 && h <= HEADS && h % 16 == 0), "DS4_TEST_ATTN_HEADS: {head_counts:?}");
        for &nheads in &head_counts {
            let fill = vec![f32::NAN; total * HEADS * DIM];
            let mut canaried = fill.clone();
            canaried.extend(std::iter::repeat_n(canary, CANARY));
            let outs = [upload(dev, &canaried)?, upload(dev, &canaried)?];
            let mut tables = Vec::new();
            for out in &outs {
                let mut toks = Vec::new();
                let mut row0 = 0;
                for (k, sp) in sessions.iter().enumerate() {
                    let side = &sides[k];
                    for r in 0..sp.rows {
                        toks.push(FastTok {
                            prior: side.prior.data::<u16>(),
                            current: unsafe { side.current.data::<u16>().add(usize::from(sp.odd_current)) },
                            cache: unsafe { cache_data.cast::<u8>().add(2 * usize::from(sp.odd_cache)).cast() },
                            picks: unsafe { side.ids.data::<i32>().add(r * sp.width) },
                            sink: sink.data(),
                            q: unsafe { side.q.data::<f32>().add(r * HEADS * DIM + usize::from(sp.odd_q)) },
                            out: unsafe { out.data::<f32>().add((row0 + r) * HEADS * DIM) },
                            width: sp.width as i32,
                            pos: sp.pos as i32,
                            tile: r as i32,
                            span: span as i32,
                            decode: 1,
                            pad: 0,
                        });
                    }
                    row0 += sp.rows;
                }
                tables.push(toks);
            }
            let cols = tables[0].iter().map(|t| ((t.span + t.width) as usize).next_multiple_of(64)).max().unwrap();
            let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, total as i32) };
            let pattern: Vec<u8> = (0..needed).map(|i| (i * 131 + 0x5a) as u8).collect();
            let scratch = [upload(dev, &pattern)?, upload(dev, &pattern)?];
            for (v, (table, work)) in tables.iter().zip(&scratch).enumerate() {
                let dev_table = upload(dev, &words(table))?;
                cuda_ok(
                    unsafe {
                        ds4_attn_sparse_fast_group_version(dev, work.ptr.as_ptr(), dev_table.data(), total as i32, cols as i32, nheads as i32, versions[v])
                    },
                    "grouped attention (reference / candidate version)",
                )?;
                // Each table must outlive its launch.
                let mut sync = [0u8; 1];
                read(work, &mut sync)?;
            }
            let mut got = [vec![0u8; needed], vec![0u8; needed]];
            read(&scratch[0], &mut got[0])?;
            read(&scratch[1], &mut got[1])?;
            let mut o = [0usize; 5];
            unsafe { ds4_attn_sparse_group_layout(cols as i32, total as i32, o.as_mut_ptr()) };
            let names = ["keys", "scores", "probs", "scales", "divisors"];
            let mut bad = Vec::new();
            for i in 0..5 {
                let end = if i < 4 { o[i + 1] } else { needed };
                let d = got[0][o[i]..end].iter().zip(&got[1][o[i]..end]).filter(|(a, b)| a != b).count();
                if d > 0 {
                    bad.push(format!("{} {d} bytes", names[i]));
                }
            }
            assert!(bad.is_empty(), "case {case}, {nheads} heads: scratch differs: {}", bad.join(", "));
            let mut out = [vec![0f32; canaried.len()], vec![0f32; canaried.len()]];
            read(&outs[0], &mut out[0])?;
            read(&outs[1], &mut out[1])?;
            let diff = out[0].iter().zip(&out[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "case {case}, {nheads} heads: {diff} of {} outputs differ", out[0].len());
            assert!(out[0][total * HEADS * DIM..].iter().all(|v| v.to_bits() == canary.to_bits()), "case {case}: canary");
            // Not vacuous: regular sessions produce finite outputs on the
            // launched heads, and nothing is written past them.
            let mut row0 = 0;
            for sp in sessions {
                for r in row0..row0 + sp.rows {
                    let row = &out[0][r * HEADS * DIM..(r + 1) * HEADS * DIM];
                    if !sp.special && !sp.odd_cache {
                        assert!(row[..nheads * DIM].iter().all(|v| v.is_finite()), "case {case}: non-finite reference row {r}");
                    }
                    assert!(row[nheads * DIM..].iter().all(|v| v.is_nan()), "case {case}: wrote past {nheads} heads");
                }
                row0 += sp.rows;
            }
            compared += out[0].len() + needed;
        }
    }
    eprintln!(
        "fast attention v{}: {compared} output floats + scratch bytes bit-identical to v{} (device {dev})",
        versions[1], versions[0]
    );
    Ok(())
}
