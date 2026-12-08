// Tests for DS4_FAST_ATTN_V3 (native/attention_fast_v3.cuh), included in
// `attention.rs`'s test module next to attention_fast_v2_tests.rs (whose
// externs and identity helper they reuse).

unsafe extern "C" {
    fn ds4_attn_fast_v3_mode(v: *const std::ffi::c_char) -> i32;
    fn ds4_attn_fast_version(v2: i32, v3: i32) -> i32;
    fn ds4_attn_fast_version_rows(version: i32, rows: i32, min_rows: i32) -> i32;
    fn ds4_attn_fast_v3_min_rows_parse(v: *const std::ffi::c_char) -> i32;
}

/// Only the exact value `1` enables v3 (`2` is reserved for a fused stage B
/// and is not implemented, so it must stay off).
#[test]
fn fast_attn_v3_flag_accepts_only_one() {
    let mode = |v: Option<&std::ffi::CStr>| unsafe { ds4_attn_fast_v3_mode(v.map_or(ptr::null(), |c| c.as_ptr())) };
    assert_eq!(mode(Some(c"1")), 1);
    for off in [None, Some(c""), Some(c"0"), Some(c"2"), Some(c"3"), Some(c"11"), Some(c"true"), Some(c" 1"), Some(c"1 ")] {
        assert_eq!(mode(off), 0, "{off:?}");
    }
}

/// Dispatch: v3 wins over v2 (it reuses v2's gather), v2 over v1, and both
/// flags off keeps v1.
#[test]
fn fast_attn_version_resolution() {
    let v = |a, b| unsafe { ds4_attn_fast_version(a, b) };
    assert_eq!(v(0, 0), 1);
    assert_eq!(v(1, 0), 2);
    assert_eq!(v(0, 1), 3);
    assert_eq!(v(1, 1), 3);
}

/// DS4_FAST_ATTN_V3_MIN_ROWS: with v3 selected, a launch below the
/// threshold runs v2 (0 = no threshold, today's semantics); v1 and v2
/// selections are never changed by it.
#[test]
fn fast_attn_v3_row_threshold_dispatch() {
    let v = |version, rows, min| unsafe { ds4_attn_fast_version_rows(version, rows, min) };
    let rows = [1, 8, 16, 36, 48];
    let expect = |min: i32| -> Vec<i32> { rows.iter().map(|&r| if min > 0 && r < min { 2 } else { 3 }).collect() };
    assert_eq!(rows.map(|r| v(3, r, 0)), [3, 3, 3, 3, 3]);
    assert_eq!(rows.map(|r| v(3, r, 16)), [2, 2, 3, 3, 3]);
    assert_eq!(rows.map(|r| v(3, r, 32)), [2, 2, 2, 3, 3]);
    for min in [0, 16, 32] {
        assert_eq!(rows.map(|r| v(3, r, min)).to_vec(), expect(min), "threshold {min}");
        for r in rows {
            assert_eq!(v(2, r, min), 2);
            assert_eq!(v(1, r, min), 1);
        }
    }
}

/// The boot parse of DS4_FAST_ATTN_V3_MIN_ROWS (decimal 0..=4096, else 0)
/// equals the runtime-flag encoding of every value.
#[test]
fn fast_attn_v3_min_rows_parse_matches_the_flag_encoding() {
    let native = |v: Option<&std::ffi::CStr>| unsafe {
        ds4_attn_fast_v3_min_rows_parse(v.map_or(ptr::null(), |c| c.as_ptr()))
    };
    let cases: &[(Option<&std::ffi::CStr>, i32)] = &[
        (None, 0), (Some(c""), 0), (Some(c"0"), 0), (Some(c"1"), 1), (Some(c"16"), 16), (Some(c"32"), 32),
        (Some(c"4096"), 4096), (Some(c"4097"), 0), (Some(c"-1"), 0), (Some(c"+1"), 0), (Some(c" 16"), 0),
        (Some(c"16 "), 0), (Some(c"1.5"), 0), (Some(c"0x10"), 0), (Some(c"99999"), 0), (Some(c"016"), 16),
    ];
    for &(v, want) in cases {
        assert_eq!(native(v), want, "{v:?}");
        let text = v.map(|c| c.to_str().unwrap());
        assert_eq!(crate::runtime_flags::v3_min_rows(text), want as u64, "{v:?}");
    }
}

/// The v3 plan: keys and softmax grids are v2's; qk and pv drop the head
/// group axis (one CTA covers all nheads / 16 groups) and keep x and the row
/// axis. Shared memory per G = nheads / 16: qk 2 (2,048 G + 8,192), pv
/// 2 (4,096 + 1,280 G); at G = 4 (32,768 / 18,432 B) three CTAs per SM fit
/// sm_120's 100 KB (the register limit at 80 registers is also 3). Version 4
/// and malformed shapes are rejected.
#[test]
fn fast_attn_v3_plan_shares_head_groups_and_fits_sm120() {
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
            for nheads in [16, 32, 48, 64] {
                let groups = (nheads / 16) as i32;
                let (rc2, g2, _) = plan(2, cols, total, nheads);
                let (rc3, g3, s3) = plan(3, cols, total, nheads);
                assert_eq!((rc2, rc3), (0, 0));
                assert_eq!(g3[0..3], g2[0..3], "keys grid is v2's");
                assert_eq!(g3[6..9], g2[6..9], "softmax grid unchanged");
                assert_eq!(g3[3..6], [(cols / 64) as i32, 1, total as i32], "qk: one CTA per (tile, row)");
                assert_eq!(g3[9..12], [8, 1, total as i32], "pv: one CTA per (64 features, row)");
                assert_eq!(g2[4] * g3[3] * g3[5], g2[3] * g2[4] * g2[5], "v3 qk CTAs x groups = v2 qk CTAs");
                assert_eq!(s3, [2 * (2048 * groups + 8192), 2 * (4096 + 1280 * groups)]);
                assert!(s3[0] <= 48 * 1024 && s3[1] <= 48 * 1024, "static shared memory");
                assert!(3 * (s3[0] + RESERVED) <= SM_SMEM, "3 qk CTAs per SM");
                assert!(3 * (s3[1] + RESERVED) <= SM_SMEM, "3 pv CTAs per SM");
            }
        }
    }
    assert_eq!(plan(3, 640, 37, 64).2, [32_768, 18_432]);
    assert_ne!(plan(4, 640, 1, 64).0, 0, "version 4");
    assert_ne!(plan(0, 640, 1, 64).0, 0, "version 0");
    for (cols, total, nheads) in [(0, 1, 64), (96, 1, 64), (640, 0, 64), (640, 1, 0), (640, 1, 8), (640, 1, 80)] {
        assert_ne!(plan(3, cols, total, nheads).0, 0, "{cols} {total} {nheads}");
    }
}

/// DS4_FAST_ATTN_V3 identity: the head-group-sharing kernels (`fast_qk_g3`,
/// `fast_pv_g3`, with v2's `fast_keys_g2` and v1's `fast_softmax_g`) against
/// the production v2 core on the v2 test's inputs: 1, 6, 36, 48 and 128 rows
/// of 404k-like sessions at 64 heads (G = 4) and 32 heads (G = 2, the TP
/// launch); the whole scratch (keys, FP32 scores, BF16 probs, per-tile scales,
/// divisors: every softmax / LSE intermediate) and every output float incl.
/// the canary tail are bit-compared. The exhaustive fp8 code x exponent and
/// BF16 rope rows, the -1 picks, the left-padded window and the unaligned
/// current / q / cache sessions (v3's scalar q loads) are inherited.
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an inference GPU"]
fn cuda_fast_attn_v3_matches_v2() -> Result<()> {
    fast_attn_versions_identical([2, 3])
}

/// The same against v1 directly (transitively implied by the two tests above
/// when both pass; run it if v2's test is ever changed).
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an inference GPU"]
fn cuda_fast_attn_v3_matches_v1() -> Result<()> {
    fast_attn_versions_identical([1, 3])
}
