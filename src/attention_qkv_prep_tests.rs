// Tests for DS4_QKV_PREP_FUSE (native/attention.cu: normalize_rows_v2,
// qkv_prep, window_out_rot), included in `attention.rs`'s test module.

/// Only the exact value `1` enables the fused q/kv preparation.
#[test]
fn qkv_prep_fuse_flag_accepts_only_one() {
    assert!(qkv_prep_fuse_value(Some("1")));
    for off in [None, Some(""), Some("0"), Some("2"), Some("11"), Some("true"), Some(" 1"), Some("1 ")] {
        assert!(!qkv_prep_fuse_value(off), "{off:?}");
    }
}

/// The grouped decode q/kv preparation launches per layer and device, with
/// and without the flag, and the fused kernels' launch geometry.
#[test]
fn qkv_prep_dispatch_launches_and_plan() {
    use PrepLaunch::*;
    // Production decode (grouped rotations, grouped window rows).
    assert_eq!(prep_launches(false, true, 6), [QNorm, KvNorm, QRot, KvPack, WindowRows, OutRot]);
    assert_eq!(prep_launches(true, true, 6), [QNormV2, QkvPrep, WindowOutRot]);
    // No window rows this step (every span's rows in its own buffer).
    assert_eq!(prep_launches(false, true, 0), [QNorm, KvNorm, QRot, KvPack, OutRot]);
    assert_eq!(prep_launches(true, true, 0), [QNormV2, QkvPrep, OutRot]);
    // Off the grouped-rotation route only the q norm changes kernel.
    assert_eq!(prep_launches(false, false, 0), [QNorm, KvNorm]);
    assert_eq!(prep_launches(true, false, 0), [QNormV2, KvNorm]);
    // 40 layers per step: 240 -> 120 launches of this family.
    assert_eq!(40 * prep_launches(false, true, 6).len(), 240);
    assert_eq!(40 * prep_launches(true, true, 6).len(), 120);
    // The key norm is deferred only into a launch that runs, and never for
    // an already-normalized early (prompt) key projection.
    assert!(defer_kv_norm(true, true, false));
    assert!(!defer_kv_norm(true, true, true));
    assert!(!defer_kv_norm(true, false, false));
    assert!(!defer_kv_norm(false, true, false));
    assert!(fused_tail(true, true, 1) && !fused_tail(true, true, 0) && !fused_tail(false, true, 1));
    assert!(!fused_tail(true, false, 1));
    for rows in [1, 6, 10, 36, 48, 128] {
        for nheads in [32, 64] {
            for npairs in [0, rows, 2 * rows] {
                let mut g = [0i32; 3];
                let rc = unsafe { ds4_attn_qkv_prep_plan(rows, nheads, npairs, g.as_mut_ptr()) };
                assert_eq!(rc, 0);
                // transform_heads' q blocks plus one key block per row.
                assert_eq!(g[0], rows * nheads + rows);
                // window_rows' blocks plus transform_heads' output blocks.
                assert_eq!(g[1], npairs + rows * nheads);
                // transform_heads' block size (its QDQ loop strides 4 warps).
                assert_eq!(g[2], 128);
            }
        }
    }
    let mut g = [0i32; 3];
    for (rows, nheads, npairs) in [(0, 64, 0), (1, 0, 0), (1, 64, -1)] {
        assert_ne!(unsafe { ds4_attn_qkv_prep_plan(rows, nheads, npairs, g.as_mut_ptr()) }, 0);
    }
}

/// The fused kernels reproduce the old launch sequences bit for bit:
/// q norm (normalize_rows<true>, width 1280) against normalize_rows_v2 with
/// the TP-input `remote` store null and non-null; key norm + query rotation
/// + window packing (normalize_rows<true> + 2 x transform_heads) against
/// qkv_prep; window_rows + output rotation against window_out_rot. Rows
/// 1/6/36/48/128, 64 heads (single GPU) and 32 (the TP owner half). Every
/// output buffer carries a canary tail that must survive.
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
fn cuda_qkv_prep_fuse_matches() -> Result<()> {
    unsafe extern "C" {
        fn cudaDeviceSynchronize() -> i32;
    }
    const CANARY: usize = 1024;
    const QW: usize = 1280;
    let canary = f32::from_bits(0x7fa5_5a5a);
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    // Spread magnitudes, signs, exact zeros, subnormals and values that are
    // not BF16-representable (the norm rounds its input first).
    let sample = |i: usize, salt: u32| -> f32 {
        let z = (i as u32 ^ salt).wrapping_mul(0x9e37_79b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a_2d97);
        let z = z ^ (z >> 13);
        match z % 97 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::from_bits(0x0000_0400 | (z >> 20)),
            _ => {
                let m = ((z >> 8) & 0xffff) as f32 / 65536.0 - 0.5;
                let e = ((z >> 4) % 13) as i32 - 6;
                m * 2f32.powi(e) * 7.3
            }
        }
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let with_tail = |mut v: Vec<f32>| {
        v.extend(std::iter::repeat_n(canary, CANARY));
        v
    };
    let get_f32 = |b: &GpuBuffer, n: usize| -> Result<Vec<f32>> {
        cuda_ok(unsafe { cudaDeviceSynchronize() }, "synchronizing")?;
        let mut h = vec![0f32; n];
        read(b, &mut h)?;
        Ok(h)
    };
    let get_u16 = |b: &GpuBuffer, n: usize| -> Result<Vec<u16>> {
        cuda_ok(unsafe { cudaDeviceSynchronize() }, "synchronizing")?;
        let mut h = vec![0u16; n];
        read(b, &mut h)?;
        Ok(h)
    };
    let mut compared = 0usize;
    for (case, rows) in [1usize, 6, 36, 48, 128].into_iter().enumerate() {
        let salt = 0x51ed_0000 + case as u32;
        // q norm, remote null and non-null.
        let qr = with_tail((0..rows * QW).map(|i| sample(i, salt)).collect());
        let gamma_q: Vec<f32> = (0..QW).map(|i| 0.5 + sample(i, salt ^ 0x77).abs()).collect();
        let gq = upload(dev, &gamma_q)?;
        for remote in [false, true] {
            let (a, b) = (upload(dev, &qr)?, upload(dev, &qr)?);
            let land = vec![canary; rows * QW + CANARY];
            let (ra, rb) = (upload(dev, &land)?, upload(dev, &land)?);
            let (pa, pb) = if remote {
                (ra.data::<f32>(), rb.data::<f32>())
            } else {
                (ptr::null_mut(), ptr::null_mut())
            };
            cuda_ok(
                unsafe { ds4_attn_normalize_to(dev, a.data(), gq.data(), QW as i32, rows as i32, pa) },
                "old q norm",
            )?;
            cuda_ok(
                unsafe { ds4_attn_normalize_to_v2(dev, b.data(), gq.data(), QW as i32, rows as i32, pb) },
                "q norm v2",
            )?;
            let (xa, xb) = (get_f32(&a, qr.len())?, get_f32(&b, qr.len())?);
            assert_eq!(bits(&xa), bits(&xb), "rows {rows} remote {remote}: q norm");
            assert!(xb[rows * QW..].iter().all(|v| v.to_bits() == canary.to_bits()));
            assert_ne!(bits(&xa[..rows * QW]), bits(&qr[..rows * QW]), "the norm ran");
            let (la, lb) = (get_f32(&ra, land.len())?, get_f32(&rb, land.len())?);
            assert_eq!(bits(&la), bits(&lb), "rows {rows} remote {remote}: TP landing");
            if remote {
                assert_eq!(bits(&lb[..rows * QW]), bits(&xb[..rows * QW]), "remote = the stored value");
            } else {
                assert!(lb.iter().all(|v| v.to_bits() == canary.to_bits()), "no remote store");
            }
            assert!(lb[rows * QW..].iter().all(|v| v.to_bits() == canary.to_bits()));
            compared += 2 * rows * QW;
        }
        // Rotary rows: real angles at long positions, both bases.
        let freqs: Vec<f32> = (0..rows)
            .flat_map(|r| rotary_freqs(404_000 + 3 * r, r % 2 == 0))
            .flatten()
            .collect();
        let fd = upload(dev, &freqs)?;
        let gamma_kv: Vec<f32> = (0..DIM).map(|i| 0.25 + sample(i, salt ^ 0x99).abs()).collect();
        let gk = upload(dev, &gamma_kv)?;
        for nheads in [HEADS, HEADS / 2] {
            let n = rows * nheads * DIM;
            let q = with_tail((0..n).map(|i| sample(i, salt ^ 0x1234)).collect());
            let kv = with_tail((0..rows * DIM).map(|i| sample(i, salt ^ 0x4321)).collect());
            let packed0 = vec![0xa55au16; rows * DIM + CANARY];
            let (qa, qb) = (upload(dev, &q)?, upload(dev, &q)?);
            let (ka, kb) = (upload(dev, &kv)?, upload(dev, &kv)?);
            let (wa, wb) = (upload(dev, &packed0)?, upload(dev, &packed0)?);
            unsafe {
                cuda_ok(ds4_attn_normalize(dev, ka.data(), gk.data(), DIM as i32, rows as i32), "old kv norm")?;
                cuda_ok(
                    ds4_attn_transform(dev, qa.data(), ptr::null_mut(), fd.data(), nheads as i32, DIM as i32, 0, 0, rows as i32),
                    "old q rotation",
                )?;
                cuda_ok(
                    ds4_attn_transform(dev, ka.data(), wa.data(), fd.data(), 1, DIM as i32, 64, 0, rows as i32),
                    "old window packing",
                )?;
                cuda_ok(
                    ds4_attn_qkv_prep(dev, qb.data(), nheads as i32, kb.data(), gk.data(), wb.data(), fd.data(), rows as i32),
                    "qkv_prep",
                )?;
            }
            let (xa, xb) = (get_f32(&qa, q.len())?, get_f32(&qb, q.len())?);
            assert_eq!(bits(&xa), bits(&xb), "rows {rows} heads {nheads}: rotated q");
            assert!(xb[n..].iter().all(|v| v.to_bits() == canary.to_bits()));
            let (xa, xb) = (get_f32(&ka, kv.len())?, get_f32(&kb, kv.len())?);
            assert_eq!(bits(&xa), bits(&xb), "rows {rows} heads {nheads}: normalized kv");
            assert!(xb[rows * DIM..].iter().all(|v| v.to_bits() == canary.to_bits()));
            let (pa, pb) = (get_u16(&wa, packed0.len())?, get_u16(&wb, packed0.len())?);
            assert_eq!(pa, pb, "rows {rows} heads {nheads}: packed window rows");
            assert!(pb[rows * DIM..].iter().all(|&v| v == 0xa55a));
            compared += n + 2 * rows * DIM;

            // Window rows (pairs into a ring, out of order) + output rotation.
            let o = with_tail((0..n).map(|i| sample(i, salt ^ 0x5555)).collect());
            let (oa, ob) = (upload(dev, &o)?, upload(dev, &o)?);
            let ring_rows = 2 * rows + 3;
            let ring0 = vec![0x3c3cu16; ring_rows * DIM + CANARY];
            let (ga, gb) = (upload(dev, &ring0)?, upload(dev, &ring0)?);
            let row_bytes = (DIM * size_of::<u16>()) as u64;
            let table = |ring: &GpuBuffer| -> Vec<u64> {
                (0..rows)
                    .flat_map(|i| {
                        let slot = (13 * i + 2) % ring_rows;
                        [ring.data::<u16>() as u64 + slot as u64 * row_bytes, wb.data::<u16>() as u64 + i as u64 * row_bytes]
                    })
                    .collect()
            };
            let (ta, tb) = (upload(dev, &table(&ga))?, upload(dev, &table(&gb))?);
            unsafe {
                cuda_ok(ds4_attn_window_rows(dev, ta.data::<c_void>(), rows as i32), "old window rows")?;
                cuda_ok(
                    ds4_attn_transform(dev, oa.data(), ptr::null_mut(), fd.data(), nheads as i32, DIM as i32, 32, 1, rows as i32),
                    "old output rotation",
                )?;
                cuda_ok(
                    ds4_attn_window_out_rot(dev, tb.data::<c_void>(), rows as i32, ob.data(), fd.data(), nheads as i32, rows as i32),
                    "window_out_rot",
                )?;
            }
            let (xa, xb) = (get_f32(&oa, o.len())?, get_f32(&ob, o.len())?);
            assert_eq!(bits(&xa), bits(&xb), "rows {rows} heads {nheads}: rotated outputs");
            assert!(xb[n..].iter().all(|v| v.to_bits() == canary.to_bits()));
            let (ra, rb) = (get_u16(&ga, ring0.len())?, get_u16(&gb, ring0.len())?);
            assert_eq!(ra, rb, "rows {rows} heads {nheads}: window ring");
            assert!(rb[ring_rows * DIM..].iter().all(|&v| v == 0x3c3c));
            assert!(rb.iter().any(|&v| v != 0x3c3c), "the copies ran");
            compared += n + ring_rows * DIM;
        }
    }
    eprintln!("qkv prep fuse: {compared} outputs bit-identical (device {dev})");
    Ok(())
}
