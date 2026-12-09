// Tests for WW_TREE_LOWCONF's attention changes (`window_row_tree`, the
// FastTok row shift in `fast_keys_g` / `fast_keys_g2`, and the tree copy /
// pick-remap kernels), included in `attention.rs`'s test module. CPU tests
// for the layout, masks and walk are in src/spec_tree/tests.rs.

/// The production grouped decode attention over a tree block, against two
/// references, for every grouped kernel version (v1 `fast_keys_g`, v2 and v3
/// `fast_keys_g2`) and the shapes the flags allow (width 2..4, depth 1..2):
///
/// 1. **Bitwise**: the per-session kernel `ds4_attn_sparse_fast` (no tree
///    code, untouched by this branch) on each branch laid out as the chain it
///    is (`[anchor, branch nodes]`, explicit per-path buffers). A tree row must
///    equal the matching chain row bit for bit: same window columns, same
///    keys, same arithmetic (the existing `cuda_grouped_sparse_fast_matches_per_session`
///    and the v2/v3 identity tests make grouped == per-session for chains).
///    Branch 0 and the anchor are the chain block itself (row shift 0): this
///    is also the "chain mask reproduces the existing kernels" check.
/// 2. **Masked mean oracle** (tolerance, as the November tree kernel's test):
///    query head 0 and its sink are zero, so head 0's output is the mean of
///    the values the row may see, computed on the host from the explicit
///    ancestor bitmask (`Layout::ancestor_mask`), the row's 128-position
///    window and its picks. Catches a wrong mask that both kernels would share.
///
/// Run (GPU agent): env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_attention
#[test]
#[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
fn cuda_tree_attention_matches_the_chain_layout_and_the_masked_mean() -> Result<()> {
    use crate::model::spec_tree::Layout;
    let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        b16(((z >> 16) as f32 - 32768.) / 24491.)
    };
    let window = |rows: usize, seed: usize| {
        let mut v: Vec<f32> = (0..rows * DIM).map(|j| sample(j + seed)).collect();
        for row in v.chunks_exact_mut(DIM) {
            fp8_qdq(&mut row[..NOPE], 64);
        }
        v
    };
    let to_bf16 = |w: &[f32]| upload(dev, &w.iter().map(|&x| bf16::from_f32(x).to_bits()).collect::<Vec<_>>());
    let n_compressed = 4096usize;
    let compressed = window(n_compressed, 341);
    let mut source = Rows::default();
    pack_values(&compressed, source.packed.for_append());
    let cache = source.on(dev, None)?;
    let cache_data: *const c_void = unsafe { ds4_attn_data(cache) };
    let sinks: Vec<f32> = (0..HEADS).map(|h| if h == 0 { 0. } else { sample(h + 119) * 4. }).collect();
    let sink = upload(dev, &sinks)?;
    let span = WINDOW;
    let words = |toks: &[FastTok]| -> Vec<f32> {
        let bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), toks.len() * size_of::<FastTok>()) };
        bytes.chunks_exact(4).map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))).collect()
    };
    let mut compared = 0usize;
    for (case, (width, depth, pos, picks_width)) in
        [(2usize, 1usize, 1001usize, 448usize), (2, 2, 5003, 512), (3, 2, 90, 320), (4, 1, 404_151, 512), (3, 1, 2049, 0)]
            .into_iter()
            .enumerate()
    {
        let branches = (0..width).map(|k| (0..depth).map(|l| (100 + 10 * k + l) as u32).collect()).collect();
        let tree = Layout::new(depth, branches)?;
        let rows = tree.rows();
        let seed = 7919 * (case + 1);
        let prior = window(2 * WINDOW, seed + 3);
        let current = window(rows, seed + 11);
        // Head 0 of every row is zero (the mean oracle); the others random.
        let queries: Vec<f32> =
            (0..rows * HEADS * DIM).map(|j| if (j / DIM) % HEADS == 0 { 0. } else { sample(j + 97 + seed) }).collect();
        let ids: Vec<i32> = (0..rows * picks_width)
            .map(|i| {
                let (t, j) = (i / picks_width, i % picks_width);
                if (t + j + case) % 11 == 0 {
                    -1
                } else {
                    ((j * 2_654_435_761 + t * 40_503 + seed) % n_compressed) as i32
                }
            })
            .collect();
        let prior_gpu = to_bf16(&prior)?;
        let current_gpu = to_bf16(&current)?;
        let q_gpu = upload(dev, &queries)?;
        let ids_gpu = upload(dev, &ids.iter().copied().chain([-1]).collect::<Vec<_>>())?;
        // Reference 1: each branch as an explicit chain [anchor, nodes].
        let chain_rows = 1 + depth;
        let mut reference = vec![vec![0f32; chain_rows * HEADS * DIM]; width];
        let scratch = GpuBuffer::new(dev)?;
        for (k, out_k) in reference.iter_mut().enumerate() {
            let path: Vec<usize> = std::iter::once(0).chain((1..=depth).map(|l| tree.row(k, l))).collect();
            let gather = |v: &[f32], cols: usize| -> Vec<f32> { path.iter().flat_map(|&r| v[r * cols..(r + 1) * cols].to_vec()).collect() };
            let cur_k = to_bf16(&gather(&current, DIM))?;
            let q_k = upload(dev, &gather(&queries, HEADS * DIM))?;
            let ids_k: Vec<i32> = path.iter().flat_map(|&r| ids[r * picks_width..(r + 1) * picks_width].to_vec()).chain([-1]).collect();
            let ids_k = upload(dev, &ids_k)?;
            let out = upload(dev, &vec![f32::NAN; chain_rows * HEADS * DIM])?;
            cuda_ok(
                unsafe {
                    ds4_attn_sparse_fast(
                        dev,
                        scratch.ptr.as_ptr(),
                        q_k.data(),
                        prior_gpu.data(),
                        cur_k.data(),
                        pos as i32,
                        0,
                        span as i32,
                        1,
                        cache,
                        if picks_width > 0 { ids_k.data() } else { ptr::null() },
                        picks_width as i32,
                        sink.data(),
                        chain_rows as i32,
                        out.data(),
                    )
                },
                "per-path chain attention",
            )?;
            read(&out, out_k)?;
        }
        for version in [1, 2, 3] {
            let out = upload(dev, &vec![f32::NAN; rows * HEADS * DIM])?;
            let toks: Vec<FastTok> = (0..rows)
                .map(|r| FastTok {
                    prior: prior_gpu.data::<u16>(),
                    current: current_gpu.data::<u16>(),
                    cache: cache_data,
                    picks: unsafe { ids_gpu.data::<i32>().add(r * picks_width) },
                    sink: sink.data(),
                    q: unsafe { q_gpu.data::<f32>().add(r * HEADS * DIM) },
                    out: unsafe { out.data::<f32>().add(r * HEADS * DIM) },
                    width: picks_width as i32,
                    pos: pos as i32,
                    tile: tree.level_of(r) as i32,
                    span: span as i32,
                    decode: 1,
                    pad: tree.shift_of(r) as i32,
                })
                .collect();
            let cols = (span + picks_width).next_multiple_of(64);
            let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, rows as i32) };
            let work = GpuBuffer::new(dev)?;
            unsafe { ds4_attn_prepare_tail(dev, work.ptr.as_ptr(), 0, needed) };
            let table = upload(dev, &words(&toks))?;
            cuda_ok(
                unsafe {
                    ds4_attn_sparse_fast_group_version(dev, work.ptr.as_ptr(), table.data(), rows as i32, cols as i32, HEADS as i32, version)
                },
                "grouped tree attention",
            )?;
            let mut got = vec![0f32; rows * HEADS * DIM];
            read(&out, &mut got)?;
            for r in 0..rows {
                let (k, level) = (tree.branch_of(r).unwrap_or(0), tree.level_of(r));
                let want = &reference[k][level * HEADS * DIM..(level + 1) * HEADS * DIM];
                let have = &got[r * HEADS * DIM..(r + 1) * HEADS * DIM];
                let diff = want.iter().zip(have).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(diff, 0, "case {case} v{version} row {r}: {diff} outputs differ from the chain layout");
                assert!(have.iter().all(|v| v.is_finite()), "case {case} v{version} row {r}: non-finite");
                compared += have.len();
                if version != 1 {
                    continue;
                }
                // Reference 2: head 0 = mean over the explicitly masked keys.
                let mask = tree.ancestor_mask(r);
                let mut mean = [0f64; DIM];
                let mut count = 1usize; // the zero sink
                let mut add = |row: &[f32]| {
                    for (a, &b) in mean.iter_mut().zip(row) {
                        *a += f64::from(b);
                    }
                    count += 1;
                };
                let own = pos + level;
                for p in own.saturating_sub(WINDOW - 1)..pos {
                    add(&prior[(p % (2 * WINDOW)) * DIM..][..DIM]);
                }
                for j in 0..rows {
                    if mask >> j & 1 == 1 {
                        add(&current[j * DIM..][..DIM]);
                    }
                }
                for &id in &ids[r * picks_width..(r + 1) * picks_width] {
                    if id >= 0 {
                        add(&compressed[id as usize * DIM..][..DIM]);
                    }
                }
                let worst = mean
                    .iter()
                    .zip(&have[..DIM])
                    .map(|(a, &b)| (*a / count as f64 - f64::from(b)).abs())
                    .fold(0f64, f64::max);
                assert!(worst < 0.004, "case {case} row {r}: masked mean worst diff {worst} over {count} keys");
            }
        }
        eprintln!("tree attention case {case} ({width}x{depth} at {pos}): {rows} rows match the chain layout (v1-v3) and the masked mean");
    }
    eprintln!("tree attention: {compared} output floats bit-identical to the per-path chain kernel (device {dev})");
    Ok(())
}

/// The tree helper kernels: `ds4_attn_tree_copy` is a plain stream-ordered
/// device copy, `ds4_attn_tree_remap_picks` rewrites exactly the picks in
/// `[first, first + count)` (and rejects a count above 2).
#[test]
#[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
fn cuda_tree_copy_and_pick_remap() -> Result<()> {
    let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
    let picks: Vec<i32> = vec![-1, 3, 9, 10, 11, 12, 10, 1000, -1, 11];
    let buf = upload(dev, &picks)?;
    cuda_ok(unsafe { ds4_attn_tree_remap_picks(dev, buf.data(), picks.len() as i32, 10, 2, 20, 21) }, "remap")?;
    let mut got = vec![0i32; picks.len()];
    read(&buf, &mut got)?;
    assert_eq!(got, [-1, 3, 9, 20, 21, 12, 20, 1000, -1, 21]);
    cuda_ok(unsafe { ds4_attn_tree_remap_picks(dev, buf.data(), picks.len() as i32, 20, 1, 5, -1) }, "remap one")?;
    read(&buf, &mut got)?;
    assert_eq!(got, [-1, 3, 9, 5, 21, 12, 5, 1000, -1, 21]);
    assert_ne!(unsafe { ds4_attn_tree_remap_picks(dev, buf.data(), 1, 0, 3, 0, 0) }, 0);
    let src: Vec<u8> = (0..4096u32).map(|i| (i * 37 % 251) as u8).collect();
    let a = upload(dev, &src)?;
    let b = upload(dev, &vec![0u8; 4096])?;
    cuda_ok(
        unsafe { ds4_attn_tree_copy(dev, b.data::<u8>().add(100).cast(), a.data::<u8>().add(1000).cast(), 584) },
        "copy",
    )?;
    let mut out = vec![0u8; 4096];
    read(&b, &mut out)?;
    assert_eq!(&out[100..684], &src[1000..1584]);
    assert!(out[..100].iter().chain(&out[684..]).all(|&v| v == 0));
    Ok(())
}
