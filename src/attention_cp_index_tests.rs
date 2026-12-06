use super::*;
use super::super::{best, INDEX_DIM, INDEX_HEADS, TOP, TOP_BLOCKS};

unsafe extern "C" {
    fn ds4_cp_index_local_rows(rows: usize, block_rows: i32, parity: i32) -> usize;
    fn ds4_cp_index_row_bytes() -> usize;
    fn ds4_cp_index_sync_bytes() -> usize;
}

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// The rank key of `attention_index.cuh::index_order`: score bits in
/// `f32::total_cmp` order, then the inverted position (earlier wins ties).
fn order_key(score: f32, id: usize) -> u64 {
    let mut bits = score.to_bits();
    bits ^= if bits >> 31 != 0 { 0xffff_ffff } else { 0x8000_0000 };
    (u64::from(bits) << 32) | u64::from(!(id as u32))
}
/// A side's candidates: its best `keep` keys, masked slots (0) after them.
fn local_best(keys: &[u64], keep: usize) -> Vec<u64> {
    let mut v = keys.to_vec();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.resize(keep.max(v.len()), 0);
    v.truncate(keep);
    v
}
/// The owner's merge: the best `keep` of both candidate lists.
fn merge_best(a: &[u64], b: &[u64], keep: usize) -> Vec<u64> {
    let mut v = [a, b].concat();
    v.sort_unstable_by(|x, y| y.cmp(x));
    v.truncate(keep);
    v
}
/// `chronological_ids`: positions in ascending order, -1 for masked slots.
fn chronological(keys: &[u64]) -> Vec<i32> {
    let mut ids: Vec<u32> = keys
        .iter()
        .map(|&k| if k == 0 { u32::MAX } else { !(k as u32) })
        .collect();
    ids.sort_unstable();
    ids.into_iter().map(|v| v as i32).collect()
}

#[test]
fn block_ownership_partitions_every_history() {
    for block in [8, 24, 4096, 8192] {
        let s = Shards { block_rows: block };
        for rows in [0, 1, 7, block - 1, block, block + 1, 2 * block, 2 * block + 3, 5 * block + 11, 13 * block] {
            let mut seen = [Vec::new(), Vec::new()];
            for g in 0..rows {
                let p = s.owner_of(g);
                assert_eq!(s.local_of(g), seen[p].len(), "block {block} row {g}");
                seen[p].push(g);
            }
            for p in 0..2 {
                assert_eq!(s.local_count(rows, p), seen[p].len(), "block {block} rows {rows} parity {p}");
                assert_eq!(
                    s.local_count(rows, p),
                    unsafe { ds4_cp_index_local_rows(rows, block as i32, p as i32) },
                    "native local count"
                );
                for (l, &g) in seen[p].iter().enumerate() {
                    assert_eq!(s.global_of(l, p), g);
                }
            }
            assert_eq!(s.local_count(rows, 0) + s.local_count(rows, 1), rows);
            assert!(s.local_count(rows, 0).abs_diff(s.local_count(rows, 1)) <= block);
        }
    }
}

#[test]
fn block_geometry_keeps_pairs_and_candidate_blocks_whole() {
    assert!(valid_block_tokens(8192) && valid_block_tokens(4096) && valid_block_tokens(16384));
    assert!(!valid_block_tokens(8200) && !valid_block_tokens(8) && !valid_block_tokens(8192 + 8));
    for ratio in [1, 2] {
        let s = Shards::for_ratio(8192, ratio);
        assert_eq!(s.block_rows % super::super::BLOCK, 0);
        assert_eq!(s.block_rows * ratio, 8192);
    }
    assert!(min_rows() >= 2 * TOP_BLOCK_ROWS);
}

#[test]
fn only_the_width_independent_scorer_splits() {
    // Mode 1 (packed) picks its <8>/<16> variant from the scanned width, so a
    // half-width scan can round differently from the full scan.
    assert!(mode_supported(2));
    for mode in [0, 1, 3, 4] {
        assert!(!mode_supported(mode), "mode {mode}");
    }
}

#[test]
fn descriptors_match_the_native_layout() {
    assert_eq!(size_of::<RowDesc>(), unsafe { ds4_cp_index_row_bytes() });
    assert_eq!(size_of::<SyncDesc>(), unsafe { ds4_cp_index_sync_bytes() });
    assert_eq!(size_of::<RowDesc>() % 8, 0);
    assert!(unsafe { ds4_cp_index_stage_bytes(36) } >= 36 * (INDEX_HEADS * (INDEX_DIM + 1) * 4 + 12));
}

#[test]
fn first_shard_allocation_leaves_room_for_the_next_block() {
    // 404k history, ratio 1: the peer needs 196,608 rows now.
    assert_eq!(shard_capacity(196_608, 0, None), 294_912);
    assert_eq!(shard_capacity(196_608, 0, Some(262_144)), 262_144);
    assert_eq!(shard_capacity(196_608, 0, Some(100_000)), 196_608);
    // Growth stays geometric.
    assert_eq!(shard_capacity(200_000, 294_912, None), 442_368);
}

#[test]
fn shard_truncate_rolls_back_mid_block_and_resyncs() {
    let shards = Shards { block_rows: 16 };
    let p = 1;
    let sync = |state: &mut ShardState, hist: &[u32], shard: &mut Vec<u32>| {
        let (from, to) = state.pending(hist.len());
        shard.resize(to, u32::MAX);
        for l in from..to {
            shard[l] = hist[shards.global_of(l, p)];
        }
        state.synced = to;
    };
    let check = |hist: &[u32], shard: &[u32]| {
        (0..shards.local_count(hist.len(), p)).all(|l| shard[l] == hist[shards.global_of(l, p)])
    };
    for with_truncate in [true, false] {
        let mut hist: Vec<u32> = (0..100).collect();
        let mut shard = Vec::new();
        let mut state = ShardState {
            shards,
            parity: p,
            synced: 0,
        };
        sync(&mut state, &hist, &mut shard);
        assert!(check(&hist, &shard));
        // Roll back into the middle of peer block 5 (rows 80..96), then write
        // different keys at the same positions.
        hist.truncate(85);
        if with_truncate {
            state.truncate(85);
            assert_eq!(state.synced, shards.local_count(85, p));
        }
        hist.extend(1000..1030);
        sync(&mut state, &hist, &mut shard);
        assert_eq!(check(&hist, &shard), with_truncate, "a missed rollback must leave stale rows");
    }
}

/// The unsharded selection (`attention::best`) against two shards that each
/// keep their best `keep` and are merged by the owner.
fn check_selection(scores: &[f32], visible: usize, shards: Shards, keep: usize) {
    let want: Vec<i32> = best(&scores[..visible], keep).into_iter().map(|v| v as i32).collect();
    let mut sides = [Vec::new(), Vec::new()];
    for p in 0..2 {
        let keys: Vec<u64> = (0..shards.local_count(scores.len(), p))
            .map(|l| {
                let g = shards.global_of(l, p);
                if g < visible {
                    order_key(scores[g], g)
                } else {
                    0
                }
            })
            .collect();
        sides[p] = local_best(&keys, keep);
    }
    let merged = merge_best(&sides[0], &sides[1], keep);
    let got: Vec<i32> = chronological(&merged).into_iter().filter(|&v| v >= 0).collect();
    assert_eq!(got, want, "visible {visible} block {}", shards.block_rows);
}

#[test]
fn order_key_matches_total_cmp_then_earlier_position() {
    let scores = [f32::NEG_INFINITY, -3.5, -0.0, 0.0, 1e-30, 2.0, 2.0, f32::INFINITY, f32::NAN];
    for &a in &scores {
        for &b in &scores {
            for (ia, ib) in [(5usize, 9usize), (9, 5), (7, 7)] {
                let want = a.total_cmp(&b).then(ib.cmp(&ia));
                assert_eq!(order_key(a, ia).cmp(&order_key(b, ib)), want);
            }
        }
    }
    assert!(order_key(f32::NEG_INFINITY, 0) > 0);
}

#[test]
fn candidate_merge_equals_unsharded_selection_with_ties() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for &(len, block, levels) in &[
        (5000usize, 64usize, 3u64),
        (5000, 64, 1_000_000),
        (3000, 512, 2),
        (2100, 1024, 1),
        (700, 128, 4),
    ] {
        let scores: Vec<f32> = (0..len)
            .map(|i| match rng(&mut seed) % 50 {
                0 => f32::NEG_INFINITY,
                1 => -0.0,
                2 => 0.0,
                _ => (rng(&mut seed) % levels) as f32 * if i % 3 == 0 { -1.0 } else { 0.5 },
            })
            .collect();
        // Padded batch rows: the tile is as wide as its longest row, shorter
        // rows see masked columns (visible < len).
        for visible in [len, len - 1, len / 2 + 3, 600, 512, 100] {
            check_selection(&scores, visible.min(len), Shards { block_rows: block }, 512);
        }
    }
    let scores: Vec<f32> = (0..4096).map(|i| if (i / 256) % 2 == 1 { 1.0 } else { 0.0 }).collect();
    check_selection(&scores, 4096, Shards { block_rows: 256 }, 512);
}

#[test]
fn candidate_blocks_merge_equals_unsharded_block_ranking() {
    let mut seed = 7u64;
    let len = 40_000;
    let scores: Vec<f32> = (0..len).map(|_| (rng(&mut seed) % 97) as f32).collect();
    for visible in [len, len - 5, 33_333] {
        let mut peaks: Vec<f32> = scores[..visible]
            .chunks(8)
            .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        *peaks.last_mut().unwrap() = f32::INFINITY;
        let want: Vec<i32> = best(&peaks, 2048).into_iter().map(|v| v as i32).collect();
        let shards = Shards { block_rows: 1024 };
        let mut sides = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let local = shards.local_count(len, p);
            let keys: Vec<u64> = (0..local.div_ceil(8))
                .map(|lb| {
                    let first = shards.global_of(lb * 8, p);
                    if first >= visible {
                        return 0;
                    }
                    order_key(peaks[first / 8], first / 8)
                })
                .collect();
            sides[p] = local_best(&keys, 2048);
        }
        let got: Vec<i32> = chronological(&merge_best(&sides[0], &sides[1], 2048))
            .into_iter()
            .filter(|&v| v >= 0)
            .collect();
        assert_eq!(got, want, "visible {visible}");
    }
}

#[test]
fn side_tiles_cover_the_batch_within_the_key_budget() {
    // Six sessions of 7 rows at ~404k (ratio 1): each side holds ~202k.
    let widths: Vec<usize> = (0..42).map(|r| 202_000 + r * 3).collect();
    let tiles = plan_side_tiles(&widths, TILE_KEYS);
    assert_eq!(tiles.len(), 5);
    let mut next = 0;
    for t in &tiles {
        assert_eq!(t.row0, next);
        assert!(t.rows == 1 || t.rows * t.width <= TILE_KEYS);
        assert_eq!(t.width, *widths[t.row0..t.row0 + t.rows].iter().max().unwrap());
        next += t.rows;
    }
    assert_eq!(next, 42);
    // Ratio-2 layers (~101k per side): 20 rows per tile.
    assert_eq!(plan_side_tiles(&vec![101_000; 42], TILE_KEYS).len(), 3);
    // A single row wider than the budget still gets its own tile.
    assert_eq!(plan_side_tiles(&[3_000_000, 10], TILE_KEYS).len(), 2);
}

// A two-stream model of the protocol: vector clocks per stream, events as
// clock snapshots, host-synchronous drains, and a hazard check per buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stream {
    Owner,
    Peer,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum Buf {
    Keys,
    Query,
    Desc,
    Shard,
    PeerStage,
    PeerWork,
    OwnerStage,
    OwnerWork,
    PeerHalf,
    OwnerHalf,
    Picks,
}
#[derive(Default)]
struct Model {
    clocks: [[u64; 2]; 2],
    last_write: std::collections::HashMap<Buf, (usize, [u64; 2])>,
    reads: std::collections::HashMap<Buf, Vec<(usize, [u64; 2])>>,
    log: Vec<String>,
    fail_at: Option<&'static str>,
    opened: bool,
}
fn idx(s: Stream) -> usize {
    match s {
        Stream::Owner => 0,
        Stream::Peer => 1,
    }
}
impl Model {
    fn tick(&mut self, s: Stream) -> [u64; 2] {
        let i = idx(s);
        self.clocks[i][i] += 1;
        self.clocks[i]
    }
    fn ordered(before: (usize, [u64; 2]), after: [u64; 2]) -> bool {
        after[before.0] >= before.1[before.0]
    }
    fn access(&mut self, s: Stream, reads: &[Buf], writes: &[Buf], what: &str) {
        let now = self.tick(s);
        let i = idx(s);
        for b in reads {
            if let Some(&w) = self.last_write.get(b) {
                assert!(Model::ordered(w, now), "{what}: read of {b:?} races its write");
            }
            self.reads.entry(*b).or_default().push((i, now));
        }
        for b in writes {
            if let Some(&w) = self.last_write.get(b) {
                assert!(Model::ordered(w, now), "{what}: write of {b:?} races a write");
            }
            for &r in self.reads.get(b).into_iter().flatten() {
                assert!(Model::ordered(r, now), "{what}: write of {b:?} races a read");
            }
            self.reads.remove(b);
            self.last_write.insert(*b, (i, now));
        }
        self.log.push(format!("{what}@{s:?}"));
    }
    fn wait(&mut self, s: Stream, e: [u64; 2]) {
        let c = &mut self.clocks[idx(s)];
        for k in 0..2 {
            c[k] = c[k].max(e[k]);
        }
    }
    /// Host-synchronous drain of a stream (cudaStreamSynchronize, cudaFree,
    /// a synchronous cudaMemcpy): later submissions on any stream follow it.
    fn drain(&mut self, s: Stream) {
        let c = self.clocks[idx(s)];
        self.wait(Stream::Owner, c);
        self.wait(Stream::Peer, c);
    }
    fn fail(&self, what: &str) -> Result<()> {
        ensure!(self.fail_at != Some(what), "injected failure at {what}");
        Ok(())
    }
    /// Before the exchange: the append and projections, then the descriptor
    /// upload, all on the owner stream.
    fn produce_inputs(&mut self) {
        self.access(Stream::Owner, &[], &[Buf::Keys, Buf::Query, Buf::Desc], "inputs");
    }
    /// After return the arena reuses the queries and descriptors on the owner.
    fn reuse_arena(&mut self) {
        self.access(Stream::Owner, &[], &[Buf::Query, Buf::Desc, Buf::OwnerStage, Buf::OwnerWork], "arena-reuse");
    }
    /// `GpuBuffer::prepare` on the peer: cudaMalloc, a synchronous copy of the
    /// synced rows, cudaFree of the old shard (device-synchronous).
    fn realloc_shard(&mut self) {
        self.drain(Stream::Peer);
        self.access(Stream::Peer, &[], &[Buf::Shard], "shard-realloc");
    }
    /// A pooled link dropped by reclaim: `ds4_cp_index_free` drains both
    /// devices, then frees the peer staging/workspace and owner candidates.
    fn reclaim_link(&mut self) {
        self.drain(Stream::Peer);
        self.drain(Stream::Owner);
        self.access(Stream::Peer, &[], &[Buf::PeerStage, Buf::PeerWork], "link-free-peer");
        self.access(Stream::Owner, &[], &[Buf::PeerHalf, Buf::OwnerHalf], "link-free-owner");
    }
}
impl Backend for Model {
    fn begin(&mut self) -> Result<bool> {
        self.fail("begin")?;
        self.tick(Stream::Owner);
        let e = self.clocks[0];
        self.wait(Stream::Peer, e);
        self.opened = true;
        Ok(true)
    }
    fn sync_shards(&mut self) -> Result<()> {
        self.access(Stream::Peer, &[Buf::Keys, Buf::Desc], &[Buf::Shard], "sync");
        self.fail("sync")
    }
    fn stage(&mut self, side: Side) -> Result<()> {
        match side {
            Side::Peer => self.access(Stream::Peer, &[Buf::Desc, Buf::Query], &[Buf::PeerStage], "peer-stage"),
            Side::Owner => self.access(Stream::Owner, &[Buf::Desc, Buf::Query], &[Buf::OwnerStage], "owner-stage"),
        }
        self.fail("stage")
    }
    fn tile(&mut self, side: Side, _: &Tile) -> Result<()> {
        match side {
            Side::Peer => {
                self.access(Stream::Peer, &[Buf::PeerStage, Buf::Shard], &[Buf::PeerWork], "peer-score");
                self.access(Stream::Peer, &[Buf::PeerWork], &[Buf::PeerHalf], "peer-push");
                self.fail("peer")
            }
            Side::Owner => {
                self.access(Stream::Owner, &[Buf::OwnerStage, Buf::Keys], &[Buf::OwnerWork], "owner-score");
                self.access(Stream::Owner, &[Buf::OwnerWork], &[Buf::OwnerHalf], "owner-push");
                self.fail("owner")
            }
        }
    }
    fn end(&mut self) -> Result<()> {
        assert!(self.opened, "end without begin");
        self.opened = false;
        if self.fail_at == Some("end") {
            // `ds_moe_peer_end` drains the peer device when an event call fails.
            self.drain(Stream::Peer);
            anyhow::bail!("injected failure at end");
        }
        self.tick(Stream::Peer);
        let e = self.clocks[1];
        self.wait(Stream::Owner, e);
        Ok(())
    }
    fn merge(&mut self) -> Result<()> {
        self.access(Stream::Owner, &[Buf::PeerHalf, Buf::OwnerHalf], &[Buf::Picks], "merge");
        Ok(())
    }
}

fn model_tiles() -> (Vec<Tile>, Vec<Tile>) {
    let widths = vec![202_000; 42];
    (plan_side_tiles(&widths, TILE_KEYS), plan_side_tiles(&widths, TILE_KEYS))
}

#[test]
fn protocol_orders_peer_reads_candidate_writes_reallocs_and_reclaims() {
    let (peer, owner) = model_tiles();
    let mut m = Model::default();
    for call in 0..4 {
        m.produce_inputs();
        assert!(run(&mut m, &peer, &owner).unwrap());
        m.reuse_arena();
        m.access(Stream::Owner, &[Buf::Picks], &[], "attention");
        match call {
            0 => m.realloc_shard(),
            1 => m.reclaim_link(),
            _ => {}
        }
    }
    let at = |what: &str| m.log.iter().position(|v| v == what);
    assert!(at("sync@Peer") < at("peer-score@Peer"));
    assert!(at("peer-score@Peer") < at("owner-score@Owner"), "peer work is enqueued first");
}

#[test]
fn protocol_joins_the_peer_on_every_failure() {
    let (peer, owner) = model_tiles();
    for at in ["sync", "stage", "peer", "owner", "end"] {
        let mut m = Model {
            fail_at: Some(at),
            ..Default::default()
        };
        m.produce_inputs();
        assert!(run(&mut m, &peer, &owner).is_err());
        assert!(!m.opened, "{at}: returned with the peer still reading owner buffers");
        assert!(!m.log.iter().any(|v| v.starts_with("merge")));
        // The caller drops the queries and descriptors and the arena reuses
        // them: safe only because the peer was joined (or drained).
        m.reuse_arena();
        // The error path drops the link: both devices drain, then frees.
        m.reclaim_link();
    }
    let mut m = Model {
        fail_at: Some("begin"),
        ..Default::default()
    };
    assert!(run(&mut m, &peer, &owner).is_err());
    assert!(m.log.is_empty());
}

#[test]
#[should_panic(expected = "races")]
fn protocol_model_detects_a_missing_join() {
    let (peer, owner) = model_tiles();
    let mut m = Model::default();
    m.produce_inputs();
    m.begin().unwrap();
    submit(&mut m, &peer, &owner).unwrap();
    m.reuse_arena();
}

#[test]
#[should_panic(expected = "races")]
fn protocol_model_detects_a_shard_write_without_the_drain() {
    // Rewriting the shard from the owner side while the peer may still be
    // reading it (no drain, no join) must be caught.
    let (peer, owner) = model_tiles();
    let mut m = Model::default();
    m.produce_inputs();
    m.begin().unwrap();
    submit(&mut m, &peer, &owner).unwrap();
    m.access(Stream::Owner, &[], &[Buf::Shard], "unjoined-shard-write");
}

fn device_bytes<T: Copy>(device: i32, host: &[T]) -> Result<GpuBuffer> {
    let buf = GpuBuffer::new(device)?;
    buf.write(host)?;
    Ok(buf)
}
fn read_back<T: Copy + Default>(buf: &GpuBuffer, len: usize) -> Result<Vec<T>> {
    let mut host = vec![T::default(); len];
    cuda_ok(
        unsafe {
            super::super::ds4_attn_read(buf.device, buf.data(), host.as_mut_ptr().cast(), std::mem::size_of_val(host.as_slice()))
        },
        "reading a test buffer",
    )?;
    Ok(host)
}

struct TestSession {
    pos: usize,
    n: usize,
    keys: Vec<u8>,
    keys_dev: GpuBuffer,
    q: GpuBuffer,
    w: GpuBuffer,
    shard: GpuBuffer,
    state: ShardState,
    picks: GpuBuffer,
    blocks: GpuBuffer,
}

fn random_keys(seed: &mut u64, rows: usize) -> Vec<u8> {
    let mut keys = vec![0u8; rows * INDEX_BYTES];
    for row in keys.chunks_exact_mut(INDEX_BYTES) {
        for b in &mut row[..INDEX_DIM] {
            let mut v = (rng(seed) & 0xff) as u8;
            if v & 0x7f == 0x7f {
                v &= 0xf0;
            }
            *b = v;
        }
        let scale = 0.001 + (rng(seed) % 1000) as f32 / 1000.0;
        row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
    }
    // 2 % duplicated rows: equal scores exercise the tie rule.
    for _ in 0..rows / 50 {
        let (a, b) = ((rng(seed) as usize) % rows, (rng(seed) as usize) % rows);
        let src: Vec<u8> = keys[a * INDEX_BYTES..(a + 1) * INDEX_BYTES].to_vec();
        keys[b * INDEX_BYTES..(b + 1) * INDEX_BYTES].copy_from_slice(&src);
    }
    keys
}

/// The unsharded scan of one session, tile by tile as `device_select` runs it.
fn reference(s: &TestSession, owner: i32, ratio: usize, blocks: bool) -> Result<(Vec<i32>, Vec<i32>)> {
    let max_len = (s.pos + s.n) / ratio;
    let picks = device_bytes(owner, &vec![-7i32; s.n * TOP])?;
    let out_blocks = device_bytes(owner, &vec![-7i32; s.n * TOP_BLOCKS])?;
    let mut t = 0;
    while t < s.n {
        let rows = (2_097_152 / max_len).max(1).min(s.n - t);
        let width = (s.pos + t + rows) / ratio;
        let work = device_bytes(owner, &vec![0u8; scan_bytes(width, rows, blocks)?])?;
        cuda_ok(
            unsafe {
                super::super::ds4_attn_index_select(
                    owner,
                    work.data(),
                    s.keys_dev.ptr.as_ptr(),
                    s.q.data::<f32>().add(t * INDEX_HEADS * INDEX_DIM),
                    s.w.data::<f32>().add(t * INDEX_HEADS),
                    ptr::null(),
                    width as i32,
                    (s.pos + t) as i32,
                    ratio as i32,
                    rows as i32,
                    picks.data::<i32>().add(t * TOP),
                    if blocks { out_blocks.data::<i32>().add(t * TOP_BLOCKS) } else { ptr::null_mut() },
                    2,
                )
            },
            "unsharded reference scan",
        )?;
        t += rows;
    }
    Ok((read_back(&picks, s.n * TOP)?, read_back(&out_blocks, s.n * TOP_BLOCKS)?))
}

/// One batched exchange over `sessions` with explicit shard sync targets
/// (`sync_to[i]` local rows), mirroring `exchange` without a runtime.
fn test_exchange(
    link: &Link,
    sessions: &mut [TestSession],
    sync_to: &[usize],
    owner: i32,
    ratio: usize,
    shards: Shards,
    blocks: bool,
    score: bool,
) -> Result<()> {
    let mut rows = Vec::new();
    let mut syncs = Vec::new();
    let mut sync_max = 0;
    for (s, &to) in sessions.iter().zip(sync_to) {
        for t in 0..s.n {
            rows.push(RowDesc {
                q: unsafe { s.q.data::<f32>().add(t * INDEX_HEADS * INDEX_DIM) },
                w: unsafe { s.w.data::<f32>().add(t * INDEX_HEADS) },
                keys: s.keys_dev.data(),
                shard: s.shard.data(),
                picks: unsafe { s.picks.data::<i32>().add(t * TOP) },
                blocks: if blocks { unsafe { s.blocks.data::<i32>().add(t * TOP_BLOCKS) } } else { ptr::null_mut() },
                visible: ((s.pos + t + 1) / ratio) as i32,
                pad: 0,
            });
        }
        let from = s.state.synced.min(to);
        if to > from {
            sync_max = sync_max.max(to - from);
            syncs.push(SyncDesc {
                src: s.keys_dev.data(),
                dst: s.shard.data(),
                from: from as i64,
                rows: (to - from) as i64,
            });
        }
    }
    let count = rows.len();
    let mut bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), count * size_of::<RowDesc>())
    }
    .to_vec();
    bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(syncs.as_ptr().cast::<u8>(), syncs.len() * size_of::<SyncDesc>())
    });
    let desc = device_bytes(owner, &bytes)?;
    let widths = |p| -> Vec<usize> { rows.iter().map(|r| shards.local_count(r.visible as usize, p)).collect() };
    let peer_tiles = plan_side_tiles(&widths(1), TILE_KEYS);
    let owner_tiles = plan_side_tiles(&widths(0), TILE_KEYS);
    let ws = |tiles: &[Tile]| tiles.iter().map(|t| scan_bytes(t.width, t.rows, blocks).unwrap()).max().unwrap_or(0);
    let stage = unsafe { ds4_cp_index_stage_bytes(count as i32) };
    let owner_buf = device_bytes(owner, &vec![0u8; stage + ws(&owner_tiles) + 4])?;
    let mut backend = Native {
        link,
        shards,
        owner_parity: 0,
        peer_parity: 1,
        owner_staging: owner_buf.data(),
        owner_work: unsafe { owner_buf.data::<u8>().add(stage) },
        peer_work: ws(&peer_tiles),
        rows: desc.data::<u8>().cast_const().cast(),
        syncs: unsafe { desc.data::<u8>().add(count * size_of::<RowDesc>()) }.cast_const().cast(),
        sync_count: syncs.len(),
        sync_max,
        count,
        with_blocks: blocks,
    };
    if score {
        assert!(run(&mut backend, &peer_tiles, &owner_tiles)?);
    } else {
        assert!(backend.begin()?);
        backend.sync_shards()?;
        backend.end()?;
    }
    for (s, &to) in sessions.iter_mut().zip(sync_to) {
        s.state.synced = to;
    }
    // Keep the descriptors and staging alive until the owner stream is done.
    let _ = read_back::<u8>(&owner_buf, 1)?;
    Ok(())
}

/// Model-free: random packed keys (2 % duplicated rows, so equal scores
/// exercise the tie rule), several sessions of different lengths in one
/// batch, the unsharded scan on GPU 0 against the context-parallel exchange
/// with GPU 1 as the peer. Picks and layer-20 candidate blocks must be equal,
/// including after a rollback that rewrites keys inside a peer block. Run with
/// the production selector flags (`DS4_PREFILL_SAMPLED_TOPK=1
/// DS4_BATCH_TOPK=1`) and without them.
#[test]
#[ignore = "needs two peer-accessible GPUs (CUDA devices 0 and 1)"]
fn cuda_cp_index_matches_the_unsharded_scan() -> Result<()> {
    let (owner, peer) = (0, 1);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let cases: &[(usize, &[(usize, usize)], bool, usize)] = &[
        (2, &[(200_000, 7)], false, 8192),
        (2, &[(404_151, 7), (380_000, 7), (200_000, 7), (150_000, 7), (404_000, 7), (300_001, 7)], false, 8192),
        (1, &[(404_151, 7), (131_000, 3), (70_000, 1)], true, 8192),
        (1, &[(131_000, 3)], true, 4096),
        (2, &[(300_001, 14)], false, 16384),
    ];
    let link = Link::open(owner, peer)?.expect("peer access between devices 0 and 1");
    for &(ratio, spec, blocks, block_tokens) in cases {
        let shards = Shards::for_ratio(block_tokens, ratio);
        let mut sessions = Vec::new();
        for &(pos, n) in spec {
            let max_len = (pos + n) / ratio;
            let keys = random_keys(&mut seed, max_len);
            let q: Vec<f32> = (0..n * INDEX_HEADS * INDEX_DIM)
                .map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let w: Vec<f32> = (0..n * INDEX_HEADS).map(|_| (rng(&mut seed) % 1001) as f32 / 1000.0).collect();
            let need = shards.local_count(max_len, 1);
            sessions.push(TestSession {
                pos,
                n,
                keys_dev: device_bytes(owner, &keys)?,
                keys,
                q: device_bytes(owner, &q)?,
                w: device_bytes(owner, &w)?,
                shard: device_bytes(peer, &vec![0u8; need * INDEX_BYTES])?,
                state: ShardState {
                    shards,
                    parity: 1,
                    synced: 0,
                },
                picks: device_bytes(owner, &vec![-9i32; n * TOP])?,
                blocks: device_bytes(owner, &vec![-9i32; n * TOP_BLOCKS])?,
            });
        }
        let need: Vec<usize> = sessions
            .iter()
            .map(|s| shards.local_count((s.pos + s.n) / ratio, 1))
            .collect();
        // A partial shard first (an earlier history), then the rest.
        let third: Vec<usize> = need.iter().map(|n| n / 3).collect();
        test_exchange(&link, &mut sessions, &third, owner, ratio, shards, blocks, false)?;
        let compare = |sessions: &[TestSession], label: &str| -> Result<()> {
            for (i, s) in sessions.iter().enumerate() {
                let (want_picks, want_blocks) = reference(s, owner, ratio, blocks)?;
                assert_eq!(read_back::<i32>(&s.picks, s.n * TOP)?, want_picks, "{label} picks ratio {ratio} session {i}");
                if blocks {
                    assert_eq!(
                        read_back::<i32>(&s.blocks, s.n * TOP_BLOCKS)?,
                        want_blocks,
                        "{label} blocks ratio {ratio} session {i}"
                    );
                }
            }
            Ok(())
        };
        test_exchange(&link, &mut sessions, &need, owner, ratio, shards, blocks, true)?;
        compare(&sessions, "first")?;
        // Roll session 0 back into its last peer block and rewrite the keys
        // from there; the shard resyncs only the stale tail.
        let s = &mut sessions[0];
        let len = (s.pos + s.n) / ratio;
        let last_peer_row = (0..len).rev().find(|&g| g / shards.block_rows % 2 == 1).unwrap();
        let cut = last_peer_row - (last_peer_row % shards.block_rows) / 2;
        s.state.truncate(cut);
        let fresh = random_keys(&mut seed, len - cut);
        s.keys[cut * INDEX_BYTES..].copy_from_slice(&fresh);
        cuda_ok(
            unsafe {
                super::super::ds4_attn_upload(owner, s.keys_dev.ptr.as_ptr(), fresh.as_ptr(), cut * INDEX_BYTES, fresh.len())
            },
            "rewriting keys after the rollback",
        )?;
        for s in sessions.iter_mut() {
            s.picks.write(&vec![-9i32; s.n * TOP])?;
        }
        test_exchange(&link, &mut sessions, &need, owner, ratio, shards, blocks, true)?;
        compare(&sessions, "after rollback")?;
        let host: Vec<u8> = read_back(&sessions[0].shard, need[0] * INDEX_BYTES)?;
        for l in 0..need[0] {
            let g = shards.global_of(l, 1);
            assert_eq!(
                &host[l * INDEX_BYTES..(l + 1) * INDEX_BYTES],
                &sessions[0].keys[g * INDEX_BYTES..(g + 1) * INDEX_BYTES],
                "shard row {l}"
            );
        }
    }
    Ok(())
}
