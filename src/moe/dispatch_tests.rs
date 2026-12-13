//! CPU evidence for `WW_RESIDENT_DISPATCH` (docs/notes/resident-dispatch-2026-12-13.md):
//! the device's residency decision (a model of the builder), the source
//! identity of the builder with the fast builder, the report protocol, the
//! decision order and the deferred bookkeeping. GPU tests: tools/test_gpu.sh.
use super::*;
use Layer::Backbone;

// ---- A model of the two builders ------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct MJob {
    expert: u64,
    begin: i32,
    count: i32,
}
#[derive(Clone, Copy, Debug, PartialEq)]
struct MRow {
    expert: u64,
    token: i32,
    output: i32,
    weight: u32,
}
#[derive(Debug, PartialEq)]
struct Built {
    jobs: Vec<MJob>,
    rows: Vec<MRow>,
    dest: Vec<i32>,
    counts: [i32; 4],
}

fn owner_expert(e: usize, div: i32) -> bool {
    if div > 0 { e % div as usize == 0 } else { e % (-div) as usize != 0 }
}

/// `build_decode_descriptors_fast` (`cold = None`, with `skip_missing`) and
/// `build_decode_descriptors_dispatch` (`cold = Some`), statement by
/// statement for one block of E threads; thread e is expert e. `counts[3]`
/// is the dispatch builder's cold-route count (the fast builder leaves it).
#[allow(clippy::too_many_arguments)]
fn model(
    ex: &[usize],
    wt: &[f32],
    slots: &[u64],
    cold: Option<&[u64]>,
    parity: i32,
    div: i32,
    staged: bool,
    job_size: usize,
    max_jobs: usize,
    max_rows: usize,
    skip_missing: bool,
) -> Built {
    const E: usize = EXPERTS;
    let n = ex.len();
    let mut missing = 0i32;
    let mut cold_routes = 0i32;
    let mut c = vec![0usize; E];
    let mut use_slot = vec![0u64; E];
    for e in 0..E {
        let mine = parity < 0 || (owner_expert(e, div) == (parity == 0));
        if mine {
            c[e] = ex.iter().filter(|&&x| x == e).count();
        }
        let my_slot = slots[e];
        use_slot[e] = my_slot;
        match cold {
            None => {
                if skip_missing && c[e] > 0 && my_slot == 0 {
                    missing += c[e] as i32;
                    c[e] = 0;
                }
            }
            Some(cold) => {
                let my_cold = if c[e] > 0 && my_slot == 0 { cold[e] } else { 0 };
                if my_cold != 0 {
                    cold_routes += c[e] as i32;
                }
                if c[e] > 0 && my_slot == 0 && my_cold == 0 {
                    missing += c[e] as i32;
                    c[e] = 0;
                }
                if my_slot == 0 {
                    use_slot[e] = my_cold;
                }
            }
        }
    }
    let (mut row_off, mut job_off) = (vec![0usize; E], vec![0usize; E]);
    let (mut r, mut j) = (0, 0);
    for e in 0..E {
        row_off[e] = r;
        job_off[e] = j;
        r += c[e];
        j += c[e].div_ceil(job_size);
    }
    let (total_rows, total_jobs) = (r, j);
    let mut rows = vec![None; total_rows.max(max_rows)];
    let mut jobs = vec![None; total_jobs.max(max_jobs)];
    let mut dest = vec![-1; total_rows.max(max_rows)];
    let k = TOP_K;
    for e in 0..E {
        let mine = parity < 0 || (owner_expert(e, div) == (parity == 0));
        if !(mine && c[e] > 0) {
            continue;
        }
        let slot = use_slot[e];
        assert_ne!(slot, 0, "a counted expert without a pointer");
        let mut r = row_off[e];
        for i in 0..n {
            if ex[i] != e {
                continue;
            }
            let t = i / k;
            let rank = (0..k).filter(|&k2| ex[t * k + k2] < e).count();
            rows[r] = Some(MRow {
                expert: slot,
                token: t as i32,
                output: if staged { r as i32 } else { (t * k + rank) as i32 },
                weight: half::f16::from_f32(wt[i]).to_f32().to_bits(),
            });
            dest[r] = (t * k + rank) as i32;
            r += 1;
        }
        let mut j = job_off[e];
        let mut start = row_off[e];
        while start < row_off[e] + c[e] {
            jobs[j] = Some(MJob { expert: slot, begin: start as i32, count: job_size.min(row_off[e] + c[e] - start) as i32 });
            j += 1;
            start += job_size;
        }
    }
    let dummy = (0..E).map(|e| slots[e]).find(|&s| s != 0).unwrap_or(0);
    for job in jobs.iter_mut().take(max_jobs).skip(total_jobs) {
        *job = Some(MJob { expert: dummy, begin: 0, count: 0 });
    }
    for row in rows.iter_mut().take(max_rows).skip(total_rows) {
        *row = Some(MRow { expert: dummy, token: 0, output: -1, weight: 0f32.to_bits() });
    }
    let keep = |v: usize, bound: usize| v.max(bound);
    Built {
        jobs: jobs.into_iter().take(keep(total_jobs, max_jobs)).map(Option::unwrap).collect(),
        rows: rows.into_iter().take(keep(total_rows, max_rows)).map(Option::unwrap).collect(),
        dest: dest.into_iter().take(total_rows).collect(),
        counts: [total_rows as i32, total_jobs as i32, missing, cold_routes],
    }
}

/// The waiting path's descriptors for one side, after its acquires gave
/// every routed expert the pointer `pointer(e)`: the host plan of
/// `verify_device_build` (expert-major, token-ascending rows; rank = the
/// token's experts with a lower index; f16 weights; jobs of `job_size`).
fn waiting_plan(ex: &[usize], wt: &[f32], mine: impl Fn(usize) -> bool, pointer: impl Fn(usize) -> u64, staged: bool) -> (Vec<MJob>, Vec<MRow>, Vec<i32>) {
    let k = TOP_K;
    let mut routes: Vec<(usize, usize, usize)> = Vec::new(); // (expert, token, i)
    for (i, &e) in ex.iter().enumerate() {
        if mine(e) {
            routes.push((e, i / k, i));
        }
    }
    routes.sort_by_key(|&(e, t, _)| (e, t));
    let mut rows = Vec::new();
    let mut dest = Vec::new();
    for (r, &(e, t, i)) in routes.iter().enumerate() {
        let rank = (0..k).filter(|&k2| ex[t * k + k2] < e).count();
        rows.push(MRow {
            expert: pointer(e),
            token: t as i32,
            output: if staged { r as i32 } else { (t * k + rank) as i32 },
            weight: half::f16::from_f32(wt[i]).to_f32().to_bits(),
        });
        dest.push((t * k + rank) as i32);
    }
    let mut jobs = Vec::new();
    let mut i = 0;
    while i < routes.len() {
        let e = routes[i].0;
        let end = i + routes[i..].iter().take_while(|r| r.0 == e).count();
        let mut start = i;
        while start < end {
            jobs.push(MJob { expert: pointer(e), begin: start as i32, count: 16.min(end - start) as i32 });
            start += 16;
        }
        i = end;
    }
    (jobs, rows, dest)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Random decode routes: `batch` tokens x 6 distinct experts, 60 % from a
/// hot block of 48 (so experts repeat across tokens and jobs hold several rows).
fn routes(rng: &mut Rng, batch: usize) -> (Vec<usize>, Vec<f32>) {
    let (mut ex, mut wt) = (Vec::new(), Vec::new());
    for _ in 0..batch {
        let mut picked: Vec<usize> = Vec::new();
        while picked.len() < TOP_K {
            let e = if rng.next(10) < 6 { rng.next(48) } else { rng.next(EXPERTS as u64) } as usize;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        for e in picked {
            ex.push(e);
            wt.push(0.01 + rng.next(1 << 20) as f32 / (1 << 20) as f32);
        }
    }
    (ex, wt)
}

/// The residency decision on the device equals the waiting path's plan: for
/// every route, the dispatch builder's descriptors are the waiting path's
/// descriptors after its acquires, with only the pointer of an expert that
/// had no slot replaced by its pinned host copy. Rows, outputs, weights,
/// jobs, destinations and counts are equal; an expert with neither is left
/// out and counted. Also: the dispatch build equals the fast builder run on
/// the table the waiting path's acquires would have published (the same
/// bytes at another address), padding aside (its dummy pointer is never read:
/// padded jobs exit before their tiles, padded rows store nowhere).
#[test]
fn dispatch_builder_decides_residency_like_the_waiting_path() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let slot_of = |e: usize| 0x7f00_0000_0000u64 + (e as u64) * 0x100_0000;
    let cold_of = |e: usize| 0x7e00_0000_0000u64 + (e as u64) * 0x100_0000;
    let mut cases = 0;
    let (mut served_cold, mut left_out) = (0i64, 0i64);
    for case in 0..1500 {
        let batch = 1 + rng.next(9) as usize;
        let (ex, wt) = routes(&mut rng, batch);
        // Residency: 0 % / 70 % / 100 % resident; cold copies for 0 % / 90 % / all of the rest.
        let resident_share = [0, 7, 10][case % 3];
        let cold_share = [10, 9, 0][(case / 3) % 3];
        let resident: Vec<bool> = (0..EXPERTS).map(|_| rng.next(10) < resident_share).collect();
        let has_cold: Vec<bool> = (0..EXPERTS).map(|e| !resident[e] && rng.next(10) < cold_share).collect();
        let slots: Vec<u64> = (0..EXPERTS).map(|e| if resident[e] { slot_of(e) } else { 0 }).collect();
        let cold: Vec<u64> = (0..EXPERTS).map(|e| if has_cold[e] { cold_of(e) } else { 0 }).collect();
        for (parity, staged) in [(-1, false), (0, false), (1, true)] {
            let div = 2;
            let mine = |e: usize| parity < 0 || (owner_expert(e, div) == (parity == 0));
            let max = batch * TOP_K;
            let got = model(&ex, &wt, &slots, Some(&cold), parity, div, staged, 16, max, max, false);
            // Waiting plan over the served routes (an expert with neither is left out).
            let served = |e: usize| mine(e) && (resident[e] || has_cold[e]);
            let pointer = |e: usize| if resident[e] { slot_of(e) } else { cold_of(e) };
            let (jobs, rows, dest) = waiting_plan(&ex, &wt, served, pointer, staged);
            assert_eq!(&got.rows[..rows.len()], &rows[..], "case {case} parity {parity}");
            assert_eq!(&got.jobs[..jobs.len()], &jobs[..], "case {case} parity {parity}");
            assert_eq!(got.dest, dest, "case {case} parity {parity}");
            let cold_routes = ex.iter().filter(|&&e| mine(e) && !resident[e] && has_cold[e]).count() as i32;
            let missing = ex.iter().filter(|&&e| mine(e) && !resident[e] && !has_cold[e]).count() as i32;
            assert_eq!(got.counts, [rows.len() as i32, jobs.len() as i32, missing, cold_routes]);
            served_cold += cold_routes as i64;
            left_out += missing as i64;
            // The fast builder on the table the acquires would publish.
            let acquired: Vec<u64> = (0..EXPERTS).map(|e| if resident[e] || has_cold[e] { pointer(e) } else { 0 }).collect();
            let fast = model(&ex, &wt, &acquired, None, parity, div, staged, 16, max, max, true);
            assert_eq!(&fast.rows[..rows.len()], &got.rows[..rows.len()]);
            assert_eq!(&fast.jobs[..jobs.len()], &got.jobs[..jobs.len()]);
            assert_eq!(fast.dest, got.dest);
            assert_eq!(fast.counts[..3], got.counts[..3]);
            // Padding: no rows, no output.
            assert!(got.jobs[jobs.len()..].iter().all(|j| j.count == 0));
            assert!(got.rows[rows.len()..].iter().all(|r| r.output == -1));
            cases += 1;
        }
    }
    assert_eq!(cases, 4500);
    assert!(served_cold > 1000 && left_out > 100, "both branches exercised ({served_cold}, {left_out})");
}

// ---- Source identity -----------------------------------------------------------

/// The body of `name`'s definition in `src` (from the opening brace of its
/// body to the matching close), comments kept.
fn body(src: &str, name: &str) -> String {
    let at = src.find(&format!(" {name}(")).unwrap_or_else(|| panic!("{name} not found"));
    let open = at + src[at..].find(") {\n").unwrap() + 2;
    let mut depth = 0;
    for (i, ch) in src[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return src[open..open + i + 1].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("{name}: unbalanced body");
}

/// The dispatch builder is the fast builder plus the lines marked
/// `// dispatch`: with those removed from it, and the fast builder's
/// `skip_missing` block and slot pointer line removed from that, the two
/// bodies are equal line for line. So every descriptor statement, the scan,
/// the padding and the PDL wait are the fast builder's own.
#[test]
fn dispatch_builder_is_the_fast_builder_plus_marked_lines() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native/moe.cu");
    let src = std::fs::read_to_string(path).unwrap();
    let fast = body(&src, "build_decode_descriptors_fast");
    let dispatch = body(&src, "build_decode_descriptors_dispatch");
    let replaced_in_fast = [
        "    if (skip_missing && c > 0 && my_slot == 0ull) {",
        "        atomicAdd(&missing, c);",
        "        c = 0;",
        "    }",
        "        const char *slot = reinterpret_cast<const char *>(my_slot);",
    ];
    let mut fast_lines: Vec<&str> = fast.lines().collect();
    // Remove the replaced lines once each, in order.
    let mut from = 0;
    for line in replaced_in_fast {
        let at = from + fast_lines[from..].iter().position(|l| *l == line).unwrap_or_else(|| panic!("{line:?} not in the fast builder"));
        fast_lines.remove(at);
        from = at;
    }
    let dispatch_lines: Vec<&str> = dispatch.lines().filter(|l| !l.trim_end().ends_with("// dispatch")).collect();
    assert_eq!(fast_lines, dispatch_lines);
    let marked = dispatch.lines().filter(|l| l.trim_end().ends_with("// dispatch")).count();
    assert_eq!(marked, 18, "the marked additions (update the note when this changes)");
}
use std::path::PathBuf;

// ---- Reports ---------------------------------------------------------------------

#[test]
fn report_layout_matches_the_native_one() {
    let (mut routes, mut ring, mut bytes) = (0, 0, 0);
    unsafe { ds_dispatch_limits(&mut routes, &mut ring, &mut bytes) };
    assert_eq!((routes as usize, ring as usize, bytes as usize), (ROUTES, RING, size_of::<Report>()));
    assert_eq!(size_of::<Report>(), 16 + 2 * ROUTES);
}

#[test]
fn sequence_numbers_skip_zero_and_reports_need_their_word() {
    let counter = AtomicU32::new(u32::MAX - 1);
    assert_eq!(next_seq(&counter), u32::MAX);
    assert_eq!(next_seq(&counter), 1, "0 is never issued");
    let mut report = Box::new(Report { seq: 0, missing: 0, cold_routes: 3, n: 2, experts: [0; ROUTES] });
    report.experts[..2].copy_from_slice(&[7, 9]);
    let p: *const Report = &*report;
    assert!(read_ready(p, 5).is_none(), "a zeroed slot is never ready");
    report.seq = 4;
    let p: *const Report = &*report;
    assert!(read_ready(p, 5).is_none(), "an older report in the slot is not this one");
    report.seq = 5;
    let p: *const Report = &*report;
    let got = read_ready(p, 5).unwrap();
    assert_eq!((got.cold_routes, got.n, &got.experts[..2]), (3, 2, &[7u16, 9][..]));
}

/// Review fix: the ring is full by sequence distance, not by queue length. A
/// gap (a layer that failed after taking its number) must not let a new
/// report land in the slot of an unread one.
#[test]
fn ring_full_counts_the_distance_to_the_oldest_unread_report() {
    let ring = RING as u32;
    assert!(!ring_full(None, 5));
    assert!(!ring_full(Some(1), ring - 1), "62 behind: room left");
    assert!(ring_full(Some(1), ring), "63 behind: full");
    // Two queued reports, 1 and 65 - 63 = 2 apart in slots: the queue length
    // rule (2 < 63) would have let seq 65 overwrite report 1's slot.
    assert_eq!(1 % ring, (1 + ring) % ring);
    assert!(ring_full(Some(1), 1 + ring));
    // Over the wrap (0 is skipped, slot = seq % RING still holds).
    assert!(!ring_full(Some(u32::MAX - 3), 1));
    assert!(ring_full(Some(u32::MAX - 3), ring - 4));
    for oldest in [1u32, 17, u32::MAX - 70, u32::MAX] {
        let mut seq = oldest;
        let counter = AtomicU32::new(oldest);
        while !ring_full(Some(oldest), seq) {
            assert!(seq == oldest || seq % ring != oldest % ring, "slot of {oldest} reused by {seq}");
            seq = next_seq(&counter);
        }
    }
}

#[test]
fn side_experts_are_unique_and_ascending_per_side() {
    let experts = [40u16, 3, 40, 7, 2, 3, 383, 0];
    assert_eq!(side_experts(&experts, |_| true), vec![0, 2, 3, 7, 40, 383]);
    assert_eq!(side_experts(&experts, |e| e % 2 == 0), vec![0, 2, 40]);
    assert_eq!(side_experts(&experts, |e| e % 2 == 1), vec![3, 7, 383]);
    assert!(side_experts(&[], |_| true).is_empty());
}

// ---- The decision -----------------------------------------------------------------

#[test]
fn decision_declines_in_order() {
    let ok = Inputs { backbone: true, ready: true, routes: 18, ..Default::default() };
    assert_eq!(decline(&ok, || true), None);
    assert_eq!(decline(&ok, || false), Some(Decline::Coverage));
    let rows = Inputs { routes: ROUTES + 6, ..ok };
    assert_eq!(decline(&rows, || panic!("coverage asked after rows")), Some(Decline::Rows));
    assert_eq!(decline(&Inputs { routes: ROUTES, ..ok }, || true), None, "64 rows fit");
    for path in [Inputs { backbone: false, ..ok }, Inputs { ready: false, ..ok }, Inputs { vetoed: true, ..ok }] {
        assert_eq!(decline(&path, || panic!("coverage asked on a declined path")), Some(Decline::Path));
    }
    // A recording or a graph entry outranks every other reason.
    for graph in [Inputs { capturing: true, ..rows }, Inputs { graph_entry: true, backbone: false, ..ok }] {
        assert_eq!(decline(&graph, || true), Some(Decline::Graph));
    }
}

// ---- The deferred bookkeeping ------------------------------------------------------

fn cache_with(pinned: &[Key], resident: &[Key]) -> DeviceCache {
    let mut cache = DeviceCache::new(0).unwrap();
    cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
    cache.rank_first = false;
    for (i, &key) in resident.iter().chain(pinned).enumerate() {
        cache.clock += 1;
        let stamp = cache.clock;
        cache.publish_slot(key, 0x1000 + i, stamp, |_, _, _| Ok(())).unwrap();
        cache.resident_bytes += key.2.bytes();
    }
    for &key in pinned {
        cache.pinned.insert(key);
    }
    cache
}

/// The waiting path's touch for a resident expert (`acquire_for_group`'s hit
/// branch, as the F2b test replays it).
fn waiting_touch(cache: &mut DeviceCache, key: Key) {
    cache.clock += 1;
    let stamp = cache.clock;
    cache.decoding = key.2 == SlotFormat::Full;
    assert!(cache.touch(key, stamp).is_some());
}

/// With every routed expert resident (the case the path is for), the
/// dispatched layers' bookkeeping leaves the cache exactly as the waiting
/// path's acquires do: the same clock, stamps, LFU counts and eviction
/// order, over a canned sequence of layers. With misses, `promote` is asked
/// once per missing expert, in ascending order, with the group's start as
/// the eviction guard, after every touch of the group.
#[test]
fn bookkeeping_matches_the_waiting_touches() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let layers = 4;
    let resident: Vec<Key> = (0..layers).flat_map(|l| (0..64).map(move |e| Backbone(l).full(e))).collect();
    let pinned: Vec<Key> = (0..layers).map(|l| Backbone(l).full(100)).collect();
    let mut wait = cache_with(&pinned, &resident);
    let mut dispatch = cache_with(&pinned, &resident);
    for step in 0..3000 {
        let layer = Backbone(step % layers);
        let mut experts: Vec<u16> = (0..18).map(|_| rng.next(64) as u16).collect();
        if step % 7 == 0 {
            experts.push(100);
        }
        let unique = side_experts(&experts, |_| true);
        let group_start = wait.clock;
        for &e in &unique {
            waiting_touch(&mut wait, layer.full(e));
        }
        let started = bookkeeping(&mut dispatch, layer, &unique, |_, _, _| panic!("no miss here")).unwrap();
        assert_eq!(started, 0);
        assert_eq!(group_start + unique.len() as u64, wait.clock);
    }
    assert_eq!(wait.clock, dispatch.clock);
    assert_eq!(wait.frequencies, dispatch.frequencies);
    assert!(wait.eviction_order == dispatch.eviction_order);
    assert_eq!(wait.slots.len(), dispatch.slots.len());
    for (key, entry) in &wait.slots {
        assert_eq!(dispatch.slots.get(key), Some(entry));
    }
    // Misses: asked after all touches, ascending, with the group's start.
    let layer = Backbone(1);
    let before = dispatch.clock;
    let mut asked = Vec::new();
    let started = bookkeeping(&mut dispatch, layer, &[3, 70, 90, 200], |c, key, start| {
        asked.push((key.1, start, c.clock));
        Ok(key.1 != 90)
    })
    .unwrap();
    assert_eq!(started, 2);
    assert_eq!(asked, vec![(70, before, before + 4), (90, before, before + 4), (200, before, before + 4)]);
    assert!(dispatch.slots[&layer.full(3)].1 > before, "the resident one was touched");
    for devices in [&mut wait, &mut dispatch] {
        devices.slots.clear();
    }
}

/// A promotion that lands at once (evict below capacity, publish) never
/// evicts an expert the same layer touched, nor a pinned one; every missing
/// expert becomes resident.
#[test]
fn promotions_never_evict_the_layer_they_serve() {
    let mut rng = Rng(0x6a09_e667_f3bc_c909);
    let capacity = 48usize;
    let pinned: Vec<Key> = (0..8).map(|e| Backbone(0).full(e)).collect();
    let mut cache = cache_with(&pinned, &[]);
    let mut next_slot = 0x10_0000usize;
    let mut fills = 0;
    for step in 0..4000 {
        let layer = Backbone(step % 3);
        let experts: Vec<u16> = (0..12).map(|_| rng.next(96) as u16).collect();
        let unique = side_experts(&experts, |_| true);
        let touched: Vec<Key> = unique.iter().map(|&e| layer.full(e)).collect();
        bookkeeping(&mut cache, layer, &unique, |c, key, group_start| {
            let bytes = key.2.bytes();
            while c.resident_bytes + bytes > capacity * bytes && c.has_evictable() {
                let Some(victim) = c.eviction_candidate(group_start) else { break };
                assert!(!touched.contains(&victim.2), "evicted {:?} of the layer being served", victim.2);
                assert!(!pinned.contains(&victim.2), "evicted a pinned expert");
                c.evict_slot(group_start).unwrap();
            }
            c.clock += 1;
            let stamp = c.clock;
            next_slot += 1;
            c.publish_slot(key, next_slot, stamp, |_, _, _| Ok(())).unwrap();
            c.resident_bytes += bytes;
            fills += 1;
            Ok(true)
        })
        .unwrap();
        for key in &touched {
            assert!(cache.slots.contains_key(key), "{key:?} resident after its layer");
        }
    }
    assert!(fills > 1000, "the sequence must miss ({fills})");
    cache.slots.clear();
}

// ---- GPU: the kernels (tools/test_gpu.sh, resident dispatch section) ---------------

/// The dispatch kernels on the hardware, no checkpoint (one GPU; the gather
/// part needs the second):
/// - unified addressing: a cold-plan allocation (`ds_cold_alloc`, portable,
///   not explicitly mapped) is dereferenced by every device through its own
///   address (`ds_dispatch_host_mapped`), the premise of the miss path;
/// - the expert pass over the dispatch builder's descriptors, with some
///   routed experts read from pinned host memory, writes the same bits as the
///   pass over the fast builder's descriptors on a table where every expert
///   has a VRAM slot holding the same bytes: 1 / 3 / 8 tokens, parity -1 / 0,
///   `fused` 1 and 2 (plain and packed trellis decode), PDL off and on;
/// - the counts and the mapped report (sequence word, cold routes, experts);
/// - a routed expert with neither a slot nor a copy is left out and counted,
///   every other rank slot unchanged;
/// - the peer gather (two GPUs) writes the bits `ds_moe_peer_collect_dev_n`
///   writes, and nothing for rows past the device count.
///
/// The expert bytes are random finite halves: the kernels read whatever
/// bytes a slot holds, and the comparison is bit for bit.
#[test]
#[ignore = "requires one or two RTX PRO 6000 (tools/test_gpu.sh, resident dispatch section)"]
fn cuda_resident_dispatch_kernels() -> Result<()> {
    unsafe extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        fn ds_cold_free(ptr: *mut c_void);
        fn ds_pdl_arm(mode: i32, check_ns: u32);
        fn ds_pdl_disarm() -> u64;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    const NX: usize = 40;
    let devices: usize = crate::env::var("CUDA_VISIBLE_DEVICES").map_or(1, |v| v.split(',').count());
    let (device, peer) = (0i32, 1i32);
    let ok = |code: i32, what: &str| -> Result<()> {
        ensure!(code == 0, "{what}: code {code}");
        Ok(())
    };
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    let mut owned: Vec<(i32, *mut c_void)> = Vec::new();
    let mut cold_base = ptr::null_mut();
    let result = (|| -> Result<()> {
        ok(unsafe { cudaSetDevice(device) }, "set device")?;
        let mut alloc = |dev: i32, bytes: usize| -> Result<*mut c_void> {
            ok(unsafe { cudaSetDevice(dev) }, "set device")?;
            let mut p = ptr::null_mut();
            ok(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
            ok(unsafe { cudaMemset(p, 0, bytes) }, "cudaMemset")?;
            owned.push((dev, p));
            ok(unsafe { cudaSetDevice(device) }, "set device")?;
            Ok(p)
        };
        // Expert bytes: random finite halves, once in pinned host memory (the
        // cold plan's allocator) and once in VRAM.
        ok(unsafe { ds_cold_alloc(NX * SLOT_BYTES, &mut cold_base) }, "cold alloc")?;
        let host = unsafe { std::slice::from_raw_parts_mut(cold_base as *mut u16, NX * SLOT_BYTES / 2) };
        for h in host.iter_mut() {
            *h = half::f16::from_f32((rng.next(1 << 16) as f32 / 32768.0 - 1.0) * 0.5).to_bits();
        }
        for dev in 0..devices as i32 {
            let mapped = unsafe { ds_dispatch_host_mapped(dev, cold_base) };
            ensure!(mapped == 1, "device {dev} does not map the cold allocation at its host address ({mapped})");
        }
        let slots = alloc(device, NX * SLOT_BYTES)?;
        ok(unsafe { cudaMemcpy(slots, cold_base, NX * SLOT_BYTES, H2D) }, "slots")?;
        // Expert index of test expert i: spread over the 384 (both parities).
        let expert_of = |i: usize| (i * 37 + 5) % EXPERTS;
        let slot_ptr = |i: usize| slots as u64 + (i * SLOT_BYTES) as u64;
        let cold_ptr = |i: usize| cold_base as u64 + (i * SLOT_BYTES) as u64;
        let table = alloc(device, EXPERTS * 8)? as *mut u64;
        let full = alloc(device, EXPERTS * 8)? as *mut u64;
        let cold = alloc(device, EXPERTS * 8)? as *mut u64;
        let up64 = |dst: *mut u64, v: &[u64]| ok(unsafe { cudaMemcpy(dst.cast(), v.as_ptr().cast(), v.len() * 8, H2D) }, "table");
        let mut ring = ptr::null_mut();
        ok(unsafe { ds_dispatch_ring(device, &mut ring) }, "report ring")?;
        let max_batch = 8;
        let max = max_batch * TOP_K;
        let packed = alloc(device, max * 8)? as *mut f32;
        let x = alloc(device, max_batch * HIDDEN * 4)? as *mut f32;
        let xs: Vec<f32> = (0..max_batch * HIDDEN).map(|_| rng.next(1 << 16) as f32 / 65536.0 - 0.5).collect();
        ok(unsafe { cudaMemcpy(x.cast(), xs.as_ptr().cast(), xs.len() * 4, H2D) }, "x")?;
        let mut desc = || -> Result<(*mut c_void, *mut c_void, *mut i32)> {
            Ok((alloc(device, max * 16)?, alloc(device, max * 24)?, alloc(device, 64)? as *mut i32))
        };
        let (ja, ra, ca) = desc()?;
        let (jb, rb, cb) = desc()?;
        let wa = alloc(device, max * HIDDEN * 4)? as *mut f32;
        let wb = alloc(device, max * HIDDEN * 4)? as *mut f32;
        let (mut scratch, mut scratch_bytes) = (ptr::null_mut::<c_void>(), 0usize);
        let down = |p: *const f32, n: usize| -> Result<Vec<u32>> {
            ok(unsafe { cudaDeviceSynchronize() }, "sync")?;
            let mut v = vec![0f32; n];
            ok(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), p.cast(), n * 4, D2H) }, "download")?;
            Ok(v.into_iter().map(f32::to_bits).collect())
        };
        let mut seq = 0u32;
        let mut compared = 0;
        let mut cold_seen = 0;
        for &batch in &[1usize, 3, 8] {
            for parity in [-1i32, 0] {
                for fused in [1, 2] {
                    for pdl in [false, true] {
                        for left_out in [false, true] {
                            // Routes: 6 distinct test experts per token.
                            let mut ex = Vec::new();
                            let mut packed_host = Vec::new();
                            for _ in 0..batch {
                                let mut picked: Vec<usize> = Vec::new();
                                while picked.len() < TOP_K {
                                    let i = rng.next(NX as u64) as usize;
                                    if !picked.contains(&i) {
                                        picked.push(i);
                                    }
                                }
                                for i in picked {
                                    ex.push(i);
                                    packed_host.push(f32::from_bits(expert_of(i) as u32));
                                    packed_host.push(0.05 + rng.next(1000) as f32 / 1000.0);
                                }
                            }
                            ok(unsafe { cudaMemcpy(packed.cast(), packed_host.as_ptr().cast(), packed_host.len() * 4, H2D) }, "routes")?;
                            // Residency: even test experts in VRAM, odd ones cold; in
                            // the left-out arm the first routed one has neither.
                            let orphan = ex[0];
                            let mut t = vec![0u64; EXPERTS];
                            let mut f = vec![0u64; EXPERTS];
                            let mut c = vec![0u64; EXPERTS];
                            for i in 0..NX {
                                f[expert_of(i)] = slot_ptr(i);
                                if left_out && i == orphan {
                                    continue;
                                }
                                if i % 2 == 0 {
                                    t[expert_of(i)] = slot_ptr(i);
                                } else {
                                    c[expert_of(i)] = cold_ptr(i);
                                }
                            }
                            up64(table, &t)?;
                            up64(full, &f)?;
                            up64(cold, &c)?;
                            let mine = |i: usize| parity < 0 || (owner_expert(expert_of(i), 2) == (parity == 0));
                            let want_cold = ex.iter().filter(|&&i| mine(i) && t[expert_of(i)] == 0 && c[expert_of(i)] != 0).count();
                            let want_missing = ex.iter().filter(|&&i| mine(i) && t[expert_of(i)] == 0 && c[expert_of(i)] == 0).count();
                            for w in [wa, wb] {
                                ok(unsafe { cudaMemset(w.cast(), 0, max * HIDDEN * 4) }, "clear")?;
                            }
                            seq += 1;
                            let report = (ring as usize + (seq as usize % RING) * size_of::<Report>()) as *mut Report;
                            if pdl {
                                unsafe { ds_pdl_arm(1, 0) };
                            }
                            let rows_n = batch * TOP_K;
                            ok(unsafe {
                                ds_moe_build_decode_dispatch(packed, batch as i32, EXPERTS as i32, TOP_K as i32,
                                    table as *const c_void, parity, 2, 0, JOB_ROWS as i32, ja, ra, ca, rows_n as i32,
                                    rows_n as i32, cold as *const c_void, ptr::null_mut(), report.cast(), seq, 1)
                            }, "dispatch build")?;
                            ok(unsafe {
                                ds_moe_run_resident(&mut scratch, &mut scratch_bytes, ja, rows_n as i32, ra, rows_n as i32,
                                    x, wa, 0, 8, fused)
                            }, "dispatch pass")?;
                            ok(unsafe {
                                ds_moe_build_decode(packed, batch as i32, EXPERTS as i32, TOP_K as i32, full as *const c_void,
                                    parity, 2, 0, JOB_ROWS as i32, jb, rb, cb, rows_n as i32, rows_n as i32, 1,
                                    ptr::null_mut())
                            }, "fast build")?;
                            ok(unsafe {
                                ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jb, rows_n as i32, rb, rows_n as i32,
                                    x, wb, 0, 8, fused)
                            }, "resident pass")?;
                            if pdl {
                                unsafe { ds_pdl_disarm() };
                            }
                            let got = down(wa, rows_n * HIDDEN)?;
                            let want = down(wb, rows_n * HIDDEN)?;
                            let mut counts = [0i32; 4];
                            ok(unsafe { cudaMemcpy(counts.as_mut_ptr().cast(), ca.cast(), 16, D2H) }, "counts")?;
                            ensure!(counts[2] == want_missing as i32 && counts[3] == want_cold as i32,
                                "batch {batch} parity {parity}: counts {counts:?}, want missing {want_missing} cold {want_cold}");
                            let r = read_ready(report, seq).context("report not published")?;
                            ensure!((r.missing, r.cold_routes, r.n) == (want_missing as i32, want_cold as i32, rows_n as i32),
                                "report {} {} {}", r.missing, r.cold_routes, r.n);
                            ensure!(r.experts[..rows_n].iter().zip(&ex).all(|(&e, &i)| e as usize == expert_of(i)),
                                "report experts");
                            cold_seen += want_cold;
                            // The rank slots of the left-out routes were not computed.
                            let skipped: Vec<usize> = (0..rows_n)
                                .filter(|&j| left_out && ex[j] == orphan && mine(orphan))
                                .map(|j| {
                                    let tok = j / TOP_K;
                                    tok * TOP_K
                                        + (0..TOP_K).filter(|&k| expert_of(ex[tok * TOP_K + k]) < expert_of(orphan)).count()
                                })
                                .collect();
                            ensure!(skipped.len() == want_missing, "left-out slots {} vs {want_missing}", skipped.len());
                            for s in 0..rows_n {
                                if skipped.contains(&s) {
                                    ensure!(got[s * HIDDEN..(s + 1) * HIDDEN].iter().all(|&b| b == 0), "slot {s} written");
                                    continue;
                                }
                                ensure!(got[s * HIDDEN..(s + 1) * HIDDEN] == want[s * HIDDEN..(s + 1) * HIDDEN],
                                    "batch {batch} parity {parity} fused {fused} pdl {pdl} left-out {left_out}: rank slot {s} differs");
                            }
                            ensure!(parity >= 0 || got.iter().any(|&b| b != 0), "vacuous: no output written");
                            compared += 1;
                        }
                    }
                }
            }
        }
        ensure!(compared == 48 && cold_seen > 50, "{compared} cases, {cold_seen} cold routes");
        // The peer gather against the copy + scatter.
        if devices >= 2 {
            let rows_n = 30;
            let peer_out = alloc(peer, max * HIDDEN * 4)? as *mut f32;
            let dest = alloc(peer, max * 4)? as *mut i32;
            let count = alloc(peer, 64)? as *mut i32;
            let compact = alloc(device, max * HIDDEN * 4)? as *mut f32;
            let vals: Vec<f32> = (0..max * HIDDEN).map(|_| rng.next(1 << 20) as f32 - 5e5).collect();
            let mut perm: Vec<i32> = (0..max as i32).collect();
            for i in (1..perm.len()).rev() {
                perm.swap(i, rng.next(i as u64 + 1) as usize);
            }
            ok(unsafe { cudaSetDevice(peer) }, "peer")?;
            ok(unsafe { cudaMemcpy(peer_out.cast(), vals.as_ptr().cast(), vals.len() * 4, H2D) }, "peer rows")?;
            ok(unsafe { cudaMemcpy(dest.cast(), perm.as_ptr().cast(), perm.len() * 4, H2D) }, "dest")?;
            ok(unsafe { cudaMemcpy(count.cast(), [rows_n as i32].as_ptr().cast(), 4, H2D) }, "count")?;
            ok(unsafe { cudaSetDevice(device) }, "device")?;
            ok(unsafe { ds_dispatch_preload(device, peer) }, "preload")?;
            for w in [wa, wb] {
                ok(unsafe { cudaMemset(w.cast(), 0, max * HIDDEN * 4) }, "clear")?;
            }
            let mut link = ptr::null_mut();
            ok(unsafe { ds_moe_peer_begin(&mut link, device, peer) }, "link")?;
            ok(unsafe { ds_moe_peer_end(link) }, "end")?;
            ok(unsafe { ds_moe_peer_gather_dev_n(link, peer_out, dest, count, max as i32, wa) }, "gather")?;
            ok(unsafe { ds_moe_peer_collect_dev_n(link, peer_out, compact, dest, count, max as i32, wb) }, "collect")?;
            let (got, want) = (down(wa, max * HIDDEN)?, down(wb, max * HIDDEN)?);
            unsafe { ds_moe_peer_free(link) };
            ensure!(got == want, "gather differs from the copy + scatter");
            let written = (0..max).filter(|&s| got[s * HIDDEN..(s + 1) * HIDDEN].iter().any(|&b| b != 0)).count();
            ensure!(written == rows_n, "{written} rank slots written, want {rows_n}");
        }
        Ok(())
    })();
    for (dev, p) in owned {
        unsafe {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    if !cold_base.is_null() {
        unsafe { ds_cold_free(cold_base) };
    }
    unsafe { cudaSetDevice(device) };
    result
}

/// What the upper-bound grid costs (the replay's `R_EXPERT_US`, plan step 1):
/// the expert pass at the padded bound (`ds_moe_run_resident`, every job
/// slot launched, padded ones exiting at once) against the exact job count
/// (`WW_EXPERT_GRID_FIT`'s grid), same descriptors, 1-9 tokens with every
/// route on this device (the worst case of the parity split) and with
/// half of them (parity 0). Prints the microseconds per pass; asserts only
/// that both grids write the same bits.
#[test]
#[ignore = "requires an RTX PRO 6000 (tools/test_gpu.sh, resident dispatch section)"]
fn cuda_resident_dispatch_padding_cost() -> Result<()> {
    unsafe extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    const NX: usize = 64;
    let ok = |code: i32, what: &str| -> Result<()> {
        ensure!(code == 0, "{what}: code {code}");
        Ok(())
    };
    let mut rng = Rng(0x1319_8a2e_0370_7344);
    let mut owned: Vec<*mut c_void> = Vec::new();
    let result = (|| -> Result<()> {
        ok(unsafe { cudaSetDevice(0) }, "set device")?;
        let mut alloc = |bytes: usize| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            ok(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
            owned.push(p);
            Ok(p)
        };
        let bytes: Vec<u16> = (0..NX * SLOT_BYTES / 2)
            .map(|_| half::f16::from_f32((rng.next(1 << 16) as f32 / 32768.0 - 1.0) * 0.5).to_bits())
            .collect();
        let slots = alloc(NX * SLOT_BYTES)?;
        ok(unsafe { cudaMemcpy(slots, bytes.as_ptr().cast(), NX * SLOT_BYTES, H2D) }, "slots")?;
        let expert_of = |i: usize| (i * 37 + 5) % EXPERTS;
        let mut t = vec![0u64; EXPERTS];
        for i in 0..NX {
            t[expert_of(i)] = slots as u64 + (i * SLOT_BYTES) as u64;
        }
        let table = alloc(EXPERTS * 8)?;
        ok(unsafe { cudaMemcpy(table, t.as_ptr().cast(), EXPERTS * 8, H2D) }, "table")?;
        let max = 9 * TOP_K;
        let packed = alloc(max * 8)? as *mut f32;
        let x = alloc(9 * HIDDEN * 4)? as *mut f32;
        let xs: Vec<f32> = (0..9 * HIDDEN).map(|_| rng.next(1 << 16) as f32 / 65536.0 - 0.5).collect();
        ok(unsafe { cudaMemcpy(x.cast(), xs.as_ptr().cast(), xs.len() * 4, H2D) }, "x")?;
        let (jobs, rows, counts) = (alloc(max * 16)?, alloc(max * 24)?, alloc(64)? as *mut i32);
        let (wa, wb) = (alloc(max * HIDDEN * 4)? as *mut f32, alloc(max * HIDDEN * 4)? as *mut f32);
        let (mut scratch, mut scratch_bytes) = (ptr::null_mut::<c_void>(), 0usize);
        let iters = 200;
        for parity in [-1i32, 0] {
            for batch in 1..=9usize {
                let mut packed_host = Vec::new();
                for _ in 0..batch {
                    let mut picked: Vec<usize> = Vec::new();
                    while picked.len() < TOP_K {
                        let i = rng.next(NX as u64) as usize;
                        if !picked.contains(&i) {
                            picked.push(i);
                        }
                    }
                    for i in picked {
                        packed_host.push(f32::from_bits(expert_of(i) as u32));
                        packed_host.push(0.1);
                    }
                }
                ok(unsafe { cudaMemcpy(packed.cast(), packed_host.as_ptr().cast(), packed_host.len() * 4, H2D) }, "routes")?;
                let n = batch * TOP_K;
                ok(unsafe {
                    ds_moe_build_decode(packed, batch as i32, EXPERTS as i32, TOP_K as i32, table, parity, 2, 0,
                        JOB_ROWS as i32, jobs, rows, counts, n as i32, n as i32, 1, ptr::null_mut())
                }, "build")?;
                let mut c = [0i32; 4];
                ok(unsafe { cudaMemcpy(c.as_mut_ptr().cast(), counts.cast(), 16, D2H) }, "counts")?;
                let real = c[1].max(1);
                let mut time = |grid: i32, out: *mut f32| -> Result<f64> {
                    let started = std::time::Instant::now();
                    for _ in 0..iters {
                        ok(unsafe {
                            ds_moe_run_resident_grid(&mut scratch, &mut scratch_bytes, jobs, n as i32, rows, n as i32,
                                x, out, 0, 8, 1, grid)
                        }, "pass")?;
                    }
                    ok(unsafe { cudaDeviceSynchronize() }, "sync")?;
                    Ok(started.elapsed().as_secs_f64() * 1e6 / iters as f64)
                };
                time(n as i32, wa)?;
                let padded = time(n as i32, wa)?;
                let fit = time(real, wb)?;
                let mut a = vec![0u32; n * HIDDEN];
                let mut b = vec![0u32; n * HIDDEN];
                ok(unsafe { cudaMemcpy(a.as_mut_ptr().cast(), wa.cast(), n * HIDDEN * 4, D2H) }, "a")?;
                ok(unsafe { cudaMemcpy(b.as_mut_ptr().cast(), wb.cast(), n * HIDDEN * 4, D2H) }, "b")?;
                ensure!(a == b, "parity {parity} batch {batch}: padded and fitted grids differ");
                eprintln!(
                    "padding cost: parity {parity:2} tokens {batch}: jobs {real:2} of {n:2}; pass {padded:7.1} us padded, \
                     {fit:7.1} us fitted, {:+6.1} us",
                    padded - fit
                );
            }
        }
        Ok(())
    })();
    for p in owned {
        unsafe { cudaFree(p) };
    }
    result
}
