//! `WW_DECODE_FUSE` (src/decode_fuse.rs): the flag's parse, and the CPU
//! evidence that each group's fused kernel computes the same values in the
//! same order as the launches it replaces (docs/notes/planning-gap-round2-2026-12-13.md
//! §8). The GPU identity arms are `cuda_decode_fuse_identity` (src/model.rs)
//! and the extended hop tests (tools/test_gpu.sh, decode-fuse section).
use super::*;
use std::path::PathBuf;

#[test]
fn parse_accepts_comma_lists_of_the_three_groups_only() {
    assert_eq!(parse(None).unwrap(), 0);
    assert_eq!(parse(Some("")).unwrap(), 0);
    assert_eq!(parse(Some("  ")).unwrap(), 0);
    assert_eq!(parse(Some("prep")).unwrap(), PREP);
    assert_eq!(parse(Some("hop")).unwrap(), HOP);
    assert_eq!(parse(Some("entry")).unwrap(), ENTRY);
    assert_eq!(parse(Some(" entry , prep ")).unwrap(), PREP | ENTRY);
    assert_eq!(parse(Some("prep,hop,entry,hop")).unwrap(), PREP | HOP | ENTRY);
    for bad in ["1", "0", "all", "prep,,hop", "prep;hop", "Prep", "markov", "dense"] {
        let e = parse(Some(bad)).unwrap_err().to_string();
        assert!(e.contains("WW_DECODE_FUSE"), "{bad}: {e}");
        assert!(!valid(bad), "{bad}");
    }
    assert_eq!(encode(Some("hop,entry")), u64::from(HOP | ENTRY));
    assert_eq!(encode(Some("bogus")), 0);
    assert_eq!(names(PREP | HOP | ENTRY), "prep,hop,entry");
    assert_eq!(names(ENTRY | PREP), "prep,entry");
    assert_eq!(names(0), "");
    // The native group bits (native/decode_fuse.cuh) are the same values.
    let header = native("decode_fuse.cuh");
    assert!(header.contains("constexpr unsigned WW_FUSE_PREP = 1u, WW_FUSE_HOP = 2u, WW_FUSE_ENTRY = 4u;"));
}

/// `cvt.rn.bf16.f32` (and each half of `cvt.rn.bf16x2.f32`): round to
/// nearest even; a NaN becomes the canonical NaN (`canonical`) or keeps its
/// sign and top payload bits, quieted.
fn bf16_rn(x: f32, canonical: bool) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return if canonical { 0x7fff } else { ((b >> 16) | 0x0040) as u16 };
    }
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// prep: `prepare` stores `__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(x)))`
/// (native/dense.cu `prepare_body`, quantisation off on the decode path) and
/// `mx_project` loads that BF16; the fused projection rounds the FP32 input
/// once, `__floats2bfloat162_rn(x)` (native/mxfp8.cuh, the `RoundB` B path).
/// Exhaustive over every one of the 2^32 FP32 bit patterns, with either NaN
/// rule: the second rounding of a BF16-exact value is the identity, so the B
/// operand bits are the same for every input. This checks an emulation with
/// one NaN rule per run: the plain path's two instructions (`F2F.BF16.F32`,
/// then `F2FP.BF16.F32.PACK_AB`) against the fused path's one `F2FP` are
/// compared on the GPU by `cuda_decode_fuse_kernels` (special inputs:
/// subnormals, ties, signed zeros, infinities, NaN payloads).
#[test]
fn prep_rounding_is_bit_identical_for_every_f32() {
    for canonical in [true, false] {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) as u64;
        let chunk = (1u64 << 32) / threads;
        let bad: u64 = std::thread::scope(|s| {
            (0..threads)
                .map(|t| {
                    s.spawn(move || {
                        let mut bad = 0u64;
                        for bits in t * chunk..(t + 1) * chunk {
                            let x = f32::from_bits(bits as u32);
                            let once = bf16_rn(x, canonical);
                            let twice = bf16_rn(widen(once), canonical);
                            bad += u64::from(once != twice);
                        }
                        bad
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .sum()
        });
        assert_eq!(bad, 0, "canonical NaN {canonical}: {bad} inputs round differently twice");
    }
    // The emulation is RNE (ties to even, overflow to infinity).
    assert_eq!(bf16_rn(1.0, true), 0x3f80);
    assert_eq!(bf16_rn(f32::from_bits(0x3f80_8000), true), 0x3f80); // tie, even stays
    assert_eq!(bf16_rn(f32::from_bits(0x3f81_8000), true), 0x3f82); // tie, odd rounds up
    assert_eq!(bf16_rn(f32::MAX, true), 0x7f80);
    assert_eq!(bf16_rn(-0.0, true), 0x8000);
}

/// prep: the MMA B registers. The plain kernel loads two adjacent BF16
/// elements as one 32-bit word (little-endian: element k low, k + 1 high);
/// the fused path packs `__floats2bfloat162_rn(p.x, p.y)` as
/// `(r.y << 16) | r.x` with `p` = the float2 at the same element index
/// (`cvt.rn.bf16x2.f32 d, b, a` puts `a` = `p.x` in the low half). Same
/// words for the same rows, columns and tokens (`(token * groups + group) *
/// cols + tile * 16 + 2 * (lane % 4)` and `+ 8` on both paths).
#[test]
fn prep_b_operand_words_match_the_stored_copy() {
    let (tokens, groups, cols) = (5usize, 2usize, 64usize);
    let mut state = 0x9e37_79b9u32;
    let x: Vec<f32> = (0..tokens * groups * cols)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(state)
        })
        .collect();
    // `prepare`: one BF16 per element, stored.
    let stored: Vec<u16> = x.iter().map(|&v| bf16_rn(widen(bf16_rn(v, true)), true)).collect();
    for token in 0..tokens {
        for group in 0..groups {
            for tile in 0..cols / 16 {
                for lane in 0..32 {
                    for off in [0, 8] {
                        let at = (token * groups + group) * cols + tile * 16 + 2 * (lane % 4) + off;
                        let plain = u32::from(stored[at]) | (u32::from(stored[at + 1]) << 16);
                        let fused = (u32::from(bf16_rn(x[at + 1], true)) << 16) | u32::from(bf16_rn(x[at], true));
                        assert_eq!(plain, fused, "token {token} group {group} tile {tile} lane {lane}");
                    }
                }
            }
        }
    }
}

fn native(file: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native").join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The body of the first function definition whose text starts with `head`
/// (from its opening brace to the matching closing one, exclusive).
fn body_of(text: &str, head: &str) -> String {
    let at = text.find(head).unwrap_or_else(|| panic!("{head} not found"));
    let open = at + text[at..].find('{').unwrap();
    let mut depth = 0;
    for (i, c) in text[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return text[open + 1..open + i].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("{head}: unbalanced");
}

/// Whitespace-normalized text from `from` on (comments dropped).
fn tail_from(body: &str, from: &str) -> String {
    let at = body.find(from).unwrap_or_else(|| panic!("{from} not in body"));
    body[at..]
        .lines()
        .map(|l| l.split("//").next().unwrap())
        .flat_map(str::split_whitespace)
        .collect::<Vec<_>>()
        .join(" ")
}

/// entry (router): `route_topk_kernel`'s two bodies stay unchanged (their SASS
/// is identical to main, tools/sass_diff.py), and the fused kernel's per-token
/// bodies are verbatim copies of them from `row` on: same statements, same
/// order. The fused kernel visits token t with warp t % 8 (its loop
/// `token = warp; token += warps`), as block t / 8, warp t % 8 of the
/// separate launch (256 threads, `token = blockIdx.x * warps + warp`).
#[test]
fn entry_router_rows_are_verbatim_copies_of_the_kernels() {
    let moe = native("moe.cu");
    let from = "const float *row = logits + size_t(token) * E;";
    for (kernel, row) in [
        (
            "__global__ void route_topk_kernel(const float *logits, const float *bias, int batch, float *out, float *remote)",
            "__device__ __forceinline__ void route_topk_row(",
        ),
        (
            "__global__ void route_topk_kernel(RegisterState, const float *logits",
            "__device__ __forceinline__ void route_topk_row_v2(",
        ),
    ] {
        let k = body_of(&moe, kernel);
        let r = body_of(&moe, row);
        assert_eq!(tail_from(&k, from), tail_from(&r, from), "{row}");
        // The prologue of each: the kernel's lane, the copy's lane.
        assert!(k.contains("const int lane = threadIdx.x % 32;") && r.contains("const int lane = threadIdx.x % 32;"));
    }
    let fused = body_of(&moe, "__global__ void route_topk_kernel(FuseSum,");
    assert!(fused.contains("for (int token = threadIdx.x / 32; token < batch; token += warps)"), "{fused}");
    assert!(fused.contains("const int warps = blockDim.x / 32;"));
    assert!(moe.contains("route_topk_kernel<384, 6, true, Pdl>)), grid, 256,"));
    assert!(moe.contains("route_topk_kernel<384, 6, false, Pdl>)), grid, 256,"));
}

/// The split sum: every fused kernel that replaces an `mx_sum` launch runs
/// `fuse_sum_elem`, which is `mx_sum`'s body (`mx_sum` itself calls it; its
/// SASS is identical to main's), at `mx_sum`'s geometry (256 threads, one
/// element per thread, `(count + 255) / 256` CTAs), before anything else.
/// And each entry consumer runs the separate kernel's own row function.
#[test]
fn fused_kernels_run_the_separate_kernels_bodies() {
    let mx = native("mxfp8.cuh");
    let sum = body_of(&mx, "__global__ void mx_sum(const float *parts,float *result,size_t count,int splits,bool round)");
    assert_eq!(
        tail_from(&sum, "ww_pdl_wait"),
        "ww_pdl_wait<Pdl>(); fuse_sum_elem(parts, result, count, splits, round); ww_pdl_trigger<Pdl>();"
    );
    let publish = body_of(&mx, "__global__ void mx_sum(FusePublish,");
    assert_eq!(
        tail_from(&publish, "ww_pdl_wait"),
        "ww_pdl_wait<Pdl>(); fuse_sum_elem(parts, result, count, splits, round); fuse_publish(pub); ww_pdl_trigger<Pdl>();"
    );
    let header = native("decode_fuse.cuh");
    let elem = body_of(&header, "__device__ __forceinline__ void fuse_sum_elem(");
    assert_eq!(
        tail_from(&elem, "size_t i"),
        "size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < count) { float v = 0; for (int k = 0; \
         k < splits; ++k) v += parts[size_t(k) * count + i]; result[i] = round ? \
         __bfloat162float(__float2bfloat16_rn(v)) : v; }"
    );
    // q norm: the separate kernel and the fused one call `norm_row<true, Width, Threads>`.
    let attn = native("attention.cu");
    let plain = body_of(&attn, "__launch_bounds__(Threads) normalize_rows_v2(float *x");
    let fused = body_of(&attn, "__launch_bounds__(Threads) normalize_rows_v2(FuseSum,");
    assert!(plain.contains("norm_row<true, Width, Threads>(x + size_t(blockIdx.x) * Width, gamma,"));
    // One row = Width / Threads whole CTAs of the sum; the row's last CTA normalizes row b.
    assert!(fused.contains("const int b = int(blockIdx.x) / (Width / Threads);"));
    assert!(fused.contains("if (!fuse_last_cta(counter + b, Width / Threads)) return;"));
    assert!(fused.contains("norm_row<true, Width, Threads>(x + size_t(b) * Width, gamma, remote ? remote + size_t(b) * Width : nullptr,"));
    assert!(attn.contains("normalize_rows_v2<1280, 256, Pdl>)), unsigned((count + 255) / 256),\n              256,"));
    // HC mix: the separate block t's 64 threads = the fused CTA's group t, with
    // `update_mix`'s body verbatim (thread index as a parameter).
    let res = native("residual.cu");
    let plain = body_of(&res, "__global__ void mix_update(float *mix");
    let fused = body_of(&res, "__global__ void mix_update(FuseSum,");
    assert!(plain.contains("update_mix(projection + t * controls, h_inv[t], scale, base, mix + t * controls);"));
    assert!(fused.contains("const int t = threadIdx.x / 64;"));
    assert!(fused.contains("update_mix_at(threadIdx.x % 64, projection + t * controls, h_inv[t], scale, base, mix + t * controls);"));
    assert!(res.contains("mix_update<Pdl>)), 1, unsigned(64 * t.batch), 0, ds_stream(),"));
    assert!(res.contains("ww_launch(WW_PDL_KERNEL(static_cast<MixFn>(mix_update<Pdl>)), batch, 64, 0,"));
    let update = body_of(&res, "__device__ void update_mix(");
    let update_at = body_of(&res, "__device__ void update_mix_at(");
    assert!(update.trim_start().starts_with("const int tid = threadIdx.x;"));
    assert_eq!(tail_from(&update, "if (tid < 8)"), tail_from(&update_at, "if (tid < 8)"));
    // No barrier inside (each 64-thread group runs on its own).
    assert!(!update.contains("__syncthreads"), "update_mix grew a barrier");
    // prepare (hop fold without prep): the same body function.
    let dense = native("dense.cu");
    let plain = body_of(&dense, "__global__ void prepare(const float *x");
    let spin = body_of(&dense, "__global__ void prepare(FuseSpin,");
    assert!(plain.contains("prepare_body(x, y, n, quant);") && spin.contains("prepare_body(x, y, n, quant);"));
    assert_eq!(tail_from(&spin, "ww_pdl_wait"), "ww_pdl_wait<Pdl, false>(); fuse_spin_cta(spin); prepare_body(x, y, n, quant); ww_pdl_trigger<Pdl>();");
    // The TP-return interleave and the collect scatter: the stores verbatim.
    let hop = native("hop.cu");
    let plain = body_of(&hop, "__global__ void hop_interleave_split(const float *home");
    let spin = body_of(&hop, "__global__ void hop_interleave_split(FuseSpin,");
    let from = "int i = blockIdx.x * blockDim.x + threadIdx.x;";
    assert_eq!(tail_from(&plain, from), tail_from(&spin, from));
    let plain = body_of(&moe_text(), "__global__ void scatter_peer(const __grid_constant__ Destinations rows");
    let spin = body_of(&moe_text(), "__global__ void scatter_peer_spin(");
    let from = "size_t c = blockIdx.x * blockDim.x + threadIdx.x;";
    assert_eq!(tail_from(&plain, from) + " ww_pdl_trigger<Pdl>();", tail_from(&spin, from));
}

fn moe_text() -> String {
    native("moe.cu")
}

/// hop: the spin in a consumer is the poller's loop: same flag word, same
/// `ld.acquire.sys`, same cyclic `>=`, same backoff and timeout (the
/// statements compared after normalizing the variable names), then a CTA
/// barrier before the consumer's body; the publish is `hop_publish` (fence,
/// counter, fence, `st.release.sys`).
#[test]
fn hop_spin_and_publish_are_the_poller_and_push_protocols() {
    let hop = native("hop.cu");
    let header = native("decode_fuse.cuh");
    let poller = body_of(&hop, "__global__ void hop_poll_kernel(");
    let spin = body_of(&header, "__device__ __forceinline__ void fuse_spin_cta(");
    let norm = |s: &str| {
        s.replace("hop_now()", "NOW").replace("fuse_now()", "NOW")
            .replace("hop_ld_acquire(flag)", "LOAD").replace("fuse_ld_acquire(s.flag)", "LOAD")
            .replace("s.timeout_ns", "timeout_ns").replace("s.want", "want")
    };
    for stmt in [
        "const unsigned long long start = NOW;",
        "unsigned sleep = 0;",
        "unsigned long long v = LOAD;",
        "if (waited > 4000) {",
        "__nanosleep(sleep);",
        "sleep = sleep < 256 ? sleep + 32 : 256;",
        "v = LOAD;",
    ] {
        let p = norm(&poller).replace("const u64 start", "const unsigned long long start").replace("u64 v = ", "unsigned long long v = ");
        assert!(p.contains(stmt), "poller lacks {stmt}");
        assert!(norm(&spin).contains(stmt), "spin lacks {stmt}");
    }
    assert!(poller.contains("while (!hop_reached(v, want))") && hop.contains("return (long long)(v - want) >= 0;"));
    assert!(spin.contains("while ((long long)(v - s.want) < 0)"));
    assert!(spin.trim_end().ends_with("__syncthreads();"), "the CTA barrier ends the spin");
    // Review F1: the same abort word, read once per iteration only after
    // 100 us of spinning (a healthy wait loads nothing more than before:
    // docs/notes/native-timeouts-2026-12-13-review.md, finding 2), before the
    // timeout check, stored with the step's epoch by a wait that timed out.
    assert!(poller.contains("if (waited > ABORT_AFTER_NS && hop_ld_acquire(accum + ACCUM_ABORT_EPOCH) == u64(epoch)) { aborted = true; break; }"));
    assert!(hop.contains("constexpr u64 ABORT_AFTER_NS = WW_HOP_ABORT_AFTER_NS;"));
    assert!(header.contains("constexpr unsigned long long WW_HOP_ABORT_AFTER_NS = 100000;"));
    assert!(poller.contains("hop_st_release(accum + ACCUM_ABORT_EPOCH, u64(epoch));"));
    assert!(spin.contains("unsigned long long *abort = s.accum + WW_HOP_ACCUM_ABORT_EPOCH;"));
    assert!(spin.contains("if (waited > WW_HOP_ABORT_AFTER_NS && fuse_ld_acquire(abort) == (unsigned long long)s.epoch) {"));
    assert!(spin.contains("fuse_st_release(abort, (unsigned long long)s.epoch);"));
    for body in [&poller, &spin] {
        let abort = body.find("ld_acquire(a").expect("abort load");
        assert!(body.find("waited = ").expect("elapsed") < abort, "abort read before the elapsed time");
        assert!(abort < body.find("timeout_ns) {").expect("timeout check"), "abort read before the timeout check");
        assert_eq!(body.matches("ld_acquire(a").count(), 1, "one abort load per iteration");
    }
    // Finding 1 of that review: an abort is not a timeout. The step check's
    // total (`ds_hop_counters` out[0]) sums the timeouts only; the aborts
    // have their own getter.
    let counters = body_of(&hop, "extern \"C\" int ds_hop_counters(");
    assert!(counters.contains("timeouts += s->timeouts;") && !counters.contains("aborts"), "{counters}");
    assert!(hop.contains("extern \"C\" unsigned long long ds_hop_aborts() {"));
    assert!(header.contains("\"ld.acquire.sys.global.u64 %0, [%1];\""));
    assert!(header.contains("\"st.release.sys.global.u64 [%0], %1;\""));
    let push = body_of(&hop, "__device__ void hop_publish(");
    let publish = body_of(&header, "__device__ __forceinline__ void fuse_publish(");
    let p = tail_from(&push, "__syncthreads").replace("counter", "C").replace("flag", "F").replace("seq", "S")
        .replace("hop_st_release", "REL");
    let f = tail_from(&publish, "__syncthreads").replace("p.counter", "C").replace("p.flag", "F").replace("p.seq", "S")
        .replace("fuse_st_release", "REL");
    assert_eq!(p, f);
}

/// hop, CPU model of the folded wait: a producer publishes a payload with a
/// release store of the sequence number; each consumer "CTA" has one thread
/// spin on the flag with acquire loads, then a CTA barrier, then every
/// thread of the CTA reads its share of the payload. Every read sees the
/// published payload, over many rounds with fresh payloads and monotonic
/// sequence numbers (the cyclic `>=` of the protocol).
#[test]
fn hop_spin_model_every_thread_reads_the_published_payload() {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Barrier};
    const CTAS: usize = 3;
    const THREADS: usize = 4;
    const WORDS: usize = 64;
    const ROUNDS: u64 = 300;
    let payload: Arc<Vec<AtomicU32>> = Arc::new((0..WORDS).map(|_| AtomicU32::new(0)).collect());
    let flag = Arc::new(AtomicU64::new(0));
    let done = Arc::new(Barrier::new(CTAS * THREADS + 1));
    let mut handles = Vec::new();
    for cta in 0..CTAS {
        let barrier = Arc::new(Barrier::new(THREADS));
        for t in 0..THREADS {
            let (payload, flag, barrier, done) = (payload.clone(), flag.clone(), barrier.clone(), done.clone());
            handles.push(std::thread::spawn(move || {
                let mut bad = 0u64;
                for want in 1..=ROUNDS {
                    if t == 0 {
                        while (flag.load(Ordering::Acquire).wrapping_sub(want) as i64) < 0 {
                            std::hint::spin_loop();
                        }
                    }
                    barrier.wait(); // __syncthreads
                    for w in (cta * THREADS + t..WORDS).step_by(CTAS * THREADS) {
                        bad += u64::from(payload[w].load(Ordering::Relaxed) != (want as u32) * 1000 + w as u32);
                    }
                    done.wait(); // the round's consumer grid completed (the producer's next round may start)
                }
                bad
            }));
        }
    }
    for want in 1..=ROUNDS {
        for (w, word) in payload.iter().enumerate() {
            word.store((want as u32) * 1000 + w as u32, Ordering::Relaxed);
        }
        flag.store(want, Ordering::Release);
        done.wait();
    }
    let bad: u64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(bad, 0);
}

/// entry, CPU model of the q norm's fused schedule: the split sum element by
/// element, each 256-element CTA of the sum finishing in an arbitrary order;
/// a row's norm runs when the last of its 5 CTAs finishes (the row counter
/// reaching 5), against the separate launches (the whole sum first, then one
/// block per row, in any order). The row body is modelled with `norm_row`'s
/// operations (`__fmul_rn`, the serial `__fadd_rn` chain from 0 in feature
/// order, `__fdiv_rn`, `__fsqrt_rn`, BF16 rounding), in place. Same bits for
/// every order: a row is normalized only after all its elements are summed,
/// and no row reads another row's elements.
#[test]
fn entry_last_cta_schedule_matches_the_separate_launches() {
    fn bf16(v: f32) -> f32 {
        widen(bf16_rn(v, true))
    }
    fn norm_row(row: &mut [f32], gamma: &[f32]) {
        let v: Vec<f32> = row.iter().map(|&x| bf16(x)).collect();
        let mut sum = 0f32;
        for x in &v {
            sum += x * x;
        }
        let inv = 1.0 / (sum / row.len() as f32 + 1e-20).sqrt();
        for (j, x) in row.iter_mut().enumerate() {
            *x = bf16(v[j] * inv * gamma[j]);
        }
    }
    fn split_sum(parts: &[f32], splits: usize, i: usize, count: usize) -> f32 {
        let mut v = 0f32;
        for k in 0..splits {
            v += parts[k * count + i];
        }
        v
    }
    let (width, batch, splits) = (1280usize, 7usize, 26usize);
    let count = width * batch;
    let mut state = 12345u64;
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
    };
    let parts: Vec<f32> = (0..splits * count).map(|_| rnd()).collect();
    let gamma: Vec<f32> = (0..width).map(|_| rnd()).collect();
    // Separate launches: mx_sum, then normalize_rows_v2 with blocks in reverse order.
    let mut separate = vec![0f32; count];
    for i in 0..count {
        separate[i] = split_sum(&parts, splits, i, count);
    }
    for b in (0..batch).rev() {
        norm_row(&mut separate[b * width..(b + 1) * width], &gamma);
    }
    // Fused: CTAs of 256 elements finish in a scrambled order; a row's last CTA normalizes it.
    let ctas = count.div_ceil(256);
    let per_row = width / 256;
    assert_eq!(width % 256, 0);
    let mut order: Vec<usize> = (0..ctas).collect();
    for i in (1..ctas).rev() {
        order.swap(i, (rnd().abs() * 1e6) as usize % (i + 1));
    }
    let mut fused = vec![f32::NAN; count];
    let mut counter = vec![0usize; batch];
    let mut normalized = 0;
    for &cta in &order {
        for i in cta * 256..((cta + 1) * 256).min(count) {
            fused[i] = split_sum(&parts, splits, i, count);
        }
        let b = cta / per_row;
        counter[b] += 1;
        if counter[b] == per_row {
            // Every element of the row is summed (the NaN poison is gone).
            assert!(fused[b * width..(b + 1) * width].iter().all(|v| !v.is_nan()));
            norm_row(&mut fused[b * width..(b + 1) * width], &gamma);
            normalized += 1;
        }
    }
    assert_eq!(normalized, batch);
    assert!(separate.iter().zip(&fused).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// The launch counts per layer the groups remove, from the round-2 note's
/// layer sequence (benchmarks/results/agents/planning-gap-r2-20261213/N2.layer-sequence.txt,
/// layers 5 and 25), by the same pair rules as the built launch sites (the
/// replay tool's `prep`, `hopb` and `entryb` groups apply them to a whole
/// trace: benchmarks/harness/analysis/nsys_host_replay.py).
#[test]
fn counted_pairs_match_the_built_sites() {
    let src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks/results/agents/planning-gap-r2-20261213/N2.layer-sequence.txt"),
    )
    .unwrap();
    let mut per_layer = Vec::new();
    for layer in src.split("== layer ").skip(1) {
        let rows: Vec<(String, String)> = layer
            .lines()
            .skip(1)
            .filter_map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                (f.len() >= 4).then(|| (format!("{} {}", f[1], f[2]), f[3].to_string()))
            })
            .collect();
        let (mut prep, mut hop, mut entry) = (0, 0, 0);
        for (i, (stream, name)) in rows.iter().enumerate() {
            let next = rows[i + 1..].iter().find(|(s, _)| s == stream).map(|(_, n)| n.as_str());
            match (name.as_str(), next) {
                ("prepare", Some("mx_project")) => prep += 1,
                ("hop_poll_kernel", Some("prepare" | "hop_interleave_split" | "scatter_peer")) => hop += 1,
                ("mx_sum", Some("hop_signal_kernel")) => hop += 1,
                ("mx_sum", Some("normalize_rows_v2" | "mix_update" | "route_topk_kernel")) => entry += 1,
                _ => {}
            }
        }
        per_layer.push((prep, hop, entry));
    }
    assert_eq!(per_layer, vec![(10, 7, 4), (10, 7, 4)]);
}

/// The fused kernels on the hardware (one GPU, no checkpoint), against the
/// separate launches on the same inputs, bit for bit, with PDL off and on:
/// - prep: packed projections (mode 4 per-block scales, mode 7 per-row
///   scales) at 1 / 3 / 8 / 40 rows and token tiles 1 / 2 / 4 (8 for mode 7);
/// - entry: the q norm after a mode 4 projection (1280 rows, with and
///   without the remote copy), the HC mix update after a mode 5 projection
///   (24 rows), the router top-k after a mode 5 projection (384 rows, both
///   top-k kernels), each through the plain and the weight-stationary dot
///   (`WW_STABLE_DOT_WS` forced), at 1 / 3 / 8 / 9 / 16 / 17 tokens: above
///   the caps (router 8, mix 16) nothing is registered and the consumer runs
///   separately;
/// - a registered tail that a projection of another shape does not claim.
///
/// The launches saved are counted per group (non-vacuity). The hop group is
/// exercised by the TP-wire and collect identity tests (two GPUs).
///
/// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
///   cuda_decode_fuse_kernels -- --ignored --nocapture
#[test]
#[ignore = "requires an RTX PRO 6000"]
fn cuda_decode_fuse_kernels() -> anyhow::Result<()> {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    unsafe extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        fn cudaSetDevice(device: i32) -> i32;
        fn cudaDeviceSynchronize() -> i32;
        fn ds_dense_create(device: i32, out: *mut *mut c_void) -> i32;
        fn ds_dense_destroy(ctx: *mut c_void);
        fn ds_upload(dev: i32, out: *mut *mut c_void, src: *const c_void, scales: *const c_void, rows: i32, cols: i32,
                     mode: i32) -> i32;
        fn ds_free(device: i32, ptr: *mut c_void);
        fn ds_project(ctx: *mut c_void, w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, batch: i32,
                      groups: i32, mode: i32, round_output: i32, prefill: i32, mx_tiles: i32, full_rows: i32) -> i32;
        fn ds4_attn_normalize_to_v2(dev: i32, x: *mut f32, gamma: *const f32, width: i32, batch: i32,
                                    remote: *mut f32) -> i32;
        fn ds4_attn_qnorm_tail(dev: i32, gamma: *const f32, remote: *mut f32, batch: i32) -> i32;
        fn ds_hc_mix_update(dev: i32, mix: *mut f32, projection: *const f32, h_inv: *const f32, scale: *const f32,
                            base: *const f32, batch: i32) -> i32;
        fn ds_hc_mix_tail(dev: i32, mix: *mut f32, h_inv: *const f32, scale: *const f32, base: *const f32,
                          batch: i32) -> i32;
        fn ds_moe_route_topk_to(logits: *const f32, bias: *const f32, batch: i32, experts: i32, top_k: i32,
                                out: *mut f32, remote: *mut f32) -> i32;
        fn ds_moe_route_tail(dev: i32, bias: *const f32, batch: i32, experts: i32, top_k: i32, out: *mut f32,
                             remote: *mut f32) -> i32;
        fn ds_route_topk_v2_force(v: i32);
        fn ds_stable_dot_ws_force(v: i32);
        fn ds_pdl_arm(mode: i32, check_ns: u32);
        fn ds_pdl_disarm() -> u64;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    let device = 0;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut owned: Vec<*mut c_void> = Vec::new();
    let mut weights: Vec<*mut c_void> = Vec::new();
    let mut ctx = null_mut();
    let ok = |code: i32, what: &str| -> anyhow::Result<()> {
        anyhow::ensure!(code == 0, "{what}: code {code}");
        Ok(())
    };
    let result = (|| -> anyhow::Result<()> {
        ok(unsafe { cudaSetDevice(device) }, "set device")?;
        ok(unsafe { ds_fuse_init(device) }, "decode fuse init")?;
        ok(unsafe { ds_dense_create(device, &mut ctx) }, "dense context")?;
        let mut alloc = |floats: usize| -> anyhow::Result<*mut f32> {
            let mut p = null_mut();
            ok(unsafe { cudaMalloc(&mut p, floats * 4) }, "cudaMalloc")?;
            ok(unsafe { cudaMemset(p, 0, floats * 4) }, "cudaMemset")?;
            owned.push(p);
            Ok(p.cast())
        };
        let up = |dst: *mut f32, src: &[f32]| {
            ok(unsafe { cudaMemcpy(dst.cast(), src.as_ptr().cast(), src.len() * 4, H2D) }, "upload")
        };
        let down = |src: *const f32, n: usize| -> anyhow::Result<Vec<u32>> {
            let mut v = vec![0f32; n];
            ok(unsafe { cudaDeviceSynchronize() }, "sync")?;
            ok(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), src.cast(), n * 4, D2H) }, "download")?;
            Ok(v.into_iter().map(f32::to_bits).collect())
        };
        let totals = |group: usize| {
            let mut t = [0u64; 6];
            unsafe { ds_fuse_totals(t.as_mut_ptr()) };
            t[group]
        };
        // Weights: mode 4 (FP8 bytes + per-32x32 scales), mode 7 (BF16 words), mode 5 (FP32).
        let mut upload = |rows: usize, cols: usize, mode: i32, next: &mut dyn FnMut() -> f32| -> anyhow::Result<*mut c_void> {
            let mut out = null_mut();
            let code = match mode {
                4 => {
                    let raw: Vec<u8> = (0..rows * cols)
                        .map(|_| {
                            let v = next() - 0.5;
                            (((v.abs() * 9.) as u8) + 16) | if v < 0. { 0x80 } else { 0 }
                        })
                        .collect();
                    let scales: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|i| (120 + (i * 7) % 6) as u8).collect();
                    unsafe { ds_upload(device, &mut out, raw.as_ptr().cast(), scales.as_ptr().cast(), rows as i32, cols as i32, 4) }
                }
                7 => {
                    let words: Vec<u16> = (0..rows * cols).map(|_| (f32::to_bits((next() - 0.5) * 0.1) >> 16) as u16).collect();
                    unsafe { ds_upload(device, &mut out, words.as_ptr().cast(), std::ptr::null(), rows as i32, cols as i32, 7) }
                }
                _ => {
                    let w: Vec<f32> = (0..rows * cols).map(|_| (next() - 0.5) * 0.02).collect();
                    unsafe { ds_upload(device, &mut out, w.as_ptr().cast(), std::ptr::null(), rows as i32, cols as i32, mode) }
                }
            };
            ok(code, "ds_upload")?;
            weights.push(out);
            Ok(out)
        };
        let arm = |mask: u32, pdl: bool| unsafe {
            ds_fuse_arm(mask);
            ds_pdl_arm(i32::from(pdl), 0);
        };
        let disarm = || unsafe {
            ds_fuse_disarm(null_mut());
            ds_pdl_disarm();
        };
        for pdl in [false, true] {
            // prep
            for (mode, rows, cols) in [(4, 512usize, 1024usize), (7, 256, 512)] {
                let w = upload(rows, cols, mode, &mut next)?;
                for batch in [1usize, 3, 8, 40] {
                    for &tiles in if mode == 7 { &[1, 2, 4, 8][..] } else { &[1, 2, 4][..] } {
                        let x: Vec<f32> = (0..batch * cols).map(|_| (next() - 0.5) * 3.).collect();
                        let (xd, y0, y1) = (alloc(batch * cols)?, alloc(batch * rows)?, alloc(batch * rows)?);
                        up(xd, &x)?;
                        let project = |y: *mut f32| unsafe {
                            ds_project(ctx, w, xd, y, rows as i32, cols as i32, batch as i32, 1, mode, 0, 0, tiles, rows as i32)
                        };
                        arm(0, pdl);
                        ok(project(y0), "plain projection")?;
                        disarm();
                        let before = totals(0);
                        arm(PREP, pdl);
                        ok(project(y1), "prep projection")?;
                        disarm();
                        anyhow::ensure!(totals(0) == before + 1, "mode {mode}: prep did not fold");
                        anyhow::ensure!(down(y0, batch * rows)? == down(y1, batch * rows)?,
                                        "prep mode {mode} batch {batch} tiles {tiles} pdl {pdl}: outputs differ");
                    }
                }
                // Special inputs (review 2026-12-13): `prepare` rounds with two different instructions
                // (`F2F.BF16.F32`, then `F2FP.BF16.F32.PACK_AB` on the BF16-exact value), the fused path with
                // one `F2FP`; `prep_rounding_is_bit_identical_for_every_f32` checks an emulation, not these
                // instructions. Finite specials (subnormals, signed zeros, round-to-nearest-even ties at
                // several exponents, values one ulp off a rounding step) keep the outputs finite, so any
                // B operand difference shows; the second vector adds infinities, quiet and signalling NaNs
                // and values that round to infinity (Inf / NaN outputs, compared bit for bit as well).
                const FINITE: [u32; 16] = [
                    0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_8000, 0x0001_8000, 0x0000_8000,
                    0x0000_0000, 0x8000_0000, 0x3f80_8000, 0x3f81_8000, 0xbf81_8000, 0x4000_8000,
                    0x3f80_7fff, 0x3f80_8001, 0x0080_0000, 0x0080_8000,
                ];
                const NONFINITE: [u32; 6] = [0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 0xffa0_0000, 0x7f7f_ffff, 0xff7f_8000];
                for nonfinite in [false, true] {
                    let batch = 3usize;
                    let x: Vec<f32> = (0..batch * cols)
                        .map(|i| match i % 4 {
                            0 => (next() - 0.5) * 3.,
                            1 if nonfinite && (i / 4) % 5 == 0 => f32::from_bits(NONFINITE[(i / 20) % NONFINITE.len()]),
                            _ => f32::from_bits(FINITE[(i / 4 + i) % FINITE.len()]),
                        })
                        .collect();
                    for &tiles in if mode == 7 { &[1, 8][..] } else { &[1, 4][..] } {
                        let (xd, y0, y1) = (alloc(batch * cols)?, alloc(batch * rows)?, alloc(batch * rows)?);
                        up(xd, &x)?;
                        let project = |y: *mut f32| unsafe {
                            ds_project(ctx, w, xd, y, rows as i32, cols as i32, batch as i32, 1, mode, 0, 0, tiles, rows as i32)
                        };
                        arm(0, pdl);
                        ok(project(y0), "plain projection, special inputs")?;
                        disarm();
                        let before = totals(0);
                        arm(PREP, pdl);
                        ok(project(y1), "prep projection, special inputs")?;
                        disarm();
                        anyhow::ensure!(totals(0) == before + 1, "mode {mode}: prep did not fold (special inputs)");
                        let (a, b) = (down(y0, batch * rows)?, down(y1, batch * rows)?);
                        anyhow::ensure!(nonfinite || a.iter().all(|&v| f32::from_bits(v).is_finite()),
                                        "prep mode {mode}: finite special inputs gave a non-finite plain output");
                        anyhow::ensure!(a == b, "prep mode {mode} tiles {tiles} pdl {pdl} nonfinite {nonfinite}: \
                                                 special-input outputs differ (first at {:?})",
                                        a.iter().zip(&b).position(|(p, q)| p != q));
                    }
                }
            }
            // entry: the q norm after a mode 4 projection (1280 rows).
            let (rows, cols) = (1280usize, 1024usize);
            let w = upload(rows, cols, 4, &mut next)?;
            let gamma: Vec<f32> = (0..rows).map(|_| 0.5 + next()).collect();
            let gd = alloc(rows)?;
            up(gd, &gamma)?;
            for batch in [1usize, 3, 7, 16] {
                for remote_on in [false, true] {
                    let x: Vec<f32> = (0..batch * cols).map(|_| (next() - 0.5) * 3.).collect();
                    let xd = alloc(batch * cols)?;
                    up(xd, &x)?;
                    let (y0, y1) = (alloc(batch * rows)?, alloc(batch * rows)?);
                    let (r0, r1) = (alloc(batch * rows)?, alloc(batch * rows)?);
                    let (r0p, r1p) = if remote_on { (r0, r1) } else { (null_mut(), null_mut()) };
                    let project = |y: *mut f32| unsafe {
                        ds_project(ctx, w, xd, y, rows as i32, cols as i32, batch as i32, 1, 4, 0, 0, 1, rows as i32)
                    };
                    arm(0, pdl);
                    ok(project(y0), "q")?;
                    ok(unsafe { ds4_attn_normalize_to_v2(device, y0, gd, rows as i32, batch as i32, r0p) }, "q norm")?;
                    disarm();
                    let before = totals(2);
                    arm(ENTRY, pdl);
                    let tail = Tail::new(unsafe { ds4_attn_qnorm_tail(device, gd, r1p, batch as i32) });
                    ok(project(y1), "q fused")?;
                    anyhow::ensure!(tail.finish(), "q norm tail not claimed");
                    disarm();
                    anyhow::ensure!(totals(2) == before + 1, "q norm: not counted");
                    anyhow::ensure!(down(y0, batch * rows)? == down(y1, batch * rows)?, "q norm batch {batch} pdl {pdl}: x differs");
                    anyhow::ensure!(down(r0, batch * rows)? == down(r1, batch * rows)?, "q norm batch {batch}: remote differs");
                }
            }
            // entry: the HC mix update (24 rows) and the router top-k (384 rows) after mode 5 dots.
            for ws in [0, 1] {
                unsafe { ds_stable_dot_ws_force(ws) };
                let cols = 4096usize;
                let wm = upload(24, cols, 5, &mut next)?;
                let wr = upload(384, cols, 5, &mut next)?;
                let scale: Vec<f32> = (0..3).map(|_| 0.5 + next()).collect();
                let base: Vec<f32> = (0..24).map(|_| next() - 0.5).collect();
                let bias: Vec<f32> = (0..384).map(|_| (next() - 0.5) * 0.1).collect();
                let (sd, bd, biasd) = (alloc(3)?, alloc(24)?, alloc(384)?);
                up(sd, &scale)?;
                up(bd, &base)?;
                up(biasd, &bias)?;
                for batch in [1usize, 3, 8, 9, 16, 17] {
                    let x: Vec<f32> = (0..batch * cols).map(|_| (next() - 0.5) * 2.).collect();
                    let xd = alloc(batch * cols)?;
                    up(xd, &x)?;
                    let h_inv: Vec<f32> = (0..batch).map(|_| 0.5 + next()).collect();
                    let mix0: Vec<f32> = (0..batch * 24).map(|_| next()).collect();
                    let hd = alloc(batch)?;
                    up(hd, &h_inv)?;
                    let (p0, p1, m0, m1) = (alloc(batch * 24)?, alloc(batch * 24)?, alloc(batch * 24)?, alloc(batch * 24)?);
                    up(m0, &mix0)?;
                    up(m1, &mix0)?;
                    let hc = |y: *mut f32| unsafe { ds_project(ctx, wm, xd, y, 24, cols as i32, batch as i32, 1, 5, 0, 0, 0, 24) };
                    arm(0, pdl);
                    ok(hc(p0), "hc")?;
                    ok(unsafe { ds_hc_mix_update(device, m0, p0, hd, sd, bd, batch as i32) }, "mix")?;
                    disarm();
                    arm(ENTRY, pdl);
                    let tail = Tail::new(unsafe { ds_hc_mix_tail(device, m1, hd, sd, bd, batch as i32) });
                    ok(hc(p1), "hc fused")?;
                    // Above the cap (16 tokens) nothing is registered and the update runs separately.
                    let fused = tail.finish();
                    anyhow::ensure!(fused == (batch <= 16), "mix tail claimed {fused} at {batch} tokens");
                    if !fused {
                        ok(unsafe { ds_hc_mix_update(device, m1, p1, hd, sd, bd, batch as i32) }, "mix after a decline")?;
                    }
                    disarm();
                    anyhow::ensure!(down(p0, batch * 24)? == down(p1, batch * 24)?, "hc ws {ws} batch {batch}: projection differs");
                    anyhow::ensure!(down(m0, batch * 24)? == down(m1, batch * 24)?, "hc ws {ws} batch {batch} pdl {pdl}: mix differs");
                    for v2 in [0, 1] {
                        unsafe { ds_route_topk_v2_force(v2) };
                        let (l0, l1) = (alloc(batch * 384)?, alloc(batch * 384)?);
                        let (o0, o1) = (alloc(batch * 12)?, alloc(batch * 12)?);
                        let router = |y: *mut f32| unsafe {
                            ds_project(ctx, wr, xd, y, 384, cols as i32, batch as i32, 1, 5, 0, 0, 0, 384)
                        };
                        arm(0, pdl);
                        ok(router(l0), "router")?;
                        ok(unsafe { ds_moe_route_topk_to(l0, biasd, batch as i32, 384, 6, o0, null_mut()) }, "top-k")?;
                        disarm();
                        arm(ENTRY, pdl);
                        let tail = Tail::new(unsafe { ds_moe_route_tail(device, biasd, batch as i32, 384, 6, o1, null_mut()) });
                        ok(router(l1), "router fused")?;
                        // Above the cap (8 tokens) nothing is registered and the top-k runs separately.
                        let fused = tail.finish();
                        anyhow::ensure!(fused == (batch <= 8), "router tail claimed {fused} at {batch} tokens");
                        if !fused {
                            ok(unsafe { ds_moe_route_topk_to(l1, biasd, batch as i32, 384, 6, o1, null_mut()) }, "top-k after a decline")?;
                        }
                        disarm();
                        anyhow::ensure!(down(l0, batch * 384)? == down(l1, batch * 384)?, "router logits differ");
                        anyhow::ensure!(down(o0, batch * 12)? == down(o1, batch * 12)?,
                                        "router ws {ws} v2 {v2} batch {batch} pdl {pdl}: routes differ");
                    }
                    // A tail registered for another shape is not claimed (a path decline).
                    arm(ENTRY, pdl);
                    let tail = Tail::new(unsafe { ds_hc_mix_tail(device, m1, hd, sd, bd, batch as i32 + 1) });
                    ok(hc(p1), "hc, other shape")?;
                    anyhow::ensure!(!tail.finish(), "a tail of another shape was claimed");
                    disarm();
                }
            }
        }
        unsafe {
            ds_stable_dot_ws_force(-1);
            ds_route_topk_v2_force(-1);
        }
        let mut t = [0u64; 6];
        unsafe { ds_fuse_totals(t.as_mut_ptr()) };
        eprintln!(
            "decode fuse kernels: prep {} hop {} entry {} saved; declined capture {} grid {} path {}",
            t[0], t[1], t[2], t[3], t[4], t[5]
        );
        Ok(())
    })();
    for p in owned {
        unsafe { cudaFree(p) };
    }
    for w in weights {
        unsafe { ds_free(device, w) };
    }
    if !ctx.is_null() {
        unsafe { ds_dense_destroy(ctx) };
    }
    result
}
