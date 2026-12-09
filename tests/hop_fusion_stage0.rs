//! R4-9 hop fusion, stage 0 (docs/notes/r4-9-hop-fusion-2026-12-06.md §7): a
//! model-free two-GPU microbenchmark and ordering test of cross-device hops.
//!
//! It prices and checks, at the payload sizes the decode step really moves,
//! today's hop (producer kernel, cross-device event, `cuMemcpyPeerAsync`,
//! event, consumer kernel) against the fused alternatives:
//!
//! | mode | producer side | consumer side |
//! |---|---|---|
//! | `copy-event` | local write; event; copy on the destination's non-blocking stream; event (the TP-dense wire, `ds_tp_project`) | stream waits the copy's event |
//! | `copy-legacy` | local write; event; copy on the destination's legacy stream (the decode staging, `ds_moe_peer_routes` / `ds_moe_peer_stage`) | stream order |
//! | `store-event` | P2P stores into the peer's landing buffer; event | `cuStreamWaitEvent` (no copy, no flag) |
//! | `store-flag-poller` | P2P stores; the last CTA publishes a flag (`fence.sc.sys` + `st.release.sys`) | one-CTA poller kernel (`ld.acquire.sys`), then the consumer |
//! | `store-flag-inline` | same | the consumer's thread 0 of every CTA spins before it reads |
//! | `store-flag-waitvalue` | same | `cuStreamWaitValue32` (GEQ, + FLUSH when supported), then one acquire load per CTA |
//! | `store-signal-kernel` | P2P stores, then a separate one-thread signal kernel | poller |
//! | `push-flag-poller` | local write, then a push kernel (SM copy into the peer + flag) on the same stream | poller |
//! | `push-side-flag-poller` | local write; same-device event; push kernel on a side stream | poller |
//!
//! Negative controls (`neg-no-wait`, `neg-flag-first`) must show stale data,
//! otherwise the harness is blind and the test fails.
//!
//! Everything is driven through the CUDA driver API and NVRTC, both opened
//! with `dlopen` at run time, so this file has no link-time dependency and
//! builds on the CPU-only machine. The host-side enqueue plan is a pure data
//! structure; `check_plan` proves on the CPU that every plan the GPU run
//! uses orders every read after its write and every overwrite after the
//! earlier reads (no race), and that every wait points at an op enqueued
//! earlier (no deadlock under in-order stream execution).
//!
//! GPU run (GPU owner, both inference GPUs idle, production stopped):
//!
//! ```sh
//! WW_TEST_DEVICE=0 WW_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
//!   nice -n 19 env CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
//!   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
//!   --test hop_fusion_stage0 -- --ignored --nocapture
//! ```
//!
//! Optional: `WW_HOP_STAGE0_SIZES` (bytes, comma-separated, multiples of
//! 16), `WW_HOP_STAGE0_ROUNDS` (round trips per timed batch, default 64),
//! `WW_HOP_STAGE0_BATCHES` (timed batches, default 5, plus one warm-up),
//! `WW_HOP_STAGE0_STRESS_HOPS` (hops per chain in the ordering stress,
//! default 512), `WW_HOP_STAGE0_TIMEOUT_MS` (bounded spin, default 2000),
//! `WW_HOP_STAGE0_CHECK_STRIDE` (words between checked words in timed runs,
//! default 32 = one word per 128-byte line), `WW_HOP_STAGE0_JSON` (write the
//! results as JSON lines to this path).

use anyhow::{bail, ensure, Context, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
// The engine's `WW_*` env helper with the legacy-prefix alias.
#[path = "../src/env.rs"]
mod ww_env;

// ---------------------------------------------------------------------------
// Kernels (compiled with NVRTC at run time; no headers).
// ---------------------------------------------------------------------------

const KERNELS: &str = r#"
typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ u64 hop_now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ u64 hop_ld_acquire(const u64 *p) {
    u64 v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void hop_st_release(u64 *p, u64 v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
// Cyclic comparison, as CU_STREAM_WAIT_VALUE_GEQ.
__device__ __forceinline__ bool hop_reached(u64 v, u64 want) { return (long long)(v - want) >= 0; }
// Payload word i of sequence number seq (must match `stamp` on the host).
__device__ __forceinline__ u32 hop_stamp(u64 seq, u32 i) {
    return (u32)((seq * 0x9E3779B97F4A7C15ull) >> 32) ^ (i * 0x85EBCA6Bu);
}

#define ERR_MISMATCH 0
#define ERR_VIOLATION 1
#define ERR_TIMEOUT 2
#define ERR_GATE 3

// Bounded spin on a local flag word written by the peer. Tight for 4 us,
// then __nanosleep backoff capped at 256 ns (bounded extra wake latency).
__device__ bool hop_spin(const u64 *flag, u64 want, u64 timeout_ns) {
    const u64 start = hop_now();
    unsigned sleep = 0;
    while (!hop_reached(hop_ld_acquire(flag), want)) {
        const u64 waited = hop_now() - start;
        if (waited > timeout_ns) return false;
        if (waited > 4000) {
            __nanosleep(sleep);
            sleep = sleep < 256 ? sleep + 32 : 256;
        }
    }
    return true;
}

// All CTAs have stored their part of the payload: the last CTA to arrive
// publishes `seq`. Same pattern as a cooperative-groups grid barrier, with
// system-scope fences because the payload and the flag live on the peer.
__device__ void hop_publish(u64 *flag, u32 *counter, u64 seq) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const u32 prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {
            atomicExch(counter, 0u);
            __threadfence_system();
            hop_st_release(flag, seq);
        }
    }
}

// One hop endpoint: optionally wait for and check the incoming payload
// (`in`, local), then optionally write the outgoing payload (`out`: the
// peer's landing buffer for the store modes, a local outbox otherwise) and
// publish it.
//   in_wait:    0 none, 1 spin on in_flag (inline), 2 one acquire load (after cuStreamWaitValue)
//   out_signal: 0 none, 1 last-CTA release, 2 flag first without fence (negative control)
extern "C" __global__ void hop_kernel(
    const u32 *in, u64 in_seq, u32 in_words, u32 check_stride, const u64 *in_flag, int in_wait,
    u32 *out, u64 out_seq, u32 out_words, u64 *out_flag, u32 *out_counter, int out_signal,
    u64 delay_ns, u64 timeout_ns, u64 *errors)
{
    const u32 tid = threadIdx.x;
    if (out && out_signal == 2 && blockIdx.x == 0 && tid == 0)
        *(volatile u64 *)out_flag = out_seq;
    if (tid == 0) {
        if (in && in_wait == 1) {
            if (!hop_spin(in_flag, in_seq, timeout_ns)) atomicAdd(errors + ERR_TIMEOUT, 1ull);
        } else if (in && in_wait == 2) {
            if (!hop_reached(hop_ld_acquire(in_flag), in_seq)) atomicAdd(errors + ERR_VIOLATION, 1ull);
        }
        if (delay_ns) {
            const u64 s = hop_now();
            while (hop_now() - s < delay_ns) {}
        }
    }
    __syncthreads();
    const u64 first = u64(blockIdx.x) * blockDim.x + tid;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    if (in) {
        const u64 step = check_stride ? check_stride : 1;
        u32 bad = 0;
        for (u64 k = first; k * step < in_words; k += stride) {
            const u32 i = u32(k * step);
            bad += in[i] != hop_stamp(in_seq, i);
        }
        if (first == 0 && in_words && in[in_words - 1] != hop_stamp(in_seq, in_words - 1)) ++bad;
        if (bad) atomicAdd(errors + ERR_MISMATCH, (u64)bad);
    }
    if (out) {
        for (u64 i = first; i < out_words; i += stride) out[i] = hop_stamp(out_seq, u32(i));
        if (out_signal == 1) hop_publish(out_flag, out_counter, out_seq);
    }
}

// One CTA, one spinning thread: the consumer stream's wait.
extern "C" __global__ void hop_poll(const u64 *flag, u64 want, u64 timeout_ns, u64 *errors) {
    if (threadIdx.x == 0 && !hop_spin(flag, want, timeout_ns)) atomicAdd(errors + ERR_TIMEOUT, 1ull);
}

// Separate signal kernel after a producer that stored without publishing.
extern "C" __global__ void hop_signal(u64 *flag, u64 seq) {
    __threadfence_system();
    hop_st_release(flag, seq);
}

// SM copy of a local outbox into the peer's landing buffer, then publish.
extern "C" __global__ void hop_push(const uint4 *src, uint4 *dst, u32 vecs, u64 *flag, u32 *counter, u64 seq) {
    const u64 first = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    for (u64 i = first; i < vecs; i += stride) dst[i] = src[i];
    hop_publish(flag, counter, seq);
}

// Holds a stream until the host opens the gate (mapped pinned word), so a
// whole batch is queued before the GPU starts. Bounded: a host blocked in
// a full launch queue cannot deadlock the test.
extern "C" __global__ void hop_gate(const volatile u32 *go, u64 timeout_ns, u64 *errors) {
    const u64 s = hop_now();
    while (*go == 0) {
        if (hop_now() - s > timeout_ns) { atomicAdd(errors + ERR_GATE, 1ull); return; }
        __nanosleep(1000);
    }
}

extern "C" __global__ void hop_time(u64 *slot) { *slot = hop_now(); }

// Occupies SMs on a side stream during the ordering stress.
extern "C" __global__ void hop_hog(u64 ns) {
    if (threadIdx.x == 0) {
        const u64 s = hop_now();
        while (hop_now() - s < ns) {}
    }
    __syncthreads();
}
"#;

/// Host copy of `hop_stamp`.
fn stamp(seq: u64, i: u32) -> u32 {
    ((seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32) ^ i.wrapping_mul(0x85EB_CA6B)
}

// ---------------------------------------------------------------------------
// The enqueue plan: what the host issues, in host order.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    CopyEvent,
    CopyLegacy,
    StoreEvent,
    StoreFlagPoller,
    StoreFlagInline,
    StoreFlagWaitValue,
    StoreSignalKernel,
    PushFlagPoller,
    PushSideFlagPoller,
    NegNoWait,
    NegFlagFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// Stores go straight into the destination's landing buffer (P2P).
    Remote,
    /// Stores go into the source's outbox; a copy or push moves them.
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    None,
    LastCta,
    /// Negative control: flag stored before the payload, no fence.
    FlagFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    None,
    /// The consuming kernel spins on the flag itself.
    Spin,
    /// One acquire load per CTA after a stream-level wait (`cuStreamWaitValue32`).
    Check,
}

impl Mode {
    const TIMED: [Mode; 9] = [
        Mode::CopyEvent,
        Mode::CopyLegacy,
        Mode::StoreEvent,
        Mode::StoreFlagPoller,
        Mode::StoreFlagInline,
        Mode::StoreFlagWaitValue,
        Mode::StoreSignalKernel,
        Mode::PushFlagPoller,
        Mode::PushSideFlagPoller,
    ];
    const NEGATIVE: [Mode; 2] = [Mode::NegNoWait, Mode::NegFlagFirst];

    fn name(self) -> &'static str {
        match self {
            Mode::CopyEvent => "copy-event",
            Mode::CopyLegacy => "copy-legacy",
            Mode::StoreEvent => "store-event",
            Mode::StoreFlagPoller => "store-flag-poller",
            Mode::StoreFlagInline => "store-flag-inline",
            Mode::StoreFlagWaitValue => "store-flag-waitvalue",
            Mode::StoreSignalKernel => "store-signal-kernel",
            Mode::PushFlagPoller => "push-flag-poller",
            Mode::PushSideFlagPoller => "push-side-flag-poller",
            Mode::NegNoWait => "neg-no-wait",
            Mode::NegFlagFirst => "neg-flag-first",
        }
    }
    fn target(self) -> Target {
        match self {
            Mode::CopyEvent
            | Mode::CopyLegacy
            | Mode::PushFlagPoller
            | Mode::PushSideFlagPoller => Target::Local,
            _ => Target::Remote,
        }
    }
    fn signal(self) -> Signal {
        match self {
            Mode::StoreFlagPoller | Mode::StoreFlagInline | Mode::StoreFlagWaitValue => {
                Signal::LastCta
            }
            Mode::NegFlagFirst => Signal::FlagFirst,
            _ => Signal::None,
        }
    }
    fn wait(self) -> Wait {
        match self {
            Mode::StoreFlagInline => Wait::Spin,
            Mode::StoreFlagWaitValue => Wait::Check,
            _ => Wait::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamId {
    /// The device's legacy default stream (where the engine computes).
    Compute(usize),
    /// The device's non-blocking side stream (transfer stream / push stream).
    Side(usize),
    /// Engine model only: the device's expert fetch stream (`WW_FETCH_SPLIT`).
    Fetch(usize),
    /// Engine model only: the link's peer stage stream (`WW_EARLY_STAGING`).
    Stage(usize),
}

impl StreamId {
    fn device(self) -> usize {
        match self {
            StreamId::Compute(d) | StreamId::Side(d) | StreamId::Fetch(d) | StreamId::Stage(d) => d,
        }
    }
}

/// One event per (channel, end): created on the channel's source (`dst == false`)
/// or destination context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ev {
    ch: usize,
    dst: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct In {
    ch: usize,
    seq: u64,
    words: u32,
    wait: Wait,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Out {
    ch: usize,
    seq: u64,
    words: u32,
    target: Target,
    signal: Signal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Kernel {
        dev: usize,
        input: Option<In>,
        output: Option<Out>,
        delay_ns: u64,
    },
    Record {
        stream: StreamId,
        ev: Ev,
    },
    WaitEvent {
        stream: StreamId,
        ev: Ev,
    },
    CopyPeer {
        stream: StreamId,
        ch: usize,
        seq: u64,
        words: u32,
    },
    Poll {
        dev: usize,
        ch: usize,
        seq: u64,
    },
    WaitValue {
        dev: usize,
        ch: usize,
        seq: u64,
    },
    Signal {
        dev: usize,
        ch: usize,
        seq: u64,
    },
    Push {
        stream: StreamId,
        ch: usize,
        seq: u64,
        words: u32,
    },
    /// Engine model only (never executed): an operation on `stream` with the
    /// given buffer accesses (expert fetches into slots, late passes).
    Access {
        stream: StreamId,
        reads: [Option<Buf>; 2],
        writes: [Option<Buf>; 1],
        label: &'static str,
    },
}

/// (source, destination) per channel. Chain 0 starts on device 0 and uses
/// channels 0 (0 -> 1) and 1 (1 -> 0); chain 1 starts on device 1 and uses
/// channels 2 (1 -> 0) and 3 (0 -> 1): like the two links (layers 0-19
/// owned by device 0, layers 20-39 by device 1), with both directions in
/// flight at once.
const CHANNELS: [(usize, usize); 4] = [(0, 1), (1, 0), (1, 0), (0, 1)];
const HOME: [usize; 2] = [0, 1];

fn transport(mode: Mode, ch: usize, seq: u64, words: u32) -> Vec<Op> {
    let (src, dst) = CHANNELS[ch];
    let at_src = Ev { ch, dst: false };
    let at_dst = Ev { ch, dst: true };
    match mode {
        Mode::CopyEvent => vec![
            Op::Record {
                stream: StreamId::Compute(src),
                ev: at_src,
            },
            Op::WaitEvent {
                stream: StreamId::Side(dst),
                ev: at_src,
            },
            Op::CopyPeer {
                stream: StreamId::Side(dst),
                ch,
                seq,
                words,
            },
            Op::Record {
                stream: StreamId::Side(dst),
                ev: at_dst,
            },
            Op::WaitEvent {
                stream: StreamId::Compute(dst),
                ev: at_dst,
            },
        ],
        Mode::CopyLegacy => vec![
            Op::Record {
                stream: StreamId::Compute(src),
                ev: at_src,
            },
            Op::WaitEvent {
                stream: StreamId::Compute(dst),
                ev: at_src,
            },
            Op::CopyPeer {
                stream: StreamId::Compute(dst),
                ch,
                seq,
                words,
            },
        ],
        Mode::StoreEvent => vec![
            Op::Record {
                stream: StreamId::Compute(src),
                ev: at_src,
            },
            Op::WaitEvent {
                stream: StreamId::Compute(dst),
                ev: at_src,
            },
        ],
        Mode::StoreFlagPoller | Mode::NegFlagFirst => vec![Op::Poll { dev: dst, ch, seq }],
        Mode::StoreFlagInline | Mode::NegNoWait => vec![],
        Mode::StoreFlagWaitValue => vec![Op::WaitValue { dev: dst, ch, seq }],
        Mode::StoreSignalKernel => vec![
            Op::Signal { dev: src, ch, seq },
            Op::Poll { dev: dst, ch, seq },
        ],
        Mode::PushFlagPoller => vec![
            Op::Push {
                stream: StreamId::Compute(src),
                ch,
                seq,
                words,
            },
            Op::Poll { dev: dst, ch, seq },
        ],
        Mode::PushSideFlagPoller => vec![
            Op::Record {
                stream: StreamId::Compute(src),
                ev: at_src,
            },
            Op::WaitEvent {
                stream: StreamId::Side(src),
                ev: at_src,
            },
            Op::Push {
                stream: StreamId::Side(src),
                ch,
                seq,
                words,
            },
            Op::Poll { dev: dst, ch, seq },
        ],
    }
}

/// `chains` ping-pong chains of `hops` hops each, interleaved hop by hop in
/// host order (each consumer is enqueued after its producer, as the engine's
/// single issuing thread does). `payload(chain, hop)` gives (words, producer
/// delay in ns). Sequence numbers continue from `seqs` (monotonic per
/// channel for the whole process).
fn plan(
    mode: Mode,
    chains: usize,
    hops: usize,
    seqs: &mut [u64; 4],
    mut payload: impl FnMut(usize, usize) -> (u32, u64),
) -> Vec<Op> {
    assert!((1..=2).contains(&chains));
    let mut ops = Vec::new();
    let mut at = HOME;
    let mut pending: [Option<In>; 2] = [None, None];
    for hop in 0..hops {
        for c in 0..chains {
            let dev = at[c];
            let ch = 2 * c + usize::from(dev != HOME[c]);
            debug_assert_eq!(CHANNELS[ch].0, dev);
            seqs[ch] += 1;
            let seq = seqs[ch];
            let (words, delay_ns) = payload(c, hop);
            let output = Out {
                ch,
                seq,
                words,
                target: mode.target(),
                signal: mode.signal(),
            };
            ops.push(Op::Kernel {
                dev,
                input: pending[c].take(),
                output: Some(output),
                delay_ns,
            });
            ops.extend(transport(mode, ch, seq, words));
            pending[c] = Some(In {
                ch,
                seq,
                words,
                wait: mode.wait(),
            });
            at[c] = CHANNELS[ch].1;
        }
    }
    for c in 0..chains {
        if let Some(input) = pending[c].take() {
            ops.push(Op::Kernel {
                dev: at[c],
                input: Some(input),
                output: None,
                delay_ns: 0,
            });
        }
    }
    ops
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Buf {
    Landing(usize),
    Outbox(usize),
    /// Engine model: the expert slots a device fetches into (`WW_FETCH_SPLIT`).
    Slot(usize),
}

#[derive(Debug, Default)]
struct Node {
    stream: Option<StreamId>,
    reads: Vec<Buf>,
    writes: Vec<Buf>,
    publishes: Option<(usize, u64)>,
    waits_flag: Option<(usize, u64)>,
    records: Option<Ev>,
    waits_event: Option<Ev>,
    label: String,
}

/// Model check of a plan under CUDA stream semantics: in-order streams,
/// `cuStreamWaitEvent` binds to the latest earlier record, and a flag wait
/// is satisfied by the op that publishes that sequence number. Returns the
/// violations: a wait with no earlier producer (it could only be satisfied
/// by work the host has not issued yet: the deadlock pattern), and every
/// pair of conflicting buffer accesses that is not ordered (a race).
fn check_plan(ops: &[Op]) -> Vec<String> {
    let mut nodes: Vec<Node> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        match *op {
            Op::Kernel {
                dev, input, output, ..
            } => {
                if let Some(o) = output.filter(|o| o.signal == Signal::FlagFirst) {
                    // The early flag store happens before the kernel's payload stores.
                    nodes.push(Node {
                        stream: Some(StreamId::Compute(dev)),
                        publishes: Some((o.ch, o.seq)),
                        label: format!("#{i} early flag ch{} seq{}", o.ch, o.seq),
                        ..Node::default()
                    });
                }
                let mut n = Node {
                    stream: Some(StreamId::Compute(dev)),
                    label: format!("#{i} kernel dev{dev}"),
                    ..Node::default()
                };
                if let Some(input) = input {
                    n.reads.push(Buf::Landing(input.ch));
                    if input.wait == Wait::Spin {
                        n.waits_flag = Some((input.ch, input.seq));
                    }
                }
                if let Some(o) = output {
                    n.writes.push(match o.target {
                        Target::Remote => Buf::Landing(o.ch),
                        Target::Local => Buf::Outbox(o.ch),
                    });
                    if o.signal == Signal::LastCta {
                        n.publishes = Some((o.ch, o.seq));
                    }
                }
                nodes.push(n);
            }
            Op::Record { stream, ev } => nodes.push(Node {
                stream: Some(stream),
                records: Some(ev),
                label: format!("#{i} record {ev:?}"),
                ..Node::default()
            }),
            Op::WaitEvent { stream, ev } => nodes.push(Node {
                stream: Some(stream),
                waits_event: Some(ev),
                label: format!("#{i} wait {ev:?}"),
                ..Node::default()
            }),
            Op::CopyPeer { stream, ch, .. } => nodes.push(Node {
                stream: Some(stream),
                reads: vec![Buf::Outbox(ch)],
                writes: vec![Buf::Landing(ch)],
                label: format!("#{i} copy ch{ch}"),
                ..Node::default()
            }),
            Op::Poll { dev, ch, seq } | Op::WaitValue { dev, ch, seq } => nodes.push(Node {
                stream: Some(StreamId::Compute(dev)),
                waits_flag: Some((ch, seq)),
                label: format!("#{i} flag wait ch{ch} seq{seq}"),
                ..Node::default()
            }),
            Op::Signal { dev, ch, seq } => nodes.push(Node {
                stream: Some(StreamId::Compute(dev)),
                publishes: Some((ch, seq)),
                label: format!("#{i} signal ch{ch} seq{seq}"),
                ..Node::default()
            }),
            Op::Push {
                stream, ch, seq, ..
            } => nodes.push(Node {
                stream: Some(stream),
                reads: vec![Buf::Outbox(ch)],
                writes: vec![Buf::Landing(ch)],
                publishes: Some((ch, seq)),
                label: format!("#{i} push ch{ch} seq{seq}"),
                ..Node::default()
            }),
            Op::Access {
                stream,
                reads,
                writes,
                label,
            } => nodes.push(Node {
                stream: Some(stream),
                reads: reads.iter().flatten().copied().collect(),
                writes: writes.iter().flatten().copied().collect(),
                label: format!("#{i} {label} {stream:?}"),
                ..Node::default()
            }),
        }
    }
    let n = nodes.len();
    let mut errors = Vec::new();
    let words = n.div_ceil(64);
    let mut reach = vec![vec![0u64; words]; n];
    for j in 0..n {
        let mut deps = Vec::new();
        if let Some(i) = (0..j).rev().find(|&i| nodes[i].stream == nodes[j].stream) {
            deps.push(i);
        }
        if let Some(ev) = nodes[j].waits_event {
            match (0..j).rev().find(|&i| nodes[i].records == Some(ev)) {
                Some(i) => deps.push(i),
                None => errors.push(format!(
                    "{}: waits on an event never recorded before it",
                    nodes[j].label
                )),
            }
        }
        if let Some((ch, seq)) = nodes[j].waits_flag {
            let publisher =
                |i: usize| matches!(nodes[i].publishes, Some((c, s)) if c == ch && s >= seq);
            match (0..n).find(|&i| publisher(i)) {
                Some(i) if i < j => deps.push(i),
                Some(i) => errors.push(format!(
                    "{}: its producer {} is enqueued later (deadlock if a host or device sync falls in between)",
                    nodes[j].label, nodes[i].label
                )),
                None => errors.push(format!("{}: nothing ever publishes ch{ch} seq{seq}", nodes[j].label)),
            }
        }
        let mut row = vec![0u64; words];
        for i in deps {
            row[i / 64] |= 1 << (i % 64);
            for (w, v) in row.iter_mut().zip(&reach[i]) {
                *w |= *v;
            }
        }
        reach[j] = row;
    }
    let ordered = |before: usize, after: usize| reach[after][before / 64] >> (before % 64) & 1 == 1;
    let mut accesses: Vec<(Buf, usize, bool)> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        accesses.extend(node.reads.iter().map(|&b| (b, i, false)));
        accesses.extend(node.writes.iter().map(|&b| (b, i, true)));
    }
    for (x, &(buf, a, wa)) in accesses.iter().enumerate() {
        for &(other, b, wb) in &accesses[x + 1..] {
            if other != buf || a == b || !(wa || wb) {
                continue;
            }
            let (first, second) = if a < b { (a, b) } else { (b, a) };
            if !ordered(first, second) {
                errors.push(format!(
                    "{buf:?}: {} and {} are not ordered ({})",
                    nodes[first].label,
                    nodes[second].label,
                    match (wa, wb) {
                        (true, true) => "write/write",
                        _ => "read/write",
                    }
                ));
            }
        }
    }
    errors
}

// ---------------------------------------------------------------------------
// Settings and small helpers (CPU-testable).
// ---------------------------------------------------------------------------

const DEFAULT_SIZES: [usize; 6] = [4 << 10, 40 << 10, 160 << 10, 512 << 10, 1 << 20, 3 << 20];

fn parse_sizes(text: Option<&str>) -> Result<Vec<usize>> {
    let Some(text) = text.filter(|t| !t.trim().is_empty()) else {
        return Ok(DEFAULT_SIZES.to_vec());
    };
    let mut sizes = Vec::new();
    for part in text.split(',') {
        let bytes: usize = part
            .trim()
            .parse()
            .with_context(|| format!("invalid size {part:?}"))?;
        ensure!(
            bytes >= 16 && bytes % 16 == 0,
            "sizes must be positive multiples of 16 bytes: {bytes}"
        );
        ensure!(bytes <= 64 << 20, "size above 64 MiB: {bytes}");
        sizes.push(bytes);
    }
    Ok(sizes)
}

fn env_usize(name: &str, default: usize) -> Result<usize> {
    match ww_env::var(name) {
        Ok(v) => v
            .trim()
            .parse()
            .with_context(|| format!("invalid {name}={v:?}")),
        Err(_) => Ok(default),
    }
}

/// Deterministic xorshift for the stress payload sizes and delays.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

// ---------------------------------------------------------------------------
// dlopen'd CUDA driver and NVRTC.
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

fn open_library(candidates: &[String]) -> Result<*mut c_void> {
    let mut tried = Vec::new();
    for name in candidates {
        let c = CString::new(name.as_str())?;
        let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if !handle.is_null() {
            return Ok(handle);
        }
        let why = unsafe { dlerror() };
        tried.push(if why.is_null() {
            name.clone()
        } else {
            unsafe { CStr::from_ptr(why) }
                .to_string_lossy()
                .into_owned()
        });
    }
    bail!("could not open any of {candidates:?}: {tried:?}")
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {{
        let p = unsafe { dlsym($lib, concat!($name, "\0").as_ptr().cast()) };
        if p.is_null() {
            bail!("{} not found", $name);
        }
        unsafe { std::mem::transmute(p) }
    }};
}

type Handle = *mut c_void;
type DevPtr = u64;
type CuResult = i32;

struct Nvrtc {
    create: unsafe extern "C" fn(
        *mut Handle,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile: unsafe extern "C" fn(Handle, c_int, *const *const c_char) -> c_int,
    ptx_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    ptx: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
    cubin_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    cubin: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
    log_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut Handle) -> c_int,
}

impl Nvrtc {
    fn open() -> Result<Self> {
        let mut candidates = Vec::new();
        for root in [
            std::env::var("CUDA_HOME").ok(),
            Some("/usr/local/cuda".into()),
        ]
        .into_iter()
        .flatten()
        {
            candidates.push(format!("{root}/lib64/libnvrtc.so"));
        }
        candidates.extend(["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"].map(String::from));
        let lib = open_library(&candidates)?;
        Ok(Self {
            create: sym!(lib, "nvrtcCreateProgram"),
            compile: sym!(lib, "nvrtcCompileProgram"),
            ptx_size: sym!(lib, "nvrtcGetPTXSize"),
            ptx: sym!(lib, "nvrtcGetPTX"),
            cubin_size: sym!(lib, "nvrtcGetCUBINSize"),
            cubin: sym!(lib, "nvrtcGetCUBIN"),
            log_size: sym!(lib, "nvrtcGetProgramLogSize"),
            log: sym!(lib, "nvrtcGetProgramLog"),
            destroy: sym!(lib, "nvrtcDestroyProgram"),
        })
    }

    /// PTX (NUL-terminated) of `KERNELS` for `compute_<cc>`.
    fn compile_kernels(&self, cc: u32) -> Result<Vec<u8>> {
        self.compile(cc, false)
    }

    /// SASS cubin of `KERNELS` for `sm_<cc>`: what the GPU test loads, so the
    /// driver never JIT-compiles PTX (a toolkit newer than the driver, e.g.
    /// NVRTC 13.5 under a 13.4 driver, makes cuModuleLoadData reject the PTX
    /// with error 222).
    fn compile_cubin(&self, cc: u32) -> Result<Vec<u8>> {
        self.compile(cc, true)
    }

    fn compile(&self, cc: u32, sass: bool) -> Result<Vec<u8>> {
        let src = CString::new(KERNELS)?;
        let name = CString::new("hop_fusion_stage0.cu")?;
        let mut prog: Handle = ptr::null_mut();
        let rc = unsafe {
            (self.create)(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        ensure!(rc == 0, "nvrtcCreateProgram failed ({rc})");
        let options = [
            format!("--gpu-architecture={}_{cc}", if sass { "sm" } else { "compute" }),
            "--std=c++17".into(),
        ];
        let options: Vec<CString> = options
            .into_iter()
            .map(|o| CString::new(o).unwrap())
            .collect();
        let pointers: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let rc = unsafe { (self.compile)(prog, pointers.len() as c_int, pointers.as_ptr()) };
        let mut log_len = 0usize;
        unsafe { (self.log_size)(prog, &mut log_len) };
        let mut log = vec![0u8; log_len.max(1)];
        unsafe { (self.log)(prog, log.as_mut_ptr().cast()) };
        let log = String::from_utf8_lossy(&log)
            .trim_end_matches('\0')
            .to_string();
        if rc != 0 {
            unsafe { (self.destroy)(&mut prog) };
            bail!("NVRTC compile failed ({rc}):\n{log}");
        }
        if sass {
            let mut size = 0usize;
            let rc = unsafe { (self.cubin_size)(prog, &mut size) };
            ensure!(rc == 0, "nvrtcGetCUBINSize failed ({rc})");
            let mut cubin = vec![0u8; size];
            let rc = unsafe { (self.cubin)(prog, cubin.as_mut_ptr().cast()) };
            unsafe { (self.destroy)(&mut prog) };
            ensure!(rc == 0, "nvrtcGetCUBIN failed ({rc})");
            return Ok(cubin);
        }
        let mut size = 0usize;
        let rc = unsafe { (self.ptx_size)(prog, &mut size) };
        ensure!(rc == 0, "nvrtcGetPTXSize failed ({rc})");
        let mut ptx = vec![0u8; size];
        let rc = unsafe { (self.ptx)(prog, ptx.as_mut_ptr().cast()) };
        unsafe { (self.destroy)(&mut prog) };
        ensure!(rc == 0, "nvrtcGetPTX failed ({rc})");
        if ptx.last() != Some(&0) {
            ptx.push(0);
        }
        Ok(ptx)
    }
}

struct Cu {
    init: unsafe extern "C" fn(u32) -> CuResult,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> CuResult,
    device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult,
    device_can_access_peer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult,
    primary_ctx_retain: unsafe extern "C" fn(*mut Handle, c_int) -> CuResult,
    primary_ctx_release: unsafe extern "C" fn(c_int) -> CuResult,
    ctx_set_current: unsafe extern "C" fn(Handle) -> CuResult,
    ctx_enable_peer_access: unsafe extern "C" fn(Handle, u32) -> CuResult,
    mem_alloc: unsafe extern "C" fn(*mut DevPtr, usize) -> CuResult,
    mem_free: unsafe extern "C" fn(DevPtr) -> CuResult,
    memset_d8: unsafe extern "C" fn(DevPtr, u8, usize) -> CuResult,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, DevPtr, usize) -> CuResult,
    mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> CuResult,
    mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    mem_host_get_device_pointer: unsafe extern "C" fn(*mut DevPtr, *mut c_void, u32) -> CuResult,
    stream_create: unsafe extern "C" fn(*mut Handle, u32) -> CuResult,
    stream_destroy: unsafe extern "C" fn(Handle) -> CuResult,
    stream_synchronize: unsafe extern "C" fn(Handle) -> CuResult,
    stream_wait_event: unsafe extern "C" fn(Handle, Handle, u32) -> CuResult,
    event_create: unsafe extern "C" fn(*mut Handle, u32) -> CuResult,
    event_record: unsafe extern "C" fn(Handle, Handle) -> CuResult,
    event_destroy: unsafe extern "C" fn(Handle) -> CuResult,
    memcpy_peer_async:
        unsafe extern "C" fn(DevPtr, Handle, DevPtr, Handle, usize, Handle) -> CuResult,
    module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> CuResult,
    module_unload: unsafe extern "C" fn(Handle) -> CuResult,
    #[allow(clippy::type_complexity)]
    launch_kernel: unsafe extern "C" fn(
        Handle,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    stream_wait_value32: unsafe extern "C" fn(Handle, DevPtr, u32, u32) -> CuResult,
    get_error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DISABLE_TIMING: u32 = 2;
const CU_MEMHOSTALLOC_PORTABLE: u32 = 1;
const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 2;
const CU_STREAM_WAIT_VALUE_GEQ: u32 = 0;
const CU_STREAM_WAIT_VALUE_FLUSH: u32 = 1 << 30;
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CuResult = 704;
const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_UNIFIED_ADDRESSING: c_int = 41;
const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;
const ATTR_CAN_FLUSH_REMOTE_WRITES: c_int = 98;

impl Cu {
    fn open() -> Result<Self> {
        let lib = open_library(&["libcuda.so.1".into(), "libcuda.so".into()])?;
        Ok(Self {
            init: sym!(lib, "cuInit"),
            device_get: sym!(lib, "cuDeviceGet"),
            device_get_count: sym!(lib, "cuDeviceGetCount"),
            device_get_attribute: sym!(lib, "cuDeviceGetAttribute"),
            device_can_access_peer: sym!(lib, "cuDeviceCanAccessPeer"),
            primary_ctx_retain: sym!(lib, "cuDevicePrimaryCtxRetain"),
            primary_ctx_release: sym!(lib, "cuDevicePrimaryCtxRelease_v2"),
            ctx_set_current: sym!(lib, "cuCtxSetCurrent"),
            ctx_enable_peer_access: sym!(lib, "cuCtxEnablePeerAccess"),
            mem_alloc: sym!(lib, "cuMemAlloc_v2"),
            mem_free: sym!(lib, "cuMemFree_v2"),
            memset_d8: sym!(lib, "cuMemsetD8_v2"),
            memcpy_dtoh: sym!(lib, "cuMemcpyDtoH_v2"),
            mem_host_alloc: sym!(lib, "cuMemHostAlloc"),
            mem_free_host: sym!(lib, "cuMemFreeHost"),
            mem_host_get_device_pointer: sym!(lib, "cuMemHostGetDevicePointer_v2"),
            stream_create: sym!(lib, "cuStreamCreate"),
            stream_destroy: sym!(lib, "cuStreamDestroy_v2"),
            stream_synchronize: sym!(lib, "cuStreamSynchronize"),
            stream_wait_event: sym!(lib, "cuStreamWaitEvent"),
            event_create: sym!(lib, "cuEventCreate"),
            event_record: sym!(lib, "cuEventRecord"),
            event_destroy: sym!(lib, "cuEventDestroy_v2"),
            memcpy_peer_async: sym!(lib, "cuMemcpyPeerAsync"),
            module_load_data: sym!(lib, "cuModuleLoadData"),
            module_get_function: sym!(lib, "cuModuleGetFunction"),
            module_unload: sym!(lib, "cuModuleUnload"),
            launch_kernel: sym!(lib, "cuLaunchKernel"),
            stream_wait_value32: sym!(lib, "cuStreamWaitValue32_v2"),
            get_error_string: sym!(lib, "cuGetErrorString"),
        })
    }

    fn check(&self, rc: CuResult, what: &str) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let mut text: *const c_char = ptr::null();
        unsafe { (self.get_error_string)(rc, &mut text) };
        let text = if text.is_null() {
            "unknown".into()
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        };
        bail!("{what}: CUDA driver error {rc} ({text})")
    }
}

// ---------------------------------------------------------------------------
// GPU state and plan executor.
// ---------------------------------------------------------------------------

struct Kernels {
    hop: Handle,
    poll: Handle,
    signal: Handle,
    push: Handle,
    gate: Handle,
    time: Handle,
    hog: Handle,
}

struct Device {
    ordinal: c_int,
    ctx: Handle,
    module: Handle,
    k: Kernels,
    side: Handle,
    hog: Handle,
    sms: u32,
    can_flush: bool,
    /// [channel] u64 flags, 128 bytes apart (flags of the channels this device receives).
    flags: DevPtr,
    /// [channel] u32 last-CTA counters, 128 bytes apart (channels this device sends).
    counters: DevPtr,
    /// [mismatch, violation, timeout, gate] u64.
    errors: DevPtr,
    /// t0, t1 (device 0 only).
    times: DevPtr,
    go: DevPtr,
}

struct Gpu {
    cu: Cu,
    devs: Vec<Device>,
    /// Landing buffer of each channel, on its destination.
    landing: [DevPtr; 4],
    /// Outbox of each channel, on its source.
    outbox: [DevPtr; 4],
    /// events[ch][0] on the source context, events[ch][1] on the destination.
    events: [[Handle; 2]; 4],
    go_host: *mut c_void,
    max_bytes: usize,
    timeout_ns: u64,
}

const FLAG_STRIDE: u64 = 128;
const BLOCK: u32 = 256;

impl Gpu {
    fn open(ordinals: [c_int; 2], max_bytes: usize, timeout_ns: u64) -> Result<Self> {
        // A lazily loaded kernel's first launch synchronizes its context
        // (F1 ordering test, 2026-12-06): behind a closed gate or a spinning
        // poller that would block the host. Load eagerly and warm every
        // kernel below before anything waits.
        if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
            std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
        }
        let cu = Cu::open()?;
        cu.check(unsafe { (cu.init)(0) }, "cuInit")?;
        let mut count = 0;
        cu.check(
            unsafe { (cu.device_get_count)(&mut count) },
            "cuDeviceGetCount",
        )?;
        ensure!(
            ordinals.iter().all(|&o| o < count),
            "need devices {ordinals:?}, {count} visible"
        );
        let mut handles = [0; 2];
        for (h, &o) in handles.iter_mut().zip(&ordinals) {
            cu.check(unsafe { (cu.device_get)(h, o) }, "cuDeviceGet")?;
        }
        for (a, b) in [(0, 1), (1, 0)] {
            let mut can = 0;
            cu.check(
                unsafe { (cu.device_can_access_peer)(&mut can, handles[a], handles[b]) },
                "cuDeviceCanAccessPeer",
            )?;
            ensure!(
                can == 1,
                "device {} cannot access device {} (no P2P)",
                ordinals[a],
                ordinals[b]
            );
        }
        let attr = |dev: c_int, a: c_int| -> Result<c_int> {
            let mut v = 0;
            cu.check(
                unsafe { (cu.device_get_attribute)(&mut v, a, dev) },
                "cuDeviceGetAttribute",
            )?;
            Ok(v)
        };
        let cc = attr(handles[0], ATTR_CC_MAJOR)? * 10 + attr(handles[0], ATTR_CC_MINOR)?;
        let ptx = Nvrtc::open()?.compile_cubin(cc as u32)?;
        let mut go_host: *mut c_void = ptr::null_mut();
        let mut devs = Vec::new();
        for (i, &o) in ordinals.iter().enumerate() {
            ensure!(
                attr(handles[i], ATTR_UNIFIED_ADDRESSING)? == 1,
                "device {o} lacks unified addressing"
            );
            let mut ctx: Handle = ptr::null_mut();
            cu.check(
                unsafe { (cu.primary_ctx_retain)(&mut ctx, handles[i]) },
                "cuDevicePrimaryCtxRetain",
            )?;
            cu.check(unsafe { (cu.ctx_set_current)(ctx) }, "cuCtxSetCurrent")?;
            if go_host.is_null() {
                cu.check(
                    unsafe {
                        (cu.mem_host_alloc)(
                            &mut go_host,
                            64,
                            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                        )
                    },
                    "cuMemHostAlloc",
                )?;
                unsafe { ptr::write_volatile(go_host as *mut u32, 0) };
            }
            let mut module: Handle = ptr::null_mut();
            cu.check(
                unsafe { (cu.module_load_data)(&mut module, ptx.as_ptr().cast()) },
                "cuModuleLoadData",
            )?;
            let function = |name: &str| -> Result<Handle> {
                let c = CString::new(name)?;
                let mut f: Handle = ptr::null_mut();
                cu.check(
                    unsafe { (cu.module_get_function)(&mut f, module, c.as_ptr()) },
                    name,
                )?;
                Ok(f)
            };
            let k = Kernels {
                hop: function("hop_kernel")?,
                poll: function("hop_poll")?,
                signal: function("hop_signal")?,
                push: function("hop_push")?,
                gate: function("hop_gate")?,
                time: function("hop_time")?,
                hog: function("hop_hog")?,
            };
            let mut side: Handle = ptr::null_mut();
            let mut hog: Handle = ptr::null_mut();
            cu.check(
                unsafe { (cu.stream_create)(&mut side, CU_STREAM_NON_BLOCKING) },
                "cuStreamCreate",
            )?;
            cu.check(
                unsafe { (cu.stream_create)(&mut hog, CU_STREAM_NON_BLOCKING) },
                "cuStreamCreate",
            )?;
            let alloc = |bytes: usize| -> Result<DevPtr> {
                let mut p = 0;
                cu.check(unsafe { (cu.mem_alloc)(&mut p, bytes) }, "cuMemAlloc")?;
                cu.check(unsafe { (cu.memset_d8)(p, 0, bytes) }, "cuMemsetD8")?;
                Ok(p)
            };
            let mut go: DevPtr = 0;
            cu.check(
                unsafe { (cu.mem_host_get_device_pointer)(&mut go, go_host, 0) },
                "cuMemHostGetDevicePointer",
            )?;
            devs.push(Device {
                ordinal: o,
                ctx,
                module,
                k,
                side,
                hog,
                sms: attr(handles[i], ATTR_MULTIPROCESSOR_COUNT)? as u32,
                can_flush: attr(handles[i], ATTR_CAN_FLUSH_REMOTE_WRITES)? == 1,
                flags: alloc(4 * FLAG_STRIDE as usize)?,
                counters: alloc(4 * FLAG_STRIDE as usize)?,
                errors: alloc(64)?,
                times: alloc(64)?,
                go,
            });
        }
        for (a, b) in [(0usize, 1usize), (1, 0)] {
            cu.check(
                unsafe { (cu.ctx_set_current)(devs[a].ctx) },
                "cuCtxSetCurrent",
            )?;
            let rc = unsafe { (cu.ctx_enable_peer_access)(devs[b].ctx, 0) };
            if rc != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                cu.check(rc, "cuCtxEnablePeerAccess")?;
            }
        }
        let mut gpu = Gpu {
            cu,
            devs,
            landing: [0; 4],
            outbox: [0; 4],
            events: [[ptr::null_mut(); 2]; 4],
            go_host,
            max_bytes,
            timeout_ns,
        };
        for (ch, &(src, dst)) in CHANNELS.iter().enumerate() {
            gpu.landing[ch] = gpu.alloc_on(dst, max_bytes)?;
            gpu.outbox[ch] = gpu.alloc_on(src, max_bytes)?;
            for (end, dev) in [src, dst].into_iter().enumerate() {
                gpu.set(dev)?;
                let mut e: Handle = ptr::null_mut();
                gpu.cu.check(
                    unsafe { (gpu.cu.event_create)(&mut e, CU_EVENT_DISABLE_TIMING) },
                    "cuEventCreate",
                )?;
                gpu.events[ch][end] = e;
            }
        }
        gpu.warm()?;
        gpu.sync_all()?;
        Ok(gpu)
    }

    /// Launch every kernel once per device with no-op arguments, then
    /// synchronize: no first launch can happen behind a gate or a poller.
    fn warm(&self) -> Result<()> {
        unsafe { ptr::write_volatile(self.go_host as *mut u32, 1) };
        for d in 0..2 {
            let dev = &self.devs[d];
            let scratch_flag = dev.flags + 3 * FLAG_STRIDE + 64;
            let scratch_counter = dev.counters + 3 * FLAG_STRIDE + 64;
            let (mut null, mut zero64, mut zero32, mut zero_int) = (0u64, 0u64, 0u32, 0 as c_int);
            let (mut flag, mut counter, mut errors) = (scratch_flag, scratch_counter, dev.errors);
            let mut timeout = self.timeout_ns;
            let mut hop: [*mut c_void; 15] = [
                (&mut null as *mut u64).cast(),
                (&mut zero64 as *mut u64).cast(),
                (&mut zero32 as *mut u32).cast(),
                (&mut zero32 as *mut u32).cast(),
                (&mut null as *mut u64).cast(),
                (&mut zero_int as *mut c_int).cast(),
                (&mut null as *mut u64).cast(),
                (&mut zero64 as *mut u64).cast(),
                (&mut zero32 as *mut u32).cast(),
                (&mut null as *mut u64).cast(),
                (&mut null as *mut u64).cast(),
                (&mut zero_int as *mut c_int).cast(),
                (&mut zero64 as *mut u64).cast(),
                (&mut timeout as *mut u64).cast(),
                (&mut errors as *mut u64).cast(),
            ];
            self.launch(d, dev.k.hop, 1, BLOCK, ptr::null_mut(), &mut hop)?;
            // flag (0) >= 0: returns at once.
            let mut poll: [*mut c_void; 4] = [
                (&mut flag as *mut u64).cast(),
                (&mut zero64 as *mut u64).cast(),
                (&mut timeout as *mut u64).cast(),
                (&mut errors as *mut u64).cast(),
            ];
            self.launch(d, dev.k.poll, 1, 32, ptr::null_mut(), &mut poll)?;
            let mut signal: [*mut c_void; 2] = [
                (&mut flag as *mut u64).cast(),
                (&mut zero64 as *mut u64).cast(),
            ];
            self.launch(d, dev.k.signal, 1, 1, ptr::null_mut(), &mut signal)?;
            let mut push: [*mut c_void; 6] = [
                (&mut null as *mut u64).cast(),
                (&mut null as *mut u64).cast(),
                (&mut zero32 as *mut u32).cast(),
                (&mut flag as *mut u64).cast(),
                (&mut counter as *mut u64).cast(),
                (&mut zero64 as *mut u64).cast(),
            ];
            self.launch(d, dev.k.push, 1, BLOCK, ptr::null_mut(), &mut push)?;
            let mut go = dev.go;
            let mut gate: [*mut c_void; 3] = [
                (&mut go as *mut u64).cast(),
                (&mut timeout as *mut u64).cast(),
                (&mut errors as *mut u64).cast(),
            ];
            self.launch(d, dev.k.gate, 1, 1, ptr::null_mut(), &mut gate)?;
            let mut times = dev.times;
            let mut time: [*mut c_void; 1] = [(&mut times as *mut u64).cast()];
            self.launch(d, dev.k.time, 1, 1, ptr::null_mut(), &mut time)?;
            let mut hog: [*mut c_void; 1] = [(&mut zero64 as *mut u64).cast()];
            self.launch(d, dev.k.hog, 1, BLOCK, dev.hog, &mut hog)?;
        }
        self.sync_all()?;
        let errors = self.take_errors()?;
        ensure!(errors == [0; 4], "warm-up reported errors {errors:?}");
        unsafe { ptr::write_volatile(self.go_host as *mut u32, 0) };
        Ok(())
    }

    fn set(&self, dev: usize) -> Result<()> {
        self.cu.check(
            unsafe { (self.cu.ctx_set_current)(self.devs[dev].ctx) },
            "cuCtxSetCurrent",
        )
    }

    fn alloc_on(&self, dev: usize, bytes: usize) -> Result<DevPtr> {
        self.set(dev)?;
        let mut p = 0;
        self.cu
            .check(unsafe { (self.cu.mem_alloc)(&mut p, bytes) }, "cuMemAlloc")?;
        self.cu
            .check(unsafe { (self.cu.memset_d8)(p, 0, bytes) }, "cuMemsetD8")?;
        Ok(p)
    }

    fn stream(&self, s: StreamId) -> Handle {
        match s {
            StreamId::Compute(_) => ptr::null_mut(), // the context's legacy stream
            StreamId::Side(d) => self.devs[d].side,
            StreamId::Fetch(_) | StreamId::Stage(_) => unreachable!("engine-model streams are never executed"),
        }
    }

    fn flag(&self, ch: usize) -> DevPtr {
        self.devs[CHANNELS[ch].1].flags + ch as u64 * FLAG_STRIDE
    }

    fn counter(&self, ch: usize) -> DevPtr {
        self.devs[CHANNELS[ch].0].counters + ch as u64 * FLAG_STRIDE
    }

    fn grid(&self, dev: usize, items: u64, per_thread: u64) -> u32 {
        let per_block = BLOCK as u64 * per_thread;
        (items.div_ceil(per_block).max(1)).min(2 * self.devs[dev].sms as u64) as u32
    }

    fn launch(
        &self,
        dev: usize,
        f: Handle,
        grid: u32,
        block: u32,
        stream: Handle,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        self.set(dev)?;
        let rc = unsafe {
            (self.cu.launch_kernel)(
                f,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.cu.check(rc, "cuLaunchKernel")
    }

    fn exec(&self, op: &Op, check_stride: u32) -> Result<()> {
        match *op {
            Op::Kernel {
                dev,
                input,
                output,
                delay_ns,
            } => {
                let mut in_ptr: DevPtr = 0;
                let mut in_seq: u64 = 0;
                let mut in_words: u32 = 0;
                let mut stride: u32 = check_stride;
                let mut in_flag: DevPtr = 0;
                let mut in_wait: c_int = 0;
                if let Some(i) = input {
                    ensure!(
                        CHANNELS[i.ch].1 == dev,
                        "input channel {} does not land on device {dev}",
                        i.ch
                    );
                    in_ptr = self.landing[i.ch];
                    in_seq = i.seq;
                    in_words = i.words;
                    in_flag = self.flag(i.ch);
                    in_wait = match i.wait {
                        Wait::None => 0,
                        Wait::Spin => 1,
                        Wait::Check => 2,
                    };
                }
                let mut out_ptr: DevPtr = 0;
                let mut out_seq: u64 = 0;
                let mut out_words: u32 = 0;
                let mut out_flag: DevPtr = 0;
                let mut out_counter: DevPtr = 0;
                let mut out_signal: c_int = 0;
                if let Some(o) = output {
                    ensure!(
                        CHANNELS[o.ch].0 == dev,
                        "output channel {} does not start on device {dev}",
                        o.ch
                    );
                    out_ptr = match o.target {
                        Target::Remote => self.landing[o.ch],
                        Target::Local => self.outbox[o.ch],
                    };
                    out_seq = o.seq;
                    out_words = o.words;
                    out_flag = self.flag(o.ch);
                    out_counter = self.counter(o.ch);
                    out_signal = match o.signal {
                        Signal::None => 0,
                        Signal::LastCta => 1,
                        Signal::FlagFirst => 2,
                    };
                }
                ensure!(
                    in_words as usize * 4 <= self.max_bytes
                        && out_words as usize * 4 <= self.max_bytes,
                    "payload above the landing capacity"
                );
                let mut delay = delay_ns;
                let mut timeout = self.timeout_ns;
                let mut errors = self.devs[dev].errors;
                let mut args: [*mut c_void; 15] = [
                    (&mut in_ptr as *mut DevPtr).cast(),
                    (&mut in_seq as *mut u64).cast(),
                    (&mut in_words as *mut u32).cast(),
                    (&mut stride as *mut u32).cast(),
                    (&mut in_flag as *mut DevPtr).cast(),
                    (&mut in_wait as *mut c_int).cast(),
                    (&mut out_ptr as *mut DevPtr).cast(),
                    (&mut out_seq as *mut u64).cast(),
                    (&mut out_words as *mut u32).cast(),
                    (&mut out_flag as *mut DevPtr).cast(),
                    (&mut out_counter as *mut DevPtr).cast(),
                    (&mut out_signal as *mut c_int).cast(),
                    (&mut delay as *mut u64).cast(),
                    (&mut timeout as *mut u64).cast(),
                    (&mut errors as *mut DevPtr).cast(),
                ];
                let items = in_words.max(out_words) as u64;
                let grid = self.grid(dev, items, 4);
                self.launch(
                    dev,
                    self.devs[dev].k.hop,
                    grid,
                    BLOCK,
                    ptr::null_mut(),
                    &mut args,
                )
            }
            Op::Record { stream, ev } => {
                self.set(stream.device())?;
                let e = self.events[ev.ch][usize::from(ev.dst)];
                self.cu.check(
                    unsafe { (self.cu.event_record)(e, self.stream(stream)) },
                    "cuEventRecord",
                )
            }
            Op::WaitEvent { stream, ev } => {
                self.set(stream.device())?;
                let e = self.events[ev.ch][usize::from(ev.dst)];
                self.cu.check(
                    unsafe { (self.cu.stream_wait_event)(self.stream(stream), e, 0) },
                    "cuStreamWaitEvent",
                )
            }
            Op::CopyPeer {
                stream, ch, words, ..
            } => {
                let (src, dst) = CHANNELS[ch];
                self.set(stream.device())?;
                let rc = unsafe {
                    (self.cu.memcpy_peer_async)(
                        self.landing[ch],
                        self.devs[dst].ctx,
                        self.outbox[ch],
                        self.devs[src].ctx,
                        words as usize * 4,
                        self.stream(stream),
                    )
                };
                self.cu.check(rc, "cuMemcpyPeerAsync")
            }
            Op::Poll { dev, ch, seq } => {
                let mut flag = self.flag(ch);
                let mut want = seq;
                let mut timeout = self.timeout_ns;
                let mut errors = self.devs[dev].errors;
                let mut args: [*mut c_void; 4] = [
                    (&mut flag as *mut DevPtr).cast(),
                    (&mut want as *mut u64).cast(),
                    (&mut timeout as *mut u64).cast(),
                    (&mut errors as *mut DevPtr).cast(),
                ];
                self.launch(
                    dev,
                    self.devs[dev].k.poll,
                    1,
                    32,
                    ptr::null_mut(),
                    &mut args,
                )
            }
            Op::WaitValue { dev, ch, seq } => {
                self.set(dev)?;
                let flags = CU_STREAM_WAIT_VALUE_GEQ
                    | if self.devs[dev].can_flush {
                        CU_STREAM_WAIT_VALUE_FLUSH
                    } else {
                        0
                    };
                // Low 32 bits of the little-endian u64 flag; GEQ is cyclic.
                let rc = unsafe {
                    (self.cu.stream_wait_value32)(ptr::null_mut(), self.flag(ch), seq as u32, flags)
                };
                self.cu.check(rc, "cuStreamWaitValue32")
            }
            Op::Signal { dev, ch, seq } => {
                let mut flag = self.flag(ch);
                let mut value = seq;
                let mut args: [*mut c_void; 2] = [
                    (&mut flag as *mut DevPtr).cast(),
                    (&mut value as *mut u64).cast(),
                ];
                self.launch(
                    dev,
                    self.devs[dev].k.signal,
                    1,
                    1,
                    ptr::null_mut(),
                    &mut args,
                )
            }
            Op::Push {
                stream,
                ch,
                seq,
                words,
            } => {
                ensure!(words % 4 == 0, "push payloads are whole 16-byte vectors");
                let dev = stream.device();
                let mut src = self.outbox[ch];
                let mut dst = self.landing[ch];
                let mut vecs = words / 4;
                let mut flag = self.flag(ch);
                let mut counter = self.counter(ch);
                let mut value = seq;
                let mut args: [*mut c_void; 6] = [
                    (&mut src as *mut DevPtr).cast(),
                    (&mut dst as *mut DevPtr).cast(),
                    (&mut vecs as *mut u32).cast(),
                    (&mut flag as *mut DevPtr).cast(),
                    (&mut counter as *mut DevPtr).cast(),
                    (&mut value as *mut u64).cast(),
                ];
                let grid = self.grid(dev, vecs as u64, 2);
                self.launch(
                    dev,
                    self.devs[dev].k.push,
                    grid,
                    BLOCK,
                    self.stream(stream),
                    &mut args,
                )
            }
            Op::Access { .. } => bail!("engine-model operations are never executed"),
        }
    }

    fn gate(&self) -> Result<()> {
        unsafe { ptr::write_volatile(self.go_host as *mut u32, 0) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        for d in 0..2 {
            let mut go = self.devs[d].go;
            let mut timeout: u64 = 10_000_000_000;
            let mut errors = self.devs[d].errors;
            let mut args: [*mut c_void; 3] = [
                (&mut go as *mut DevPtr).cast(),
                (&mut timeout as *mut u64).cast(),
                (&mut errors as *mut DevPtr).cast(),
            ];
            self.launch(d, self.devs[d].k.gate, 1, 1, ptr::null_mut(), &mut args)?;
        }
        Ok(())
    }

    fn open_gate(&self) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        unsafe { ptr::write_volatile(self.go_host as *mut u32, 1) };
    }

    fn time(&self, slot: u64) -> Result<()> {
        let mut p = self.devs[0].times + 8 * slot;
        let mut args: [*mut c_void; 1] = [(&mut p as *mut DevPtr).cast()];
        self.launch(0, self.devs[0].k.time, 1, 1, ptr::null_mut(), &mut args)
    }

    fn hog(&self, launches: usize, ns: u64) -> Result<()> {
        for d in 0..2 {
            for _ in 0..launches {
                let mut v = ns;
                let mut args: [*mut c_void; 1] = [(&mut v as *mut u64).cast()];
                self.launch(
                    d,
                    self.devs[d].k.hog,
                    2 * self.devs[d].sms,
                    BLOCK,
                    self.devs[d].hog,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    fn sync_all(&self) -> Result<()> {
        for d in 0..2 {
            self.set(d)?;
            for s in [ptr::null_mut(), self.devs[d].side, self.devs[d].hog] {
                self.cu.check(
                    unsafe { (self.cu.stream_synchronize)(s) },
                    "cuStreamSynchronize",
                )?;
            }
        }
        Ok(())
    }

    fn read_u64s(&self, dev: usize, p: DevPtr, n: usize) -> Result<Vec<u64>> {
        self.set(dev)?;
        let mut out = vec![0u64; n];
        self.cu.check(
            unsafe { (self.cu.memcpy_dtoh)(out.as_mut_ptr().cast(), p, n * 8) },
            "cuMemcpyDtoH",
        )?;
        Ok(out)
    }

    /// [mismatch, violation, timeout, gate] summed over both devices, then cleared.
    fn take_errors(&self) -> Result<[u64; 4]> {
        let mut total = [0u64; 4];
        for d in 0..2 {
            let e = self.read_u64s(d, self.devs[d].errors, 4)?;
            for (t, v) in total.iter_mut().zip(e) {
                *t += v;
            }
            self.cu.check(
                unsafe { (self.cu.memset_d8)(self.devs[d].errors, 0, 64) },
                "cuMemsetD8",
            )?;
        }
        Ok(total)
    }

    fn run(&self, ops: &[Op], check_stride: u32) -> Result<()> {
        for op in ops {
            self.exec(op, check_stride)?;
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.sync_all();
        for d in 0..self.devs.len() {
            let _ = self.set(d);
            let dev = &self.devs[d];
            unsafe {
                for p in [dev.flags, dev.counters, dev.errors, dev.times] {
                    (self.cu.mem_free)(p);
                }
                (self.cu.stream_destroy)(dev.side);
                (self.cu.stream_destroy)(dev.hog);
            }
        }
        for (ch, &(src, dst)) in CHANNELS.iter().enumerate() {
            unsafe {
                let _ = self.set(dst);
                (self.cu.mem_free)(self.landing[ch]);
                (self.cu.event_destroy)(self.events[ch][1]);
                let _ = self.set(src);
                (self.cu.mem_free)(self.outbox[ch]);
                (self.cu.event_destroy)(self.events[ch][0]);
            }
        }
        for d in 0..self.devs.len() {
            let _ = self.set(d);
            unsafe {
                (self.cu.module_unload)(self.devs[d].module);
            }
        }
        unsafe { (self.cu.mem_free_host)(self.go_host) };
        for dev in &self.devs {
            let mut h = 0;
            unsafe {
                (self.cu.device_get)(&mut h, dev.ordinal);
                (self.cu.primary_ctx_release)(h);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CPU tests (run by the default `cargo test`).
// ---------------------------------------------------------------------------

fn sample_plan(mode: Mode, chains: usize) -> Vec<Op> {
    let mut seqs = [0u64; 4];
    plan(mode, chains, 6, &mut seqs, |c, h| {
        (1024 * (1 + ((c + h) % 3) as u32), 0)
    })
}

#[test]
fn every_fused_and_reference_mode_is_race_and_deadlock_free_in_the_model() {
    for mode in Mode::TIMED {
        for chains in [1, 2] {
            let errors = check_plan(&sample_plan(mode, chains));
            assert!(
                errors.is_empty(),
                "{} with {chains} chain(s): {errors:#?}",
                mode.name()
            );
        }
    }
}

#[test]
fn the_model_sees_the_negative_controls_race() {
    for mode in Mode::NEGATIVE {
        let errors = check_plan(&sample_plan(mode, 1));
        assert!(
            errors.iter().any(|e| e.starts_with("Landing(")),
            "{}: the model must report an unordered landing access: {errors:#?}",
            mode.name()
        );
    }
}

#[test]
fn the_model_rejects_a_poller_enqueued_before_its_producer() {
    let mut seqs = [0u64; 4];
    let mut ops = plan(Mode::StoreFlagPoller, 1, 2, &mut seqs, |_, _| (256, 0));
    // Move the first poll in front of the kernel that publishes it.
    let poll = ops
        .iter()
        .position(|op| matches!(op, Op::Poll { .. }))
        .unwrap();
    let p = ops.remove(poll);
    ops.insert(0, p);
    let errors = check_plan(&ops);
    assert!(
        errors.iter().any(|e| e.contains("enqueued later")),
        "{errors:#?}"
    );
}

#[test]
fn the_model_rejects_an_unjoined_copy_and_a_missing_event() {
    // copy-event without the destination stream's wait on the copy: the
    // consumer reads the landing buffer unordered with the copy.
    let mut seqs = [0u64; 4];
    let mut ops = plan(Mode::CopyEvent, 1, 2, &mut seqs, |_, _| (256, 0));
    let wait = ops
        .iter()
        .position(|op| {
            matches!(
                op,
                Op::WaitEvent {
                    stream: StreamId::Compute(_),
                    ..
                }
            )
        })
        .unwrap();
    ops.remove(wait);
    assert!(check_plan(&ops).iter().any(|e| e.starts_with("Landing(")));
    // A wait on an event that was never recorded is reported, not ignored.
    let ops = vec![Op::WaitEvent {
        stream: StreamId::Compute(1),
        ev: Ev { ch: 0, dst: false },
    }];
    assert!(check_plan(&ops)
        .iter()
        .any(|e| e.contains("never recorded")));
}

#[test]
fn plan_alternates_devices_and_numbers_each_channel_monotonically() {
    let mut seqs = [0u64; 4];
    let ops = plan(Mode::StoreFlagPoller, 2, 4, &mut seqs, |_, _| (64, 0));
    assert_eq!(seqs, [2, 2, 2, 2]);
    let kernels: Vec<(usize, Option<In>, Option<Out>)> = ops
        .iter()
        .filter_map(|op| match *op {
            Op::Kernel {
                dev, input, output, ..
            } => Some((dev, input, output)),
            _ => None,
        })
        .collect();
    // 2 chains x 4 hops producers + 2 final consumers.
    assert_eq!(kernels.len(), 10);
    for (dev, input, output) in &kernels {
        if let Some(i) = input {
            assert_eq!(CHANNELS[i.ch].1, *dev);
        }
        if let Some(o) = output {
            assert_eq!(CHANNELS[o.ch].0, *dev);
        }
    }
    // Every chain ends where it started (even hop count).
    let finals: Vec<usize> = kernels
        .iter()
        .filter(|k| k.2.is_none())
        .map(|k| k.0)
        .collect();
    assert_eq!(finals, vec![0, 1]);
    // A second plan continues the sequence numbers.
    let more = plan(Mode::StoreFlagPoller, 1, 2, &mut seqs, |_, _| (64, 0));
    assert!(more
        .iter()
        .any(|op| matches!(op, Op::Poll { ch: 0, seq: 3, .. })));
}

#[test]
fn stamps_differ_between_sequence_numbers_and_words() {
    let a: Vec<u32> = (0..4096).map(|i| stamp(7, i)).collect();
    let b: Vec<u32> = (0..4096).map(|i| stamp(8, i)).collect();
    assert!(
        a.iter().zip(&b).all(|(x, y)| x != y),
        "consecutive sequences must differ in every word"
    );
    let mut sorted = a.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), a.len(), "words of one payload must differ");
}

#[test]
fn sizes_parse_and_validate() {
    assert_eq!(parse_sizes(None).unwrap(), DEFAULT_SIZES.to_vec());
    assert_eq!(parse_sizes(Some(" ")).unwrap(), DEFAULT_SIZES.to_vec());
    assert_eq!(parse_sizes(Some("16, 4096")).unwrap(), vec![16, 4096]);
    assert!(parse_sizes(Some("10")).is_err());
    assert!(parse_sizes(Some("x")).is_err());
    assert!(parse_sizes(Some("0")).is_err());
}

// ---------------------------------------------------------------------------
// The engine's protocol (stages 1, 2 and 3 as built: native/hop.cu,
// `ds_moe_peer_stage_fused`, `ds_moe_peer_collect_fused`,
// `ds_tp_project_fused`; and the direct producers of §10.13:
// `ds_moe_peer_stage_direct`, the `x_direct` TP input), model-checked with the
// same `check_plan`. Kept in sync with the engine: change both together.
// ---------------------------------------------------------------------------

/// Per link (owner `l` = device `l`, peer `1 - l`), the engine's channels:
/// staging (owner -> peer), TP input (owner -> peer), TP return (peer ->
/// owner), and the collect (peer -> owner). Event-path fallbacks of a hop
/// reuse the hop's channel number for their destination buffer, which
/// conflates `p->staging` / `p->routes` / the TP `Staging` buffers / the
/// pooled collect destination with the landing: conservative (more accesses
/// conflict), never weaker. `Outbox(staging)` stands for both the packed
/// routes and the arena MoE input `x` (written by the owner's router/expand
/// kernels every layer, read by the staging push or copy).
fn engine_channels(l: usize) -> (usize, usize, usize, usize) {
    (4 * l, 4 * l + 1, 4 * l + 2, 4 * l + 3)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EngineDefect {
    None,
    /// The peer's staging poller is not enqueued at all.
    NoStagingPoll,
    /// The owner's TP-return poller is not enqueued at all.
    NoReturnPoll,
    /// The staging poller is enqueued before the push.
    PollBeforePush,
    /// Stage 2: the owner's collect poller is not enqueued at all.
    NoCollectPoll,
    /// Stage 2: the collect poller is enqueued before the peer's push.
    CollectPollBeforePush,
    /// Stage 2: the collect push runs on a peer side stream forked before the
    /// late pass (not at the `done` position on the peer's legacy stream).
    CollectPushOffStream,
    /// Fetch hiding: the late pass without the fetch-stream join.
    LateWithoutFetchJoin,
    /// Stage 1/2: a fused layer without `hop::SideJoin`. Not a race in the
    /// model: the staging push publishes only after every CTA loaded its
    /// share of `x`, and the owner's legacy stream is ordered after that
    /// publish by the collect poller (fully fused) or by `done` (otherwise).
    /// The engine keeps the join anyway (belt and braces).
    NoSideJoin,
    /// Stage 2 misapplied: the `done` pairs skipped in a staging-fallback
    /// layer (the early-staging stage stream's read of `x` loses its join).
    SkipDoneOnFallback,
    /// Direct staging: the FFN-input producer's remote store issued on the
    /// owner's side stream (not in legacy-stream order after the previous
    /// layer's collect poller / `done`, nor before the signal).
    DirectStoreOffStream,
    /// Direct staging: the signal enqueued before the top-k kernel's remote
    /// store (the flag can publish before the routes land).
    SignalBeforeRouter,
}

/// `WW_HOP_FUSION_STAGING` (§10.13): `Push` (stage 1: side-stream push of
/// routes + x) or `Direct` (the top-k and FFN-input kernels store into the
/// landing on the owner's legacy stream; a one-thread signal publishes; a
/// layer whose `x` producer did not store pushes `x` alone on the side).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StagingPath {
    Push,
    Direct,
}

/// `WW_HOP_FUSION_TP_INPUT` (§10.13): `Push` (stage 3) or `Direct` (the q
/// norm stores `wq_b`'s input into the landing, a signal replaces the push;
/// `wo_b`'s input keeps the push).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TpInput {
    Push,
    Direct,
}

/// The fused TP return (`WW_HOP_FUSION_TP_RETURN`): `Push` (default, every
/// mode: the peer projects into its own buffer and pushes it) or `Direct`
/// (modes 3/4/7 opt-in: the projection stores into the owner's landing, a
/// one-thread signal kernel publishes; the model takes the kernel boundary
/// as ordering those stores, which is what stage 0 has to show).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TpReturn {
    Push,
    Direct,
}

/// The fused collect (`WW_HOP_FUSION_COLLECT`): `Push` (default: the peer's
/// passes write its own output, a push at the `done` position moves it and
/// publishes) or `Direct` (opt-in: the passes store into the owner's
/// landing, a signal kernel publishes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CollectPath {
    Push,
    Direct,
}

/// What one layer does (per-call decisions of the engine).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct LayerHops {
    /// Staging and TP fused (else the event path: rows above the bound).
    fused: bool,
    /// The collect fused (only behind a fused staging; else `done` + copy).
    collect: bool,
    /// The peer and the owner fetched experts (`WW_FETCH_SPLIT`: fetch
    /// stream, join, late pass).
    fetch: bool,
    /// A staging fallback uses `WW_EARLY_STAGING`'s stage stream (else the
    /// legacy copies on the peer's legacy stream).
    early: bool,
    /// Direct producers stored this layer's payload (`x` / `wq_b`'s input)
    /// into the landing. In a fused layer: `x` direct (else pushed); in a
    /// fallback layer: a speculative store the layer then does not use.
    direct_x: bool,
}

/// One decode step: `layers` layers, the first half owned by device 0 and the
/// rest by device 1 (layers 0-19 / 20-39 in the engine). Per layer: TP
/// `wq_b`, TP `wo_b`, then the MoE (router, staging, shared expert, fetches,
/// first passes, late passes, collect, finish, link ends) in the host order of
/// `forward_resident` / `moe::forward`.
fn engine_plan(
    layers: usize,
    seqs: &mut [u64; 8],
    hops: impl Fn(usize) -> LayerHops,
    defect: EngineDefect,
    ret: TpReturn,
    collect_path: CollectPath,
    staging: StagingPath,
    tp_input: TpInput,
) -> Vec<Op> {
    let mut ops = Vec::new();
    let ev = |ops: &mut Vec<Op>, stream, ch, dst| ops.push(Op::Record { stream, ev: Ev { ch, dst } });
    // Engine-only events (ids above the channels): per link `l` and kind.
    const READY: usize = 0;
    const DONE: usize = 1;
    const STAGE_FREE: usize = 2;
    const STAGE_SRC: usize = 3;
    const STAGE_DONE: usize = 4;
    const PEER_FORK: usize = 5;
    const PEER_JOIN: usize = 6;
    const OWNER_FORK: usize = 7;
    const OWNER_JOIN: usize = 8;
    const OFF_STREAM: usize = 9;
    let eid = |l: usize, kind: usize| Ev { ch: 100 + 16 * l + kind, dst: false };
    let record = |ops: &mut Vec<Op>, stream, e: Ev| ops.push(Op::Record { stream, ev: e });
    let wait = |ops: &mut Vec<Op>, stream, e: Ev| ops.push(Op::WaitEvent { stream, ev: e });
    let words = 64;
    let out = |ch, seq, target| Some(Out { ch, seq, words, target, signal: Signal::None });
    let inp = |ch, seq| Some(In { ch, seq, words, wait: Wait::None });
    for layer in 0..layers {
        let l = usize::from(layer >= layers / 2);
        let (o, p) = (l, 1 - l);
        let (st, tin, tret, col) = engine_channels(l);
        let h = hops(layer);
        assert!(!h.collect || h.fused, "the collect fuses only behind a fused staging");
        let fuse = h.fused;
        // TP wq_b and wo_b.
        for call in 0..2 {
            // The producer kernel (q norm / wo_a) writes the input on the owner.
            ops.push(Op::Kernel { dev: o, input: None, output: out(tin, 0, Target::Local), delay_ns: 0 });
            // `WW_HOP_FUSION_TP_INPUT=direct`: the q norm (wq_b only) also
            // stores into the peer's TP-input landing, in its own kernel on the
            // owner's legacy stream (fallback layers: a speculative store).
            let tin_direct = tp_input == TpInput::Direct && call == 0 && (fuse || h.direct_x);
            if tin_direct {
                ops.push(Op::Access {
                    stream: StreamId::Compute(o),
                    reads: [None, None],
                    writes: [Some(Buf::Landing(tin))],
                    label: "q norm remote store",
                });
            }
            if fuse {
                seqs[tin] += 1;
                if tin_direct {
                    ops.push(Op::Signal { dev: o, ch: tin, seq: seqs[tin] });
                } else {
                    ops.push(Op::Push { stream: StreamId::Compute(o), ch: tin, seq: seqs[tin], words });
                }
                ops.push(Op::Poll { dev: p, ch: tin, seq: seqs[tin] });
                seqs[tret] += 1;
                if ret == TpReturn::Direct {
                    // The peer's half stores straight into the owner's return landing.
                    ops.push(Op::Kernel { dev: p, input: inp(tin, seqs[tin]), output: out(tret, 0, Target::Remote), delay_ns: 0 });
                    ops.push(Op::Signal { dev: p, ch: tret, seq: seqs[tret] });
                } else {
                    // The peer's half into its own `peer_parts`, then pushed.
                    ops.push(Op::Kernel { dev: p, input: inp(tin, seqs[tin]), output: out(tret, 0, Target::Local), delay_ns: 0 });
                    ops.push(Op::Push { stream: StreamId::Compute(p), ch: tret, seq: seqs[tret], words });
                }
                ops.push(Op::Kernel { dev: o, input: None, output: None, delay_ns: 0 }); // own half
                if defect != EngineDefect::NoReturnPoll {
                    ops.push(Op::Poll { dev: o, ch: tret, seq: seqs[tret] });
                }
                ops.push(Op::Kernel { dev: o, input: inp(tret, seqs[tret]), output: None, delay_ns: 0 }); // interleave_split
            } else {
                // ds_tp_project: owner.done -> peer transfer stream copies ->
                // input_ready -> peer; peer.done -> owner transfer copies ->
                // output_ready -> owner.
                ev(&mut ops, StreamId::Compute(o), tin, false);
                ops.push(Op::WaitEvent { stream: StreamId::Side(p), ev: Ev { ch: tin, dst: false } });
                ops.push(Op::CopyPeer { stream: StreamId::Side(p), ch: tin, seq: 0, words });
                ev(&mut ops, StreamId::Side(p), tin, true);
                ops.push(Op::WaitEvent { stream: StreamId::Compute(p), ev: Ev { ch: tin, dst: true } });
                ops.push(Op::Kernel { dev: p, input: inp(tin, 0), output: out(tret, 0, Target::Local), delay_ns: 0 });
                ev(&mut ops, StreamId::Compute(p), tret, false);
                ops.push(Op::WaitEvent { stream: StreamId::Side(o), ev: Ev { ch: tret, dst: false } });
                ops.push(Op::CopyPeer { stream: StreamId::Side(o), ch: tret, seq: 0, words });
                ev(&mut ops, StreamId::Side(o), tret, true);
                ops.push(Op::Kernel { dev: o, input: None, output: None, delay_ns: 0 }); // own half
                ops.push(Op::WaitEvent { stream: StreamId::Compute(o), ev: Ev { ch: tret, dst: true } });
                ops.push(Op::Kernel { dev: o, input: inp(tret, 0), output: None, delay_ns: 0 }); // interleave
            }
        }
        // MoE entry. The expand/router kernels write x and the packed routes.
        ops.push(Op::Kernel { dev: o, input: None, output: out(st, 0, Target::Local), delay_ns: 0 });
        let direct = staging == StagingPath::Direct;
        // Direct staging: the FFN-input kernel (expand_prepare) stores `x`
        // into the landing too (a fused layer with a matching record, or a
        // speculative store in a layer that then falls back).
        let x_stored = direct && h.direct_x;
        if x_stored {
            ops.push(Op::Access {
                stream: if defect == EngineDefect::DirectStoreOffStream {
                    StreamId::Side(o)
                } else {
                    StreamId::Compute(o)
                },
                reads: [None, None],
                writes: [Some(Buf::Landing(st))],
                label: "x producer remote store",
            });
        }
        if fuse && direct {
            seqs[st] += 1;
            let poll = Op::Poll { dev: p, ch: st, seq: seqs[st] };
            if defect == EngineDefect::PollBeforePush {
                ops.push(poll);
            }
            let router = Op::Access {
                stream: StreamId::Compute(o),
                reads: [None, None],
                writes: [Some(Buf::Landing(st))],
                label: "top-k remote store",
            };
            let signal_first = defect == EngineDefect::SignalBeforeRouter && x_stored;
            if !signal_first {
                ops.push(router);
            }
            if x_stored {
                // One-thread signal on the owner's legacy stream: no side stream.
                ops.push(Op::Signal { dev: o, ch: st, seq: seqs[st] });
            } else {
                // `x` not stored by its producer: the x push alone, on the side.
                ev(&mut ops, StreamId::Compute(o), st, false);
                ops.push(Op::WaitEvent { stream: StreamId::Side(o), ev: Ev { ch: st, dst: false } });
                ops.push(Op::Push { stream: StreamId::Side(o), ch: st, seq: seqs[st], words });
                ev(&mut ops, StreamId::Side(o), st, true);
            }
            if signal_first {
                ops.push(router);
            }
            if !matches!(defect, EngineDefect::NoStagingPoll | EngineDefect::PollBeforePush) {
                ops.push(poll);
            }
        } else if fuse {
            // ds_moe_peer_open records nothing; the push forks off the owner's
            // legacy stream onto its hop side stream.
            seqs[st] += 1;
            let poll = Op::Poll { dev: p, ch: st, seq: seqs[st] };
            if defect == EngineDefect::PollBeforePush {
                ops.push(poll);
            }
            ev(&mut ops, StreamId::Compute(o), st, false);
            ops.push(Op::WaitEvent { stream: StreamId::Side(o), ev: Ev { ch: st, dst: false } });
            ops.push(Op::Push { stream: StreamId::Side(o), ch: st, seq: seqs[st], words });
            ev(&mut ops, StreamId::Side(o), st, true);
            if !matches!(defect, EngineDefect::NoStagingPoll | EngineDefect::PollBeforePush) {
                ops.push(poll);
            }
        } else {
            // Event path: `ready` (the outer and inner begin).
            record(&mut ops, StreamId::Compute(o), eid(l, READY));
            wait(&mut ops, StreamId::Compute(p), eid(l, READY));
            if h.early {
                // WW_EARLY_STAGING: the copies on the link's peer stage stream.
                record(&mut ops, StreamId::Compute(p), eid(l, STAGE_FREE));
                wait(&mut ops, StreamId::Stage(p), eid(l, STAGE_FREE));
                record(&mut ops, StreamId::Compute(o), eid(l, STAGE_SRC));
                wait(&mut ops, StreamId::Stage(p), eid(l, STAGE_SRC));
                ops.push(Op::CopyPeer { stream: StreamId::Stage(p), ch: st, seq: 0, words });
                record(&mut ops, StreamId::Stage(p), eid(l, STAGE_DONE));
                wait(&mut ops, StreamId::Compute(p), eid(l, STAGE_DONE));
            } else {
                ops.push(Op::CopyPeer { stream: StreamId::Compute(p), ch: st, seq: 0, words });
            }
        }
        ops.push(Op::Kernel { dev: o, input: None, output: None, delay_ns: 0 }); // shared expert
        // Acquires: fetch-stream copies into slots, forked off each legacy stream.
        if h.fetch {
            for (dev, fork) in [(o, OWNER_FORK), (p, PEER_FORK)] {
                record(&mut ops, StreamId::Compute(dev), eid(l, fork));
                wait(&mut ops, StreamId::Fetch(dev), eid(l, fork));
                ops.push(Op::Access {
                    stream: StreamId::Fetch(dev),
                    reads: [None, None],
                    writes: [Some(Buf::Slot(dev))],
                    label: "expert fetch",
                });
            }
        }
        // Where the peer's passes put their rows: its own output (push / event
        // path) or the owner's collect landing (direct).
        let peer_out = if h.collect && collect_path == CollectPath::Direct { Buf::Landing(col) } else { Buf::Outbox(col) };
        // First passes (resident experts): the owner's, then the peer's, which
        // reads the staged routes/x and writes its rows.
        ops.push(Op::Kernel { dev: o, input: None, output: None, delay_ns: 0 });
        ops.push(Op::Access {
            stream: StreamId::Compute(p),
            reads: [Some(Buf::Landing(st)), None],
            writes: [Some(peer_out)],
            label: "peer first pass",
        });
        if h.collect && defect == EngineDefect::CollectPushOffStream {
            record(&mut ops, StreamId::Compute(p), eid(l, OFF_STREAM));
        }
        // Late passes behind the fetch-stream joins.
        if h.fetch {
            for (dev, join) in [(o, OWNER_JOIN), (p, PEER_JOIN)] {
                if defect != EngineDefect::LateWithoutFetchJoin {
                    record(&mut ops, StreamId::Fetch(dev), eid(l, join));
                    wait(&mut ops, StreamId::Compute(dev), eid(l, join));
                }
                ops.push(Op::Access {
                    stream: StreamId::Compute(dev),
                    reads: [Some(Buf::Slot(dev)), (dev == p).then_some(Buf::Landing(st))],
                    writes: [(dev == p).then_some(peer_out)],
                    label: "late pass",
                });
            }
        }
        // Collect, at the position of the explicit `ds_moe_peer_end`.
        if h.collect {
            seqs[col] += 1;
            let poll = Op::Poll { dev: o, ch: col, seq: seqs[col] };
            if defect == EngineDefect::CollectPollBeforePush {
                ops.push(poll);
            }
            match collect_path {
                CollectPath::Push if defect == EngineDefect::CollectPushOffStream => {
                    wait(&mut ops, StreamId::Side(p), eid(l, OFF_STREAM));
                    ops.push(Op::Push { stream: StreamId::Side(p), ch: col, seq: seqs[col], words });
                }
                CollectPath::Push => {
                    ops.push(Op::Push { stream: StreamId::Compute(p), ch: col, seq: seqs[col], words });
                }
                CollectPath::Direct => ops.push(Op::Signal { dev: p, ch: col, seq: seqs[col] }),
            }
            if !matches!(defect, EngineDefect::NoCollectPoll | EngineDefect::CollectPollBeforePush) {
                ops.push(poll);
            }
            ops.push(Op::Kernel { dev: o, input: inp(col, seqs[col]), output: None, delay_ns: 0 }); // scatter
        } else {
            record(&mut ops, StreamId::Compute(p), eid(l, DONE));
            wait(&mut ops, StreamId::Compute(o), eid(l, DONE));
            ops.push(Op::CopyPeer { stream: StreamId::Compute(o), ch: col, seq: 0, words });
            ops.push(Op::Kernel { dev: o, input: inp(col, 0), output: None, delay_ns: 0 }); // scatter
        }
        // The inner link's drop (`done` unless fully fused), finish, the side
        // join, then the outer link's drop (`done` unless fully fused).
        let skip_done = h.collect || (defect == EngineDefect::SkipDoneOnFallback && !fuse);
        if !skip_done {
            record(&mut ops, StreamId::Compute(p), eid(l, DONE));
            wait(&mut ops, StreamId::Compute(o), eid(l, DONE));
        }
        ops.push(Op::Kernel { dev: o, input: None, output: None, delay_ns: 0 }); // finish
        let side_push = fuse && !(staging == StagingPath::Direct && h.direct_x);
        if side_push && defect != EngineDefect::NoSideJoin {
            // hop::SideJoin: the owner's legacy stream waits the push (none in
            // a direct layer: nothing ran on the side stream).
            ops.push(Op::WaitEvent { stream: StreamId::Compute(o), ev: Ev { ch: st, dst: true } });
        }
        if !skip_done {
            record(&mut ops, StreamId::Compute(p), eid(l, DONE));
            wait(&mut ops, StreamId::Compute(o), eid(l, DONE));
        }
        if defect == EngineDefect::SkipDoneOnFallback && !fuse && !h.collect {
            // The skipped explicit end too: nothing joins the peer this layer.
            ops.retain(|op| !matches!(op, Op::WaitEvent { ev, .. } if *ev == eid(l, DONE)));
        }
    }
    ops
}

/// The step patterns the engine can produce (per-call decisions).
fn engine_patterns() -> Vec<(&'static str, Box<dyn Fn(usize) -> LayerHops>)> {
    let all = |fused, collect, fetch, early, direct_x| move |_: usize| LayerHops { fused, collect, fetch, early, direct_x };
    vec![
        ("all fused", Box::new(all(true, true, false, true, true))),
        ("all fused + fetch split", Box::new(all(true, true, true, true, true))),
        ("all fused, x pushed (no producer record)", Box::new(all(true, true, true, true, false))),
        ("staging/tp fused, collect event path", Box::new(all(true, false, true, true, true))),
        ("all event path (early staging)", Box::new(all(false, false, true, true, false))),
        ("all event path (legacy copies)", Box::new(all(false, false, false, false, false))),
        // Producers stored speculatively, then every layer fell back.
        ("all event path after speculative stores", Box::new(all(false, false, true, true, true))),
        (
            "mixed",
            Box::new(|l: usize| LayerHops {
                fused: l % 3 != 1,
                collect: l % 3 != 1 && (l % 3 == 0 || l % 5 == 2),
                fetch: l % 2 == 0,
                early: l % 4 != 3,
                direct_x: l % 2 == 1 || l % 7 == 0,
            }),
        ),
    ]
}

#[test]
fn engine_protocol_is_race_and_deadlock_free_in_the_model() {
    for (ret, path, staging, tp_input) in engine_variants() {
        for (name, hops) in engine_patterns() {
            let mut seqs = [0u64; 8];
            // Two steps with continuing sequence numbers.
            for _ in 0..2 {
                let ops = engine_plan(10, &mut seqs, &hops, EngineDefect::None, ret, path, staging, tp_input);
                let errors = check_plan(&ops);
                assert!(errors.is_empty(), "{name}, {ret:?}, {path:?}, {staging:?}, {tp_input:?}: {errors:#?}");
                if staging == StagingPath::Direct {
                    // Direct staging: no staging push (and nothing on the
                    // owners' side streams) in a layer whose x was stored.
                    let all_direct = (0..10).all(|l| hops(l).fused && hops(l).direct_x);
                    if all_direct {
                        assert!(
                            !ops.iter().any(|op| matches!(op, Op::Push { stream: StreamId::Side(_), .. })
                                || matches!(op, Op::Record { stream: StreamId::Side(_), .. })
                                || matches!(op, Op::WaitEvent { stream: StreamId::Side(_), .. })),
                            "{name}: a direct staging step uses no side stream"
                        );
                        let staging_pushes = ops
                            .iter()
                            .filter(|op| matches!(op, Op::Push { ch, .. } if ch % 4 == 0))
                            .count();
                        assert_eq!(staging_pushes, 0, "{name}: no staging push");
                    }
                }
                if tp_input == TpInput::Direct {
                    // `wq_b`'s input is signalled, `wo_b`'s pushed: one TP-input
                    // push and one TP-input signal per fused layer.
                    let fused_layers = (0..10).filter(|&l| hops(l).fused).count();
                    let tin_pushes = ops.iter().filter(|op| matches!(op, Op::Push { ch, .. } if ch % 4 == 1)).count();
                    let tin_signals = ops.iter().filter(|op| matches!(op, Op::Signal { ch, .. } if ch % 4 == 1)).count();
                    assert!(tin_pushes == fused_layers && tin_signals == fused_layers, "{name}");
                }
                // Fully fused layers record no `done` (no event id 101/117).
                let fully: usize = (0..10).filter(|&l| hops(l).collect).count();
                if fully == 10 {
                    assert!(
                        !ops.iter().any(|op| matches!(op, Op::Record { ev, .. } if ev.ch >= 100 && (ev.ch - 100) % 16 == 1)),
                        "{name}: a fully fused step must record no `done`"
                    );
                }
            }
            for l in 0..2 {
                let (st, tin, tret, col) = engine_channels(l);
                let fused_layers: u64 = (0..10).filter(|&x| usize::from(x >= 5) == l && hops(x).fused).count() as u64;
                let collect_layers: u64 =
                    (0..10).filter(|&x| usize::from(x >= 5) == l && hops(x).collect).count() as u64;
                assert_eq!(seqs[st], 2 * fused_layers, "{name} {seqs:?}");
                assert!(seqs[tin] == 2 * seqs[st] && seqs[tret] == seqs[tin], "{name} {seqs:?}");
                assert_eq!(seqs[col], 2 * collect_layers, "{name} {seqs:?}");
            }
        }
    }
}

/// Every protocol variant the flags can select: TP return x collect path x
/// staging producer x TP-input producer.
fn engine_variants() -> Vec<(TpReturn, CollectPath, StagingPath, TpInput)> {
    let mut v = Vec::new();
    for ret in [TpReturn::Push, TpReturn::Direct] {
        for path in [CollectPath::Push, CollectPath::Direct] {
            for staging in [StagingPath::Push, StagingPath::Direct] {
                for tp_input in [TpInput::Push, TpInput::Direct] {
                    v.push((ret, path, staging, tp_input));
                }
            }
        }
    }
    v
}

#[test]
fn the_model_catches_engine_protocol_defects() {
    let fused = |_: usize| LayerHops { fused: true, collect: true, fetch: true, early: true, direct_x: true };
    let fallback = |_: usize| LayerHops { fused: false, collect: false, fetch: true, early: true, direct_x: false };
    let staging_only = |_: usize| LayerHops { fused: true, collect: false, fetch: true, early: true, direct_x: true };
    let cases: [(EngineDefect, &str, &dyn Fn(usize) -> LayerHops); 9] = [
        (EngineDefect::NoStagingPoll, "Landing(", &staging_only),
        (EngineDefect::NoReturnPoll, "Landing(", &staging_only),
        (EngineDefect::PollBeforePush, "enqueued later", &staging_only),
        (EngineDefect::NoStagingPoll, "Landing(", &fused),
        (EngineDefect::NoCollectPoll, "Landing(", &fused),
        (EngineDefect::CollectPollBeforePush, "enqueued later", &fused),
        (EngineDefect::LateWithoutFetchJoin, "Slot(", &fused),
        // Skipping `done` where the collect was not fused: the owner's copy
        // reads the peer's rows unordered.
        (EngineDefect::SkipDoneOnFallback, "Outbox(", &fallback),
        (EngineDefect::PollBeforePush, "enqueued later", &fused),
    ];
    for (defect, expect, hops) in cases {
        for (ret, path, staging, tp_input) in engine_variants() {
            let mut seqs = [0u64; 8];
            let errors = check_plan(&engine_plan(4, &mut seqs, hops, defect, ret, path, staging, tp_input));
            assert!(
                errors.iter().any(|e| e.contains(expect)),
                "{defect:?} {ret:?} {path:?} {staging:?} {tp_input:?}: {errors:#?}"
            );
        }
    }
    // Direct staging defects: the x producer's remote store off the owner's
    // legacy stream, and the signal before the top-k's remote store, both
    // race the landing (with and without a fused collect).
    for defect in [EngineDefect::DirectStoreOffStream, EngineDefect::SignalBeforeRouter] {
        for hops in [&fused as &dyn Fn(usize) -> LayerHops, &staging_only] {
            for (ret, path, _, tp_input) in engine_variants() {
                let mut seqs = [0u64; 8];
                let errors =
                    check_plan(&engine_plan(4, &mut seqs, hops, defect, ret, path, StagingPath::Direct, tp_input));
                assert!(errors.iter().any(|e| e.contains("Landing(")), "{defect:?}: {errors:#?}");
                // The same defect flag is inert on the push path.
                let mut seqs = [0u64; 8];
                let clean =
                    check_plan(&engine_plan(4, &mut seqs, hops, defect, ret, path, StagingPath::Push, tp_input));
                assert!(clean.is_empty(), "{defect:?} push: {clean:#?}");
            }
        }
    }
    // The collect push off the peer's legacy stream (forked before the late
    // pass) races the late pass's rows.
    let mut seqs = [0u64; 8];
    let errors = check_plan(&engine_plan(
        4,
        &mut seqs,
        fused,
        EngineDefect::CollectPushOffStream,
        TpReturn::Push,
        CollectPath::Push,
        StagingPath::Push,
        TpInput::Push,
    ));
    assert!(errors.iter().any(|e| e.contains("Outbox(") && e.contains("late pass")), "{errors:#?}");
    // A missing SideJoin is covered by the hop chain (collect poller) in a
    // fully fused layer and by `done` otherwise: redundant in the model, kept
    // in the engine.
    for hops in [&fused as &dyn Fn(usize) -> LayerHops, &staging_only] {
        let mut seqs = [0u64; 8];
        let errors = check_plan(&engine_plan(
            4,
            &mut seqs,
            hops,
            EngineDefect::NoSideJoin,
            TpReturn::Push,
            CollectPath::Push,
            StagingPath::Push,
            TpInput::Push,
        ));
        assert!(errors.is_empty(), "{errors:#?}");
    }
}

/// Compiles the kernels with NVRTC when the library is present (it needs no
/// GPU). Skips with a note when NVRTC cannot be opened.
#[test]
fn kernels_compile_with_nvrtc() {
    let nvrtc = match Nvrtc::open() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    let ptx = nvrtc
        .compile_kernels(120)
        .expect("kernels compile for compute_120");
    let text = String::from_utf8_lossy(&ptx);
    for name in [
        "hop_kernel",
        "hop_poll",
        "hop_signal",
        "hop_push",
        "hop_gate",
        "hop_time",
        "hop_hog",
    ] {
        assert!(
            text.contains(&format!(".entry {name}")),
            "missing entry {name}"
        );
    }
    assert!(
        text.contains("ld.acquire.sys"),
        "the poller must use a system-scope acquire load"
    );
    assert!(
        text.contains("st.release.sys"),
        "the publisher must use a system-scope release store"
    );
}

// ---------------------------------------------------------------------------
// GPU test.
// ---------------------------------------------------------------------------

struct Row {
    mode: Mode,
    bytes: usize,
    per_hop_us: f64,
    samples: Vec<f64>,
    errors: [u64; 4],
}

#[test]
#[ignore = "requires two peer-capable GPUs (WW_TEST_DEVICE, WW_TEST_PEER); see the file header"]
fn cuda_hop_fusion_stage0_latency_and_ordering() -> Result<()> {
    let ordinals: [c_int; 2] = [
        env_usize("WW_TEST_DEVICE", 0)? as c_int,
        env_usize("WW_TEST_PEER", 1)? as c_int,
    ];
    ensure!(
        ordinals[0] != ordinals[1],
        "test requires different devices"
    );
    let sizes = parse_sizes(ww_env::var("WW_HOP_STAGE0_SIZES").ok().as_deref())?;
    let rounds = env_usize("WW_HOP_STAGE0_ROUNDS", 64)?.max(1);
    let batches = env_usize("WW_HOP_STAGE0_BATCHES", 5)?.max(1);
    let stress_hops = env_usize("WW_HOP_STAGE0_STRESS_HOPS", 512)?.max(2) & !1;
    let timeout_ns = env_usize("WW_HOP_STAGE0_TIMEOUT_MS", 2000)? as u64 * 1_000_000;
    let check_stride = env_usize("WW_HOP_STAGE0_CHECK_STRIDE", 32)?.max(1) as u32;
    let max_bytes = *sizes.iter().max().unwrap();
    let gpu = Gpu::open(ordinals, max_bytes, timeout_ns)?;
    eprintln!(
        "devices {:?}: SMs {} / {}, CAN_FLUSH_REMOTE_WRITES {} / {}, P2P both ways, landing {} bytes per channel",
        ordinals, gpu.devs[0].sms, gpu.devs[1].sms, gpu.devs[0].can_flush, gpu.devs[1].can_flush, max_bytes
    );
    let mut seqs = [0u64; 4];

    // 1. Latency: one chain, `rounds` round trips per batch, queued behind a
    //    gate, timed on device 0 between two globaltimer stamps.
    let mut rows: Vec<Row> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for mode in Mode::TIMED {
        for &bytes in &sizes {
            let words = (bytes / 4) as u32;
            let mut samples = Vec::new();
            let mut errors = [0u64; 4];
            for batch in 0..=batches {
                let ops = plan(mode, 1, 2 * rounds, &mut seqs, |_, _| (words, 0));
                debug_assert!(check_plan(&ops).is_empty());
                gpu.gate()?;
                gpu.time(0)?;
                gpu.run(&ops, check_stride)?;
                gpu.time(1)?;
                gpu.open_gate();
                gpu.sync_all()?;
                let t = gpu.read_u64s(0, gpu.devs[0].times, 2)?;
                errors = gpu.take_errors()?;
                if errors != [0; 4] {
                    // A gate timeout means the host blocked while queueing:
                    // lower WW_HOP_STAGE0_ROUNDS.
                    failures.push(format!(
                        "{} at {bytes} B, batch {batch}: mismatches {}, violations {}, timeouts {}, gate timeouts {}",
                        mode.name(),
                        errors[0],
                        errors[1],
                        errors[2],
                        errors[3]
                    ));
                    break;
                }
                if batch > 0 {
                    samples.push(t[1].wrapping_sub(t[0]) as f64 / 1e3 / (2 * rounds) as f64);
                }
            }
            let per_hop_us = if samples.is_empty() {
                f64::NAN
            } else {
                median(&mut samples.clone())
            };
            rows.push(Row {
                mode,
                bytes,
                per_hop_us,
                samples,
                errors,
            });
        }
    }

    // 2. Ordering stress: two chains (both directions in flight), random
    //    sizes up to 1 MiB and producer delays up to 20 us, every word
    //    checked, SM hogs on side streams of both devices.
    let small: Vec<usize> = sizes.iter().copied().filter(|&b| b <= 1 << 20).collect();
    let small = if small.is_empty() {
        vec![sizes[0]]
    } else {
        small
    };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut stress = Vec::new();
    let stress_modes =
        [Mode::CopyEvent, Mode::StoreEvent]
            .into_iter()
            .chain(Mode::TIMED.into_iter().filter(|m| {
                m.signal() == Signal::LastCta
                    || matches!(
                        m,
                        Mode::StoreSignalKernel | Mode::PushFlagPoller | Mode::PushSideFlagPoller
                    )
            }));
    for mode in stress_modes {
        let ops = plan(mode, 2, stress_hops, &mut seqs, |_, _| {
            let bytes = small[(rng.next() % small.len() as u64) as usize];
            ((bytes / 4) as u32, rng.next() % 20_000)
        });
        ensure!(
            check_plan(&ops).is_empty(),
            "{}: stress plan fails the model",
            mode.name()
        );
        gpu.hog(40, 250_000)?;
        gpu.run(&ops, 1)?;
        gpu.sync_all()?;
        let errors = gpu.take_errors()?;
        stress.push((mode, errors));
        if errors != [0; 4] {
            failures.push(format!(
                "ordering stress {}: mismatches {}, violations {}, timeouts {}",
                mode.name(),
                errors[0],
                errors[1],
                errors[2]
            ));
        }
    }

    // 3. Negative controls: the harness must see stale payloads.
    let mut negatives = Vec::new();
    for mode in Mode::NEGATIVE {
        let words = (sizes
            .iter()
            .copied()
            .find(|&b| b >= 160 << 10)
            .unwrap_or(max_bytes)
            / 4) as u32;
        let ops = plan(mode, 1, 32, &mut seqs, |_, _| (words, 50_000));
        gpu.run(&ops, 1)?;
        gpu.sync_all()?;
        let errors = gpu.take_errors()?;
        negatives.push((mode, errors));
        if errors[0] == 0 {
            failures.push(format!(
                "negative control {} saw no stale data: the harness is blind (errors {errors:?})",
                mode.name()
            ));
        }
    }

    // Report.
    let base = |bytes: usize| {
        rows.iter()
            .find(|r| r.mode == Mode::CopyEvent && r.bytes == bytes)
            .map(|r| r.per_hop_us)
    };
    let mut table = String::from("\nper-hop latency, us (median of batches; one hop = producer kernel -> consumer kernel on the other GPU)\n");
    table += &format!("{:<24}", "mode");
    for &b in &sizes {
        table += &format!("{:>12}", format!("{} KiB", b >> 10));
    }
    table += "\n";
    for mode in Mode::TIMED {
        table += &format!("{:<24}", mode.name());
        for &b in &sizes {
            let r = rows
                .iter()
                .find(|r| r.mode == mode && r.bytes == b)
                .unwrap();
            let delta = base(b).map(|c| r.per_hop_us - c).unwrap_or(0.0);
            table += &format!("{:>12}", format!("{:.2} ({:+.1})", r.per_hop_us, delta));
        }
        table += "\n";
    }
    table += "(in brackets: difference to copy-event)\n";
    for (mode, e) in &stress {
        table += &format!("stress {:<24} errors {e:?}\n", mode.name());
    }
    for (mode, e) in &negatives {
        table += &format!(
            "negative {:<22} stale words seen {} (must be > 0)\n",
            mode.name(),
            e[0]
        );
    }
    eprintln!("{table}");
    if let Ok(path) = ww_env::var("WW_HOP_STAGE0_JSON") {
        let mut out = String::new();
        for r in &rows {
            out += &format!(
                "{{\"kind\":\"latency\",\"mode\":\"{}\",\"bytes\":{},\"per_hop_us\":{},\"samples\":{:?},\"errors\":{:?}}}\n",
                r.mode.name(),
                r.bytes,
                if r.per_hop_us.is_finite() { format!("{:.3}", r.per_hop_us) } else { "null".into() },
                r.samples,
                r.errors
            );
        }
        for (mode, e) in &stress {
            out += &format!(
                "{{\"kind\":\"stress\",\"mode\":\"{}\",\"errors\":{:?}}}\n",
                mode.name(),
                e
            );
        }
        for (mode, e) in &negatives {
            out += &format!(
                "{{\"kind\":\"negative\",\"mode\":\"{}\",\"errors\":{:?}}}\n",
                mode.name(),
                e
            );
        }
        out += &format!(
            "{{\"kind\":\"device\",\"can_flush_remote_writes\":[{},{}],\"sms\":[{},{}]}}\n",
            gpu.devs[0].can_flush, gpu.devs[1].can_flush, gpu.devs[0].sms, gpu.devs[1].sms
        );
        std::fs::write(&path, out).with_context(|| format!("writing {path}"))?;
    }
    ensure!(
        failures.is_empty(),
        "stage 0 failed:\n{}",
        failures.join("\n")
    );
    Ok(())
}
