<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/own-output-r5 (1c04c9d0 on origin/main 75bf8657). Both round 5 rules are correct as built. Rule 2 (Preparing counter): the SeqCst ordering argument holds (tokio 1.54 try_recv waits out an in-progress send), the handler never blocks on the queue (try_reserve), every exit path drops the guard, the check runs before the first and every later step of own-output and tool replays alike; no deadlock, no starvation of foreground work. The uncounted body-read gap measured 0.2-0.6 ms (loopback) and 0.6-0.95 ms (Docker bridge, LiteLLM's path) for a 2.4 MB body (~400k tokens of JSON); the 32 MiB body limit reads in 3-4.5 ms: well under one replay step (~100-170 ms), so it can only fail the waits gate for an arrival landing in that window before a step decision. One fix (4c2644ab on review/own-output-r5-fixes): own_output.yields was counted with WW_IDLE_OWN_OUTPUT=0 too (production's tool replays share the idle slot), which made the flag-off /metrics publish an own_output block; now counted only with the flag on. Flag-off cost otherwise: one metrics-mutex lock and two SeqCst RMWs per generation request; tool replays now also defer to a preparing request (intended, note §14.2). Rule 1 detection is token level on the engine's own output, so the same on every wire. Open, not blocking: (F2) a thinking-off conversation can no longer be proven (every re-send is neutral), so own-output never replays it with FIRST=0 although its replay would hit for any client; (F3) the mixed gate "no own_output_wait_ms > 0" also fails on a request that arrives while a step is already in flight, which the bounded-step rule allows: score only waits whose step started after the arrival. Cargo 695 + 6 + 14 OK on the fix.
link: turn-ttft-floor-and-own-output-2026-12-11.md
-->
# Review: own-output round 5 (`feature/own-output-r5`), 2026-12-13

Independent CPU-only review of `feature/own-output-r5` for whoever runs [plan §8](../../benchmarks/harness/plans/turn-ttft-round2.md#8-round-5-separate-session-after-its-build) or merges the branch. Design: [note §14](turn-ttft-floor-and-own-output-2026-12-11.md#14-round-5-built-branch-featureown-output-r5-2026-12-12-cpu-only).

## 1. Verdict and branches

**MERGE-with-fixes.** One small fix is pushed. No finding blocks the GPU session.

| Branch | Commit | Content |
|---|---|---|
| `feature/own-output-r5` | `1c04c9d0` | reviewed (base `origin/main` `75bf8657`) |
| `review/own-output-r5-fixes` | `4c2644ab` | fix F1 + test, on the feature branch |
| `review/own-output-r5` | this note | |

Tests on `4c2644ab` (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): 695 unit (694 + the new one), 6 + 14 integration, all pass. Python not re-run (no Python change).

## 2. Findings

| # | Severity | Where | Finding | Action |
|---|---|---|---|---|
| F1 | low, fixed | `src/own_output.rs` `replay_yielded`; `stats()` | `yields` was counted with `WW_IDLE_OWN_OUTPUT=0`: production's tool replays (`WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768`) share the idle slot, so they yield too, and any nonzero counter makes `stats()` publish the `own_output` block. Flag-off `/metrics` (production, plan arm W) would grow that block | counted only when `replay_mode() != Off` (`yield_counted`), test `yields_are_counted_only_with_own_output_on`; note §14.2 counter line updated |
| F2 | medium, open | `src/model.rs` `record_prediction` → `reasoned`; `Conversations::admit` | A **thinking-off** prediction is never `reasoned`, so every exact re-send of a thinking-off conversation is neutral and the conversation stays `unknown` forever (the prompt proof needs a reasoning too). With `FIRST=0` own-output never replays thinking-off sessions (`deepseek-chat`, `thinking: disabled`, `reasoning_effort: none`, omp thinking off), although such a replay hits for every client: there is no reasoning to drop. Round 4 proved them at the first re-send | not a gate in plan §8. Follow-up: make a non-reasoned prediction eligible without proof (both client kinds re-send it identically), keep proof for reasoned ones. Until then, document "thinking-off sessions get no own-output reuse" |
| F3 | medium, plan | plan §8 "Mixed" gate | "No `own_output_wait_ms` > 0" also fails when client 1's request arrives while client 2's step is **already in flight**: round 5 does not and cannot prevent that wait (bounded-step rule; a cold step cannot be abandoned). Session R passed it only because steps were rare. `replay_wait` cannot tell the two cases apart (a step started after the arrival yields the full step as wait) | score waits by cause: fail only when the step started after the request's arrival (log or compare the `own-output replay` step start with the request's `started_at`); an in-flight wait <= one step is the accepted cost |
| F4 | low, note | `src/chat.rs` `blank_reasoning_as_empty` vs `virtual_next` | A whitespace-only reasoning is `reasoned` but every client's re-send renders it empty, so an exact client's re-send **misses** (not neutral): one miss on a proven conversation (`MISS_LIMIT` tolerates it). Pre-existing since round 3 | none now; a later round can strip a whitespace-only reasoning from the prediction too |
| F5 | nit | `src/api.rs:714` | `preparing.enter()` takes the `metrics` mutex on every generation request only to reach the `Arc`; holding the `Preparing` in `ServerState` would avoid it | optional |

## 3. (a) Flag-off invariance

- **Handler cost** (`src/api.rs:714`, every generation request, flag on or off): one `metrics` mutex lock (already taken later by the same handler when `WW_METRICS_REQUESTS` is on), one `Arc` clone and one `SeqCst` `fetch_add`; at queue time one `fetch_sub` and the `Arc` drop. A plain `AtomicUsize` in its own `Arc`: the only contention is between concurrent handlers on one cache line, tens of ns. No measurable cost. `count_tokens` is excluded (`!count`).
- **Scheduler** (`src/api/scheduler.rs:780-816`): the check runs only in the idle branch and only when `engine.idle_pending()`. With no idle work: one extra branch, nothing else.
- **Behaviour change with the flag off:** tool replays (`Work::Tool`, same `IdleSlot`) now also defer while a request is being prepared, and `try_recv` once more before each tool step. Both only admit a foreground request earlier; a tool replay is dropped at any admission as before. Intended (note §14.2, and correct: idle work should never sit in front of an arrival). Its counter was the only visible change (F1, fixed).

## 4. (b) Rule 1 per wire

`reasoned(rendering, prompt_len)` reads the engine's own tokens: the prompt ends in `<think>` and the first generated token is not `</think>`. It is wire-independent because every wire renders through `chat.rs` `render_with`, where thinking on ends the generation prompt in `<｜Assistant｜><think>` and thinking off in `</think>`.

| Case | `reasoned` | Re-send by exact client | Re-send by Codex-like client |
|---|---|---|---|
| OpenAI `reasoning_content`, DeepSeek route `reasoning`, Anthropic `thinking`, Responses summary; reasoning then answer or tool calls | yes | match: proof | miss |
| `</think>` first (session R `udx2`), tool call or text after it | no | match: neutral | match: neutral |
| Length stop inside the reasoning (>= 1 token; `virtual_next` appends `</think>`) | yes | match: proof | miss |
| No output (only `</think>` appended) | no | neutral | neutral |
| Thinking off (any wire) | no | neutral (F2) | neutral |
| Whitespace-only reasoning | yes | miss (F4) | miss |
| No tools, thinking on | no prediction (`history_keeps_output`: the template drops the reasoning) | – | – |

**Can a Codex-like client (never returns reasoning) still be proven?** Not with `FIRST=0`: a re-send of a reasoned turn always misses (the reasoning is missing), an empty-reasoning re-send is neutral, the prompt proof needs a re-sent reasoning in a tool-call turn (`resent_reasoning_in_tool_turn`: false for Codex and for Responses `encrypted_content` only, tested in `chat.rs`), and `Mismatches` only replays after `proven`. With `FIRST=1` it gets its first-turn replay, as documented. A Responses client that re-sends summaries is treated as exact (hinted), and its first checked re-send decides.

A hinted conversation keeps replaying through neutral re-sends (`eligible`: `Unknown` + hinted), so a run of empty-reasoning turns extends the hint credit; it ends at the first reasoned re-send. Acceptable (the hint requires a re-sent reasoning in the history, which Codex never shows).

## 5. (c) Rule 2 race

**Ordering argument: holds.** Handler: `fetch_add` (I, SeqCst) → `slot.send` (S; the permit came from `try_reserve`, so S never blocks) → guard drop `fetch_sub` (D, SeqCst). Scheduler: `load` (L, SeqCst) → when 0, `try_recv` (R).
- D after L in the counter's modification order: L reads >= 1, the scheduler yields.
- D before L: L reads D or a later RMW (RMWs continue D's release sequence), so D synchronizes with L and S happens-before R. tokio 1.54's `try_recv` waits out a concurrent in-progress send instead of returning `Empty` (the `Busy` case), so R finds the job.
- Every exit drops the guard: 429 (encoders, queue full), bad request, tokenizer worker failure, Responses overflow stream, a cancelled handler future (client gone), a panic. A stuck count is impossible short of a handler blocked forever, and the encoders semaphore bounds the count.

**No deadlock.** The handler never waits on the scheduler while counted (`try_reserve` + permit `send` are non-blocking; the guard drops before `recv.await` / the SSE body). The scheduler waits on `jobs.recv()`, `flags.woken()` or a 1 ms tick, never on the counter alone.

**Coverage.** The check sits directly before `engine.idle_tool_step()`, after the 200 ms tool-replay delay, so it applies to the first step of a replay (own-output replays start without delay) and to every later step, own-output and tool replays alike. After a received job the loop admits it before any step (`waiting` non-empty skips the idle branch).

**Starvation.** Under continuous arrivals replays wait (1 ms ticks): fine, they are idle work. Foreground work is never deferred: the yield runs only with no active and no waiting session.

**Uncounted body-read gap** (headers parsed, `RequestId.at` = the `own_output_wait_ms` origin, until the handler's `enter`): the axum `Bytes` extractor reads the body after the headers. Measured on this host (socket server timing header end → last body byte, 5 sends each):

| Path | Body | Gap |
|---|---|---|
| loopback | 2.4 MB (~400k-token prompt as JSON) | 0.16-0.56 ms |
| loopback | 38 MB (above the 32 MiB limit) | 3.2-4.4 ms |
| Docker bridge → `host.docker.internal` (LiteLLM's path; `python:3.12-slim` client) | 2.4 MB | 0.60-0.95 ms |

LiteLLM serialises the body before sending (no streaming body), and curl's `Expect: 100-continue` for > 1 MB bodies is answered by hyper as soon as the extractor polls the body (one loopback round trip). A replay step runs ~100-170 ms (session R: 576 rows, 161 ms wait). The gap causes a wait only when a request's headers land within ~1 ms before a step decision: at most ~1 % of arrivals that coincide with stepping, and the wait is then one step, the same as an in-flight wait. It cannot affect the first step (it is decided at the previous response's finish, before the client can send). Not worth counting earlier (it would need a middleware increment for every route).

## 6. (d) Counters, docs, plan

- `resends_neutral` and `yields` are in `Stats` and the note; `resend_checked(Check)` keeps `matched` / `mismatched` / `neutral` disjoint. Tests cover the Codex-like (one and two empty turns), exact (empty first, empty in the middle), hinted-through-neutral and the round 4 reasoned-proof cases, and the scheduler preemption with a control arm (deterministic: the hook enters the counter inside step 1).
- **Plan §8** (~1.5 h, 3 boots) is sufficient for the two failed gates and the identity, with two changes: score the mixed gate by wait cause (F3), and expect `yields` on E only (W reports none after F1). Optional, ~5 min: one thinking-off exact-client step on E (e.g. `ud1` with thinking disabled) to record F2's `replays_started` = 0 and `resends_neutral` > 0 explicitly, so the limitation is measured, not inferred.
