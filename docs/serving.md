# Serving the engine

How the engine serves requests: the prefix cache, concurrency, live KV offload and the context limit. Read it to size a deployment or to understand an over-limit error.

## Run

- Setup, the `ww` Compose function and the image build: [setup](setup.md).
- Operation (stop, logs, `/health`, `/metrics`, `/admin/flags`, upgrade): [operate](operate.md).
- Every variable, flag, route and Compose profile: [CONFIGURATION.md](../CONFIGURATION.md).
- Overlays of earlier releases: [Compose profiles](../deploy/profiles/README.md).

Both on-disk KV tiers live in `WW_HOST_PREFIX_DIR` (mounted at `/prefix`): the prefix snapshots ([prefix tier](glossary.md#prefix-tier)) and the live swap (`live/`).

- The directory is shared by every image. Since 2026-12-13 the snapshot key carries the prompt-path epoch and the prompt-numerics flags, so a new image or a flag change simply misses old snapshots (one cold prefill each) instead of restoring them wrongly. The key does not cover the engine build.
- Wipe the `*.kv` files only after a rollback to an image older than that epoch, or to free disk ([key contents and procedure](operate.md#prefix-tier-and-live-swap)).
- The benchmark harness keeps a separate tier per image id instead ([harness](../benchmarks/harness/README.md)).

## Prefix caching and API

The native prefix cache saves target attention state and the [drafter](glossary.md#drafter)'s last 128 positions at completed prefill boundaries:

- Keys cover the token prefix, attention layout and numerical settings, checkpoint files and tokenizer. Draft sidecars also bind to the drafter weights.
- Entries carry checksums, disk writes use atomic renames, and the store bounds RAM and disk independently.
- A request can restore a shared prefix after a tool call or a process restart. The engine evaluates the suffix and generates the new completion.
- Set both cache budgets to 0 to disable persistence and cross-request memoization.

The worker serves up to **six concurrent text requests of 524,288 tokens each**, for **3,145,728 total context positions**:

- Input and generated output share each request's window. Each request has independent sliding-window KV, compressed KV, drafter state and sampling.
- At full size the six sets of compressed target KV and sliding windows occupy 3,252 MiB on the first inference GPU and 2,178 MiB on the second.
- Drafter windows, index buffers, activations, model weights and expert slots use additional VRAM.
- The 6 GiB RAM prefix tier can hold the last prefill checkpoint for six full-window requests.
  - At 524,096 cached positions, their six target images and drafter sidecars total 5.27 GiB.
  - The disk prefix tier holds another 64 GiB.

Scheduling:

- The scheduler advances each GPU-resident runnable prompt by up to 64 input tokens per round and batches ready requests for drafting and target verification. A small request can start decoding while another is ingesting a long prompt.
- At the default settings, up to 32 requests can participate in rotation and another 32 can wait in the bounded intake queue. A full intake queue returns HTTP 429.
- The `/metrics` endpoint (behind the API key when one is set) exposes resident, waiting and suspended requests, processed GPU positions, and successful six-request target passes.

### Live KV offload

When another runnable client needs a GPU slot, the worker:

1. saves one request's committed target KV and learned drafter state;
2. keeps that request's sampler, token history, stream and pending output alive;
3. releases the GPU buffers and lets the waiting client advance.

On the next turn the suspended request resumes at the same token position. With six or fewer runnable clients the worker can serve each on a resident slot.

The backing store:

- places each image in RAM if space is available, then uses an anonymous file on the NVMe drive mounted at `/prefix/live`;
- checks disk writeback before releasing the GPU state and verifies the checksum on restore;
- releases the backing space on completion and cancellation.

These files belong to ongoing connections and disappear when their owner exits. Reusable prompt snapshots survive a service restart in the separate prefix cache.

The live tiers use the original LMCache budgets of **48 GiB RAM and 128 GiB disk**.

- **Combined limits:** with the separate prefix tier budgets, the combined payload limits are 54 GiB RAM and 192 GiB disk.
- **Image size:** a full 524,288-position suspended target image is about 900 MiB, plus drafter state.
- **Other host memory:** GPU staging, live token histories and the operating system's reclaimable file cache use additional host memory.
- **Full tiers:** if both live tiers fill, resident requests can finish and release their slots.
- **Counters:** the `swap` object in `/metrics` reports charged/peak bytes, reads, writes and failures for the two tiers; `rotations` and `resumes` count successful slot changes.

The HTTP API (Anthropic Messages, OpenAI Chat Completions and Responses, DeepSeek-compatible paths, model ids, auth, limits, client recipes) is documented in [API.md](../API.md).

### Requests at the context limit

The server tokenizes the fully rendered request, including role markers, tool definitions and reasoning instructions. The **524,288 positions** include the prompt and generated tokens. Context validation runs before model admission and before a streaming response starts.

| Request | Result |
|---|---|
| 524,287 input, 1 requested output | HTTP 200, one output token fits |
| 524,287 input, 2 requested output | HTTP 200, output capped at one token |
| 524,288 or more input | HTTP 400 with the rendered length and the maximum usable generation prompt of 524,287 |
| Explicit output budget greater than 524,288 | HTTP 400 with the requested budget and available room |
| Native `POST /v1/messages/count_tokens` with 524,289 input | HTTP 200 with the full count, zero inference admissions |

For a valid prompt, the native service caps an otherwise valid output budget at the remaining room, preserving the original serving recipe's behaviour.

- When it caps the budget, it sends `x-ww-effective-max-tokens` and either `x-ww-requested-max-tokens` or `x-ww-default-max-tokens` (plus the deprecated `x-ds4-*` twins for one release cycle; [API.md](../API.md#response-headers)).
- LiteLLM delivered the capped output and usage but omitted those custom response headers in the tested routes.

| API | Over-limit error |
|---|---|
| OpenAI chat and LiteLLM Responses | `error.code=context_length_exceeded` |
| Anthropic Messages | `invalid_request_error`, with the measured length in the message |

- Stock LiteLLM v1.109.0 converted the symbolic OpenAI code to `"400"`. The local proxy image preserves the code so Codex recognizes the error.
- On the workstation, all 12 rejected cases returned HTTP 400 before streaming and produced zero native admissions, batch steps, prefix reuse or swaps. All 10 valid cases returned one generated token.

[Direct and proxy boundary checks](../benchmarks/results/clients/context-limits-live.jsonl) · [Installed Codex classification](../benchmarks/results/clients/codex-context-classification.json) · [Release tests](../benchmarks/results/context/test-context-release.txt)

Related resources:

- [Model pack](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000).
- [LiteLLM patch](../integrations/litellm-context-errors/): the optional patch that preserves oversized-request errors for Codex.
- [Archived prototype](https://github.com/theogravity/white-whale/tree/archive/vllm-engram-prototype): the earlier Engram prototype, archived separately.
