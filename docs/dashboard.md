# Live engine dashboard (`white-whale top`)

`white-whale top` is a terminal dashboard for a running White Whale engine. It polls `GET /metrics` (plus `nvidia-smi`)
once per interval. It shows throughput, requests, caches, GPU state, every counter with its rate, and the runtime
flags on nine pages ([Two audiences](#two-audiences), [Pages](#pages)):

- a plain-language overview for users;
- a one-screen summary for engine tuners;
- seven detail pages.

- Part of the engine binary, so every image has it. It touches no GPU, CUDA context or model: it runs beside a
  serving engine, from the image without one, or on another machine. The binary still loads the CUDA runtime
  libraries it links (bundled in the `source` image; the host-built image needs the host toolkit mounted, as compose does).
- `ww-top` is the same program as a standalone, CUDA-free binary (`ww-top/`, a library plus a thin `ww-top` bin):
  `ww-top [flags]` = `white-whale top [flags]`, same flags, defaults and output.
- Read-only: it sends `GET /metrics`, `GET /v1/models` (once per connection) and two fallbacks for older engines:
  `GET /health` (no key; skipped while the engine is unreachable) only when `/metrics` has no `health` block, and
  `GET /admin/flags` only when `/metrics` has no `runtime_flags` block.
  It never generates load.

## Run

| Where | Command |
|---|---|
| Inside the running engine container | `docker exec -it white-whale white-whale top` |
| Same, through compose (from this checkout) | `docker compose -f compose.yml -f deploy/profiles/tp2-prefill.yml exec white-whale white-whale top` |
| From the image, without the engine container | `docker run --rm -it --network host -e WW_API_KEY white-whale:latest top` (host-built image: add `-v /usr/local/cuda:/usr/local/cuda:ro`; GPU panel: add `--gpus all`) |
| From the host with a host build | `white-whale top --base http://127.0.0.1:8001` (`target/release/white-whale`) |
| Standalone, no CUDA on the machine | `cargo install --path ww-top`, then `ww-top` (or `cargo run -p ww-top -- --base URL` from the checkout) |
| One JSON snapshot (scripts, no terminal needed) | `white-whale top --json` (`docker exec white-whale white-whale top --json`) |
| One frame as plain text | `white-whale top --screen 150x50` (any page: add `--page N`) |
| Record a CSV time series | `white-whale top --log /tmp/ww-top.csv` (TUI) or `white-whale top --json --log f.csv` (one row) |
| Tests (CPU only) | `cargo test -p ww-top`; the engine side: `tests/engine_top.rs` in the root `cargo test` |

Inside the engine container no flag is needed:

| Setting | How `white-whale top` finds it in the container |
|---|---|
| Engine URL | Read from the `white-whale serve` process in the same container ([details](#engine-url-inside-the-container)). |
| Key | The container has it as `LITELLM_MASTER_KEY` (compose maps `WW_API_KEY` to it), the second name of the key order below. |
| GPUs | The NVIDIA runtime renumbers the container's cards from 0 (`NVIDIA_VISIBLE_DEVICES=${WW_GPUS}`), so `top` shows every visible GPU instead of the host default `1,2`. |
| No `nvidia-smi` | Without `nvidia-smi` on `PATH` (an image run without the NVIDIA runtime) the GPU panel is off, as with `--no-gpu`. |
| No terminal | `docker exec` without `-it` (or a pipe): `top` prints one `--screen` frame (`$COLUMNS`x`$LINES`, else 120x40) and a note on stderr instead of starting the live view. `--json` never needs a terminal. |

#### Engine URL inside the container

- Compose passes the port as `serve --port ${WW_PORT:-8001}`, not as a variable.
- So `top` reads it from the `white-whale serve` process in the same container (`/proc/<pid>/cmdline`, only inside a
  container).
- `WW_BASE` / `WW_PORT` in the environment still win.
- `network_mode: host`, so `127.0.0.1` reaches it.

`docker run <image> top` and `docker run <image> white-whale top` are the same: the image's `ENTRYPOINT` is the binary,
which drops its own name when it arrives as the first argument. Engine flags placed before `top` (`white-whale --model-dir X top`)
are accepted and ignored.

## Flags

The setup variables are the same ones the harness and compose use (CONFIGURATION.md, "Binary CLI flags"); the retired `DS4_` spellings are not read.

| Flag | Default | Notes |
|---|---|---|
| `--base URL` | `$WW_BASE`, else `http://127.0.0.1:<port>`: `$WW_PORT`, else (inside a container) the `--port` of the `white-whale serve` process there, else `8001` | Trailing `/` dropped. |
| `--api-key KEY` | first non-empty of `$WW_API_KEY`, `$LITELLM_MASTER_KEY`, `$DSV41_API_KEY`; then the same names in `$WW_ENV_FILE`, else in the file `deploy/.env` names in its `WW_ENV_FILE` line and in `deploy/.env` | Same order as `tools/ww_env.py api_key()`. `--api-key ""` sends no header (an open engine). `--api-key env:NAME` or `file:PATH` reads the key from a variable or a file's first line; a literal key is visible in the process list. The header shows only where the key came from. |
| `--interval S` | `1` | 0.1 to 60 s. `+`/`-` change it live (0.25 to 60 s). |
| `--gpus LIST` | every visible GPU inside a container with an NVIDIA device subset, else `$WW_GPUS`, else `1,2` | Passed to `nvidia-smi -i`: indices or UUIDs. |
| `--no-gpu` | off; on when `nvidia-smi` is not on `PATH` | Skips `nvidia-smi` (other machines, containers without the tool). |
| `--json` | off | Two samples one interval apart, prints the snapshot document, exits 0 (1 when the engine was not reachable). |
| `--screen COLSxROWS` | off; the default without a terminal | Same two samples, prints one rendered frame of the `--page` page as text (no colour codes), exits. |
| `--page N[a-c]` or `--page NAME[/SUB]` | the `--mode` start page | Page shown first in the live view, or printed by `--screen`: 1–9 as in [Pages](#pages), a subpage by letter (`4b`, `6c`) or by name (`steps/speculation`, `memory/expert`; prefixes are enough). |
| `--mode user\|tuner` | `user` | Start item only ([Two audiences](#two-audiences)): `user` starts on page 1, `tuner` on page 2. The tree, the keys and the footer are the same in both. |
| `--no-color` | off; on when `$NO_COLOR` is set and not empty | No colours; bold and reverse video stay, the text is the same ([Colours](#colours)). |
| `--whale braille\|ascii` | `braille` | The page-1 header whale: a Braille silhouette, or the text whale for fonts without Braille ([frames](#overview-page-1)). |
| `--no-animation` | off; on when `$WW_TOP_NO_ANIMATION` is set and not `0` | Keeps the page-1 header whale on its first frame. It is also still without colour, while paused and in `--screen` frames. |
| `--log FILE` | off | Appends one CSV row per sample; writes the header when the file is empty. GPU columns follow the GPU list of the first row. |

Times on screen (page 9 events, last sample, last error) are local (`TZ`, else `/etc/localtime`; the offset is in the events title and next to "last sample"); `--json`, the `--log` CSV and snapshot file names keep UTC unix ms.

## Keys

Design rule (2026-12-12): **everything works with the four arrow keys, `Enter`, `Tab`, `Esc` and plain letters /
digits.** An iPad keyboard (and many compact ones) has no `PgUp` / `PgDn` / `Home` / `End`, so no action depends on
them; they stay bound as optional extras that only duplicate a letter key (`tests/pages.rs`
`optional_page_keys_only_duplicate_letter_keys` greps the key map for this).

One key map on every page, with no focus or mode: `←` / `→` move between places, `↑` / `↓` move the content. The `?`
overlay lists the same keys under the [stop sequence](#navigation).

| Key | Action |
|---|---|
| `←` / `→` | Previous / next stop of the [flat sequence](#navigation): pages and their sections in sidebar order, opened at once; wraps from Errors to Overview and back |
| `Tab` / `Shift-Tab` | Same as `→` / `←` |
| `1`–`9` | Jump to a page, at its first stop (`4` opens `4a Speculation`) |
| `↑` / `↓`, `j` / `k` | Scroll the content one row (hold to repeat); on the requests page, move the selected row. Never changes the stop |
| `Shift` + `↑` / `↓`, `[` / `]` | Scroll one screen (`Shift` + arrows when the terminal reports `Shift`; `[` / `]` always work) |
| `g` / `G` | Content top / bottom |
| `Enter` | Requests page: open / close the selected request's details over the content area. Nothing elsewhere |
| Mouse wheel | Scroll the content, 3 rows a notch (mouse capture is on: hold `Shift` to select text in most terminals) |
| `/` | Counters and flags pages: filter by substring (case-insensitive); `Enter` keeps it |
| `Esc` | Clear the filter (counters, flags); close the request details or the `?` overlay. It never quits |
| `s`, `S` | Save the snapshot document as `ww-top-snapshot-<unix_ms>.json` in the working directory |
| `o` | Requests page: cycle the sort (newest, context, tok/s, TTFT, phase, id) |
| `h` / `l`, `Shift` or `Ctrl` + `←` / `→` | Requests page: scroll the columns sideways (the `id` column stays). `h` / `l` work everywhere; `Ctrl` is for terminals that do not report `Shift` with the arrows |
| `r` | Reset rate baselines: `avg/s` and the time series restart from the current sample |
| `p`, space | Pause polling; resuming restarts the rate baseline (the gap would read as one long interval) |
| `+` / `-` | Double / halve the refresh interval (how often `/metrics` is polled), shown as `refresh 1.0 s (+/-)` |
| `?` | Help overlay: the stops in walk order with each one's `--page` address, then the keys (on page 2 the page's terms instead). `Esc` or `?` closes it |
| `q`, `Ctrl-C` | Quit |
| `PgUp` / `PgDn`, `Home` / `End` | Optional extras: same as `[` / `]` and `g` / `G`. Never needed |

History:

- 2026-12-12, first revamp: footer tab row and sub-menu with its focus toggle removed, `Esc` no longer quits,
  requests sort moved from `s` to `o` (`s` saves a snapshot on every page).
- 2026-12-12, arrows-only: `↑` / `↓` used to walk the tree and the content scrolled with `PgUp` / `PgDn`, which an
  iPad keyboard cannot reach. Now `←` / `→` walk every stop (sections included) and `↑` / `↓` scroll.

## Two audiences

A user asks "how fast is it, what is it doing, is it healthy". An engine tuner asks "where does a step's time go, and
what changed". Each gets its own first page:

| Audience | Page | Language | Start with |
|---|---|---|---|
| User | 1 Overview ([blocks](#overview-page-1)) | Plain words, units on every number, no internal names | `--mode user` (the default) |
| Engine tuner | 2 Engine ([sections](#engine-page-2)) | Internal names (`rows`, `clips`, hop waits); the `?` overlay explains each term | `--mode tuner` |

- The mode sets only the start item. The [tree](#navigation) lists the pages 1–9 in numeric order in both modes,
  and `→` walks it in that order.
- Pages 3–9 hold the detail for both audiences.

## Pages

### Navigation

The pages form one tree, read top to bottom as a flat sequence of 12 stops. Pages 4 and 6 have sections (children),
always expanded; every other page is a single stop. `→` walks the stops in this order and `←` back, both wrapping;
the sections are simply stops on the way, and a page with sections opens at its first one.

```
White Whale
1 Overview
2 Engine
3 Requests
4 Steps
  Speculation         (4a)
  Timing              (4b)
5 GPUs
6 Memory
  Tiers               (6a)
  Prefix & restores   (6b)
  Expert cache        (6c)
7 Counters
8 Flags
9 Errors
```

- The sequence: Overview → Engine → Requests → Steps/Speculation → Steps/Timing → GPUs → Memory/Tiers →
  Memory/Prefix & restores → Memory/Expert cache → Counters → Flags → Errors → (Overview).
- 12 stops: 7 pages without sections and the 5 sections of pages 4 and 6. Digits `1`–`9` jump to a page's first
  stop; `--page 4b` or `--page steps/timing` opens one directly; `--mode` picks the start stop.
- The open stop is highlighted in the sidebar (the inverted accent of the theme; its parent page is bold), so the
  rows above and below it are where `←` and `→` go next.
- `↑` / `↓` never change the stop: they scroll the content (or move the selected request on page 3).
- Pages 2–9 have a one-line status bar on top. It starts with the breadcrumb of the open stop (`Steps ▸ Timing`),
  then the connection status, uptime, a "more below: ↓" hint when the page scrolls, and the decode rate
  (`decode N tok/s`) on the right. Page 1 has the whale header instead; the sidebar names the open stop.

Where the tree shows depends on the terminal width only, so nothing shifts while you move:

| Width | Tree | Footer |
|---|---|---|
| 120 columns and up | Left sidebar, 20 cells (19 for the labels, `  Prefix & restores` is the longest, plus a gap), headed by the engine name; the status bar then leaves the name out | One key row |
| 100–119 | Left sidebar of numbers, 4 cells (` 4 `, ` 4a`) | One key row |
| Below 100 | None | A row of numbered tabs (` White Whale · 1  2  3  4 steps ▸ timing  5 …`: numbers only, the open page named with its subsection; all names when they fit) above the key row |

The key row is the same on every page:

```
 ←/→ pages & sections  ↑/↓ scroll  1-9 jump  / filter  s snapshot  r reset  p pause  ? help  q quit  refresh 1.0 s (+/-)
```

It is exactly 120 columns wide. Hints that do not fit are dropped from the right; a message (snapshot path, reset) takes the room of the last ones
for 10 s.

Width rule (2026-12-12): page 1's panel layout needs 100 page columns.

| Terminal columns | Sidebar | Page columns left |
|---|---|---|
| 120 and more | the full 20-cell tree | 100 and more |
| 104–119 | the numbers sidebar | 100–115 |

So a 110-column terminal keeps the panels (106 columns) instead of falling back to the compact text layout. The
alternative (the full tree from 116 columns) would have needed a 16-cell tree, too narrow for the longest label.

The pages share page 1's visual language: rounded panels with a dim-accent border and bold titles, values
right-aligned in their column, gauges (`[###..]`) for shares and ratios coloured by meaning, `n/a` dimmed, no
background behind text.

### Subsections

Pages 4 and 6 are split into subsections, the children of their page in the [tree](#navigation):

| Page | Subsection | Shows |
|---|---|---|
| 4 Steps & speculation | a speculation (opens first) | Tokens per step against [spec k](glossary.md#spec-k) + 1 as a gauge; accepted / proposed gauges; learned and [lookup](glossary.md#lookup) proposed / accepted / rounds with rates and an acceptance gauge each; the last step's split; `spec_sampling` and draft counters |
| 4 Steps & speculation | b timing | Step percentiles, histogram, forward / draft / finish split (gauges: share of the step), queue, decode tok/s history (10 rows from 36 terminal rows) |
| 6 Memory & prefix | a tiers | [Prefix tier](glossary.md#prefix-tier) and live-KV swap gauges and counters |
| 6 Memory & prefix | b prefix & restores | Prefix stores, restores by kind as bars against the largest kind, prefix share, own output |
| 6 Memory & prefix | c expert cache | Slots used, hit ratio (interval and since boot), cold fills from cache as gauges, the counters |

| # | Page | Shows | Source |
|---|---|---|---|
| 1 | Overview (user, the default) | Six blocks: header, speed right now, trends, requests, efficiency, hardware ([Overview](#overview-page-1)) | [Overview](#overview-page-1) |
| 2 | Engine (tuner summary) | Twelve sections in [priority order](#what-comes-first), decode rates first ([list](#page-2-and-3-contents)) | [Engine page](#engine-page-2) |
| 3 | Requests | All `requests[]` rows, live rows on top, with a details pane per row ([list](#page-2-and-3-contents)) | `/metrics` `requests[]` |
| 4 | Steps & speculation (4a speculation, 4b timing) | Step percentiles; a histogram table (one labelled row per bucket, p50/p95 marks); forward/draft/finish per step; tokens per step; acceptance and `spec_sampling`; learned vs lookup since boot and in the last step; queue depth and wait; decode tok/s history (up to 600 samples) | `step_time_ms`, `step_timing` (`WW_STEP_TIMING=1`), `draft_*`, `spec`, `spec_sampling`, `queue` |
| 5 | GPUs | Per GPU: utilisation, VRAM, power, SM and memory clocks, temperature, PCIe link, uuid; sparklines of utilisation, VRAM and power. Without `nvidia-smi`: a note and the engine's own VRAM view | `nvidia-smi` (query in the notes below); `/metrics` `gpu[]` |
| 6 | Memory & prefix (6a tiers, 6b prefix & restores, 6c expert cache) | Prefix tier bars and counters, prefix stores, restores by kind, prefix share, own output, expert cache (hit ratio, hits, misses, evictions, cold fills), live-KV swap tier | `prefix_tier`, `prefix_store_*`, `prefix_grid`, `prefix_share`, `own_output`, `expert_cache`, `swap` |
| 7 | Counters | Every numeric `/metrics` leaf (booleans as 0/1): value, change per second over the last interval, mean per second since the baseline; `/` filter, shown in the panel title (`counters · filter "prefix" · 12 of 336`); every other field name dimmed (zebra by foreground) | Flattened paths, e.g. `swap.ram_bytes`, `decode_arena_v2.classes[attention].allocs` |
| 8 | Flags | Every runtime flag with its boot and live value; changed rows in yellow ([list](#page-8-and-9-contents)) | `/metrics` `runtime_flags` (`boot`, `flags`), else `GET /admin/flags` |
| 9 | Errors & events | Connection and health state, errors, and this session's events ([list](#page-8-and-9-contents)) | Consecutive samples |

#### Page 2 and 3 contents

Page 2, Engine, in [priority order](#what-comes-first) ([Engine page](#engine-page-2)):

- decode by concurrency (rate now, [C1](glossary.md#c1-c6) to C6 maxima);
- step time (p50 / p95 / max as gauges against the max) and its split;
- prefill;
- speculation per round (acceptance gauge);
- prefix restores by kind;
- expert cache (hit ratio and cold-from-cache gauges for interval values; `(boot)` fallbacks plain);
- GPUs (busy gauges, both-busy share);
- hop waits, changed flags, session totals;
- identity and API key source, errors.

Page 3, Requests:

- All `requests[]` rows: id, wire, phase, context, generated, [TTFT](glossary.md#ttft) ms, tok/s, accepted %, prefix
  rows and kind ([prefix kind](#notes-on-the-data)), age, tag, think style.
- Live rows (generating, reading a prompt, queued) stay on top in every sort.
- `o` sorts, `↑` / `↓` move the selection, `Enter` opens the details over the content area (`Esc` closes).
- A details pane shows every field of the selected row (`restore_kind`, `restore_label`, `restore_rows` included),
  draft accepted/proposed and age.

#### Page 8 and 9 contents

Page 8, Flags:

- `N of M switched since boot · generation G` on top.
- Every runtime flag: boot value, live value, switchable, `changed` when they differ, the whole row yellow.
- Values over 24 cells end in `…`; the snapshot has them whole.
- `/` filter in the title.
- Without `runtime_flags.boot` the reference column is `first seen` ([flags](#notes-on-the-data)).

Page 9, Errors & events:

- Connection status.
- Last health state (status, latency; `(in /metrics)` when it came from the `health` block).
- Request error count, the last error event, every error-like counter.
- This session's events: connects, disconnects, engine restarts, flag changes, increases of failure, error, timeout,
  OOM, [Xid](glossary.md#xid) and capture counters. Restarts, captures, Xid and flag changes are in red.

### Overview (page 1)

From 100 page columns and 24 body rows, page 1 is a set of rounded panels with gauges. That is a 120x25 terminal with
the full sidebar, or 104x25 with the numbers sidebar. Every value sits in a fixed-width field and every panel has a
constant height, so nothing moves between refreshes.

The panels adapt to the width:

- From 120 columns the two top panels split the width evenly.
- Narrower, the generation panel keeps 60 columns and the first-token panel takes the rest with shorter wording.
  The efficiency and cache-tier gauges then get 7 cells instead of 12.
- Below 108 inner columns the GPU rows drop the GiB text.

The panels also adapt to the rows. The variant depends on the terminal size only. The row counts below are at 120
columns; narrower terminals can need up to two more:

| Body rows (terminal rows − the footer: 1 row from 100 columns, 2 below) | Variant |
|---|---|
| 36 and more | Sparklines 4 rows, cache-tier lines; the request table grows from 5 to at most 8 rows into spare rows |
| 34–35 | Sparklines 2 rows |
| 32–33 | Requests 3 rows |
| 30–31 | No cache-tier lines in the hardware panel |
| 25–29 | No trend panels |
| 24 | Efficiency gauges only (no totals line) |
| below 24, or below 100 page columns | The compact text layout |

The fullest variant that fits is chosen from its exact height at the current width; the rows it leaves free are
filled, never left blank: first the trend panels come back with 2-row sparklines (when dropped and 5 rows are
free), then the request table grows up to 8 rows, then the sparklines grow up to 4 rows.


| Panel | Answers | Shows | Source |
|---|---|---|---|
| Header (3 rows from 20 terminal rows; text only below) | Which engine and model; is it up and healthy | The swimming whale, then image, model, up time, health, base URL ([details](#header-panel)) | `engine`, `image.*` / `build.*`, `GET /v1/models`, `uptime_s`, `health` (else `GET /health`) |
| Status strip (beside the whale on the header's third row, else its own row) | Is anything wrong right now, and why | `━━ OK` (green), `DEGRADED · <reason>` (yellow), `STARTING · <progress>` (yellow, while the engine boots) or `DOWN     · <reason>` (red); the state word and the reason sit in fixed fields (8 and 28 cells) ([strip rules](#status-strip-rules)) | `waiting`, `requests[]`, `active` / `max_seqs`, `nvidia-smi`, `health` (else `GET /health`) |
| Generation (decode) · tok/s (5 rows) | How fast does it generate now | The rate in block digits, trend arrow, per-concurrency maxima and a gauge against the max seen ([details](#generation-panel)) | See [speed fields](#speed-fields) |
| Prompt processing & first token (5 rows) | How fast are prompts read; how long until the first token | Prompt read rate (block digits while reading), then the first-token gauge ([details](#prompt-processing-and-first-token-panel)) | See [speed fields](#speed-fields) |
| Generation / First token · last 5 min (5 or 3 rows each) | Was it faster or slower recently | Filled sparklines (generation green, first token magenta), the window maximum bar in cyan / yellow; current value in the title; min, avg, max under each (max in the marker colour) | The history of the speed fields, bucketed to the width |
| Active requests (5–10 rows) | What is running now | One row per request: phase badge, tokens, speed, first token, running time ([details](#active-requests-panel)) | `requests[]`; title: `decoding` (else `decode` rows), `prefill` rows, `waiting` |
| Efficiency (2 or 1 rows) | How much do caching and speculation save; how full is it | Gauges: drafted tokens accepted since start, prompt cache share of the last 20 requests, request slots in use / capacity; tokens saved since start, acceptance now, peak slots, conversations held | `draft_accepted` / `draft_proposed`, `restored_prefix_tokens` / `prompt_tokens` of `requests[]` (not `restore_rows`, [why](#efficiency-panel)), `active` / `max_seqs`, `prefix_reused_tokens`, `peak_active`, `logical_active` / `max_live_seqs` |
| Hardware (4 or 2 rows) | Are the GPUs and cache tiers near their limits | Per GPU: busy, memory and power gauges (memory also as used / total GiB) and the temperature (2 GPU rows reserved, also while sampling is off); prompt (prefix) cache and paused-conversation swap: RAM and disk gauges with used / capacity | `nvidia-smi`; `prefix_tier.*`, `swap.*` |

#### Header panel

- The swimming blue whale sits in a fixed field: 20 cells x 3 rows, then one gap cell, in every layout from 20
  terminal rows.
  - It is a Braille silhouette (`--whale ascii` for fonts without Braille).
  - Bold white body, cyan eye cell, light-blue spout, on the default background.
  - Below 20 rows there is no whale, since a 1-row whale is not recognisable.
- The animation runs at ~4 frames per second on its own timer (not the sampling interval):
  - the tail flukes flap up and down every frame;
  - the spout goes small, tall, none (one step every 2 frames);
  - the whale bobs 0–2 cells (every 4 frames).
- The whale replaces the title text, so the engine name appears once on page 1 and in `--screen` text:
  - from 120 columns the engine name heads the sidebar;
  - below 100 it leads the footer tab row, `White Whale · 1 overview …`;
  - with the numbers sidebar, 100–119 columns, page 1 shows only the whale.
- Then: the image label @ short revision, the model name (no `model` label), up time, healthy or not; base URL, a
  reserved `PAUSED` field.
- The request counts are in the requests title, the refresh interval in the footer.

#### Generation panel

- The rate in 3-row block digits: accent colour, the same field as every tok/s value, `-` when unknown.
- Generating requests and tok/s each.
- A trend arrow against the 1-minute average: `↑` green above +5 %, `↓` red below −5 %, `→` grey.
- One fixed-width line of per-concurrency maxima, `1 request max  170.0   3 requests max  600.0, 200.0 each`
  (`2+ requests max    n/a` before any).
- A gauge of the rate as a share of the max seen.

#### Prompt processing and first token panel

The panel starts with 3 reserved rows, level with the generation panel's block digits. What they show depends on
whether a prompt is being read:

- **While any request is reading a prompt:** prompt processing tok/s in block digits (cyan; the 5-second average, see
  [Prompt session max](#speed-fields)), with the number of prompts being read, and then:
  - the session max and the last big prompt rate;
  - or, until a big prompt has finished, how many prompt tokens have been read of how many
    (`read so far  143k of  2.4M`; `read  143k/2.4M` in the narrow layout).

  While reading, the session max sits beside the big number.
- **When idle:** as text, prompt processing tok/s now, the last big prompt (rate, new tokens, seconds) and the prompt
  session max.

Then the first-token gauge: a 0–2 s scale filled to the last request, `|` at the median of the last 20, and the two
values.

#### Active requests panel

- Title `Active requests · N generating · N reading prompt · N waiting` (fixed-width counts; shorter wording below 68
  columns).
- Always the variant's 3–8 rows: in flight first, then the newest done. Blank rows when fewer, "no requests yet" when
  none.
- Columns: request, phase as a coloured badge, prompt and generated tokens, speed, first token (first-token
  thresholds), running for.
- Speed for a request reading its prompt: tokens done/total in the prompt column and the read rate in light blue in
  the speed column.
- Speed otherwise: green from 90 % of the max seen, yellow below 50 %.
- The newest request is bold, done rows dim; "N more on page 3".

#### Efficiency panel

The prompt cache share uses `restored_prefix_tokens` / `prompt_tokens`, not `restore_rows`. `restore_rows` counts the
rows a restore saved over the previous checkpoint, 0 for exact restores.

Below 100 page columns, or with fewer than 24 body rows, the page falls back to the compact text layout: header (with the whale
from 20 rows) and status strip, "Speed right now" (generation, prompt processing, time to first token as labelled lines), and trends, efficiency and hardware as
one summary line each, the requests with 3 rows ([Layout](#layout)).

The whale's first four frames (`--whale braille`, the default: 20 Braille cells drawn from
bitmap masks in `ww-top/src/whale.rs`; the tail changes every frame, the spout every 2 frames, the bob every 4, so
frames 4-7 are shifted one cell right). A test checks this listing against the code:

```
⠀⠀⠢⠤⠂⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⡶⠀⠀   ⠀⠀⠢⠤⠂⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀   ⠀⠈⠢⠧⠊⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⡶⠀⠀   ⠀⠈⠢⠧⠊⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⣴⣏⣹⣿⣿⣿⣷⣶⣶⣶⣦⣤⣤⣤⡄⢾⣯⣀⠀⠀   ⣴⣏⣹⣿⣿⣿⣷⣶⣶⣶⣦⣤⣤⣤⡄⣠⣤⠶⠀⠀   ⣴⣏⣹⣿⣿⣿⣷⣶⣶⣶⣦⣤⣤⣤⡄⢾⣯⣀⠀⠀   ⣴⣏⣹⣿⣿⣿⣷⣶⣶⣶⣦⣤⣤⣤⡄⣠⣤⠶⠀⠀
⠻⢿⣿⠿⠛⠻⠿⠿⠛⠛⠋⠉⠉⠁⠀⠀⠀⠉⠀⠀   ⠻⢿⣿⠿⠛⠻⠿⠿⠛⠛⠋⠉⠉⠁⠀⠙⢷⣄⠀⠀   ⠻⢿⣿⠿⠛⠻⠿⠿⠛⠛⠋⠉⠉⠁⠀⠀⠀⠉⠀⠀   ⠻⢿⣿⠿⠛⠻⠿⠿⠛⠛⠋⠉⠉⠁⠀⠙⢷⣄⠀⠀
```

With `--whale ascii` (fonts without Braille; 19 cells):

```
      .   _                 .   _                 :   _                 :   _
 ,-'''''-'-.__ /       ,-'''''-'-.__ \       ,-'''''-'-.__ /       ,-'''''-'-.__ \
(  °  _________\/     (  °  _________/\     (  °  _________\/     (  °  _________/\
```

Moved off page 1 on 2026-12-12, to make it calmer:

| Was on page 1 | Now on |
|---|---|
| Header `key: …` (the key source; never the key) | Page 2, engine section, `api key` (`NAME (file)`); the full path: `ww env` |
| Tokens per step and acceptance | Page 2 (`tokens / step`, speculation `acceptance`); page 4 (`tokens per step`, `accepted / proposed`) |
| Totals since the engine started | Page 2, [session totals](#engine-page-2); the error count and the last error also on page 9 |

#### Speed fields

| Field | Formula |
|---|---|
| Generation | Rate of `generated_tokens` (else the sum of `requests[].tok_s_recent` over decode rows); per request: divided by `decoding` (else the decode rows) |
| Max seen | The best steady generation rate ww-top saw since it started or since `r`: the top of the per-concurrency maxima ([details](#max-seen)) |
| Prompt session max | The best last-big-prompt rate seen this session; `r` resets it ([details](#prompt-session-max)) |
| 1 request max (C1 max) | The highest generation rate on the same basis over a sample interval with exactly one request generating at both ends (`decoding`, else the `decode` rows of `requests[]`); an interval across a change (3 → 1) counts for no concurrency, so it cannot inflate C1; `r` resets it |
| N requests max (Cn max) | The same per count n > 1: page 1 shows the highest of them with its n (the smaller n on a tie) and the rate per request (aggregate ÷ n); page 2 lists C1 to C6 (higher counts once seen) |
| Prompt processing now | Rate of `prompt_tokens` |
| Last big prompt | The newest `requests[]` row with at least 1,000 new tokens: (`prompt_tokens` − `restored_prefix_tokens`) / `ttft_ms` |
| Time to first token | `ttft_ms` of the newest row; median of the newest 20 rows |
| Drafts accepted now (efficiency) | Δ`draft_accepted` / Δ`draft_proposed` |
| Trends | Per sample: the generation rate; time to first token = Δ`ttft_ms_sum` / Δ`ttft_count` (only samples where a request got its first token) |

##### Max seen

- "Session" means while this dashboard is watching: `/metrics` publishes no since-boot maximum.
- It counts only samples with the same number of requests generating at both ends and no request started or finished
  inside them (`requests_started` / `requests_completed` unchanged).
- A sample across a request starting or finishing, or with short requests that came and went between two polls, is
  skipped.
- Not shown as its own row since 2026-12-13, because it repeated one of the `1 request max` / `N requests max` values.
  It drives the `of max seen` gauge and the generation colour.

##### Prompt session max

- The rate is new prompt tokens over the first-token time of a request that computed at least 1k new tokens.
- That is the same basis as the last big prompt, so it is never below it; `r` resets both.
- The `now` rate is a different measure: the growth of `prompt_tokens` averaged over the last 5 seconds of samples.
  - Prompt tokens land one prefill chunk (12k tokens) at a time, so the raw per-second rate flips between 0 and tens
    of thousands.
  - A short read never shows in the 5-second average, which is why the max is not taken from it.

Colours:

| Value | Green | Yellow | Red |
|---|---|---|---|
| Generation | within 10 % of the max seen | below 50 % of it | — |
| Time to first token | below 500 ms | below 1,500 ms | above |
| GPU memory | — | above 90 % | — |

### Engine (page 2)

Sections in [priority order](#what-comes-first), top-left first; per-step values divide interval deltas by Δ`batch_steps` (per round: also by the generating requests). A value marked
`(boot)` falls back to totals since boot because the interval had no steps. `n/a (no metric)` marks a field `/metrics`
does not publish yet.

| Section | Shows | Source |
|---|---|---|
| decode by concurrency | The aggregate generation rate now and the number of requests generating; C1 to C6 max (higher counts once seen): the highest aggregate generation tok/s with exactly n requests generating, and per request (aggregate ÷ n); `n/a` until sampled. First on the page (top-left), so the decode rates never need a scroll | Rate of `generated_tokens`; `decoding` (else `decode` rows) at both ends of the interval ([speed fields](#speed-fields)) |
| decode step | p50, p95, max; forward, draft, finish, rows and sessions per step; tokens per step; steps/s; spec k multi / solo | `step_time_ms.*`; `step_timing.*` (`WW_STEP_TIMING=1`, multi-session steps only); `generated_tokens`; `batch_steps`; `spec_k`, `spec_k_solo` |
| prefill | Prompt tok/s now, context tok/s (estimate, as in [Derived series](#derived-series)), last big prompt rate and size, prefilling, idle tool prefill, prompt chunk | `prompt_tokens`, `processed_tokens`, `requests[]`, `prefilling`, `idle_tool_prefill_tokens`; runtime flags with `CHUNK` in the name (none yet) |
| speculation | Proposed and accepted per round, acceptance; learned and lookup accepted / proposed since boot with an acceptance gauge each, and the last step's split; confidence-gate truncations | `draft_proposed`, `draft_accepted`; `spec.learned`, `spec.lookup`, `spec.step` (older engines: counters whose path contains `lookup` / `learned`); counters with `gate` / `trunc` (none yet) |
| prefix restores / min | Grid (+ pow2), last compute / prefix, turn, own output, share, all, turn clips; tokens reused per minute | `prefix_grid.*`, `own_output.*restore*`, `prefix_share.restores`, `prefix_tier.restores`, `prefix_reused_tokens` |
| expert cache (per step) | Hits, misses, fills, evictions per step; hit ratio; cold-from-cache vs cold-from-host share; resident / capacity | `expert_cache.*`, `decode_arena.decode_expert_fills` |
| GPUs | Utilisation and VRAM per GPU; both busy: share of the sampled history with both GPUs at 50 % or more | `nvidia-smi` |
| hop / peer waits | Mean wait (µs) and wait per step (ms) for the staging, tp and collect hops | `hop_fusion_<hop>_wait_us`, `hop_fusion_<hop>_waits` |
| runtime flags | Count and list of flags whose live value differs from the boot value (`changed since boot`; without `runtime_flags.boot`: `changed since first seen`); generation | `runtime_flags` |
| session totals | Requests served, tokens generated, tok/s per request of the last finished requests, first token average and p95, request errors | `requests_completed`, `generated_tokens`, `requests[]`, `ttft_ms_sum` / `ttft_count`, `request_errors.total` |
| engine | Engine, image, revision, uptime, boot time, `/health`, API key source (`NAME (file)`, `$NAME`, `--api-key` or `none`; never the key) | `image.*` / `build.*`, `uptime_s`, `boot_time_s`, `health` (`200 (in /metrics)`; older engines: `GET /health` with its latency), ww-top's key resolution |
| errors | Request errors, HTTP 5xx and 4xx, OOM retries, scratch recovery failures, Xid | `request_errors.total`, `errors.*`, `scratch_recovery_failures`; Xid counters once published (else `n/a`: the kernel log has them) |

### Notes on the data


- Prefix kind: the column shows `requests[].restore_kind` in short labels:

  | `restore_kind` | Column |
  |---|---|
  | `grid`, `turn`, `share`, `exact` | as is |
  | `own-output-exact` | `own-exact` |
  | `own-output-kv` | `own-kv` |
  | `none` | `-` |

  An engine before `/metrics` v3 has no `restore_kind`: a restored row shows `n/a` (the details pane says
  `restore_kind n/a (no metric)`), a row without a restore `-`.
- Flags: the reference column is `runtime_flags.boot`, so "switched since boot" is exact, also for a flag switched
  before ww-top started. Without `boot` (before `/metrics` v3) the column is `first seen`: the value ww-top saw first
  on this engine boot (reset when the engine restarts), and every label says "first seen".
- Learned vs lookup proposals: from `spec.learned` / `spec.lookup` (since boot; rates from deltas) and
  `spec.step` (the last step). Before `/metrics` v3: every counter whose path contains `lookup` or `learned`, else
  `n/a (no metric)`.
- Health: from the `/metrics` `health` block, so one request per interval covers both; the latency shown is the
  `/metrics` request's. Before `/metrics` v3: a separate `GET /health`.
- Events are derived by ww-top from two consecutive samples; they cover only the time ww-top has been running.
- GPUs: `nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,clocks.sm,temperature.gpu,clocks.mem,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits -i <gpus>`; `[N/A]` fields show `n/a`.
- Status values: `CONNECTED`, `DISCONNECTED (reason)` (keeps retrying), `unauthorized: set WW_API_KEY` (401/403),
  `ERROR (...)` (other status, bad JSON).

## Layout

Nothing is cut at any size from 120 columns up; the overview also from 80 columns (panels from 100 page columns).
Page columns are the terminal width less the [sidebar](#navigation) (20 cells from 120 columns, 4 from 100 to 119):

| Element | Rule |
|---|---|
| Tables | Column widths come from the content (header and every value), values right-aligned with units. Only whole columns are drawn; a table wider than the terminal scrolls sideways with `h`/`l` or `Shift`+`←`/`→` (requests page), the title says how many columns are hidden on each side |
| Titles | Each panel picks the longest title variant that fits its width |
| Label/value rows | The header and "now" rows wrap between items, never inside one |
| Section pages (2, 4, 5, 6, 9) | Blocks are laid out in as many columns as fit and scroll with `j`/`k` |
| Overview values | Nothing moves when the numbers change: every value sits in a fixed-width field ([rules](#overview-value-fields)) |
| Overview from 100 page columns | The panel layout from 24 body rows, shrinking step by step ([Overview](#overview-page-1)); spare rows bring back the trend panels, then grow the request table (up to 8 rows) and the sparklines |
| Overview below 100 page columns, or below 24 body rows | The compact text layout (header, status strip, fixed-width fields as in the panels): trends (`avg last 5 min`), efficiency and hardware collapse into one summary line each; the requests reserve 3 rows |
| Overview, still too short | The summary lines go in this order: hardware, efficiency, trends; then the requests. Header and speed stay; a line under the last block names the hidden blocks |
| Generation speed | Never hidden: the generation panel (or the speed block of the compact layout) is on page 1 at every size, and pages 2–9 show `decode N tok/s` on the right of the status bar |

### Overview value fields

- Every value sits in a fixed-width, right-aligned field sized for its largest value.
- The two block-digit numbers are the exception: left-aligned in their 23-cell field, so both start on the same
  column whatever their digit counts.
- Field widths:

  | Value | Field |
  |---|---|
  | tok/s | 6 cells: one decimal below 1,000 (` 139.8`), whole from 1,000 (` 13034`), fixed up to 99,999 |
  | ms | `%5d ms` |
  | percent | `%3d %` |
  | `n/a` | padded the same way |

- Gauges have a fixed number of cells; labels are fixed strings; panel heights are constant.
- Wrapping and panel placement depend on the terminal size only.

### Layout tests

- **Whole headers:** the tests render every page at 120x40 and 200x60, and the overview from 80 to 200 columns. They
  check that every header and title drawn appears whole (`ww-top/tests/pages.rs`).
- **Stability:** a test renders page 1 at 120x40 (100 page columns) and 140x40 (120 page columns) from two snapshots,
  and checks that every label starts at the same row and column in both frames.
  - Snapshot one: no requests and rates near 1 tok/s.
  - Snapshot two: five generating requests, 12 waiting and 12,346 tok/s.
  - A third snapshot reads a prompt at 13,034 tok/s (prompt processing in block digits) and moves nothing outside that
    panel's three reserved rows.
- **Colour:** page 1 renders the same text with colour on and off at 120, 170 and 200 page columns (gauges
  included), and without colour no cell has a colour.

## What comes first

Every page puts what most people look at first at the top-left, where it never needs a scroll. The order:

| Rank | Kind | Examples |
|---|---|---|
| 1 | Speed: decode, then prefill, then speculation | Decode by concurrency and decode step time; prompt tok/s; acceptance |
| 2 | Latency | First token, queue wait |
| 3 | Efficiency | Prefix restores, expert cache hit ratio |
| 4 | Resources | GPUs (utilisation, then memory, then power and temperature), hop waits, cache tiers |
| 5 | Bookkeeping | Runtime flags, session totals, engine identity |
| 6 | Errors | Last on the summary pages; page 9 holds them in full |

Where it applies:

| Page | Order |
|---|---|
| 1 Overview | Generation, then first token and prompt processing, trends, requests, efficiency, hardware |
| 2 Engine | `decode by concurrency`, `decode step`, `prefill`, `speculation`, `prefix restores / min`, `expert cache (per step)`, `GPUs`, `hop / peer waits`, `runtime flags`, `session totals`, `engine`, `errors` (`tuner::ORDER`; the test `engine_page_shows_decode_first_and_errors_last` checks it) |
| 3 Requests | Live rows (generating, reading a prompt, queued) above done rows in every sort |
| 4 Steps | Speculation (4a) before timing (4b): the page is the speculation page |
| 5 GPUs | Utilisation, VRAM, power, clocks, temperature |
| 6 Memory | Tiers (6a) first |

## Colours

The base 16-colour palette only (no truecolor needed). `--no-color` or `NO_COLOR` turns colours off; bold and
reverse video stay and the text is identical. `--screen` prints text only.

| Colour | Meaning |
|---|---|
| Cyan (bold) | Panel titles, section headings, table headers, the active tab (black on cyan), the overview's hero number |
| Cyan (dim) | The overview's rounded panel borders |
| Green | Healthy or within budget: `CONNECTED`, `healthy`, `/health` 200, bars below their threshold, the decode phase, generation within 10 % of the max seen, first token below 500 ms |
| Yellow | Warning: VRAM, prefix tier or sequence slots above 90 %, requests waiting, step ms above p95, a flag whose live value differs from its boot (or first-seen) value, queued or draining requests, generation below 50 % of the max seen, first token 500–1,500 ms |
| Red (bold) | Error: disconnected or unauthorized, `/health` down, a non-zero error or failure counter, swap tier above 98 %, first token above 1,500 ms |
| Dark grey | Idle, done requests, zero rates, unset flags, labels |
| Light cyan | Counters that moved in the last interval |
| Per series | Overview trends: generation green (maximum bar cyan), time to first token magenta (maximum bar yellow); prompt processing light blue; steps page: decode green; GPU utilisation cyan, VRAM light magenta, power light red |
| Badges | Requests table phase in bold colour: green (generating), cyan (reading prompt), yellow (waiting, draining), magenta (swapped), red (failed); done and cancelled dim |
| Magenta / yellow | Histogram bars / the p50 and p95 bucket marks |

Selected rows are in reverse video. The help overlay dims the page behind it.

Text never depends on a background colour (16-colour palettes differ: a "cyan" background can be bright purple).
Backgrounds are used only for the selected row (reverse video), the active tab (bold black on cyan) and gauge fills
(cells, not text); the whale, phase badges and footer key hints are coloured text on the default background.

### Status strip rules

The strip names its state and, for `DEGRADED` and `DOWN`, the reason. When several `DEGRADED` conditions hold, the
first in this order is shown and `+N` counts the rest (`2 waiting +1`). The reason is padded to 28 cells, so the
strip never shifts.

| State | Condition | Reason text |
|---|---|---|
| `STARTING` (yellow) | `GET /health` 503 `starting`: the engine boots (the header's health field shows `starting 35%`) | the boot progress: `35% hot set` ([API.md, Boot progress](../API.md#boot-progress)); the phase for an engine without it |
| `DOWN` (red) | health (`/metrics` `health`, else `GET /health`) not 200 | `health 503` (`health <error>` when unreachable) |
| `DOWN` | `/metrics` not reachable, not JSON or not authorized | the error's first part, lower case: `io: connection refused`, `unauthorized` |
| `DEGRADED` (yellow) 1 | requests waiting (`waiting` > 0) | `2 waiting` |
| `DEGRADED` 2 | request slots above 90 % (`active` / `max_seqs`) | `slots 6 of 6` |
| `DEGRADED` 3 | the last request's first token from 500 ms | `first token 750 ms`, `first token 180 s` (seconds from 10 s) |
| `DEGRADED` 4 | a GPU at 75 °C or more | `GPU 2 78 °C` |
| `DEGRADED` 5 | a GPU above 90 % of its power limit | `GPU 1 power 92 %` |
| `OK` (green) | none of the above | none: `━━ OK ━━━…` |

Gauges are text, `[#####.....]  52 %` (`|` marks a second value), so `--screen` and `--no-color` show them in
full; in colour the filled cells are solid blocks of the gauge colour and the empty ones dark grey.

| Gauge (page 1) | Scale | Green | Yellow | Red |
|---|---|---|---|---|
| First token | 0–2,000 ms (fill: last request; `\|`: median of the last 20) | below 500 ms | 500–1,500 ms | from 1,500 ms |
| Of max seen (generation) | 0–100 % of the best steady rate seen | from 90 % | below 50 % | never (cyan between) |
| Drafts accepted, prompt cache | 0–100 % | from 50 % | 20–50 % | below 20 % |
| Request slots | active / `max_seqs` | up to 90 % | above 90 % | never |
| GPU busy | 0–100 % utilisation | always | never | never |
| GPU memory | used / total | never: cyan (the engine reserves VRAM at boot, a full card is normal) | | |
| GPU power | draw / limit | up to 90 % | above 90 % | never |
| GPU temperature (value) | °C | below 75 | 75–84 | from 85 |
| Prompt (prefix) cache RAM / disk | used / capacity | never: cyan (a full cache evicts, that is normal) | | |
| Paused-conversation swap RAM / disk | used / limit | up to 90 % | above 90 % | never |

Page 2 adds a 5-cell gauge to the interval values of `acceptance`, expert-cache `hit ratio` and `both busy`
(boot fallbacks marked `(boot)` stay plain), coloured like the drafts gauge; the page stays dense.

## Derived series

All rates come from two consecutive samples: `max(cur - prev, 0) / dt`. A counter that goes backwards (engine
restart) counts as 0 for that interval, never negative. Ratios use interval deltas and are blank when the
denominator did not move.

| Series | Formula | Available (engine at 1ba724ce / with the dashboard schema, `feature/metrics-v2`) |
|---|---|---|
| in flight, waiting | `active`, `waiting` (gauges) | yes |
| req/s | rate of `requests_started` | yes |
| request speed (tables, pages 1 and 3, the same function) | Depends on the request's state ([formulas](#request-speed)) | yes |
| steps/s | rate of `batch_steps` | yes |
| context tok/s (est.) | rate of `processed_tokens`, the live sessions' context (prompt + generated). Tokens of a request that started and finished between two samples are missed. | yes (estimate) |
| prefix reuse tok/s | rate of `prefix_reused_tokens` | yes |
| decode tok/s | rate of `generated_tokens`, else sum of `requests[].tok_s_recent` over decode rows | no / yes |
| prompt tok/s | rate of `prompt_tokens` | no / yes |
| step ms | `step_time_ms.p50`, else `Δ(step_timing.draft_ms_sum + forward_ms_sum + finish_ms_sum) / Δstep_timing.steps` | only with `WW_STEP_TIMING=1` (and only multi-session steps) |
| TTFT | `Δttft_ms_sum / Δttft_count`, else mean `requests[].ttft_ms` | no / yes |
| draft acceptance | `Δdraft_accepted / Δdraft_proposed`, else summed over `requests[]` | no / yes |
| errors/s | rate of `request_errors.total` | yes (JSON and CSV only) |
| arena hit ratio | `Δarena_v2_hits / Δ(hits + fallbacks)` | yes (JSON and CSV only) |
| meminfo hit ratio | `Δqueries_skipped / Δ(skipped + real)` | yes (JSON and CSV only) |
| expert fills/s | rate of `decode_arena.decode_expert_fills` | yes (JSON and CSV only) |
| expert hit ratio | `Δexpert_cache.hits / Δ(hits + misses)` | no / yes |

### Request speed

The tables on pages 1 and 3 use the same function, by the request's state:

| State | Speed |
|---|---|
| generating | `tok_s_recent` |
| reading its prompt | the prompt read rate, `(prompt_tokens_done − restored_prefix_tokens) / (now − started_at − prepare_ms)` (light blue on page 1) |
| done | the average `generated_tokens / decode_ms` (else `generated_tokens / ((finished_at − started_at) / 1000 − ttft_ms / 1000)`) |
| done without a usable average | the last non-zero `tok_s_recent` seen for that id |

- The done average needs at least 2 generated tokens and 50 ms of decode. A one-token
  [prime](glossary.md#prime) shows `-`; its division used to read tens of thousands of tok/s.
- The page-3 details pane shows the average (`avg tok/s`) for every row.

## What the live `/metrics` exposes (2026-12-09, r82 production)

- Exposed and shown: sequence counts and limits, swap tier bytes and limits, scheduler steps, requests started,
  prefix-reused tokens, the context-token gauge, request errors by class, decode-arena, meminfo-cache,
  hop-fusion, upload-stream, split-argmax and prompt-rebalance counters, speculative widths (`spec_k*`), the runtime
  flags. 223 numeric leaves in total, all in the counters table.
- Not exposed: generated or prompt token counters, TTFT, draft acceptance, per-request state, step-time
  distribution (only cumulative sums under `WW_STEP_TIMING`), expert-cache hits, prefix-tier (not swap-tier)
  occupancy, queue wait, uptime and image revision. The proposal below covers them.
- `feature/metrics-v2` publishes all of them (see the next section for the few differences from the proposal).

## `/metrics` dashboard schema (the contract; implemented in `feature/metrics-v2`)

Status: implemented additively (no existing field renamed or removed) on `feature/metrics-v2`. API.md
[`/metrics`](../API.md#metrics) is the reference for the served fields; the tables below stay the contract `ww-top`
parses. Differences from the original proposal, all handled by `ww-top`:

- `requests[].started_at` is unix **ms** (`finished_at` too); `ww-top` accepts seconds or ms (`metrics::unix_s`).
- `requests[].phase` adds `swapped`, `draining` (resident, its stream backed up) and `done`; the last 16 finished
  requests stay in `requests[]` with `finished_at`. Extra row fields: `prompt_tokens`, `reasoning_tokens`,
  `finished_at`. `context_tokens` = prompt + generated.
- `step_time_ms.window_steps` is 256 (plus `steps_in_window`); `forward_ms_p50`/`p95` need `WW_STEP_TIMING=1`;
  `draft_ms_p50` and `finish_ms_p50` are not published.
- Extra totals: `reasoning_tokens`, `requests_completed`; extra blocks/fields: `build {engine, version, revision,
  image_label}` beside `image {label, revision}`, `prefix_tier.snapshots_legacy`/`snapshots_grid`,
  `errors.request_errors`. TTFT is measured from arrival (not admission).
- `gpu[]` has no `uuid` (no NVML; `cudaMemGetInfo` only) and is absent when no device is visible or with
  `WW_METRICS_GPU=0`. Its cost is unmeasured: the next GPU session must A/B a decode benchmark with and without a
  10 Hz `/metrics` poller before anyone relies on it (API.md, `/metrics`).
- `expert_cache` counts full (decode-format) slots only; `resident_experts` is `resident_bytes / SLOT_BYTES`, so it
  stays at or below `capacity`.
- `requests[].client_tag` is null on an open server unless `WW_METRICS_CLIENT_TAG=1`. Rows add `prepare_ms`
  (arrival to queued); TTFT counts from the arrival of the request headers.
- `WW_METRICS_REQUESTS=0` drops `requests[]`; `WW_IMAGE_TAG` sets the image label; `WW_BUILD_REVISION` (set by the
  images) the revision.

`tests/fixtures/metrics-engine.json` is a sample from the engine's serializer (written by
`api::context_tests::write_ww_top_engine_fixture`; the engine's shape test fails when it goes stale) and is parsed
and rendered by `ww-top`'s tests.

### v3 additions (`feature/metrics-v3`)

Additive, like v2: no existing field changed. The gaps the paged `ww-top` (`feature/ww-top-pages`) found:

| Field | Type | Kind | Meaning | Source |
|---|---|---|---|---|
| `requests[].decode_ms` | f64 or null | | Ms from the first generated token to the last (to the latest step while generating), resident time only (swapped-out spans excluded); null until the first token. A finished request's average tok/s = `generated_tokens / (decode_ms / 1000)` (replaces `(finished_at - started_at - ttft_ms)`, which counted swapped time) | `Track` spans in src/api/live.rs: opened at the first token and at each resume, closed at each suspension; folded per step |
| `requests[].restore_kind` | string | | The request's last prefix restore: `none`, `grid`, `turn`, `own-output-exact`, `own-output-kv`, `share`, `exact` (a legacy checkpoint, or any restore with `WW_PREFIX_GRID` off) | `Restore` on the session (src/model.rs), set from the admission's `prefix grid restore=` kind; a later `prefix share restore` makes it `share` |
| `requests[].restore_label` | string | | The log label: `restore=` of the `prefix grid` line (`grid`, `pow2`, `last_compute`, `last_prefix`, `turn`, `own-output-exact`, `own-output-kv`), else `share`, `exact` (grid off: no line) or `none` | Same |
| `requests[].restore_rows` | u64 | | `rows_saved` of the request's restore lines, summed (0 for `exact` and `none`). The restored rows themselves stay `restored_prefix_tokens` | The same values `prefix_grid.rows_saved` / `turn_rows_saved`, `own_output.restore_exact_rows_saved` / `kv_restore_rows_saved` and `prefix_share` count |
| `spec.learned`, `spec.lookup` | `{proposed, accepted, rounds}` u64 | C | Draft tokens proposed and accepted and verified rounds by proposal source since boot; `learned + lookup` = `draft_proposed` / `draft_accepted` | The per-request `DraftStats` behind the `speculative source=learned\|lookup` log lines, folded per step like the totals |
| `spec.step.learned`, `spec.step.lookup` | `{proposed, accepted, rounds}` u64 | G | The same split for the last engine step alone (zero for a step without drafts) | Growth folded by the step's `record()` |
| `runtime_flags.boot` | object | | Every switchable flag's boot (environment) value, same encoding as `runtime_flags.flags` (`""` = unset); also in `GET /admin/flags`. A flag differs from its boot value when `flags[name] != boot[name]`; `generation` (unchanged) counts the applied changes | `Store::boot` (src/runtime_flags.rs) |
| `health` | `{status: u64, ok: bool, reason?: string}` | G | What `GET /health` answers (an empty-body 200 while the engine serves; 503 with `reason` once it is down, [API.md, Health](../API.md#health)), so one `/metrics` poll covers it; a dashboard that cannot reach `/metrics` still has to treat the engine as down | `liveness::Liveness` (src/api/liveness.rs) |

What `ww-top` reads from them (older engines keep the fallbacks in [Notes on the data](#notes-on-the-data)):

| Field | Where |
|---|---|
| `restore_kind` | Page 3 prefix kind column; all three fields in the details pane |
| `requests[].decode_ms` | Average tok/s of done (and running) rows on pages 1 and 3: `generated_tokens / (decode_ms / 1000)`; without it (older engine, null before the first token) the wall-clock `finished_at - started_at - ttft_ms` formula |
| `spec.learned`, `spec.lookup`, `spec.step` | Page 2 speculation (accepted / proposed and acceptance since boot, last step) and page 4a (counters with rates, acceptance gauges, last step) |
| `runtime_flags.boot` | Page 8 reference column, page 2 runtime flags |
| `health` | Every health display; replaces the `GET /health` poll |

### Original proposal

Every field is optional for `ww-top`: the requests table, the histogram and the extra capacity rows appear as soon
as the engine publishes them. `tests/fixtures/metrics-proposed.json` is the live sample plus every proposed field
(illustrative values) and is what the tests render. Kind: **C** = cumulative counter since boot, **G** = gauge.
"Source today" is a read-only survey of the code at `ad4a6d1`.

### Totals (top level)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `generated_tokens` | u64 | tokens | C | Per session `Session.emitted` (src/model.rs:459); add a global counter next to `requests_started` in `record()` (src/api/scheduler.rs:378) |
| `prompt_tokens` | u64 | tokens | C | Prefill progress `Session.pos` / `processed_tokens()` (src/model.rs:442, 535); count per prefill chunk |
| `draft_proposed`, `draft_accepted` | u64 | tokens | C | Per session `DraftStats` `Counts{proposed, accepted}` (src/model.rs:364-376), private and only logged on drop; add globals in `DraftStats::record` |
| `ttft_ms_sum`, `ttft_count` | f64, u64 | ms, requests | C | TTFT computed at src/model.rs:1692 (`started.elapsed()`) and fed only to `prompt_order::stats::first_token`; measured from admission, not arrival |

### 1. `requests[]` (one object per queued or live request)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `id` | string | | | None until the response: `Output.id` is built in `Output::new` (src/api.rs:798); create it in `post_request` (src/api.rs:363) and keep it on `Job` |
| `wire` | `openai` \| `anthropic` \| `responses` | | | `Job.wire` (src/api.rs:359); `Wire` (src/api.rs:91) has only Anthropic and OpenAi today |
| `model_id` | string | | | Only the constant `MODEL_NAME` (src/api.rs:46); the request's `model` is not stored |
| `phase` | `queued` \| `prefill` \| `decode` \| `draining` | | G | `Session::is_prefill` via `ServingModel::prefill()` (src/api/scheduler.rs:144); queued = `Waiting::New`; swapped = `Waiting::Suspended` (suggest `swapped` as a fifth value); `draining` has no state yet |
| `started_at` | f64 | unix s | | `Session.started` is an `Instant` set at admission (src/model.rs:455, 1211); stamp wall-clock arrival in `post_request` |
| `context_tokens` | u64 | tokens | G | `Session.prompt_len` / `limit` (src/model.rs:442-444) |
| `prompt_tokens_done` | u64 | tokens | G | `Session.pos` / `processed_tokens()` (src/model.rs:535) |
| `generated_tokens` | u64 | tokens | C | `Session.emitted` (src/model.rs:459) |
| `ttft_ms` | f64 or null | ms | | src/model.rs:1692; null until the first token |
| `tok_s_recent` | f64 | tokens/s | G | None; engine-computed over the last ~2 s from per-session results in `Model::step_batch` (src/model.rs ~1480-1700) |
| `steps` | u64 | steps | C | None; same hook |
| `accepted_draft_tokens`, `proposed_draft_tokens` | u64 | tokens | C | `Session.stats: DraftStats` (src/model.rs:451) |
| `restored_prefix_tokens` | u64 | tokens | | `Session.reused` (src/model.rs:453); the scheduler adds it to `prefix_reused_tokens` (src/api/scheduler.rs:572, 590) |
| `client_tag` | string or null | | | None: `metadata.user_id` and `user` are never read; parse in `prepare()` (src/api.rs:157) into `Prepared` |

### 2. `step_time_ms`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `window_steps` | u64 | steps | G | Size of the ring buffer the percentiles cover (suggest 512) |
| `p50`, `p95`, `max`, `mean` | f64 | ms | G (window) | None: `step_timing::Stats` (src/model.rs:242) has only cumulative sums, only with `WW_STEP_TIMING`, only for 2+ session steps; add a ring buffer in `step_timing::step()` (src/model.rs:271) |
| `forward_ms_p50`, `forward_ms_p95`, `draft_ms_p50`, `finish_ms_p50` | f64 | ms | G (window) | Phase timers at src/model.rs:1616 (draft), 2140 (forward), 2164 (finish) |
| `histogram.bounds_ms` | f64[] | ms | | Bucket upper bounds, ascending (suggest 5, 10, 20, 50, 100, 200, 500) |
| `histogram.counts` | u64[] | steps | C | One more entry than `bounds_ms` (last = `+Inf`); cumulative so clients can diff any interval |

### 3. `expert_cache`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `hits`, `misses` | u64 | lookups | C | None; `DeviceCache::touch` (src/moe.rs:2610): `Some` = hit, `None` = miss |
| `evictions` | u64 | experts | C | None; `slots.remove` (src/moe.rs:1067, 2156), `evict_reservation_slot` (:2084); the local `evicted` (:1239) is only logged |
| `resident_experts` | u64 | experts | G | `resident_slots(device)` (src/moe.rs:1187), summed over devices (or per device as an array) |
| `capacity` | u64 | experts | G | `fn capacity(slot_bytes)` (src/moe.rs:2271); byte form `DeviceCache.limit_bytes` (:1589) |

### 4. `prefix_tier` (the prefix store, not the session swap tier `swap.*`)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `ram_bytes`, `ram_capacity` | u64 | bytes | G | `PrefixCache` fields (src/prefix.rs:180, 176); capacity from `WW_PREFIX_RAM_MIB` |
| `disk_bytes`, `disk_capacity` | u64 | bytes | G | No running total (directory scanned only in `trim_disk_in`, src/prefix.rs:571); capacity src/prefix.rs:177 (`WW_PREFIX_DISK_MIB`) |
| `restores` | u64 | restores | C | `tier_stats::RESTORED_RAM` + `RESTORED_DISK` (src/prefix.rs:118-119), not in `/metrics` today |
| `restore_tokens` | u64 | tokens | C | Closest today: `prefix_reused_tokens` |
| `stores` | u64 | entries | C | None in general (async path only: `STORE_LANDED`, src/prefix.rs:817); hook `PrefixCache::store` (src/prefix.rs:729) |

### 5. `queue`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `depth` | u64 | requests | G | `Metrics.waiting` (src/api.rs:483), which misses jobs still in the mpsc channel (`QUEUE=8`, src/api.rs:50); include both |
| `wait_ms_p50`, `wait_ms_max` | f64 | ms | G (last N admissions) | None: `Job` has no arrival time; stamp in `post_request` (src/api.rs:363), measure in `admit()` (src/api/scheduler.rs:167) |

### 6. `gpu[]` (optional; nvidia-smi covers it)

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `index`, `uuid` | u64, string | | | Engine-visible ordinal and UUID |
| `mem_used`, `mem_total` | u64 | bytes | G | `cudaMemGetInfo` in `runtime::sample_physical_free` (src/runtime.rs:1006) keeps only free; sample both from `fn metrics` |

### 7. `errors`

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `http_4xx`, `http_5xx` | u64 | responses | C | `request_errors::Stats` counts by class (src/api/request_errors.rs:79-82); the status mapping is `Wire::logged_error` (src/api.rs:113) |
| `oom_retries` | u64 | retries | C | `scratch_recoveries` (src/scratch_recovery.rs:24), already in `/metrics` |
| `context_length_exceeded` | u64 | requests | C | `ContextOverflow` (src/api.rs:58) is counted as `bad_request`; hook `Wire::bad_request` (src/api.rs:124) |

### 8. Identity

| Field | Type | Unit | Kind | Source today / hook |
|---|---|---|---|---|
| `uptime_s` | f64 | s | G | None; store an `Instant` in `api::serve` (src/api.rs ~746) |
| `boot_time_s` | f64 | s | | Checkpoint open to serving; local `t` in src/main.rs:166 (only logged), pass it to `api::serve` |
| `image.label`, `image.revision` | string | | | None; `build.rs` sets no `rustc-env`; add `cargo:rustc-env=WW_GIT_SHA` and an optional runtime `WW_IMAGE` label |

## Snapshot document (`--json`, `s`)

| Key | Content |
|---|---|
| `base`, `key_mode`, `unix_ms`, `status`, `engine`, `model`, `interval_s` | Connection and identity |
| `derived` | Every series of "Derived series" (`null` when not available) |
| `gpus` | Array of GPU objects, `{"error": ...}`, or `null` with `--no-gpu` |
| `counters` | `[{path, value, per_s, avg_per_s}]` |
| `runtime_flags` | The flag snapshot or `null` |
| `metrics` | The raw `/metrics` document |

## Capture against the live engine

The single-page layout this capture shows was replaced on 2026-12-11, first by the pages and then by the
two-audience overview ([2026-12-11 capture](#capture-2026-12-11-two-audience-overview)). The current page 1:
[panels and gauges capture](#capture-2026-12-12-panels-and-gauges); page 2:
[2026-12-12 capture](#capture-2026-12-12-calm-overview).

`ww-top --screen 150x50 --interval 6` on 2026-12-09 against the r82 production engine (idle, one 37-token chat
request sent during the interval; GPU 1/2 hold the resident weights and KV pool):

```
┌ ww-top ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ White Whale  model DeepSeek V4.1 Flash  watched 0m06s  CONNECTED                                                                                   │
│ http://127.0.0.1:8001  key: LITELLM_MASTER_KEY from /home/theo/llm/models/.env  every 6.0s   in flight 0  waiting 0  req/s 0.16  steps/s 1.81      │
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ capacity ────────────────────────────────────────────────────────┐┌ GPUs ──────────────────────────────────────────────────────────────────────────┐
│resident           0/6         ───────────────────────────────────││GPU1 RTX PRO 6000 Blackwell  util   0%  75/600 W  SM 2610 MHz  28C              │
│live               0/32        ───────────────────────────────────││  VRAM      94.0 GiB/95.6 GiB  ─────────────────────────────────────────────────│
│swapped            0/32        ───────────────────────────────────││GPU2 RTX PRO 6000 Blackwell  util   0%  88/600 W  SM 2610 MHz  27C              │
│swap RAM         0 B/48.0 GiB  ───────────────────────────────────││  VRAM      94.0 GiB/95.6 GiB  ─────────────────────────────────────────────────│
│swap disk        0 B/128.0 GiB ───────────────────────────────────││                                                                                │
│arena v2   254.5 MiB/256.0 MiB ───────────────────────────────────││                                                                                │
└──────────────────────────────────────────────────────────────────┘└────────────────────────────────────────────────────────────────────────────────┘
┌ decode tok/s n/a ──────────────────┐┌ prompt tok/s n/a ─────────────────┐┌ context tok/s (est.) 0 (max 0) ────┐┌ prefix reuse tok/s 0 (max 0) ─────┐
│not in /metrics                     ││not in /metrics                    ││                                    ││                                   │
│                                    ││                                   ││                                    ││                                   │
│                                    ││                                   ││                                    ││                                   │
└────────────────────────────────────┘└───────────────────────────────────┘└────────────────────────────────────┘└───────────────────────────────────┘
┌ in flight 0 (max 0) ───────────────┐┌ steps/s 1.81 (max 1.81) ──────────┐┌ step ms n/a ───────────────────────┐┌ TTFT n/a ─────────────────────────┐
│                                    ││█                                  ││not in /metrics                     ││not in /metrics                    │
│                                    ││█                                  ││                                    ││                                   │
│                                    ││█                                  ││                                    ││                                   │
└────────────────────────────────────┘└───────────────────────────────────┘└────────────────────────────────────┘└───────────────────────────────────┘
┌ counters 1-24 of 223 (j/k) ────────────────────────────────────────────────────────────────────┐┌ runtime flags gen 0 (26 switchable) ─────────────┐
│field                                                         value        /s         avg/s     ││WW_FAST_ATTN_V2=1                                 │
│max_seqs                                                      6            0          0         ││WW_FAST_ATTN_V3=1                                 │
│max_live_seqs                                                 32           0          0         ││WW_FAST_ATTN_V3_MIN_ROWS=16                       │
│swap_quantum_steps                                            32           0          0         ││WW_EXPAND_PREPARE_V2=1                            │
│requests_started                                              15           0.16       0.16      ││WW_STABLE_DOT_WS=1                                │
│prefix_reused_tokens                                          153.6k       0          0         ││WW_STABLE_DOT_WS_R=8                              │
│idle_tool_prefill_tokens                                      0            0          0         ││WW_STABLE_DOT_WS_TB=4                             │
│logical_active                                                0            0          0         ││WW_ROUTE_TOPK_V2=1                                │
│peak_logical_active                                           6            0          0         ││WW_EXPERT_EPILOGUE_FUSE=(unset)                   │
│resident                                                      0            0          0         ││WW_DRAFT_EXPERT_GROUP=(unset)                     │
│waiting                                                       0            0          0         ││WW_DECODE_INDEX_MMA=3                             │
│swapped                                                       0            0          0         ││WW_INDEX_SCORE_EPILOGUE=2                         │
│peak_swapped                                                  0            0          0         ││WW_INDEX_SELECT_BATCH=1                           │
│rotations                                                     0            0          0         ││WW_INDEX_SELECT_RADIX=1                           │
│resumes                                                       0            0          0         ││WW_INDEX_SELECT_BATCH_MIB=(unset)                 │
│suspend_failures                                              0            0          0         ││WW_QKV_PREP_FUSE=1                                │
│resume_failures                                               0            0          0         ││WW_EXPERT_GRID_FIT=1                              │
│swap.ram_limit_bytes                                          48.0 GiB     0          0         ││WW_DENSE_GROUPED=(unset)                          │
│swap.disk_limit_bytes                                         128.0 GiB    0          0         ││WW_HEAD_TOKEN_TILES=8                             │
│swap.ram_bytes                                                0 B          0          0         ││WW_HEAD_ROW_TILES=1                               │
│swap.disk_bytes                                               0 B          0          0         ││WW_VERIFY_MX_TILES=4                              │
│swap.peak_ram_bytes                                           0 B          0          0         ││WW_VERIFY_MX_TILES_UPTO=48                        │
│swap.peak_disk_bytes                                          0 B          0          0         ││WW_SPLIT_ARGMAX=1                                 │
│swap.ram_writes                                               0            0          0         ││WW_CONFIDENCE_THRESHOLD=0.4                       │
│swap.disk_writes                                              0            0          0         ││WW_CONFIDENCE_BATCH_DELTA=0.1                     │
└────────────────────────────────────────────────────────────────────────────────────────────────┘└──────────────────────────────────────────────────┘
 q quit  p pause  +/- interval  j/k scroll  g GPUs  r reset rates  s snapshot
```

### Capture 2026-12-12: pages 2–9

`ww-top --screen 120x40 --page N` on 2026-12-12 against the engine on `:8001` (the `white-whale-bench` container,
image `white-whale:70dfce5`, idle after one request; `WW_STEP_TIMING` off). Page 2, the timing subsection of page 4 (4b since speculation moved first), subsection 6b in
full; pages 7, 8 and 9 to their first rows.

```
 White Whale   CONNECTED   uptime 2m53s   Engine (tuner summary)                                          decode 0 tok/s
╭ engine ─────────────────────────────╮ ╭ session totals ─────────────────────╮ ╭ decode step ────────────────────────╮
│engine                  White Whale  │ │requests served                  1   │ │p50                  [#....] 23.49 ms│
│image                           n/a  │ │tokens generated                27   │ │p95                  [#####] 99.32 ms│
│revision               70dfce517fc9  │ │tok/s per request   119.8 (last 1)   │ │max                  [#####] 99.32 ms│
│uptime                        2m53s  │ │first token avg     100 ms (all 1)   │ │forward / step                    n/a│
│boot                         75.9 s  │ │first token p95    100 ms (last 1)   │ │draft / step                      n/a│
│/health               200 in 0.2 ms  │ │errors                           0   │ │finish / step                     n/a│
│api key   LITELLM_MASTER_KEY (.env)  │ ╰─────────────────────────────────────╯ │rows / step                       n/a│
╰─────────────────────────────────────╯ ╭ speculation ────────────────────────╮ │sessions / step                   n/a│
╭ expert cache (per step) ────────────╮ │proposed / round      3.73 (boot)    │ │tokens / step             2.45 (boot)│
│hits                 7399.73 (boot)  │ │accepted / round      1.45 (boot)    │ │steps/s                           0.0│
│misses               1190.64 (boot)  │ │acceptance          39.0 % (boot)    │ │spec k multi / solo             7 / 9│
│fills                 219.00 (boot)  │ │learned / lookup  n/a (no metric)    │ │split needs          WW_STEP_TIMING=1│
│evictions              46.18 (boot)  │ │gate truncations  n/a (no metric)    │ ╰─────────────────────────────────────╯
│hit ratio             86.1 % (boot)  │ ╰─────────────────────────────────────╯ ╭ prefix restores / min ──────────────╮
│cold from cache       40.1 % (boot)  │ ╭ prefill ────────────────────────────╮ │grid                     0.0         │
│cold from host        59.9 % (boot)  │ │prompt tok/s now                 0   │ │last compute / prefix    0.0         │
│resident / capacity   12589 / 12902  │ │ctx tok/s (est.)                 0   │ │turn                     0.0         │
╰─────────────────────────────────────╯ │last prompt tok/s              n/a   │ │own output               n/a         │
╭ hop / peer waits ───────────────────╮ │last prompt                    n/a   │ │share                    0.0         │
│hop waits  n/a (no metric)           │ │prefilling                       0   │ │all (prefix tier)        0.0         │
╰─────────────────────────────────────╯ │idle tool prefill                0   │ │turn clips               0.0         │
╭ GPUs ───────────────────────────────╮ │prompt chunk       n/a (no metric)   │ │tokens reused / min        0         │
│GPU1 busy  [.....]      0 %          │ ╰─────────────────────────────────────╯ ╰─────────────────────────────────────╯
│GPU1 VRAM          85.4 GiB          │ ╭ runtime flags ──────────────────────╮ ╭ errors ─────────────────────────────╮
│GPU2 busy  [.....]      0 %          │ │changed since boot      0            │ │request errors            0          │
│GPU2 VRAM          90.0 GiB          │ │generation              0            │ │http 5xx                  0          │
│both busy  [.....] 0 %, n=2          │ ╰─────────────────────────────────────╯ │http 4xx                  0          │
╰─────────────────────────────────────╯                                         │OOM retries               0          │
                                                                                │scratch fails             0          │
                                                                                │Xid             n/a (dmesg)          │
                                                                                ╰─────────────────────────────────────╯





 White Whale · 1 overview  2 engine  3 requests  4 steps  5 GPUs  6 memory  7 counters  8 flags  9 errors
 ↑/↓ scroll   s snapshot   ←/→ 1-9 pages   ? help   refresh 1.0 s (+/-)   p pause   r reset rates   q quit
```

```
 White Whale   CONNECTED   uptime 2m54s   Steps & speculation ▸ a timing   more below: j/k                decode 0 tok/s
╭ step time (rolling window) ───────────────────────────────────────╮
│p50                 23.49 ms                                       │
│p95                 99.32 ms                                       │
│max                 99.32 ms                                       │
│mean                29.51 ms                                       │
│forward p50              n/a                                       │
│forward p95              n/a                                       │
│window       11 of 256 steps                                       │
╰───────────────────────────────────────────────────────────────────╯
╭ step time histogram (since boot, idle interval) ──────────────────╮
│bucket      interval  since boot  share  distribution          mark│
│< 5 ms             0           0     0%                            │
│5–10 ms            0           0     0%                            │
│10–20 ms           0           4    36%  █████████████             │
│20–50 ms           0           6    55%  ████████████████████  p50 │
│50–100 ms          0           1     9%  ███                   p95 │
│100–200 ms         0           0     0%                            │
│200–500 ms         0           0     0%                            │
│>= 500 ms          0           0     0%                            │
╰───────────────────────────────────────────────────────────────────╯
╭ forward / draft / finish ─────────────────────────────────────────╮
│not in /metrics (step_timing needs WW_STEP_TIMING=1)               │
╰───────────────────────────────────────────────────────────────────╯
╭ queue ────────────────────────────────────────────────────────────╮
│depth            0                                                 │
│waiting          0                                                 │
│in flight        0                                                 │
╭ decode tok/s · last 0m01s · now 0 · mean 0 · max 0 ──────────────────────────────────────────────────────────────────╮
│                                                                                                                      │
│                                                                                                                      │
│                                                                                                                      │
│                                                                                                                      │
│                                                                                                                      │
│                                                                                                                      │
│                                                                                                                      │
│                                                                                                                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
 White Whale · 1  2  3  4 steps ▸ timing · speculation  5  6  7  8  9
 ↑/↓ scroll   s snapshot   ←/→ 1-9 pages   ? help   refresh 1.0 s (+/-)   p pause   r reset rates   q quit
```

```
 White Whale   CONNECTED   uptime 2m58s   Memory & prefix ▸ b prefix & restores                           decode 0 tok/s
╭ prefix stores ───────────────────────────────────╮ ╭ restores by kind (prefix_grid) ──────────────────╮
│                            value  /s             │ │                                    value  /s     │
│prefix_reused_tokens            0   0             │ │active                                  1   0     │
│prefix_store_async              0   0             │ │restores_grid               [.....]     0   0     │
│prefix_store_async_bytes      0 B   0             │ │restores_pow2               [.....]     0   0     │
│prefix_store_sync_fallback      0   0             │ │restores_last_compute       [.....]     0   0     │
│prefix_store_landed             0   0             │ │restores_last_prefix        [.....]     0   0     │
│prefix_store_land_waits         0   0             │ │rows_saved                              0   0     │
│prefix_store_failed             0   0             │ │idle_restores_grid          [.....]     0   0     │
╰──────────────────────────────────────────────────╯ │idle_restores_pow2          [.....]     0   0     │
╭ prefix share ────────────────────────────────────╮ │idle_restores_last_compute  [.....]     0   0     │
│               value  /s                          │ │idle_restores_last_prefix   [.....]     0   0     │
│active             1   0                          │ │idle_rows_saved                         0   0     │
│leaders            0   0                          │ │turn_min_gap                         1024   0     │
│followers          0   0                          │ │restores_turn               [.....]     0   0     │
│restores           0   0                          │ │turn_rows_saved                         0   0     │
│chunks_shared      0   0                          │ │idle_restores_turn          [.....]     0   0     │
│rows_saved         0   0                          │ │idle_turn_rows_saved                    0   0     │
│waits_ms           0   0                          │ │turn_clips                              0   0     │
│fallbacks          0   0                          │ ╰──────────────────────────────────────────────────╯
│pinned             0   0                          │ ╭ own output ──────────────────────────────────────╮
│dropped            0   0                          │ │not in /metrics                                   │
╰──────────────────────────────────────────────────╯ │(WW_IDLE_OWN_OUTPUT / WW_PREFIX_OWN_OUTPUT_KV off)│
                                                     ╰──────────────────────────────────────────────────╯













 White Whale · 1  2  3  4  5  6 memory ▸ tiers · prefix & restores · expert cache  7  8  9
 ↑/↓ scroll   s snapshot   ←/→ 1-9 pages   ? help   refresh 1.0 s (+/-)   p pause   r reset rates   q quit
```

```
 White Whale   CONNECTED   uptime 3m00s   Counters                                                        decode 0 tok/s
╭ counters · 1–34 of 327 · / filter · j/k g/G ─────────────────────────────────────────────────────────────────────────╮
│field                                                            value    /s  avg/s                                   │
│max_seqs                                                             6     0      0                                   │
│max_live_seqs                                                       32     0      0                                   │
│swap_quantum_steps                                                  32     0      0                                   │
│requests_started                                                     1     0      0                                   │
│prefix_reused_tokens                                                 0     0      0                                   │
…
```

```
 White Whale   CONNECTED   uptime 3m01s   Runtime flags                                                   decode 0 tok/s
╭ runtime flags · generation 0 · 69 shown · 0 changed · / filter ──────────────────────────────────────────────────────╮
│0 of 69 switched since first seen · generation 0                                                                      │
│flag                              first seen                live                      switchable  state               │
│WW_FAST_ATTN_V2                   1                         1                         yes                             │
│WW_FAST_ATTN_V3                   1                         1                         yes                             │
│WW_FAST_ATTN_V3_MIN_ROWS          16                        16                        yes                             │
│WW_EXPAND_PREPARE_V2              1                         1                         yes                             │
…
```

```
 White Whale   CONNECTED   uptime 3m03s   Errors & events                                                 decode 0 tok/s
╭ health ─────────────────────────────────╮╭ events · 0 ───────────────────────────────────────────────────────────────╮
│status                  CONNECTED        ││no events yet (times are UTC; events are derived from consecutive samples) │
│GET /health      200 OK in 0.2 ms        ││                                                                           │
│uptime                      3m03s        ││                                                                           │
│last sample          03:11:42 UTC        ││                                                                           │
│request errors                  0        ││                                                                           │
│last error      none this session        ││                                                                           │
╰─────────────────────────────────────────╯│                                                                           │
╭ error counters ─────────────────────────╮│                                                                           │
│                                value  /s││                                                                           │
│suspend_failures                    0   0││                                                                           │
…
```

### Capture 2026-12-12: panels and gauges

`ww-top --screen 120x40 --page 1` on 2026-12-12 against the engine on `:8001`.

- The engine: a benchmark session's `white-whale-bench` container, image `white-whale:70dfce5`, idle between requests
  (nothing in flight, the last requests done).
- `--screen` takes two samples, so each trend has one column.
- It shows the whale's first frame in place of the title, with the status strip beside it.
- In colour the whale is bold white with a cyan eye and a light-blue spout, the gauge fills are solid, the phase is a
  badge and the strip is green.

```
 ⠀⠀⠀⢄⡠⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⡶⣂⡤⠀⠀ rev 70dfce5   DeepSeek V4.1 Flash   up 57m05s   healthy
 ⣴⡞⢻⣿⣿⣿⣿⣶⣶⣤⣤⣤⣤⣾⣟⡋⠁⠀⠀⠀ http://127.0.0.1:8001
 ⠙⠿⣿⡿⠟⠻⠿⠿⠿⠿⠿⠿⠿⠛⠛⠛⠂⠀⠀⠀ ━━ OK       ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
╭ Generation (decode) · tok/s ─────────────────────────────╮╭ Prompt processing & first token ─────────────────────────╮
│ █▀█   █▀█                0 generating, each   n/a tok/s  ││ prompt processing    0.0 tok/s now                       │
│ █ █   █ █               → 1-min avg          n/a tok/s   ││ last big prompt   2379 tok/s (   1.1k new in   0.47 s)   │
│ ▀▀▀ ▀ ▀▀▀               1 request max        n/a tok/s   ││ session max          n/a tok/s                           │
│ 2+ requests max    n/a tok/s,   n/a each                 ││ first token [####|.........................] 0-2 s       │
│ of max seen    [....................] n/a %              ││   256 ms last request     251 ms median of last 16       │
╰──────────────────────────────────────────────────────────╯╰──────────────────────────────────────────────────────────╯
╭ Generation · last 5 min ·    0.0 tok/s ──────────────────╮╭ First token · last 5 min ·   256 ms ─────────────────────╮
│                                                          ││                                                          │
│                                                          ││                                                          │
│                                                          ││                                                          │
│                                                          ││                                                          │
│ min    n/a · avg    n/a · max    n/a tok/s               ││ min     n/a · avg     n/a · max     n/a ms               │
╰──────────────────────────────────────────────────────────╯╰──────────────────────────────────────────────────────────╯
╭ Active requests ·  0 generating ·  0 reading prompt ·  0 waiting ────────────────────────────────────────────────────╮
│ request             phase               prompt   generated          speed  first token  running for                  │
│ req_6b1cb532001fb9  done             38.7k tok      67 tok    235.0 tok/s       256 ms        0m00s                  │
│ req_6b1cb531001fb2  done             38.7k tok      66 tok    237.2 tok/s       262 ms        0m00s                  │
│ req_6b1cb52f001fa9  done             38.5k tok     115 tok    274.1 tok/s       260 ms        0m00s                  │
│ req_6b1cb4fe001f10  done             38.5k tok    7.9k tok    163.7 tok/s       251 ms        0m48s                  │
│ req_6b1cb4e8001ec7  done             38.4k tok    4.6k tok    230.3 tok/s       256 ms        0m20s                  │
│ req_6b1cb4af001e1f  done             38.3k tok    8.2k tok    150.5 tok/s        66 ms        0m54s                  │
│ req_6b1cb4ab001e0d  done             40.5k tok     176 tok    230.8 tok/s       249 ms        0m01s                  │
│   9 more on page 3 (requests)                                                                                        │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭ Efficiency ──────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ drafts accepted [########....]  63 %   prompt cache [############]  97 %   request slots [............]  0 of  6     │
│ tokens saved   7.40M since start   accepted now  63 %   peak slots  2     0 of  32 conversations held                │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭ Hardware ────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ GPU 1    busy [..........]   0 %   memory [##########]  98 % 93.8/95.6 GiB   power [..........]   2 %    28 C        │
│ GPU 2    busy [..........]   0 %   memory [##########]  98 % 93.9/95.6 GiB   power [..........]   3 %    27 C        │
│ prompt (prefix) cache      RAM [############] 100 %   6.0/6.0 GiB   disk [##..........]  19 % 12.4/64.0 GiB          │
│ paused-conversation swap   RAM [............]   0 %  0 B/48.0 GiB   disk [............]   0 % 0 B/128.0 GiB          │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
 White Whale · 1 overview  2 engine  3 requests  4 steps  5 GPUs  6 memory  7 counters  8 flags  9 errors
 s snapshot   ←/→ 1-9 pages   ? help   refresh 1.0 s (+/-)   p pause   r reset rates   q quit
```

### Capture 2026-12-12: calm overview

Changed since: the footer lists the tabs 1–9 in numeric order in both modes ([Pages](#pages)); the header has no
`active · waiting` field (the counts are in the `Active requests` title) and no `every 1.0s` (the footer shows
`refresh 1.0 s (+/-)`).

`ww-top --screen 120x40 --page 1` and `--page 2` on 2026-12-12 against the engine on `:8001` (a benchmark session's
`white-whale-bench` container, image `white-whale:70dfce5`, one agent request generating). Page 1 without the key
source, tokens per step and totals; fixed-width fields; one blank line between blocks. `--screen` takes two samples,
so each trend has one column.

```
 White Whale   rev 70dfce5   model DeepSeek V4.1 Flash   up  4m34s   healthy                     1 active ·  0 waiting
 http://127.0.0.1:8001   every 1.0s

── Speed right now ─────────────────────────────────────────────────────────────────────────────────────────────────────
 generation (decode)           173.7 tok/s    1 generating ×   173.7 tok/s each   max seen   173.7 tok/s
 prompt processing (prefill)     0.0 tok/s now   last big prompt  1959.6 tok/s (   1.4k new tokens in   0.72 s)
 time to first token           122 ms last request     207 ms median of last 15

── generation speed while generating · last 5 min ─────────  ── time to first token · last 5 min ───────────────────────
█
█
█
█
min   173.7 · avg   173.7 · max   173.7 tok/s                min     n/a · avg     n/a · max     n/a ms

── Requests ·  1 active ────────────────────────────────────────────────────────────────────────────────────────────────
 request             phase               prompt   generated          speed  first token  running for
 req_6b1ca9f8000336  generating       37.9k tok    5.0k tok    201.7 tok/s       122 ms        0m29s
 req_6b1ca9d20002a9  done             53.0k tok    8.2k tok    225.7 tok/s       118 ms        0m36s
 req_6b1ca9c2000279  done             50.6k tok    2.4k tok    172.7 tok/s       721 ms        0m14s
 req_6b1ca9b7000252  done             48.9k tok    1.6k tok    167.8 tok/s       319 ms        0m10s
 req_6b1ca9b4000245  done             48.6k tok     104 tok    256.6 tok/s        83 ms        0m00s
  10 more on page 3 (requests)

── Efficiency ──────────────────────────────────────────────────────────────────────────────────────────────────────────
 prompt cache          89 % of prompt tokens served from cache (last 15 requests)   tokens saved  648.0k since start
 speculative decoding  66 % of drafted tokens accepted since start   now  61 %
 concurrency           1 of  6 request slots busy   peak  1     1 of  32 conversations held

── Hardware ────────────────────────────────────────────────────────────────────────────────────────────────────────────
 GPU 1    busy  86 %   memory 94.0 / 95.6 GiB   power 332 W    42 C
 GPU 2    busy  94 %   memory 92.7 / 95.6 GiB   power 365 W    42 C
 cache tiers   prompt (prefix) cache       2.3 / 6.0 GiB RAM ·      1.2 / 64.0 GiB disk
 paused-conversation swap      0 B / 48.0 GiB RAM ·     0 B / 128.0 GiB disk




 1 overview  3 requests  5 gpus  9 errors  2 engine  4 steps  6 memory  7 counters  8 flags
 s snapshot   ←/→ 1-9 pages   ? help   p pause   +/- interval   r reset rates   q quit
```

```
 White Whale   CONNECTED   uptime 4m35s   Engine (tuner summary)                                      decode 164.0 tok/s
engine                                 session totals                         decode step
engine                  White Whale    requests served                   14   p50                  16.81 ms
image                           n/a    tokens generated               43.1k   p95                  22.79 ms
revision               70dfce517fc9    tok/s per request    183.5 (last 14)   max                  27.81 ms
uptime                        4m35s    first token avg      701 ms (all 15)   forward / step            n/a
boot                         77.4 s    first token p95    2167 ms (last 15)   draft / step              n/a
/health               200 in 0.2 ms    errors                             2   finish / step             n/a
api key   LITELLM_MASTER_KEY (.env)                                           rows / step               n/a
                                       speculation                            sessions / step           n/a
expert cache (per step)                proposed / round             2.56      tokens / step            2.59
hits                        627.26     accepted / round             1.59      steps/s                  63.3
misses                        3.92     acceptance                 62.1 %      spec k multi / solo     7 / 9
fills                         3.92     learned / lookup  n/a (no metric)
evictions                     3.92     gate truncations  n/a (no metric)      prefix restores / min
hit ratio                   99.4 %                                            grid                     0.0
cold from cache      51.9 % (boot)     prefill                                last compute / prefix    0.0
cold from host       48.1 % (boot)     prompt tok/s now                  0    turn                     0.0
resident / capacity  12902 / 12902     ctx tok/s (est.)              164.0    own output               0.0
                                       last prompt tok/s              1960    share                    0.0
hop / peer waits                       last prompt        1412 tok, 0.72 s    all (prefix tier)        0.0
staging / wait  25.1 us                prefilling                        0    turn clips               0.0
staging / step  1.00 ms                idle tool prefill             27200    tokens reused / min        0
tp / wait       34.0 us                prompt chunk        n/a (no metric)
tp / step       5.97 ms                                                       GPUs
collect / wait  18.2 us                runtime flags                          GPU1 util / VRAM     89 % / 94.0 GiB
collect / step  0.72 ms                changed since boot      0              GPU2 util / VRAM     94 % / 92.7 GiB
                                       generation              0              both busy         100 % of 2 samples
errors
request errors            2
http 5xx                  0
http 4xx                  2
OOM retries              23
scratch fails             0
Xid             n/a (dmesg)



 1 overview  3 requests  5 gpus  9 errors  2 engine  4 steps  6 memory  7 counters  8 flags
 ↑/↓ scroll   s snapshot   ←/→ 1-9 pages   ? help   p pause   +/- interval   r reset rates   q quit
```

### Capture 2026-12-11: two-audience overview

Superseded on 2026-12-12 by the [calm overview](#capture-2026-12-12-calm-overview).

`ww-top --screen 120x40 --page 1` and `--page 2` on 2026-12-11 against the engine on `:8001` (a benchmark session's
`white-whale-bench` container, image `white-whale:70dfce5`, one agent request generating). `--screen` takes two
samples, so each trend has one column.

```
 White Whale   rev 70dfce5   model DeepSeek V4.1 Flash   up 13m44s   healthy   1 active · 0 waiting
 http://127.0.0.1:8001   key: LITELLM_MASTER_KEY from /home/theo/llm/models/.env   every 1.0s
── Speed right now ─────────────────────────────────────────────────────────────────────────────────────────────────────
 generation (decode)         204.6 tok/s   1 request   max seen 205.0 tok/s
 prompt processing (prefill) 0 tok/s now   last big prompt 4679 tok/s (1.6k new tokens in 0.35 s)
 time to first token         64 ms last request   297 ms median of last 17
 tokens per step             3.5   (speculative decoding: ~3.5 tokens accepted per model pass)   acceptance 67 %
── generation speed while generating · last 5 min ─────────  ── time to first token · last 5 min ───────────────────────
█
█
█
█
█
█
█
█
min 204.6 · avg 204.6 · max 204.6 tok/s                      no data yet
── Requests · 1 active ─────────────────────────────────────────────────────────────────────────────────────────────────
 request             phase          prompt  generated        speed  first token  running for
 req_6b1c9e11000541  generating  37.9k tok   4.8k tok  211.8 tok/s        64 ms        0m23s
 req_6b1c9e02000528  done        64.3k tok   3.5k tok  325.5 tok/s       352 ms        0m11s
 req_6b1c9df900051b  done        62.7k tok   1.5k tok  313.6 tok/s      1698 ms        0m06s
 req_6b1c9de10004fc  done        58.7k tok   3.9k tok  187.2 tok/s       676 ms        0m21s
 req_6b1c9dc90004cf  done        54.4k tok   4.3k tok  193.5 tok/s      1997 ms        0m24s
 12 more on page 3 (requests)
── Efficiency ──────────────────────────────────────────────────────────────────────────────────────────────────────────
 prompt cache         90 % of prompt tokens served from cache (last 17 requests)   tokens saved 1.53M since start
 speculative decoding 66 % of drafted tokens accepted since start   now 67 %
 concurrency          1 of 6 request slots busy   peak 1   1 of 32 conversations held
── Hardware ────────────────────────────────────────────────────────────────────────────────────────────────────────────
 GPU 1    busy 86 %   memory 93.8 / 95.6 GiB   power 347 W   44 C
 GPU 2    busy 92 %   memory 93.6 / 95.6 GiB   power 377 W   44 C
 cache tiers   prompt (prefix) cache 3.6 / 6.0 GiB RAM · 3.6 / 64.0 GiB disk
 paused-conversation swap 0 B / 48.0 GiB RAM · 0 B / 128.0 GiB disk
── Totals since the engine started (13m44s ago) ────────────────────────────────────────────────────────────────────────
 requests served 36   tokens generated 136.3k   avg generation speed 192.6 tok/s per request (last 16 finished)
 first token avg 695 ms (all 37)   p95 1895 ms (last 17)
 errors 0   last error none
 1 overview  3 requests  5 gpus  9 errors  2 engine  4 steps  6 memory  7 counters  8 flags
 s snapshot   ←/→ 1-9 pages   ? help   p pause   +/- interval   r reset rates   q quit
```

```
 White Whale   CONNECTED   uptime 13m45s   Engine (tuner summary)                                     decode 186.6 tok/s
engine                                 decode step                            speculation
engine      White Whale                p50                  16.85 ms          proposed / round             2.88
image               n/a                p95                  21.84 ms          accepted / round             2.05
revision   70dfce517fc9                max                  23.14 ms          acceptance                 71.2 %
uptime           13m45s                forward / step            n/a          learned / lookup  n/a (no metric)
boot             77.2 s                draft / step              n/a          gate truncations  n/a (no metric)
/health   200 in 0.2 ms                finish / step             n/a
                                       rows / step               n/a          expert cache (per step)
prefix restores / min                  sessions / step           n/a          hits                        658.14
grid                     0.0           tokens / step            3.05          misses                        5.91
last compute / prefix    0.0           steps/s                  61.2          fills                         5.91
turn                     0.0           spec k multi / solo     7 / 9          evictions                     5.91
own output               n/a                                                  hit ratio                   99.1 %
share                    0.0           prefill                                cold from cache      50.1 % (boot)
all (prefix tier)        0.0           prompt tok/s now                  0    cold from host       49.9 % (boot)
turn clips               0.0           ctx tok/s (est.)              186.6    resident / capacity  12902 / 12902
tokens reused / min        0           last prompt tok/s              4679
                                       last prompt        1649 tok, 0.35 s    hop / peer waits
GPUs                                   prefilling                        0    staging / wait  25.7 us
GPU1 util / VRAM     91 % / 93.8 GiB   idle tool prefill                 0    staging / step  1.03 ms
GPU2 util / VRAM     94 % / 93.6 GiB   prompt chunk        n/a (no metric)    tp / wait       34.8 us
both busy         100 % of 2 samples                                          tp / step       6.13 ms
                                       runtime flags                          collect / wait  19.7 us
errors                                 changed since boot      0              collect / step  0.79 ms
request errors            0            generation              0
http 5xx                  0
http 4xx                  0
OOM retries              72
scratch fails             0
Xid             n/a (dmesg)







 1 overview  3 requests  5 gpus  9 errors  2 engine  4 steps  6 memory  7 counters  8 flags
 ↑/↓ scroll   s snapshot   ←/→ 1-9 pages   ? help   p pause   +/- interval   r reset rates   q quit
```

## Tests

Each entry lists what the test or test group checks.

- **`metrics::tests`:**
  - rates, counter resets clamped to 0, ratios, derived series from two samples, flattening;
  - the proposed-schema fixture (fallbacks, histogram deltas);
  - the engine-serializer fixture (`metrics-engine.json`: rates from the new totals, rows, histogram, unix ms) and the
    live fixture.
- **`gpu::tests`:** the `nvidia-smi` CSV parser with `[N/A]` / `[Not Supported]` fields and a comma in the name; the
  `PATH` lookup behind the `--no-gpu` fallback.
- **`config::tests`:** base, key and GPU resolution order (including the in-container port and GPU defaults), the
  retired-prefix names not read, env-file order, the `serve --port` parser.
- **`tests/stub.rs`:** `--json` and `--screen` against an in-process HTTP stub serving the fixtures:
  - the fixtures: `metrics-sample.json`, recorded from the live engine; `metrics-proposed.json`;
    `metrics-engine.json`, the engine's serializer;
  - `--screen --page N` for pages 1–9, `--page 10` rejected;
  - `--mode tuner` starts on page 2 with the same sidebar tree as `user`; `--no-color`;
  - 401 and connection-refused handling; the key never printed; the no-terminal fallback.
- **`tests/pages.rs`, keys:**
  - `left_right_arrows_visit_all_twelve_stops_in_order_and_wrap` (`→` through the 12 stops, wrapping, `←` back);
  - `page_switching_keys` (digits, `Tab` = `→`, same sequence in both modes);
  - `up_down_scroll_every_list_without_changing_the_stop` (`↑`/`↓`, `j`/`k`, `Shift`+`↑`/`↓`, `[`/`]`, `g`/`G`,
    wheel on requests, counters, flags, steps);
  - `numbers_jump_to_a_page_at_its_first_item`;
  - `sidebar_highlight_follows_left_right` (exactly one lit row, the open stop);
  - `enter_opens_the_selected_request_and_esc_closes_it`;
  - `optional_page_keys_only_duplicate_letter_keys` (grep of the key map: no `PgUp`/`PgDn`/`Home`/`End` arm without a
    letter twin, same effect as the twin, none in the footer);
  - `esc_clears_filters_only`; `letter_keys_do_nothing`; `--page` parsing.
- **`tests/pages.rs`, sidebar:**
  - `sidebar_full_numbers_or_hidden_by_width` (full tree at 120 and 180, numbers at 100–119, hidden at 90 with the
    footer tabs);
  - `sidebar_highlights_the_item_and_bolds_its_parent`;
  - `every_item_renders_whole_with_its_breadcrumb_colour_on_and_off` (90 to 170 columns);
  - `footer_and_help_name_the_arrow_keys` (the exact key row on every stop at 120 and 180 columns, the `?` overlay
    lists the stops in walk order).
- **`tests/pages.rs`, pages:**
  - every page at 120x40 and 200x60 with every fixture (plus `metrics-v2-live.json`, production `/metrics` of
    2026-12-11), each drawn header and title whole and its sidebar row;
  - numeric page order in both modes; the narrow footer tabs at 99 and 80 columns; the `?` page list in numeric order;
  - requests sort (`o`, live rows first), selection and sideways scroll; counters and flags filters;
  - the help overlay; colour on and off give the same text;
  - `engine_page_shows_decode_first_and_errors_last` (section order, `decode by concurrency` top-left at 120 and 180).
- **`tests/pages.rs`, overview:**
  - every panel's labels and gauges at 120 and 170 columns;
  - three whale animation ticks move the whale but no label (`whale.rs` unit tests: every frame 14 cells wide, the
    animation switches; `tests/stub.rs`: `--screen` with and without `--no-animation` shows frame 0);
  - the same text with colour on and off and no colour at all with `--no-color`; hero, gauge-fill, badge, strip and
    border colours;
  - the status strip states; fixed-width gauge text and block digits;
  - no internal terms and none of the moved fields on page 1;
  - the collapsed overview at 100 columns; the drop order at 80, 90 and 100 columns;
  - the generation speed at 80–200 columns and the status-bar rate on pages 2–9; per-request split and colours.
- **`tests/pages.rs`, stability:** `user_overview_labels_never_move`:
  - page 1 at 120x40 (100 page columns; the labels of the narrow variants listed) and 140x40;
  - from a small snapshot (no requests) and a large one (five requests, 12,345.6 tok/s);
  - every label at the same row and column in both frames;
  - the per-concurrency line (`n/a` and `2+` vs five-digit maxima at 12 requests) ends at the same column.
- **`tests/pages.rs`, concurrency maxima:** `concurrency_session_maxima`: a 1 → 3 → 1 generating sequence; transition
  intervals skipped, C1 and C3 maxima, the page 1 line at 120 and 100 columns, page 2's C1 to C6 table, `r` clears
  them.
- **`tests/pages.rs`, pages 2 and 9:** the engine page's labels (API key source, session totals) at 120 and 170
  columns and its `?` glossary; page 9's request error count and last error.
- **`tests/localtime.rs`:** local times under `TZ=America/Los_Angeles`, `UTC` and `Asia/Kolkata` for a fixed epoch:
  - clock, offset (`UTC−08:00`, summer `UTC−07:00`), page 9 events title, last sample and last error;
  - `--json` and CSV keep unix ms.
- **`tests/pages.rs`, `tests/stub.rs`, `/metrics` v3 cells:** each cell with the engine-serializer fixture and with an
  older sample (`n/a` or the labelled fallback):
  - the prefix kind labels and the details pane (page 3);
  - learned vs lookup on pages 2 and 4a;
  - the boot column and "switched since boot" for a flag switched before ww-top started (page 8, page 2);
  - `health` in `/metrics` skips `GET /health`, an older engine is still probed.
- **`tests/engine_top.rs` (root crate):**
  - `white-whale top --json` and `--screen 120x40` against a stub with the key in `LITELLM_MASTER_KEY` (as in the
    container); the no-terminal fallback;
  - `white-whale white-whale top` (image entrypoint) and global flags before `top`;
  - help and errors under the `white-whale top` name; the engine's `--help` lists every subcommand.
- **`cli_tests` in `src/main.rs`:** check the engine's clap arguments and the own-name stripping.
