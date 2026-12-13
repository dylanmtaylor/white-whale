#!/usr/bin/env python3
"""Tiny fake engine for exercising warm_bracket.py on the CPU (no GPU, no container).

Implements the runtime-flags endpoint spec (GET/POST /admin/flags, POST /admin/flags/reset, /metrics with
runtime_flags_generation and a runtime_flags block, bearer / x-api-key auth) plus POST /mock/run, which simulates
one harness step (prime, prime-coding, prime-25k, prime-app, pre, c6, c1, 25k, needle, app) and returns the JSONL records the real client tool
would print. Step-timing lines go to --log in `docker logs -t` format, accumulated over 256 multi-session steps
across phases exactly as the engine does (so the arm-straddling window is reproduced).

Mock flags (switchable): WW_MOCK_SPEED (step-time multiplier, float > 0), WW_MOCK_BREAK_HASH (1: row 0 of every
coding wave differs), WW_MOCK_FAULT (1: an 'error 700' line during the next step), plus a few real flag names.
Not switchable: WW_MOE_CACHE_GIB, WW_DECODE_ARENA_MIB (400). --conflict-once: the first POST /admin/flags answers
409 once. --step-timing-metrics: also export cumulative step_timing counters in /metrics (the requested engine
extension). The prime restores (fast, prefix_reused_tokens) when --prefix-dir already holds the marker of a
previous session; otherwise it primes "cold" and writes the marker.

POST /v1/chat/completions (streamed, for the turn-TTFT chain / resend tests): prompt tokens = len(JSON of the
messages) // 4; the prompt restores the longest message prefix an earlier request sent (floored to 64 tokens); the
output is a function of the messages, and of `seed` when `temperature` > 0; it logs `prefix grid restore=` and
`prefill tokens=` lines and keeps `/metrics` `requests[]` rows. GET /mock/requests returns the bodies received.
"""
import hashlib
import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warm_bracket as wb  # noqa: E402
app_build = wb.app_build

SWITCHABLE = {"WW_MOCK_SPEED", "WW_MOCK_BREAK_HASH", "WW_MOCK_FAULT", "WW_SPLIT_ARGMAX",
              "WW_INDEX_SELECT_RADIX", "WW_FAST_ATTN_V2", "WW_UPLOAD_STREAM", "WW_TREE_LOWCONF",
              "WW_TREE_LOWCONF_WIDTH", "WW_TREE_LOWCONF_DEPTH", "WW_TREE_LOWCONF_MAX_CONF"}
BOOT_ONLY = {"WW_MOE_CACHE_GIB", "WW_DECODE_ARENA_MIB"}
BOOT = {"WW_MOCK_SPEED": "1.0", "WW_SPLIT_ARGMAX": "1", "WW_INDEX_SELECT_RADIX": "1", "WW_FAST_ATTN_V2": "1",
        "WW_UPLOAD_STREAM": "attn,route", "WW_MOE_CACHE_GIB": "80", "WW_DECODE_ARENA_MIB": "128"}
# steps per wave, forward ms at speed 1.0, sessions per step
SHAPE = {"pre": (170, 41.3, 6), "c6": (170, 41.3, 6), "c1": (118, 19.5, 1), "25k": (235, 40.0, 6), "prime-coding": (170, 41.3, 6),
         "prime-25k": (235, 40.0, 6)}


def now_ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "000Z"


class State:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.flags = dict(BOOT)
        self.gen = 0
        self.conflict = a.conflict_once
        self.m: dict[str, Any] = dict(requests_started=0, prefix_reused_tokens=0, batch_steps=0, multi_decode_steps=0,
                      multi_sequence_steps=0, six_target_passes=0, logical_active=0, active=0, prefilling=0,
                      decoding=0, processed_tokens=0, spec_k=7, spec_k_solo=9, spec_k_solo_steps=0,
                      spec_k_multi_steps=0, hop_fusion_enabled=1, hop_fusion_tp_fused=0, hop_fusion_collect_fused=0,
                      upload_stream_uploads=0, split_argmax_steps=0)
        self.arena = dict(enabled=False, decode_expert_fills=0)
        self.arena2 = dict(enabled=True, arena_v2_bytes=268435456, arena_v2_high_water=263870976, arena_v2_hits=0,
                           arena_v2_grows=6, arena_v2_fallbacks=0, arena_v2_survivors=0)
        self.acc: dict[str, float] = dict(steps=0, sessions=0.0, rows=0.0, width=0.0, draft=0.0, fwd=0.0, fin=0.0)
        self.cum: dict[str, float] = dict(steps=0, forward_ms_sum=0.0, draft_ms_sum=0.0, finish_ms_sum=0.0, sessions_sum=0.0,
                        rows_sum=0.0, draft_tokens_sum=0.0)
        self.stored: dict[str, int] = {}   # sha of a message-prefix JSON -> its tokens
        self.bodies: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.log = open(a.log, "a", buffering=1)
        self.log.write(f"{now_ts()} serving on 127.0.0.1:{a.port} (mock)\n")

    def metrics(self):
        m = dict(self.m, decode_arena=dict(self.arena), decode_arena_v2=dict(self.arena2),
                 runtime_flags_generation=self.gen,
                 runtime_flags=dict(generation=self.gen, flags=dict(self.flags), boot=dict(BOOT),
                                    changed={k: v for k, v in self.flags.items() if BOOT.get(k) != v}),
                 health=dict(status=200, ok=True))
        # Per-source draft split (`spec`); the mock drafts nothing, so both sources stay 0.
        zero = dict(proposed=0, accepted=0, rounds=0)
        m["spec"] = dict(learned=dict(zero), lookup=dict(zero), step=dict(learned=dict(zero), lookup=dict(zero)))
        if self.a.step_timing_metrics:
            m["step_timing"] = dict(self.cum)
        m["requests"] = [dict(r) for r in self.rows[-16:]]
        return m

    def chat(self, body, arrival):
        """One mock chat completion: (SSE data lines, usage). Restores the longest stored message prefix."""
        msgs = body.get("messages") or []
        self.bodies.append(body)
        tok = lambda k: len(json.dumps(msgs[:k])) // 4  # noqa: E731
        sha = lambda k: hashlib.sha256(json.dumps(msgs[:k]).encode()).hexdigest()  # noqa: E731
        prompt = tok(len(msgs))
        restored = 0
        for k in range(len(msgs), 0, -1):
            if sha(k) in self.stored:
                restored = min(self.stored[sha(k)], max(prompt - 1, 0)) // 64 * 64
                break
        for k in range(1, len(msgs) + 1):
            self.stored[sha(k)] = tok(k)
        seed = body.get("seed") if body.get("temperature") else None
        h = hashlib.sha256((json.dumps(msgs) + f"|{seed}").encode()).hexdigest()[:12]
        n = min(int(body.get("max_tokens") or 16), 3)
        prefill_s = 0.001 * (prompt - restored) / 100
        if restored:
            self.log.write(f"{now_ts()} prefix grid restore=last_compute tokens={restored} prompt={prompt} rows_saved=0\n")
        self.log.write(f"{now_ts()} prefill tokens={prompt} reused={restored} seconds={prefill_s:.3f}\n")
        self.m["requests_started"] += 1
        self.m["prefix_reused_tokens"] += restored
        self.m["batch_steps"] += n
        self.rows.append(dict(id=f"mock-{len(self.rows)}", phase="done", started_at=int(arrival * 1000),
                              prepare_ms=0.5, prompt_tokens=prompt, prompt_tokens_done=prompt, generated_tokens=n,
                              ttft_ms=round(1000 * (time.time() - arrival) + 1000 * prefill_s, 3), steps=n,
                              restored_prefix_tokens=restored, restore_kind="exact" if restored else "none",
                              restore_label="last_compute" if restored else "none", restore_rows=0,
                              decode_ms=round(1000 * max(time.time() - arrival - prefill_s, 0.0), 3),
                              finished_at=int(time.time() * 1000)))
        deltas = [dict(reasoning_content=f"r{h}")] + [dict(content=f"c{h}-{i}") for i in range(n - 1)]
        events = [dict(choices=[dict(index=0, delta=d, finish_reason=None)]) for d in deltas]
        events.append(dict(choices=[dict(index=0, delta={}, finish_reason="length" if n >= 3 else "stop")]))
        events.append(dict(choices=[], usage=dict(prompt_tokens=prompt, completion_tokens=n,
                                                  prompt_tokens_details=dict(cached_tokens=restored),
                                                  completion_tokens_details=dict(reasoning_tokens=1))))
        return [json.dumps(e) for e in events] + ["[DONE]"]

    def set_flags(self, s):
        if not isinstance(s, dict):
            return 400, {"error": "body must be {\"set\": {...}}"}
        s = wb.ww_env.normalize(s)  # legacy-prefix names are aliases, as in the engine
        for k, v in s.items():
            if k in BOOT_ONLY:
                return 400, {"error": f"{k} is not switchable (boot-time)"}
            if k not in SWITCHABLE:
                return 400, {"error": f"unknown flag {k}"}
            if k == "WW_MOCK_SPEED" and v != "":
                try:
                    assert float(v) > 0
                except (ValueError, AssertionError):
                    return 400, {"error": f"invalid value {v!r} for {k}"}
        if self.conflict:
            self.conflict = False
            return 409, {"error": "engine busy; retry when idle"}
        if self.m["logical_active"]:
            return 409, {"error": "engine busy; retry when idle"}
        for k, v in s.items():
            if v == "":
                self.flags.pop(k, None)
            else:
                self.flags[k] = v
        self.gen += 1
        if self.a.reset_step_timing:
            self.acc = dict.fromkeys(self.acc, 0.0)
        return 200, {"applied": s, "generation": self.gen, "quiesced": True}

    def reset(self):
        applied = {k: BOOT.get(k, "") for k in set(self.flags) | set(BOOT) if self.flags.get(k) != BOOT.get(k)}
        self.flags = dict(BOOT)
        self.gen += 1
        if self.a.reset_step_timing:
            self.acc = dict.fromkeys(self.acc, 0.0)
        return {"applied": applied, "generation": self.gen, "quiesced": True}

    def steps(self, n, sessions, fwd):
        """Account n decode steps; multi-session steps feed the 256-step timing window like the engine."""
        for _ in range(n):
            self.m["batch_steps"] += 1
            if sessions < 2:
                self.m["spec_k_solo_steps"] += 1
                continue
            self.m["multi_decode_steps"] += 1
            self.m["multi_sequence_steps"] += 1
            self.m["spec_k_multi_steps"] += 1
            a = self.acc
            a["steps"] += 1
            a["sessions"] += sessions
            a["rows"] += sessions * 6.2
            a["width"] += 37
            a["draft"] += 7.0
            a["fwd"] += fwd
            a["fin"] += 1.9
            for k, v in (("forward_ms_sum", fwd), ("draft_ms_sum", 7.0), ("finish_ms_sum", 1.9),
                         ("sessions_sum", sessions), ("rows_sum", sessions * 6.2), ("draft_tokens_sum", 37)):
                self.cum[k] += v
            self.cum["steps"] += 1
            if a["steps"] == 256:
                self.log.write(f"{now_ts()} step-timing steps=256 sessions={a['sessions'] / 256:.2f} "
                               f"base_rows={a['rows'] / 256:.1f} draft_width={a['width'] / 256:.1f} "
                               f"draft_ms={a['draft'] / 256:.2f} forward_ms={a['fwd'] / 256:.2f} "
                               f"finish_ms={a['fin'] / 256:.2f}\n")
                self.acc = dict.fromkeys(a, 0.0)

    def app(self, speed, tasks=None):
        """tools/app_build.py records for the app phase: per task 3 requests, 600 decode steps at 15 ms x speed,
        learned rounds with 1.3 accepted per step, one speculative log line per request (as the engine prints them)."""
        recs = []
        for i, tid in enumerate(tasks or app_build.TASK_IDS):
            task = app_build.TASK_BY_ID[tid]
            t0 = time.time()
            before = self.m["batch_steps"]
            rows = []
            for r in range(3):
                self.m["requests_started"] += 1
                self.steps(200, 1, 15.0 * speed)
                self.log.write(f"{now_ts()} speculative source=learned rounds=200 proposed=280 accepted=260\n")
                rows.append(dict(turn=r, request=0, output_tokens=460, reasoning_tokens=300, decode_s=3.0 * speed,
                                 finish="stop", tool_calls=[], reasoning_deltas=300, content_deltas=160))
            time.sleep(0.01)
            sha = app_build.hashlib.sha256(tid.encode()).hexdigest()
            if self.flags.get("WW_MOCK_BREAK_HASH") == "1" and i == 0:
                sha = "deadbeef" + sha[8:]
            tokens = sum(x["output_tokens"] for x in rows)
            recs.append(dict(task=tid, project=task["project"], requests=3, output_tokens=tokens, reasoning_tokens=900,
                             thinking_share=round(900 / tokens, 4), decode_s=9.0 * speed,
                             decode_tok_s=round((tokens - 3) / (9.0 * speed), 2), t0=t0, t1=time.time(), sha256=sha,
                             metrics_delta=dict(batch_steps=self.m["batch_steps"] - before), rows=rows))
        return recs + [app_build.summary(recs, 1)]

    def run(self, body):
        step = body["step"]
        speed = float(self.flags.get("WW_MOCK_SPEED", "1") or 1)
        if self.flags.get("WW_MOCK_FAULT") == "1":
            self.log.write(f"{now_ts()} CUDA error 700 (illegal memory access) in decode step; terminating worker\n")
        self.m["logical_active"] = self.m["active"] = self.m["decoding"] = body.get("clients", 6)
        try:
            if step == "prime":
                marker = Path(self.a.prefix_dir) / "mock-prime.kv"
                warm = marker.exists()
                self.m["requests_started"] += 6
                if warm:
                    self.m["prefix_reused_tokens"] += 6 * (wb.PRIME_INPUT - 64)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text("mock prefix snapshot\n")
                self.steps(46, 6, 41.3 * speed)
                time.sleep(0.05)
                rows = [dict(agent=i, sha256=h + "0" * 56) for i, h in enumerate(wb.PRIME_REF)]
                return [dict(round=0, seed=wb.PRIME_SEED, seconds=4.0 if warm else 210.0, rows=rows)]
            if step == "needle":
                self.m["requests_started"] += len(wb.NEEDLE_REF)
                recs = [dict(depth=d, ok=d == 0.95, content_sha=c, reasoning_sha=r, finish="length" if d == 0.3 else "stop")
                        for d, (c, r) in wb.NEEDLE_REF.items()]
                if self.flags.get("WW_MOCK_BREAK_HASH") == "1":
                    recs[0]["reasoning_sha"] = "bad6440fb197"
                return recs
            if step in ("app", "prime-app", "app-short", "prime-app-short"):
                return self.app(speed)
            if step in ("plan1", "prime-plan1"):
                return self.app(speed, app_build.PLANNING_IDS[:1])
            spw, fwd, sessions = SHAPE[step]
            fwd *= speed
            recs = []
            if step in ("pre", "c6", "c1", "prime-coding"):
                n = body["clients"]
                for w in range(body["rounds"] + 1):
                    self.m["requests_started"] += n
                    self.m["prefix_reused_tokens"] += n * 404096
                    self.steps(spw, sessions, fwd)
                    self.arena["decode_expert_fills"] += 3500 if n == 6 else 320
                    self.arena2["arena_v2_hits"] += spw * 1100
                    self.m["hop_fusion_tp_fused"] += spw * 90
                    self.m["upload_stream_uploads"] += spw * 43
                    step_ms = fwd + 9.0 if n == 6 else fwd
                    span = spw * step_ms / 1000
                    rows = [dict(agent=i, sha256=wb.A1[i] + "0" * 56, output=wb.OUTPUT, finish="length", exact=True)
                            for i in range(n)]
                    if self.flags.get("WW_MOCK_BREAK_HASH") == "1":
                        rows[0]["sha256"] = "deadbeef" + "0" * 56
                    recs.append(dict(wave=w, warmup=not w, aggregate_decode_tok_s=n * (wb.OUTPUT - 1) / span,
                                     wall_tok_s=n * wb.OUTPUT / (span + 0.3), seconds=span + 0.3, decode_span_s=span,
                                     rows=rows))
                    time.sleep(0.02)
                recs.append(dict(clients=n, measured_waves=body["rounds"]))
                return recs
            ref = wb.ref25()
            for w in range(body["waves"]):
                self.m["requests_started"] += 6
                self.steps(spw, sessions, fwd)
                self.arena["decode_expert_fills"] += 1350
                tok = 6 * 1500 / (spw * (fwd + 9.0) / 1000)
                rr = ref.get(w, {}).get("rows") or [{}] * 6
                rows = [dict(content_sha256=x.get("content_sha256"), reasoning_sha256=x.get("reasoning_sha256"),
                             usage=dict(completion_tokens=1500)) for x in rr]
                recs.append(dict(wave=w, warmup=not w, upstream_tok_s=tok * 1.03, shared_tok_s=tok,
                                 whole_wave_tok_s=tok * 0.55, rows=rows))
                time.sleep(0.02)
            return recs
        finally:
            self.m["logical_active"] = self.m["active"] = self.m["decoding"] = 0


def handler(state, key):
    class H(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def send(self, code, obj):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def authed(self):
            h = self.headers.get("Authorization", "")
            if h == f"Bearer {key}" or self.headers.get("x-api-key") == key:
                return True
            self.send(401, {"error": "missing or invalid API key"})
            return False

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            if self.path == "/health":
                return self.send(200, {"status": "ok"})
            if not self.authed():
                return
            if self.path == "/v1/models":  # the served id, as src/api.rs lists it first (tools/ww status)
                return self.send(200, {"object": "list", "data": [{"id": "DeepSeek V4.1 Flash", "object": "model"}]})
            with state.lock:
                if self.path == "/metrics":
                    return self.send(200, state.metrics())
                if self.path == "/admin/flags":
                    return self.send(200, dict(flags=dict(state.flags), boot=dict(BOOT), switchable=sorted(SWITCHABLE),
                                               generation=state.gen))
                if self.path == "/mock/requests":
                    return self.send(200, dict(bodies=state.bodies))
            self.send(404, {"error": "not found"})

        def do_POST(self):
            arrival = time.time()
            if not self.authed():
                return
            try:
                b = self.body()
            except ValueError:
                return self.send(400, {"error": "invalid JSON"})
            if self.path == "/v1/chat/completions":
                with state.lock:
                    lines = state.chat(b, arrival)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for x in lines:
                    self.wfile.write(f"data: {x}\n\n".encode())
                    self.wfile.flush()
                return
            if self.path == "/mock/run":
                with state.lock:
                    try:
                        return self.send(200, dict(records=state.run(b)))
                    except Exception as e:  # surfaced to the harness as a client failure
                        return self.send(500, {"error": repr(e)})
            with state.lock:
                if self.path == "/admin/flags":
                    return self.send(*state.set_flags(b.get("set")))
                if self.path == "/admin/flags/reset":
                    return self.send(200, state.reset())
            self.send(404, {"error": "not found"})
    return H


def secret(value):
    """--key value: env:NAME (read the environment) or file:PATH (first line of the file) keep a real key off the
    command line; anything else is the literal key (tests use non-secret literals)."""
    if value.startswith("env:"):
        return os.environ.get(value[4:], "")
    if value.startswith("file:"):
        return Path(value[5:]).read_text().splitlines()[0].strip()
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--key", required=True, help="the key: env:NAME, file:PATH or a literal (tests only)")
    ap.add_argument("--log", required=True)
    ap.add_argument("--prefix-dir", required=True)
    ap.add_argument("--port-file", help="write the bound port here once listening")
    ap.add_argument("--conflict-once", action="store_true")
    ap.add_argument("--step-timing-metrics", action="store_true")
    ap.add_argument("--reset-step-timing", action="store_true", help="reset the 256-step window on every flag change")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), BaseHTTPRequestHandler)   # handler set once the port is known
    a.port = srv.server_address[1]
    srv.RequestHandlerClass = handler(State(a), secret(a.key))
    if a.port_file:
        Path(a.port_file).write_text(str(a.port))
    srv.serve_forever()


if __name__ == "__main__":
    main()
