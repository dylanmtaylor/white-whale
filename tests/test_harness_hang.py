"""CPU tests for the harness hang capture (code review API pass 4, P1: docs/notes/code-review-api-pass4-2026-12-13.md).

The engine's step watchdog (WW_STEP_HANG_S, 300 s) used to end a hung bench engine through its fault exit about
95 s later, in the middle of the harness watchdog's forensics. Now:
- hang-capture boots pass WW_FAULT_EXIT_SECONDS=0 (lib.sh HANG_CAPTURE_ENV), so the engine reports down but stays up;
- hang/hang_watchdog.sh also fires on GET /health 503 "down" (the engine's own verdict), once;
- the fault greps (lib.sh FATAL_RE, warm_bracket.py FATAL) match the engine's `engine down: step hang: ...` line.
No GPU, no engine: stub docker and a stub HTTP server."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "harness"
LIB = HARNESS / "lib.sh"
sys.path.insert(0, str(HARNESS))
import warm_bracket  # noqa: E402

# The engine's lines (src/api/liveness.rs mark_down + step_watchdog, src/api.rs serve).
STEP_HANG_LINE = ("engine down: step hang: no inference step completed for 300 s with requests pending "
                  "(WW_STEP_HANG_S=300) (GET /health answers 503)")
EXIT_LINE = "engine down: stopping the listener (WW_FAULT_EXIT_SECONDS) and exiting"
HEALTHY = ["serving on 0.0.0.0:8001", "step timing: 256 steps", "prefix tier: restored 6 prompts",
           "stop: draining 0 open requests", "WW_STEP_HANG_S=300"]


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("SHELLOPTS", "API_KEY", "WW_API_KEY", "LITELLM_MASTER_KEY")}
    env.update(extra)
    return env


def lib(cmd, **extra):
    return subprocess.run(["bash", "-c", f'source "{LIB}" >/dev/null 2>&1; {cmd}'], capture_output=True, text=True,
                          env=clean_env(WW_BENCH_OUT=tempfile.mkdtemp(), **extra), timeout=60)


class FatalPatternTests(unittest.TestCase):
    def lib_fatal_re(self):
        r = lib('printf %s "$FATAL_RE"')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout)
        return r.stdout

    def test_both_patterns_match_the_engine_down_lines(self):
        fre = self.lib_fatal_re()
        for line in (STEP_HANG_LINE, EXIT_LINE):
            with self.subTest(line=line):
                self.assertTrue(warm_bracket.FATAL.search(line))
                r = subprocess.run(["grep", "-qE", fre], input=line + "\n", text=True)
                self.assertEqual(r.returncode, 0, f"lib.sh FATAL_RE misses {line!r}")

    def test_healthy_lines_do_not_match(self):
        fre = self.lib_fatal_re()
        for line in HEALTHY:
            with self.subTest(line=line):
                self.assertIsNone(warm_bracket.FATAL.search(line))
                self.assertNotEqual(subprocess.run(["grep", "-qE", fre], input=line + "\n", text=True).returncode, 0)

    def test_shell_and_python_lists_agree(self):
        self.assertEqual(sorted(self.lib_fatal_re().split("|")), sorted(warm_bracket.FATAL.pattern.split("|")))

    def test_prefix_grid_scan_counts_the_step_hang_line(self):
        # turn_ttft.sh's fault() and prefix_grid.sh read this count
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("\n".join(HEALTHY + [STEP_HANG_LINE]) + "\n")
            r = subprocess.run([sys.executable, "-I", str(HARNESS / "prefix_grid.py"), "scan", str(log)],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "1")

    def test_confidence_trace_boot_greps_with_fatal_re(self):
        text = (HARNESS / "confidence_trace_boot.sh").read_text()
        faulted = next(l for l in text.splitlines() if l.startswith("faulted()"))
        self.assertIn("$FATAL_RE", faulted)
        self.assertRegex(text, r'err=\$\(grep -c -E "\$FATAL_RE')


class HangBootEnvTests(unittest.TestCase):
    def test_lib_hang_capture_env(self):
        r = lib('echo "${HANG_CAPTURE_ENV[*]}"')
        self.assertEqual(r.stdout.strip(), "WW_FAULT_EXIT_SECONDS=0", r.stderr)

    def test_apply_env_exports_it_and_a_later_argument_wins(self):
        r = lib('apply_env "${HANG_CAPTURE_ENV[@]}"; echo "a=$WW_FAULT_EXIT_SECONDS"; '
                'apply_env "${HANG_CAPTURE_ENV[@]}" WW_FAULT_EXIT_SECONDS=30; echo "b=$WW_FAULT_EXIT_SECONDS"',
                WW_IMAGE="img:stub")
        self.assertIn("a=0", r.stdout, r.stderr)
        self.assertIn("b=30", r.stdout, r.stderr)

    def test_compose_passes_it_to_the_engine(self):
        self.assertRegex((REPO / "compose.yml").read_text(),
                         r"WW_FAULT_EXIT_SECONDS: \$\{WW_FAULT_EXIT_SECONDS:-30\}")

    def session_env(self, **extra):
        # warm_bracket.sh --dry-run prints the session env; production stays alone
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(["bash", str(HARNESS / "warm_bracket.sh"), "--dry-run", "C", "X:WW_BATCH_DRAFT=0", "C"],
                               capture_output=True, text=True, timeout=120,
                               env=clean_env(WW_IMAGE="img:stub", WW_BENCH_OUT=d, **extra))
        m = re.search(r"session env: (.*)", r.stdout) or re.search(r"boot env +production\.env \+ (.*)", r.stdout)
        self.assertIsNotNone(m, r.stdout + r.stderr)
        return m.group(1).split()

    def test_warm_bracket_hang_boot_exports_fault_exit_zero(self):
        self.assertIn("WW_FAULT_EXIT_SECONDS=0", self.session_env())
        self.assertIn("WW_FAULT_EXIT_SECONDS=0", self.session_env(WATCHDOG="1", CORES="0"))
        self.assertIn("WW_FAULT_EXIT_SECONDS=0", self.session_env(WATCHDOG="0", CORES="1"))

    def test_warm_bracket_without_capture_keeps_the_exit(self):
        self.assertNotIn("WW_FAULT_EXIT_SECONDS=0", self.session_env(WATCHDOG="0", CORES="0"))

    def test_boot_env_overrides_it(self):
        env = self.session_env(BOOT_ENV="WW_FAULT_EXIT_SECONDS=30")
        self.assertLess(env.index("WW_FAULT_EXIT_SECONDS=0"), env.index("WW_FAULT_EXIT_SECONDS=30"))

    def test_confidence_trace_boot_passes_it_to_server_up(self):
        text = (HARNESS / "confidence_trace_boot.sh").read_text()
        self.assertRegex(text, r'(?m)^if server_up "\$\{HANG_CAPTURE_ENV\[@\]\}" ')

    def test_clear_mode3_hang_arms_carry_it(self):
        text = (HARNESS / "clear_mode3_hang.sh").read_text()
        cb = next(l for l in text.splitlines() if l.startswith("CB="))
        self.assertIn("WW_FAULT_EXIT_SECONDS=0", cb)

    def test_bash_syntax(self):
        for name in ("lib.sh", "warm_bracket.sh", "confidence_trace_boot.sh", "clear_mode3_hang.sh",
                     "hang/hang_watchdog.sh"):
            r = subprocess.run(["bash", "-n", str(HARNESS / name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")


class StubEngine(http.server.BaseHTTPRequestHandler):
    """GET /health and /metrics from the server's `state` dict."""
    def do_GET(self):  # noqa: N802
        st = self.server.state
        st["hits"].append(self.path)
        if self.path == "/health":
            code, body = st["health"]
        elif self.path == "/metrics":
            code, body = 200, json.dumps({"processed_tokens": st["tokens"], "active": st["active"]})
        else:
            code, body = 404, "{}"
        data = body.encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


DOCKER_STUB = """#!/bin/bash
echo "docker $*" >> "$STUB_DIR/calls"
case $1 in logs) echo "engine log line";; ps) [ -e "$STUB_DIR/gone" ] || echo idbench;; esac
exit 0
"""
STACKS_STUB = """#!/bin/bash
echo "hang_stacks $*" >> "$STUB_DIR/calls"
echo "stub $1"
"""


class WatchdogStubTests(unittest.TestCase):
    """hang_watchdog.sh against a stub /health + /metrics, a stub docker and a stub hang_stacks.sh (a copy of the
    watchdog in a scratch tree whose tools/ is this checkout's)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        hang = d / "repo" / "benchmarks" / "harness" / "hang"
        hang.mkdir(parents=True)
        (d / "repo" / "tools").symlink_to(REPO / "tools")
        shutil.copy(HARNESS / "hang" / "hang_watchdog.sh", hang / "hang_watchdog.sh")
        (hang / "hang_stacks.sh").write_text(STACKS_STUB)
        (d / "bin").mkdir()
        (d / "bin" / "docker").write_text(DOCKER_STUB)
        (d / "bin" / "docker").chmod(0o755)
        (d / "state").mkdir()
        self.out = d / "out"
        (self.out / "prefix-scratch").mkdir(parents=True)
        self.watchdog = hang / "hang_watchdog.sh"
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubEngine)
        self.srv.state = {"health": (200, ""), "tokens": 100, "active": 1, "hits": []}
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.env = clean_env(PATH=f"{d / 'bin'}:{os.environ['PATH']}", STUB_DIR=str(d / "state"),
                             METRICS_URL=f"http://127.0.0.1:{self.srv.server_address[1]}/metrics",
                             WW_ENV_FILE=str(d / "none.env"), WW_API_KEY="stub-not-a-key", POLL="1", STILL="2",
                             CORE_WAIT="1", WW_PROD_REPO=str(d / "repo"))

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def run_watchdog(self, timeout=30):
        return subprocess.run(["bash", str(self.watchdog), str(self.out), "L"], env=self.env, capture_output=True,
                              text=True, timeout=timeout)

    def calls(self):
        p = self.d / "state" / "calls"
        return p.read_text().splitlines() if p.exists() else []

    def assert_one_capture(self, r):
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(sum(c.startswith("hang_stacks stacks white-whale-bench") for c in calls), 1, calls)
        self.assertEqual(sum(c.startswith("hang_stacks cores") for c in calls), 1, calls)
        self.assertEqual(sum(c.startswith("docker stop -t 30 white-whale-bench") for c in calls), 1, calls)
        self.assertTrue((self.out / "L.hang.server.log").exists())
        hang = (self.out / "HANG-L").read_text()
        self.assertIn("stopped white-whale-bench", hang)
        self.assertNotIn("stub-not-a-key", hang + r.stdout + r.stderr)
        return hang

    def test_health_503_step_hang_fires_once_on_the_first_poll(self):
        reason = "step hang: no inference step completed for 300 s with requests pending (WW_STEP_HANG_S=300)"
        self.srv.state.update(health=(503, json.dumps({"status": "down", "reason": reason})), tokens=1)
        r = self.run_watchdog()
        hang = self.assert_one_capture(r)
        self.assertIn(f"engine down: {reason} (GET /health 503)", hang)
        self.assertNotIn("stall:", hang)
        # first poll: the watchdog fired before it ever read /metrics
        self.assertEqual(self.srv.state["hits"], ["/health"])

    def test_any_down_fires(self):
        self.srv.state["health"] = (503, json.dumps({"status": "down", "reason": "GPU fault: sticky CUDA error"}))
        hang = self.assert_one_capture(self.run_watchdog())
        self.assertIn("engine down: GPU fault: sticky CUDA error", hang)

    def test_starting_is_not_down(self):
        # 503 starting (boot) never fires; the silence rule still does
        self.srv.state["health"] = (503, json.dumps({"status": "starting", "phase": "warming"}))
        hang = self.assert_one_capture(self.run_watchdog())
        self.assertIn("stall: processed_tokens=100 active=1", hang)
        self.assertNotIn("engine down", hang)

    def test_silence_rule_still_fires_once(self):
        hang = self.assert_one_capture(self.run_watchdog())
        self.assertIn("stall: processed_tokens=100 active=1", hang)

    def test_healthy_engine_never_fires(self):
        self.srv.state["active"] = 0
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_watchdog(timeout=3)
        self.assertFalse((self.out / "HANG-L").exists())
        self.assertEqual([c for c in self.calls() if not c.startswith("docker ps")], [])

    # Ops review pass 7, V3 (probe_watchdog.sh): a watchdog started by a lock holder inherits the descriptor; it must
    # drop it at once (never the lock's holder once the driver is gone) and end by itself when the engine is gone
    def test_the_watchdog_drops_the_inherited_lock_and_ends_when_the_engine_is_gone(self):
        import fcntl
        import time
        self.srv.state["active"] = 0
        lock = self.d / "gpu.lock"
        with open(lock, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            p = subprocess.Popen(["bash", str(self.watchdog), str(self.out), "L"], pass_fds=[fh.fileno()],
                                 env=self.env | {"WW_GPU_LOCK": str(lock), "WW_GPU_LOCK_FD": str(fh.fileno())},
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.addCleanup(lambda: p.poll() is None and p.kill())
            deadline = time.monotonic() + 30
            while not self.srv.state["hits"] and time.monotonic() < deadline:   # the first poll: fds are settled
                time.sleep(0.1)
            self.assertTrue(self.srv.state["hits"], "the watchdog never polled")
            fd_dir = Path(f"/proc/{p.pid}/fd")
            targets = {os.readlink(f) for f in fd_dir.iterdir() if f.exists()}
            self.assertNotIn(str(lock), targets, "the watchdog kept the driver's lock descriptor")
            fcntl.flock(fh, fcntl.LOCK_UN)
            # the driver released: the lock is free although the watchdog runs
            r = subprocess.run(["flock", "-n", str(lock), "true"], timeout=10)
            self.assertEqual(r.returncode, 0, "the watchdog holds the lock")
            self.assertIsNone(p.poll(), "the watchdog ended while the engine was up")
            (self.d / "state" / "gone").touch()   # the container is gone (teardown, a dead hold)
            out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0, out + err)
        self.assertIn("white-whale-bench is gone; ending", err)
        self.assertFalse((self.out / "HANG-L").exists(), "a gone engine is not a hang")
        self.assertEqual([c for c in self.calls() if not c.startswith("docker ps")], [])

    def test_confidence_trace_boot_registers_its_watchdog_for_the_exit_trap(self):
        # V3: lib.sh harness_on_exit kills HARNESS_BG_PIDS on every exit path (an interrupt included)
        text = (HARNESS / "confidence_trace_boot.sh").read_text()
        self.assertRegex(text, r'hang_watchdog\.sh" "\$O" "\$label" & wd=\$!; HARNESS_BG_PIDS=\$wd')
        self.assertNotIn("kill $wd", text)
        self.assertIn("ww_close_inherited_fds", (HARNESS / "hang" / "hang_watchdog.sh").read_text())


if __name__ == "__main__":
    unittest.main()
