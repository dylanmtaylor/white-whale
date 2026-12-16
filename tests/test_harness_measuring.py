"""CPU tests for the build / measurement protocol (AGENTS.md "Build and test"; benchmarks/harness/README.md "Builds
beside a GPU session"): every measuring driver marks its timed windows (lib.sh measure_begin / measure_end,
tools/ww_measure.py), the markers nest and clean up, and tools/ww_build.sh freezes a running build while a window is
open, waits for pre-protocol sessions and the old lock, guards its shared target directory, and passes the build's
exit status through. The "build" is a shell loop; docker is a stub; no GPU, no cargo build."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import contextlib
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "harness"
WRAPPER = REPO / "tools" / "ww_build.sh"
sys.path.insert(0, str(REPO / "tools"))
import ww_measure  # noqa: E402

# Drivers that source lib.sh but have no timed window of their own (reason in the README's driver table).
EXEMPT = {
    "quality.sh": "correctness only (GSM8K, HumanEval, needles): no time is a result",
    "gate.sh": "runs the other drivers, which mark their own windows",
    "confidence_trace_boot.sh": "a trace boot, never a timing run (its header says so)",
    "clear_mode3_hang.sh": "hang clearance, not a measurement",
    "vllm_nsys_arm.sh": "runs as a vllm_reference.sh arm, inside that arm's window",
}
# Calls that must never sit inside a window: boots and image builds are where builds may run.
NOT_IN_WINDOW = re.compile(r"\b(server_up|compose up|build-image\.sh|cargo build|docker build)\b")


def drivers():
    for f in sorted(HARNESS.glob("*.sh")):
        if f.name != "lib.sh" and ("lib.sh" in f.read_text() or f.name == "vllm_nsys_arm.sh"):
            yield f


def code(text):
    """The script without comments (a `#` that starts a comment: line start or after whitespace)."""
    return "\n".join(re.split(r"(?:^|\s)#", l, maxsplit=1)[0] for l in text.splitlines())


@contextlib.contextmanager
def ww_vars(env):
    """os.environ with the WW_* names of env, for in-process ww_measure calls."""
    new = {k: v for k, v in env.items() if k.startswith("WW_")}
    old = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def clean_env(**extra):
    """The sandbox environment (tests/_sandbox.py env) without CARGO_TARGET_DIR."""
    return _sandbox.env(drop=("CARGO_TARGET_DIR",), **extra)


class StaticCoverage(unittest.TestCase):
    def test_every_measuring_driver_marks_its_windows(self):
        for f in drivers():
            if f.name in EXEMPT:
                continue
            text = code(f.read_text())
            begins = len(re.findall(r"\bmeasure_begin\b", text))
            ends = len(re.findall(r"\bmeasure_end\b", text))
            with self.subTest(driver=f.name):
                self.assertGreater(begins, 0, f"{f.name} measures but never calls measure_begin (or add it to EXEMPT)")
                self.assertEqual(begins, ends, f"{f.name}: measure_begin / measure_end calls do not pair up")

    def test_exempt_drivers_exist_and_open_no_window(self):
        for name in EXEMPT:
            self.assertNotRegex(code((HARNESS / name).read_text()), r"\bmeasure_begin\b", name)

    def test_no_boot_or_build_inside_a_window(self):
        for f in drivers():
            depth = 0
            for n, line in enumerate(code(f.read_text()).splitlines(), 1):
                if re.search(r"\bmeasure_begin\b", line):
                    depth += 1
                if re.search(r"\bmeasure_end\b", line):
                    depth = max(0, depth - 1)
                if depth and NOT_IN_WINDOW.search(line):
                    self.fail(f"{f.name}:{n}: a boot or build inside a timed window: {line.strip()}")

    def test_warm_bracket_phases_and_hold(self):
        py = (HARNESS / "warm_bracket.py").read_text()
        self.assertIn('timed = self.a.backend == "docker" and name != "prime" and step not in UNTIMED_PHASES', py)
        self.assertIn('with ww_measure.window(f"{name}:{step}", enabled=timed):', py)
        self.assertIn('UNTIMED_PHASES = ("pre", "needle")', py)
        sh = (HARNESS / "warm_bracket.sh").read_text()
        self.assertIn('[ "${HOLD_MEASURE:-1}" = 1 ] && measure_begin hold', sh)
        # turn_ttft.sh holds its boots without the hold window: its steps mark their own
        self.assertIn("HOLD_MEASURE=0", (HARNESS / "turn_ttft.sh").read_text())

    def test_test_scripts_use_the_wrapper_and_wait_for_windows(self):
        # ops review pass 2: test_gpu.sh's cargo test goes through the wrapper; test_all.sh's Python and harness-mock
        # steps start only when no window is open (N8)
        gpu = code((REPO / "tools/test_gpu.sh").read_text())
        self.assertIn('build=(env -u SHELLOPTS bash tools/ww_build.sh)', gpu)
        self.assertNotRegex(gpu, r"(?m)^\s*(exec )?cargo\s")
        lines = code((REPO / "tools/test_all.sh").read_text()).splitlines()
        for step in ("step python-unittest", "step warm-bracket-mock"):
            i = next(n for n, l in enumerate(lines) if l.startswith(step))
            self.assertEqual(lines[i - 1].strip(), "wait_windows || exit 2", step)
        self.assertIn('wait_windows() { "${BUILD[@]}" --wait-windows; }', "\n".join(lines))

    def test_restore_at_exit_clears_the_markers(self):
        lib = (HARNESS / "lib.sh").read_text()
        body = lib[lib.index("restore_at_exit() {"):]
        self.assertIn("measure_clear", body[:body.index("\n}\n")])


class LibMarkers(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp(prefix="ww-measure-test."))
        self.env = clean_env(WW_MEASURING_FILE=str(self.t / "meas"), WW_MEASURING_PROTOCOL=str(self.t / "proto"),
                             WW_BUILD_STATE_DIR=str(self.t / "state"), WW_BENCH_OUT=str(self.t / "out"),
                             WW_SESSION_DIR=str(self.t / "session-zz"))

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def bash(self, script):
        r = subprocess.run(["bash", "-c", f"source {HARNESS}/lib.sh; {script}"], env=self.env, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_nested_windows_and_idempotent_end(self):
        out = self.bash('measure_begin "arm 1:c6"; measure_begin inner; measure_end; '
                        'cat "$WW_MEASURING_FILE"; echo "--"; measure_end; measure_end; '
                        '[ -e "$WW_MEASURING_FILE" ] && echo still || echo gone')
        first, rest = out.split("--\n")
        self.assertRegex(first, r"^pid=\d+ session=session-zz label=arm_1:c6 driver=\S+ since=\S+\n$")
        self.assertEqual(rest.strip(), "gone")

    def test_clear_removes_window_and_protocol_line(self):
        out = self.bash("measure_protocol_start; measure_begin x; measure_clear; measure_clear; "
                        'if [ -e "$WW_MEASURING_FILE" ] || [ -e "$WW_MEASURING_PROTOCOL" ]; then echo left; else echo none; fi')
        self.assertEqual(out.strip(), "none")

    def test_dead_pids_are_dropped_and_others_kept(self):
        live = subprocess.Popen(["sleep", "30"])
        try:
            (self.t / "meas").write_text(f"pid=999999999 session=s label=dead since=x\n"
                                         f"pid={live.pid} session=s label=other since=x\n")
            out = self.bash('measure_begin mine; cut -d" " -f3 "$WW_MEASURING_FILE"; measure_end; echo --; '
                            'cut -d" " -f3 "$WW_MEASURING_FILE"')
            self.assertEqual(out.split(), ["label=other", "label=mine", "--", "label=other"])
        finally:
            live.kill(); live.wait()

    def test_a_driver_writes_the_protocol_line_and_removes_it_at_exit(self):
        # a scratch tree that looks like the repo: the driver must live in lib.sh's directory
        h = self.t / "repo" / "benchmarks" / "harness"
        h.mkdir(parents=True)
        (h / "lib.sh").symlink_to(HARNESS / "lib.sh")
        (self.t / "repo" / "tools").symlink_to(REPO / "tools")
        (self.t / "repo" / "compose.yml").symlink_to(REPO / "compose.yml")
        (h / "fake.sh").write_text('source "$(dirname "$0")/lib.sh"\ncat "$WW_MEASURING_PROTOCOL"\n')
        r = subprocess.run(["bash", str(h / "fake.sh")], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"^pid=\d+ session=session-zz label=protocol driver=fake.sh ")
        self.assertFalse((self.t / "proto").exists(), "the protocol line outlived the driver")
        # sourcing lib.sh from a shell (tests, interactive use) declares nothing
        self.bash("true")
        self.assertFalse((self.t / "proto").exists())

    def test_python_and_bash_share_the_format(self):
        with ww_vars(self.env):
            with ww_measure.window("py arm"):
                with ww_measure.window("nested"):
                    pass
                rows = ww_measure.live(ww_measure.measuring_file())
                self.assertEqual(len(rows), 1)
                self.assertIn(f"pid={os.getpid()} session=session-zz label=py_arm ", rows[0])
                # the bash side keeps the Python line (its pid lives) and drops only its own
                out = self.bash('measure_begin b; measure_end; cut -d" " -f3 "$WW_MEASURING_FILE"')
                self.assertEqual(out.split(), ["label=py_arm"])
            self.assertFalse(ww_measure.measuring_file().exists())
            ww_measure.end()  # extra end: no-op
            with ww_measure.window("off", enabled=False):
                self.assertFalse(ww_measure.measuring_file().exists())

    def test_cli_run_passes_the_exit_status(self):
        env = dict(self.env)
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools/ww_measure.py"), "run", "cli", "--", "bash", "-c",
                            'cut -d" " -f3 "$WW_MEASURING_FILE"; exit 7'], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 7, r.stderr)
        self.assertEqual(r.stdout.strip(), "label=cli")
        self.assertFalse((self.t / "meas").exists())

    def test_cli_run_passes_the_sessions_gpu_lock_descriptor_down(self):
        # ops review pass 6, U2: a session's WW_GPU_LOCK_FD survives `ww_measure.py run` (subprocess closes descriptors)
        lock = self.t / "gpu.lock"
        with open(lock, "a") as fh:
            fd = fh.fileno()
            r = subprocess.run([sys.executable, "-I", str(REPO / "tools/ww_measure.py"), "run", "cli", "--", "readlink",
                                f"/proc/self/fd/{fd}"], env=dict(self.env, WW_GPU_LOCK_FD=str(fd)), pass_fds=[fd],
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), str(lock))


# Real user systemd scopes (WrapperFreezeScope) only when a human opts in: WW_TEST_REAL_SCOPES=1, outside a GPU session
# (ops review pass 5, I3). The probe runs in the class's setUp, never at import, and with the real PATH (the sandbox's
# systemd-run is a deny stub).
REAL_SCOPES = _sandbox.REAL_SCOPES


def scope_available():
    path = _sandbox.real_path()
    if not shutil.which("systemd-run", path=path):
        return False
    r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"],   # sandbox: opt-in real scope probe
                       capture_output=True, env=dict(os.environ, PATH=path))
    return r.returncode == 0


class WrapperFreeze(unittest.TestCase):
    """tools/ww_build.sh around a counting shell loop."""
    SCOPE = "0"

    def setUp(self):
        self.t = Path(tempfile.mkdtemp(prefix="ww-build-test."))
        (self.t / "names").write_text("")
        docker = self.t / "docker"
        docker.write_text(f'#!/bin/sh\n[ "$1" = ps ] && cat {self.t}/names\n')
        docker.chmod(0o755)
        self.env = clean_env(
            WW_MEASURING_FILE=str(self.t / "meas"), WW_MEASURING_PROTOCOL=str(self.t / "proto"),
            WW_BUILD_LOCK=str(self.t / "lock"), WW_BUILD_STATE_DIR=str(self.t / "state"),
            WW_BUILD_DOCKER=str(docker), WW_BUILD_POLL_S="0.2", WW_BUILD_THAW_GRACE_S="0", WW_BUILD_STATUS_S="1",
            WW_BUILD_TARGET="", WW_BUILD_CPUS="", WW_BUILD_SCOPE=self.SCOPE, WW_BUILD_SLICE="ww-build-test.slice",
            WW_BUILD_MEM_HIGH="1G", WW_BUILD_MEM_MAX="2G", WW_FLASHINFER_DIR="/nonexistent")
        self.ctr, self.stop = self.t / "ctr", self.t / "stop"
        self.holders = []

    def tearDown(self):
        for p in self.holders:
            p.kill(); p.wait()
        shutil.rmtree(self.t, ignore_errors=True)

    def holder(self):
        """A live process whose pid goes into a marker line."""
        p = subprocess.Popen(["sleep", "300"])
        self.holders.append(p)
        return p.pid

    def start(self, rc=7):
        loop = (f'i=0; while [ ! -e {self.stop} ]; do i=$((i+1)); echo $i > {self.ctr}.tmp; '
                f'mv {self.ctr}.tmp {self.ctr}; sleep 0.05; done; exit {rc}')
        self.w = subprocess.Popen(["bash", str(WRAPPER), "bash", "-c", loop], env=self.env, cwd=self.t,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def count(self):
        try:
            return int(self.ctr.read_text())
        except (OSError, ValueError):
            return 0

    def state(self):
        files = list((self.t / "state").glob("*"))
        return files[0].read_text() if files else ""

    def wait_for(self, cond, what, timeout=10.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if cond():
                return
            time.sleep(0.05)
        self.fail(f"timed out waiting for {what}; state: {self.state()!r}")

    def advancing(self):
        a = self.count(); time.sleep(0.4); return self.count() > a

    def assert_frozen(self):
        self.wait_for(lambda: "state=frozen" in self.state(), "state=frozen")
        a = self.count(); time.sleep(0.6)
        self.assertEqual(self.count(), a, "the build kept running while frozen")

    def assert_running(self):
        self.wait_for(lambda: "state=running" in self.state(), "state=running")
        self.wait_for(self.advancing, "the build to advance")

    def finish(self, rc=7):
        self.stop.touch()
        out, err = self.w.communicate(timeout=30)
        self.assertEqual(self.w.returncode, rc, err)
        return err

    def test_freeze_thaw_on_windows_and_exit_status(self):
        self.start()
        self.assert_running()
        (self.t / "meas").write_text(f"pid={self.holder()} session=s-test label=c6 since=x\n")
        self.assert_frozen()
        (self.t / "meas").unlink()
        self.assert_running()
        # a window opened by a harness run inside this very build (build=<wrapper pid>) does not freeze it
        (self.t / "meas").write_text(f"pid={self.holder()} session=s label=self build={self.w.pid} since=x\n")
        time.sleep(0.6)
        self.assertIn("state=running", self.state())
        self.assertTrue(self.advancing())
        # a stale line (dead pid) does not freeze it either
        (self.t / "meas").write_text("pid=999999999 session=s label=stale since=x\n")
        time.sleep(0.6)
        self.assertTrue(self.advancing())
        err = self.finish()
        self.assertRegex(err, r"ww_build: \S+ frozen: measuring: session s-test window c6 \(pid \d+\)")
        self.assertRegex(err, r"ww_build: \S+ thawed after \d+ s frozen")
        self.assertFalse(list((self.t / "state").glob("*")), "state file left behind")

    def test_measure_begin_waits_until_the_build_is_frozen(self):
        # the window's owner is not the wrapper's ancestor (this test process is: its windows would not hold the build)
        self.start(rc=0)
        self.assert_running()
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import ww_measure; ww_measure.begin('handshake'); "
                "print('begun', flush=True); sys.stdin.readline(); ww_measure.end()")
        m = subprocess.Popen([sys.executable, "-I", "-c", code, str(REPO / "tools")], env=self.env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.assertEqual(m.stdout.readline().strip(), "begun")
            self.assertIn("state=frozen", self.state())
            a = self.count(); time.sleep(0.5)
            self.assertEqual(self.count(), a)
        finally:
            m.communicate("\n", timeout=30)
        self.assert_running()
        self.finish(rc=0)

    # Ops review pass 2, N6: a wrapper killed with SIGKILL (systemd-oomd) must not orphan its build: its watchdog
    # thaws and stops the build, logs it and removes the state file.
    def kill_wrapper_and_expect_the_build_gone(self):
        self.w.kill()
        self.w.wait(timeout=10)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if not self.advancing() and not list((self.t / "state").glob("*")):
                break
        a = self.count(); time.sleep(0.6)
        self.assertEqual(self.count(), a, "the build outlived its killed wrapper")
        self.assertFalse(list((self.t / "state").glob("*")), "state file left behind")
        self.assertIn("its watchdog stopped the build", (self.t / "state.orphans.log").read_text())
        self.w.communicate(timeout=30)   # the build's end closes the inherited pipes

    def test_a_killed_running_wrapper_stops_its_build(self):
        self.start()
        self.assert_running()
        self.kill_wrapper_and_expect_the_build_gone()

    def test_a_killed_frozen_wrapper_stops_its_build(self):
        self.start()
        self.assert_running()
        (self.t / "meas").write_text(f"pid={self.holder()} session=s label=c6 since=x\n")
        self.assert_frozen()
        self.kill_wrapper_and_expect_the_build_gone()

    def test_the_next_wrapper_stops_an_orphan_its_watchdog_missed(self):
        orphan = subprocess.Popen(["sleep", "300"], start_new_session=True)
        self.holders.append(orphan)
        (self.t / "state").mkdir()
        (self.t / "state" / "999999999").write_text(
            f"pid=999999999 state=running unit=ww-build-x pgid={orphan.pid} scope=0 freeze=1 checkout=/x since=x\n")
        st = subprocess.run(["bash", str(WRAPPER), "--status"], env=self.env, capture_output=True, text=True)
        self.assertIn("orphaned build (wrapper gone; the next wrapper stops it): pid=999999999", st.stdout)
        r = subprocess.run(["bash", str(WRAPPER), "true"], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("stopping an orphaned build: wrapper 999999999 is gone", r.stderr)
        orphan.wait(timeout=10)   # stopped (TimeoutExpired otherwise)
        self.assertFalse((self.t / "state" / "999999999").exists())

    # Ops review pass 2, N7: a window of the wrapper's own caller does not hold the build; other waits are bounded.
    def test_a_build_inside_its_callers_window_runs(self):
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools/ww_measure.py"), "run", "phase", "--",
                            "bash", str(WRAPPER), "bash", "-c", "echo built"], env=self.env, cwd=self.t,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "built")
        self.assertIn("inside the timed window phase of its own caller", r.stderr)
        self.assertNotIn("waiting", r.stderr)

    def test_the_wait_is_bounded(self):
        (self.t / "meas").write_text(f"pid={self.holder()} session=s label=c6 since=x\n")
        t0 = time.monotonic()
        r = subprocess.run(["bash", str(WRAPPER), "true"], env=dict(self.env, WW_BUILD_MAX_WAIT_S="1"), cwd=self.t,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertLess(time.monotonic() - t0, 20)
        self.assertIn("gave up after", r.stderr)
        self.assertIn("WW_BUILD_MAX_WAIT_S=1): measuring: session s window c6", r.stderr)
        self.assertFalse(list((self.t / "state").glob("*")), "state file left behind")
        # --wait-windows: the same wait without a command
        r = subprocess.run(["bash", str(WRAPPER), "--wait-windows"], env=dict(self.env, WW_BUILD_MAX_WAIT_S="1"),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)
        (self.t / "meas").unlink()
        r = subprocess.run(["bash", str(WRAPPER), "--wait-windows"], env=self.env, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)

    # Ops review pass 2, N8: `cargo test` compiles as a freezable build, then runs its tests unfrozen once no window
    # is open (a freeze stops the test threads but not their clocks).
    def test_cargo_test_compiles_frozen_and_runs_unfrozen(self):
        bin_ = self.t / "bin"; bin_.mkdir()
        loop = (f'i=0; while [ ! -e {self.stop} ]; do i=$((i+1)); echo $i > {self.ctr}.tmp; '
                f'mv {self.ctr}.tmp {self.ctr}; sleep 0.05; done; exit 0')
        # the compile phase opens a window as its last act: the tests must wait for it to close
        (bin_ / "cargo").write_text('#!/bin/bash\necho "cargo $*" >> ' + str(self.t / "cargo.calls") + '\n'
                                    'case " $* " in *" --no-run "*) echo "pid=$HOLDER session=s label=c6 since=x" '
                                    f'> {self.t}/meas; exit 0 ;; esac\n' + loop + "\n")
        (bin_ / "cargo").chmod(0o755)
        env = dict(self.env, PATH=f"{bin_}:{os.environ['PATH']}", HOLDER=str(self.holder()))
        self.w = subprocess.Popen(["bash", str(WRAPPER), "cargo", "test", "--release", "flt", "--", "--x"], env=env,
                                  cwd=self.t, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.wait_for(lambda: (self.t / "meas").exists(), "the compile phase")
        time.sleep(3)
        self.assertEqual(self.count(), 0, "the tests started inside a window")
        self.assertRegex(self.state(), r"state=(waiting|frozen)")
        (self.t / "meas").unlink()
        self.assert_running()
        self.assertIn("freeze=0", self.state())
        (self.t / "meas").write_text(f"pid={self.holder()} session=s label=late since=x\n")
        time.sleep(0.6)
        self.assertTrue(self.advancing(), "a test run was frozen")
        self.stop.touch()
        out, err = self.w.communicate(timeout=30)
        self.assertEqual(self.w.returncode, 0, err)
        calls = (self.t / "cargo.calls").read_text().splitlines()
        self.assertEqual(calls, ["cargo test --no-run --release flt", "cargo test --release flt -- --x"])
        self.assertIn("a timed window opened during the test run (not frozen", err)
        # WW_BUILD_NO_FREEZE_TESTS=0 and --no-run: one phase
        for extra, argv in (({"WW_BUILD_NO_FREEZE_TESTS": "0"}, ["cargo", "test"]), ({}, ["cargo", "test", "--no-run"]),
                            ({}, ["cargo", "build"])):
            r = subprocess.run(["bash", str(WRAPPER), "--dry-run", *argv], env=dict(env, **extra),
                               capture_output=True, text=True)
            self.assertNotIn("test run:", r.stdout, argv)
        r = subprocess.run(["bash", str(WRAPPER), "--dry-run", "cargo", "+stable", "test", "-p", "x", "--", "--y"],
                           env=env, capture_output=True, text=True)
        self.assertIn("test run: compile first", r.stdout)
        self.assertIn("cargo +stable test --no-run -p x\n", r.stdout)

    # Ops review pass 3, R5: the unfrozen test phase starts only when no GPU session is in progress: a live protocol
    # line (a gap between two windows of a session) holds it, not just an open window.
    def test_the_test_phase_waits_for_the_end_of_a_session(self):
        bin_ = self.t / "bin"; bin_.mkdir()
        loop = (f'i=0; while [ ! -e {self.stop} ]; do i=$((i+1)); echo $i > {self.ctr}.tmp; '
                f'mv {self.ctr}.tmp {self.ctr}; sleep 0.05; done; exit 0')
        (bin_ / "cargo").write_text('#!/bin/bash\ncase " $* " in *" --no-run "*) exit 0 ;; esac\n' + loop + "\n")
        (bin_ / "cargo").chmod(0o755)
        driver = self.holder()
        (self.t / "proto").write_text(f"pid={driver} session=s label=protocol driver=warm_bracket.sh since=x\n")
        env = dict(self.env, PATH=f"{bin_}:{os.environ['PATH']}")
        self.w = subprocess.Popen(["bash", str(WRAPPER), "cargo", "test"], env=env, cwd=self.t,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(2)
        self.assertEqual(self.count(), 0, "the tests started during a session (between its windows)")
        self.assertIn("state=waiting", self.state())
        (self.t / "proto").unlink()
        self.assert_running()
        self.assertIn("freeze=0", self.state())
        self.stop.touch()
        out, err = self.w.communicate(timeout=30)
        self.assertEqual(self.w.returncode, 0, err)
        self.assertIn("a GPU session is in progress: driver warm_bracket.sh", err)
        # bounded like every other wait
        (self.t / "proto").write_text(f"pid={driver} session=s label=protocol driver=warm_bracket.sh since=x\n")
        r = subprocess.run(["bash", str(WRAPPER), "cargo", "test"], env=dict(env, WW_BUILD_MAX_WAIT_S="1"),
                           cwd=self.t, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("gave up after", r.stderr)

    def test_gpu_suite_checks_the_gpus_after_the_compile_and_before_each_target(self):
        bin_ = self.t / "bin"; bin_.mkdir()
        busy = self.t / "busy"
        calls = self.t / "cargo.calls"
        art = ('{"reason":"compiler-artifact","executable":"/x/%s","profile":{"test":true},'
               '"target":{"kind":["%s"],"name":"%s"}}')
        (bin_ / "cargo").write_text(
            f'#!/bin/bash\necho "cargo $*" >> {calls}\n'
            f'case " $* " in *" --message-format=json "*) rm -f {busy}\n'   # the GPUs come free during the compile
            f"  echo '{art % ('a', 'lib', 'white_whale')}'\n"
            f"  echo '{art % ('b', 'test', 'hop_fusion_stage0')}'; exit 0 ;;\n"
            f'*" --no-run "*) exit 0 ;;\n'   # a target's own (already compiled) compile phase
            f'*" --lib "*) echo "1234, engine" > {busy} ;; esac\nexit 0\n')   # the first target's run takes a card
        (bin_ / "nvidia-smi").write_text(
            f'#!/bin/bash\ncase " $* " in *query-gpu=uuid*) echo GPU-a; echo GPU-b ;; '
            f'*query-compute-apps*) cat {busy} 2>/dev/null ;; esac\nexit 0\n')
        for f in ("cargo", "nvidia-smi"):
            (bin_ / f).chmod(0o755)
        busy.write_text("999, other-engine\n")   # busy at the start: the compile still runs
        env = dict(self.env, PATH=f"{bin_}:{os.environ['PATH']}")
        r = subprocess.run(["bash", str(REPO / "tools" / "test_gpu.sh"), "--no-features", "flt"], env=env,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(calls.read_text().splitlines(), [
            "cargo test --release --locked --no-run --message-format=json",
            "cargo test --no-run --release --locked --lib flt",
            "cargo test --release --locked --lib flt -- --include-ignored --test-threads=1",
            "cargo test --no-run --release --locked --test hop_fusion_stage0 flt"])
        self.assertIn("the inference GPUs are in use (before cargo test --test hop_fusion_stage0)", r.stderr)
        self.assertIn("the test gate refused the test phase (exit 1)", r.stderr)

    # Ops review pass 4, S4: a session's end (its driver restoring production) still holds the test phase until
    # production is up; the GPU check runs after that wait, so the tests never start on cards production boots on.
    def test_gpu_suite_waits_for_a_session_end_then_checks_the_gpus(self):
        bin_ = self.t / "bin"; bin_.mkdir()
        busy, calls, names = self.t / "busy", self.t / "cargo.calls", self.t / "names"
        art = ('{"reason":"compiler-artifact","executable":"/x/a","profile":{"test":true},'
               '"target":{"kind":["lib"],"name":"white_whale"}}')
        (bin_ / "cargo").write_text(f'#!/bin/bash\necho "cargo $*" >> {calls}\n'
                                    f'case " $* " in *" --message-format=json "*) echo \'{art}\' ;; esac\nexit 0\n')
        (bin_ / "nvidia-smi").write_text(
            f'#!/bin/bash\ncase " $* " in *query-gpu=uuid*) echo GPU-a; echo GPU-b ;; '
            f'*query-compute-apps*) cat {busy} 2>/dev/null ;; esac\nexit 0\n')
        # docker for lib.sh: production is running once the restore command wrote its name
        (bin_ / "docker").write_text(f'#!/bin/bash\n[ "$1" = ps ] && cat {names}\nexit 0\n')
        # the restore command: production boots (takes the cards) for 3 s, then serves
        (bin_ / "restore").write_text(f'#!/bin/bash\nsleep 1; echo "4242, white-whale" > {busy}; sleep 2\n'
                                      f'echo white-whale > {names}\n')
        for f in ("cargo", "nvidia-smi", "docker", "restore"):
            (bin_ / f).chmod(0o755)
        env = dict(self.env, PATH=f"{bin_}:{os.environ['PATH']}")
        # a session driver: its protocol line is live, the cards are free between its boots; then it ends and
        # restores production (restore_at_exit)
        driver = subprocess.Popen(
            ["bash", "-c", f'source {HARNESS / "lib.sh"}; measure_protocol_start; touch {self.t}/started; sleep 3; '
                           'restore_at_exit; echo "rc=$?"'],
            env=dict(env, WW_BENCH_OUT=str(self.t / "out"), WW_RESTORE_CMD=str(bin_ / "restore"),
                     STOP_PRODUCTION="1", WW_PROD_REPO=str(self.t / "prod")),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.wait_for(lambda: (self.t / "started").exists(), "the driver's protocol line")
        self.assertTrue((self.t / "proto").exists())
        r = subprocess.run(["bash", str(REPO / "tools" / "test_gpu.sh"), "--no-features", "flt"], env=env,
                           capture_output=True, text=True, timeout=120)
        out, err = driver.communicate(timeout=60)
        self.assertIn("rc=0", out, err)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("a GPU session is in progress", r.stderr)   # the wrapper waited for the session's end
        self.assertIn("the inference GPUs are in use (before cargo test --lib)", r.stderr)
        self.assertIn("4242, white-whale", r.stderr)
        self.assertNotIn("--include-ignored", calls.read_text())   # no test ran
        self.assertFalse((self.t / "proto").exists())   # the line went once production was up

    # Ops review pass 5, T3: each GPU test target holds the GPU job lock (WW_GPU_LOCK) for its tests, so a session that
    # holds the lock between its boots (no protocol line, free cards) keeps the GPU tests out
    def test_gpu_suite_takes_the_gpu_job_lock(self):
        bin_ = self.t / "bin"; bin_.mkdir()
        calls, lock = self.t / "cargo.calls", self.t / "gpu.lock"
        art = ('{"reason":"compiler-artifact","executable":"/x/a","profile":{"test":true},'
               '"target":{"kind":["lib"],"name":"white_whale"}}')
        # the test run records whether the lock is held while it runs
        (bin_ / "cargo").write_text(
            f'#!/bin/bash\necho "cargo $*" >> {calls}\n'
            f'case " $* " in *" --message-format=json "*) echo \'{art}\' ;;\n'
            f'*" --include-ignored "*) flock -n {lock} true && echo "lock: free" >> {calls} '
            f'|| echo "lock: held" >> {calls} ;; esac\nexit 0\n')
        (bin_ / "nvidia-smi").write_text('#!/bin/bash\ncase " $* " in *query-gpu=uuid*) echo GPU-a; echo GPU-b ;; '
                                         'esac\nexit 0\n')   # the cards are free
        for f in ("cargo", "nvidia-smi"):
            (bin_ / f).chmod(0o755)
        env = dict(self.env, PATH=f"{bin_}:{os.environ['PATH']}", WW_GPU_LOCK=str(lock))
        suite = ["bash", str(REPO / "tools" / "test_gpu.sh"), "--no-features", "flt"]
        # another session between two boots: it holds the lock, no protocol line, free cards: no test starts (a
        # sibling process: a holder among the suite's ancestors would be its own session, ops review pass 7 V1)
        holder = subprocess.Popen(["bash", "-c", 'exec 9>>"$1"; flock 9; echo held; exec sleep 120', "_", str(lock)],
                                  stdout=subprocess.PIPE, text=True)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        try:
            r = subprocess.run(suite, env=env, capture_output=True, text=True, timeout=120)
        finally:
            holder.kill()
            holder.wait()
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn(f"the test lock {lock} is held by another process", r.stderr)
        self.assertIn(f"held by pid {holder.pid} (sleep)", r.stderr)
        self.assertNotIn("--include-ignored", calls.read_text())
        # free: the wrapper takes the lock and holds it while the tests run
        calls.unlink()
        r = subprocess.run(suite, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls.read_text().splitlines()[-1], "lock: held")
        # a caller that holds the lock already (`flock LOCK tools/test_gpu.sh`, session scripts) passes it down
        calls.unlink()
        r = subprocess.run(["flock", str(lock)] + suite, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("held by the caller", r.stderr)
        self.assertEqual(calls.read_text().splitlines()[-1], "lock: held")
        # ops review pass 6, U2, the same rule as every harness boot (tools/ww_env.sh ww_gpu_lock): a session's
        # descriptor passed down through WW_GPU_LOCK_FD ...
        calls.unlink()
        with open(lock, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            r = subprocess.run(suite, env=env | {"WW_GPU_LOCK_FD": str(fh.fileno())}, pass_fds=[fh.fileno()],
                               capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("held by the caller (inherited)", r.stderr)
        self.assertEqual(calls.read_text().splitlines()[-1], "lock: held")
        # ... and a session that took it with the library call, whose child lost the descriptor (Python's subprocess
        # closes it): the holder in the kernel's lock table is an ancestor (pass 7, V1)
        calls.unlink()
        # (the wait: the previous wrapper's watchdog can hold the inherited descriptor for a moment)
        r = subprocess.run(["bash", "-c", 'source "$1"; shift; '
                            'ww_gpu_lock "$WW_GPU_LOCK" 30 || { echo "$WW_GPU_LOCK_WHY" >&2; exit 9; }; '
                            'python3 -c "import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:]).returncode)" "$@"',
                            "session", str(REPO / "tools" / "ww_env.sh")] + suite,
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("held by the caller (ancestor)", r.stderr)
        self.assertEqual(calls.read_text().splitlines()[-1], "lock: held")

    # Review 2026-12-15, C (docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md): a plain
    # `tools/ww_build.sh cargo test` hides the GPUs from its test phase; a caller that makes GPUs visible takes the GPU
    # job lock (WW_GPU_LOCK) for the tests, so a session that holds the lock between two boots keeps them out.
    def test_the_test_phase_hides_the_gpus_or_takes_the_gpu_job_lock(self):
        bin_ = self.t / "bin"; bin_.mkdir()
        calls, lock = self.t / "cargo.calls", self.t / "gpu.lock"
        # the test phase (no --no-run) records what it sees: CUDA_VISIBLE_DEVICES and whether the lock is held
        (bin_ / "cargo").write_text(
            '#!/bin/bash\ncase " $* " in *" --no-run "*) exit 0 ;; esac\n'
            f'echo "cvd=${{CUDA_VISIBLE_DEVICES-unset}}" >> {calls}\n'
            f'if [ -e {lock} ] && ! flock -n {lock} true; then echo "lock: held" >> {calls}; '
            f'else echo "lock: free" >> {calls}; fi\nexit 0\n')
        (bin_ / "cargo").chmod(0o755)
        env = {k: v for k, v in self.env.items() if k not in ("CUDA_VISIBLE_DEVICES", "WW_BUILD_TEST_LOCK")}
        env.update(PATH=f"{bin_}:{os.environ['PATH']}", WW_GPU_LOCK=str(lock))
        argv = ["bash", str(WRAPPER), "cargo", "test", "--release", "flt"]
        # unset: the tests run with CUDA_VISIBLE_DEVICES set and empty, without the lock
        r = subprocess.run(argv, env=env, cwd=self.t, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls.read_text().splitlines(), ["cvd=", "lock: free"])
        self.assertIn("test phase: CUDA_VISIBLE_DEVICES= (no GPU visible", r.stderr)
        dry = subprocess.run(["bash", str(WRAPPER), "--dry-run", "cargo", "test"], env=env, cwd=self.t,
                             capture_output=True, text=True, timeout=60)
        self.assertIn("test GPUs: none", dry.stdout)
        # set by the caller, the lock held by another process (a session between two boots): exit 75, no test runs
        calls.unlink()
        gpu_env = dict(env, CUDA_VISIBLE_DEVICES="0,1")
        dry = subprocess.run(["bash", str(WRAPPER), "--dry-run", "cargo", "test"], env=gpu_env, cwd=self.t,
                             capture_output=True, text=True, timeout=60)
        self.assertIn(f"test lock (after the wait, held during the tests): {lock}", dry.stdout)
        holder = subprocess.Popen(["bash", "-c", 'exec 9>>"$1"; flock 9; echo held; exec sleep 120', "_", str(lock)],
                                  stdout=subprocess.PIPE, text=True)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        try:
            r = subprocess.run(argv, env=gpu_env, cwd=self.t, capture_output=True, text=True, timeout=120)
        finally:
            holder.kill()
            holder.wait()
            holder.stdout.close()
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn(f"the test lock {lock} is held by another process", r.stderr)
        self.assertFalse(calls.exists(), "a test ran while another job held the GPU job lock")
        # set, the lock free: the wrapper takes it and holds it while the tests run on the caller's GPUs
        r = subprocess.run(argv, env=gpu_env, cwd=self.t, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls.read_text().splitlines(), ["cvd=0,1", "lock: held"])
        # set empty by the caller (tools/test_all.sh): no GPU, no lock
        calls.unlink()
        r = subprocess.run(argv, env=dict(env, CUDA_VISIBLE_DEVICES=""), cwd=self.t, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(calls.read_text().splitlines(), ["cvd=", "lock: free"])

    def test_pre_protocol_container_waits_and_protocol_line_releases(self):
        (self.t / "names").write_text("litellm_proxy\nwhite-whale-bench\n")
        self.start()
        time.sleep(1.0)
        self.assertEqual(self.count(), 0, "started beside a pre-protocol harness engine")
        self.assertIn("state=waiting", self.state())
        (self.t / "proto").write_text(f"pid={self.holder()} session=s label=protocol driver=x.sh since=x\n")
        self.assert_running()
        (self.t / "proto").unlink()  # the driver ended, the engine still runs: back to the old rule
        self.assert_frozen()
        (self.t / "names").write_text("litellm_proxy\n")
        self.assert_running()
        err = self.finish()
        self.assertIn("container white-whale-bench is up and no running driver marks its timed windows", err)

    def test_old_lock_holder_makes_it_wait(self):
        lock = open(self.t / "lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            self.start()
            time.sleep(1.0)
            self.assertEqual(self.count(), 0, "started while the old lock was held")
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
        self.assert_running()
        # during the build the wrapper holds the old lock shared: an exclusive taker has to wait
        with open(self.t / "lock", "w") as f:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        err = self.finish()
        self.assertIn("the old build lock", err)

    def test_interrupt_stops_a_frozen_build(self):
        self.start()
        self.assert_running()
        (self.t / "meas").write_text(f"pid={self.holder()} session=s label=c6 since=x\n")
        self.assert_frozen()
        self.w.send_signal(signal.SIGTERM)
        out, err = self.w.communicate(timeout=30)
        self.assertEqual(self.w.returncode, 143, err)
        a = self.count(); time.sleep(0.5)
        self.assertEqual(self.count(), a, "the build survived the interrupt")


@unittest.skipUnless(REAL_SCOPES, "real user systemd scopes: a human sets WW_TEST_REAL_SCOPES=1 (off by default)")
class WrapperFreezeScope(WrapperFreeze):
    """The same with the cgroup v2 freezer of a user scope (the workstation's mode). Creates and freezes real transient
    scopes in ww-build-test.slice: opt-in only (WW_TEST_REAL_SCOPES=1), with the real PATH."""
    SCOPE = "1"

    def setUp(self):
        if not scope_available():
            self.skipTest("no user systemd scope on this host")
        super().setUp()
        self.env["PATH"] = _sandbox.real_path(self.env["PATH"])

    def test_build_runs_in_a_capped_scope(self):
        self.start()
        self.assert_running()
        unit = re.search(r"unit=(\S+)", self.state()).group(1)
        show = subprocess.run(["systemctl", "--user", "show", f"{unit}.scope", "-p", "MemoryHigh", "-p", "MemoryMax",
                               "-p", "FreezerState"], capture_output=True, text=True,   # sandbox: opt-in real scope
                              env=self.env).stdout
        self.assertIn("MemoryHigh=1073741824", show)
        self.assertIn("MemoryMax=2147483648", show)
        self.assertIn("FreezerState=running", show)
        (self.t / "meas").write_text(f"pid={self.holder()} session=s label=c6 since=x\n")
        self.assert_frozen()
        show = subprocess.run(["systemctl", "--user", "show", f"{unit}.scope", "-p", "FreezerState"],
                              capture_output=True, text=True, env=self.env).stdout   # sandbox: opt-in real scope
        self.assertIn("FreezerState=frozen", show)
        (self.t / "meas").unlink()
        self.assert_running()
        self.finish()


class WrapperTargetGuard(unittest.TestCase):
    """The shared target directory: a different checkout cleans the workspace's own packages first (stub cargo)."""

    def setUp(self):
        self.t = Path(tempfile.mkdtemp(prefix="ww-build-guard."))
        self.calls = self.t / "calls"
        bin_ = self.t / "bin"; bin_.mkdir()
        cargo = bin_ / "cargo"
        cargo.write_text('#!/bin/sh\necho "$@" >> ' + str(self.calls) + '\n'
                         'case $1 in metadata) echo \'{"packages": [{"name": "white-whale"}, {"name": "ww-top"}]}\' ;; '
                         'esac\n')
        cargo.chmod(0o755)
        self.target = self.t / "tgt"
        (self.target / "release").mkdir(parents=True)
        self.a = self.repo("a")
        self.env = clean_env(PATH=f"{bin_}:{os.environ['PATH']}", WW_BUILD_TARGET=str(self.target),
                             WW_MEASURING_FILE=str(self.t / "meas"), WW_MEASURING_PROTOCOL=str(self.t / "proto"),
                             WW_BUILD_LOCK=str(self.t / "lock"), WW_BUILD_STATE_DIR=str(self.t / "state"),
                             WW_BUILD_BLOCK_CONTAINERS="", WW_BUILD_SCOPE="0", WW_BUILD_POLL_S="0.2",
                             WW_BUILD_CPUS="", WW_FLASHINFER_DIR="/nonexistent")

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def git(self, d, *args):
        subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    def repo(self, name):
        d = self.t / name
        d.mkdir()
        (d / "Cargo.toml").write_text('[package]\nname = "white-whale"\n')
        self.git(d, "init", "-q")
        self.git(d, "add", "Cargo.toml")
        self.git(d, "commit", "-q", "-m", "init")
        return d

    def run_in(self, d):
        if self.calls.exists():
            self.calls.unlink()
        r = subprocess.run(["bash", str(WRAPPER), "sh", "-c", 'echo "$CARGO_TARGET_DIR"'], env=self.env, cwd=d,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), str(self.target))
        calls = self.calls.read_text().splitlines() if self.calls.exists() else []
        return [c for c in calls if c.startswith("clean")], r.stderr

    def test_guard(self):
        cleans, err = self.run_in(self.a)          # artefacts of unknown origin
        self.assertEqual(len(cleans), 4, err)
        self.assertTrue(all("-p white-whale" in c or "-p ww-top" in c for c in cleans), cleans)
        self.assertEqual(self.run_in(self.a)[0], [])  # same checkout: cargo's own freshness is enough
        b = self.t / "b"
        subprocess.run(["git", "clone", "-q", str(self.a), str(b)], check=True, capture_output=True)
        self.assertEqual(self.run_in(b)[0], [])       # another checkout at the same clean commit: reuse
        (b / "new.rs").write_text("// untracked\n")
        cleans, err = self.run_in(self.a)
        self.assertEqual(cleans, [])                  # back to a (b's record was the same commit, a is clean)
        cleans, err = self.run_in(b)                  # b is dirty and differs from the last checkout (a)
        self.assertEqual(len(cleans), 4, err)
        self.assertIn(f"last build from {self.a}", err)
        record = (self.target / ".ww-source").read_text()
        self.assertEqual(record.strip(), f"path={b} commit=dirty")

    # Ops review pass 2, N5: the guard keys on the checkout the command builds, not on the caller's directory.
    def test_the_checkout_is_the_one_the_command_builds(self):
        b = self.repo("b")
        (b / "deploy").mkdir()
        (b / "deploy" / "build-image.sh").write_text("#!/bin/sh\n")
        (b / "deploy" / "build-image.sh").chmod(0o755)
        (self.target / ".ww-source").write_text(f"path={self.a} commit=dirty\n")
        for argv in ([str(b / "deploy" / "build-image.sh"), "host"],
                     ["cargo", "build", "--manifest-path", str(b / "Cargo.toml")],
                     ["cargo", "build", f"--manifest-path={b / 'Cargo.toml'}"]):
            r = subprocess.run(["bash", str(WRAPPER), "--dry-run", *argv], env=self.env, cwd=self.a,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"checkout: {b}\n", r.stdout, argv)
            self.assertIn(f"(shared; clean (last build from {self.a}))", r.stdout, argv)
        r = subprocess.run(["bash", str(WRAPPER), "--dry-run", "cargo", "build"], env=self.env, cwd=self.a,
                           capture_output=True, text=True)
        self.assertIn(f"checkout: {self.a}\n", r.stdout)
        self.assertIn("reuse (same checkout)", r.stdout)

    def test_empty_target_opts_out(self):
        env = dict(self.env, WW_BUILD_TARGET="")
        r = subprocess.run(["bash", str(WRAPPER), "--dry-run", "cargo", "build"], env=env, cwd=self.a,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("target: <checkout>/target\n", r.stdout)
        self.assertIn("-u CARGO_TARGET_DIR", r.stdout)


class BuildImageTargetDir(unittest.TestCase):
    def dry(self, **env):
        with tempfile.TemporaryDirectory() as t:
            k = Path(t) / "kernels/xmoe_do_i8"
            k.mkdir(parents=True)
            (k / "dof_gemm.cu").touch()
            # sandbox: DRY_RUN=1 under WW_TEST_SANDBOX=1 (a real build refuses with exit 3)
            r = subprocess.run(["bash", str(REPO / "deploy/build-image.sh"), "host", "white-whale:cand"],
                               env=clean_env(DRY_RUN="1", WW_RECIPE_DIR=t, WW_FLASHINFER_DIR=t, **env),
                               capture_output=True, text=True, cwd=REPO)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.splitlines()

    def test_host_build_copies_the_binary_from_cargo_target_dir(self):
        out = self.dry(CARGO_TARGET_DIR="/x/shared-target")
        i = next(n for n, l in enumerate(out) if "cargo build" in l)
        self.assertIn("+ cp -f /x/shared-target/release/white-whale target/release/white-whale.tmp", out[i + 1:])
        self.assertIn("+ mv -f target/release/white-whale.tmp target/release/white-whale", out[i + 1:])
        self.assertLess(out.index("+ mv -f target/release/white-whale.tmp target/release/white-whale"),
                        next(n for n, l in enumerate(out) if "docker build" in l))

    def test_a_target_dir_last_built_for_another_checkout_is_refused(self):
        # ops review pass 2, N5 backstop: the wrapper's record names the checkout whose binary the directory holds
        with tempfile.TemporaryDirectory() as tgt:
            Path(tgt, ".ww-source").write_text("path=/elsewhere/checkout commit=dirty\n")
            with tempfile.TemporaryDirectory() as t:
                k = Path(t) / "kernels/xmoe_do_i8"
                k.mkdir(parents=True)
                (k / "dof_gemm.cu").touch()
                # sandbox: DRY_RUN=1 under WW_TEST_SANDBOX=1 (a real build refuses with exit 3)
                r = subprocess.run(["bash", str(REPO / "deploy/build-image.sh"), "host", "white-whale:cand"],
                                   env=clean_env(DRY_RUN="1", WW_RECIPE_DIR=t, WW_FLASHINFER_DIR=t,
                                                 CARGO_TARGET_DIR=tgt), capture_output=True, text=True, cwd=REPO)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("was last built for /elsewhere/checkout", r.stderr)
            self.assertNotIn("docker build", r.stdout)
            Path(tgt, ".ww-source").write_text(f"path={REPO} commit=dirty\n")
            out = self.dry(CARGO_TARGET_DIR=tgt)
            self.assertTrue(any(l.startswith("+ cp ") for l in out))

    def test_no_copy_without_cargo_target_dir_or_when_it_is_target(self):
        for env in ({}, {"CARGO_TARGET_DIR": "target"}, {"CARGO_TARGET_DIR": str(REPO / "target")}):
            self.assertFalse([l for l in self.dry(**env) if l.startswith("+ cp ")], env)


if __name__ == "__main__":
    unittest.main()
