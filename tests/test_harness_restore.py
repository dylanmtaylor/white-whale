"""CPU tests for the harness restore rule (AGENTS.md "Benchmarking rules"; benchmarks/harness/README.md "Restore
rule"): every driver that can stop production (lib.sh server_up / stop_production) restores it at its end, whatever
its exit path, through the common trap (lib.sh install_restore_trap -> restore_at_exit -> production_postcheck).
Ops review H2 (docs/notes/code-review-ops-2026-12-13.md): seven drivers used to stop production and never restore it.

Static part: every *.sh under benchmarks/harness that calls server_up or stop_production installs the trap before
the first such call. Stub part: the drivers run against a fake docker whose harness boot fails; production must be
restored and the last stdout line must be `production: up`."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "harness"
LIB = HARNESS / "lib.sh"

STOPS = re.compile(r"\b(server_up|stop_production)\b")
# A driver's own EXIT handler (on_exit / finish) is accepted when the file applies the restore rule in it.
OWN_TRAP = re.compile(r"^\s*trap\s+(on_exit|finish)\s+EXIT\b")


def code_lines(path):
    """(line number, line) of non-comment lines; echo'd usage text is not a call."""
    for n, line in enumerate(path.read_text().splitlines(), 1):
        s = line.lstrip()
        if not s or s.startswith("#"):
            continue
        yield n, line


def stopping_drivers():
    out = []
    for p in sorted(HARNESS.rglob("*.sh")):
        if p == LIB:
            continue
        calls = [n for n, l in code_lines(p) if STOPS.search(l) and not re.match(r"\s*(echo|note|printf)\b", l)
                 and not re.search(r"\b(server_up|stop_production)\(\)", l)]
        if calls:
            out.append((p, calls[0]))
    return out


class StaticTrapTests(unittest.TestCase):
    def test_the_seven_review_drivers_are_found(self):
        names = {p.name for p, _ in stopping_drivers()}
        for n in ("decode.sh", "quality.sh", "mixed.sh", "long_ctx.sh", "prompts.sh", "agent_tail.sh",
                  "repro196.sh", "confidence_trace_boot.sh", "warm_bracket.sh"):
            self.assertIn(n, names)

    def test_every_driver_that_stops_production_installs_the_restore_trap_first(self):
        bad = []
        for p, first_stop in stopping_drivers():
            lines = list(code_lines(p))
            common = [n for n, l in lines if re.search(r"\binstall_restore_trap\b", l)]
            own = [n for n, l in lines if OWN_TRAP.search(l)]
            if common:
                if common[0] > first_stop:
                    bad.append(f"{p.relative_to(REPO)}: install_restore_trap (line {common[0]}) after the first "
                               f"server_up / stop_production (line {first_stop})")
            elif own:
                if own[0] > first_stop:
                    bad.append(f"{p.relative_to(REPO)}: EXIT trap (line {own[0]}) after line {first_stop}")
                if "restore_at_exit" not in p.read_text():
                    bad.append(f"{p.relative_to(REPO)}: its EXIT handler never calls restore_at_exit")
            else:
                bad.append(f"{p.relative_to(REPO)}: stops production (line {first_stop}) without the restore trap")
        self.assertEqual(bad, [], "\n".join(bad))

    def test_no_driver_restores_around_the_rule(self):
        # restore_production directly (no NO_RESTORE, no restore.log decision, no post-check) only inside lib.sh
        bad = [f"{p.relative_to(REPO)}:{n}" for p in sorted(HARNESS.rglob("*.sh")) if p != LIB
               for n, l in code_lines(p)
               if re.search(r"\brestore_production\b", l) and not re.match(r"\s*(echo|end\))", l)]
        self.assertEqual(bad, [], "drivers call restore_at_exit, not restore_production: " + ", ".join(bad))

    def test_bash_syntax(self):
        for p in [LIB] + [p for p, _ in stopping_drivers()]:
            r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{p}: {r.stderr}")

    # Ops review pass 7, V5: clear_mode3_hang.sh holds the GPU job lock for the whole run, and the session.sh copy it
    # generates has no restore of its own (the script's exit trap restores, under the rule)
    def test_clear_mode3_hang_holds_the_lock_and_its_copy_never_restores_itself(self):
        text = (HARNESS / "clear_mode3_hang.sh").read_text()
        lines = text.splitlines()
        lock = next(i for i, l in enumerate(lines) if l.startswith("gpu_lock_take 120 || exit 75"))
        run = next(i for i, l in enumerate(lines) if l.startswith('env -u SHELLOPTS bash "$O/session.sh"'))
        self.assertLess(lock, run, "the lock comes before the copied session runs")
        self.assertLess(next(i for i, l in enumerate(lines) if "source \"$MAIN/benchmarks/harness/lib.sh\"" in l), lock)
        self.assertNotIn("(export WW_BENCH_OUT=$O; source", text, "the trap uses the sourced lib.sh")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "bin").mkdir()
            # the dry run's preflight: image present, a binary to copy out, three debug sections
            (d / "bin" / "docker").write_text('#!/bin/bash\ncase $1 in create) echo cid;; cp) : > "${@: -1}";; esac\nexit 0\n')
            (d / "bin" / "readelf").write_text('#!/bin/bash\nprintf ".symtab\\n.debug_info\\n.debug_line\\n"\n')
            for f in ("docker", "readelf"):
                (d / "bin" / f).chmod(0o755)
            # MAIN: a scratch tree with the r3-kernels copies (their hard-coded production path pointed at it), this
            # checkout's harness and compose file
            main = d / "main"
            src = main / "benchmarks" / "results" / "agents" / "r3-kernels-20261206"
            src.mkdir(parents=True)
            for f in ("arm.sh", "session.sh", "check.py", "summarize.py", "nsys-light.yml", "core-compose.yml"):
                text = (REPO / "benchmarks" / "results" / "agents" / "r3-kernels-20261206" / f).read_text()
                (src / f).write_text(text.replace("/home/theo/llm/white-whale", str(main)))
            (main / "benchmarks" / "harness").symlink_to(HARNESS)
            (main / "compose.yml").symlink_to(REPO / "compose.yml")
            env = _sandbox.env(PATH=f"{d / 'bin'}:{os.environ['PATH']}", OUT=str(d / "out"), MAIN=str(main))
            # sandbox: --dry-run, a private fake docker and readelf, OUT and MAIN under a temporary directory
            r = subprocess.run(["bash", str(HARNESS / "clear_mode3_hang.sh"), "--dry-run"], env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("would run:", r.stdout)
            copy = (d / "out" / "session.sh").read_text()
            self.assertNotIn("restore_production", copy)
            self.assertIn("arm.sh", copy)
            self.assertFalse((d / "out" / "restore.log").exists(), "the dry run took no lock and sourced no lib.sh")


# Fake docker: records every call, keeps container state as files (run.<name>); `compose up` fails with compose_fail,
# `logs` prints the serving line with `serving`.
DOCKER_STUB = r"""#!/bin/bash
S=$STUB_DIR; echo "docker $*" >> $S/calls
name() { for a in "$@"; do case $a in name=*) n=${a#name=}; n=${n#^}; echo ${n%\$};; esac; done; }
case $1 in
image) if [ "$3" = -f ]; then echo WW_; exit 0; fi
       echo sha256:0123456789abcdef0123456789abcdef; exit 0;;
ps) n=$(name "$@"); if [ -n "$n" ]; then [ -e $S/run.$n ] && echo id$n; else ls $S | sed -n 's/^run\.//p'; fi; exit 0;;
stop) rm -f $S/run.$4; exit 0;;
rm) exit 0;;
compose) case " $* " in *" -p models "*" down "*) rm -f $S/run.white-whale;;
         *" down "*) [ -e $S/keep_bench ] || rm -f $S/run.white-whale-bench;;
         *" up "*) [ -e $S/compose_fail ] && exit 1; touch $S/run.white-whale-bench;; esac; exit 0;;
logs) [ -e $S/serving ] && echo serving; exit 0;;
inspect) n=${@: -1}; [ -e $S/run.$n ] && echo "running|img:prod||sha256:0"; exit 0;;
*) exit 0;;
esac
"""


class StubFixture(unittest.TestCase):
    """The stub docker / restore command; production runs at the start."""
    SECRET = "stub-secret-not-a-key-0123456789"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        (d / "bin").mkdir()
        (d / "state").mkdir()
        for name, body in (("docker", DOCKER_STUB), ("nvidia-smi", "#!/bin/bash\nexit 0\n"),
                           ("journalctl", "#!/bin/bash\nexit 0\n"),
                           ("restore", "#!/bin/bash\necho x >> $STUB_DIR/restores; touch $STUB_DIR/run.white-whale\n"
                                       "[ -e $STUB_DIR/run.white-whale-bench ] && touch $STUB_DIR/restored-beside-bench\n"
                                       "exit 0\n")):
            f = d / "bin" / name
            f.write_text(body)
            f.chmod(0o755)
        prod = self.prod = d / "prod"
        prod.mkdir()
        shutil.copy(REPO / "compose.yml", prod / "compose.yml")
        (prod / "tools").symlink_to(REPO / "tools")
        (d / "models.env").write_text(f"LITELLM_MASTER_KEY={self.SECRET}\n")
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("SHELLOPTS", "API_KEY", "NO_RESTORE", "STOP_PRODUCTION", "RESTORE", "KEEP",
                                 "WW_SESSION_DIR", "WW_RESTORE_OWNER", "SERVER")} | {
            "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STUB_DIR": str(d / "state"),
            "WW_IMAGE": "img:stub", "WW_ENV_FILE": str(d / "models.env"), "WW_BENCH_OUT": str(d / "out"),
            "WW_RESTORE_CMD": str(d / "bin" / "restore"), "WW_BASE": "http://127.0.0.1:9", "WW_PROD_REPO": str(prod)}
        # sandbox: these runs drive tools/ww down / status against the fake docker above (first on PATH) and a private
        # WW_PROD_REPO, so the second belt (WW_TEST_SANDBOX=1 refuses ww down) is off; markers and locks stay private
        self.env.pop("WW_TEST_SANDBOX", None)
        # production runs at the start; the harness boot fails
        (d / "state" / "run.white-whale").touch()

    def tearDown(self):
        self.tmp.cleanup()

    def run_sh(self, argv, extra=None):
        return subprocess.run(["bash"] + [str(a) for a in argv], env=self.env | (extra or {}), capture_output=True,
                              text=True, timeout=180)

    def restores(self):
        p = self.d / "state" / "restores"
        return len(p.read_text().splitlines()) if p.exists() else 0

    def restore_log(self):
        p = self.d / "out" / "restore.log"
        return p.read_text() if p.exists() else ""

    def assert_restored(self, r, rc=1):
        self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
        self.assertRegex((self.d / "state" / "calls").read_text(), r"docker compose -p models .* down")  # ww down
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertIn("restoring: production was stopped earlier in this session", self.restore_log())
        self.assertIn("restore outcome: production running", self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")
        self.assertNotIn(self.SECRET, r.stdout + r.stderr)



class StubRunTests(StubFixture):
    def test_each_driver_restores_production_after_a_failed_boot(self):
        for argv in (["decode.sh", "x"], ["quality.sh", "x"], ["mixed.sh", "x"], ["long_ctx.sh", "x"],
                     ["prompts.sh", "x"], ["agent_tail.sh", "x"], ["perf_capture.sh", "x"], ["profile.sh", "x"]):
            with self.subTest(driver=argv[0]):
                self.setUp()
                (self.d / "state" / "compose_fail").touch()
                self.assert_restored(self.run_sh([HARNESS / argv[0]] + argv[1:]))
                self.tearDown()

    def test_repro196_restores_once_after_every_boot_failed(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([HARNESS / "repro196.sh", "x", "2"])
        self.assert_restored(r, rc=0)
        self.assertIn("x faults=0 of 2", r.stdout)

    def test_no_restore_opt_out(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([HARNESS / "decode.sh", "x"], {"NO_RESTORE": "1"})
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.restores(), 0)
        self.assertIn("not restored: NO_RESTORE=1", self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN")

    def test_external_server_mode_never_stops_or_restores(self):
        r = self.run_sh([HARNESS / "prompts.sh", "x"], {"SERVER": "external"})
        calls = (self.d / "state" / "calls").read_text() if (self.d / "state" / "calls").exists() else ""
        self.assertNotIn("docker stop", calls)
        self.assertNotIn(" down", calls)
        self.assertEqual(self.restores(), 0)
        self.assertNotIn("production:", r.stdout)

    def test_gate_restores_once_for_all_its_nested_drivers(self):
        # nested drivers (quality.sh, repro196.sh, ...) take their own engine down; gate.sh restores once at its end
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([HARNESS / "gate.sh", "g"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertGreaterEqual(self.restore_log().count("nested under"), 6)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")

    def write_driver(self, body):
        p = self.d / "drv.sh"
        p.write_text(f'#!/bin/bash\nsource "{LIB}"\n{body}\n')
        return p

    def test_server_up_installs_the_trap_when_the_driver_has_none(self):
        (self.d / "state" / "compose_fail").touch()
        self.assert_restored(self.run_sh([self.write_driver('server_up || exit 1\necho unreachable')]))

    def test_server_up_in_an_unarmed_subshell_refuses_before_stopping_production(self):
        # a subshell's trap would restore production as soon as the subshell ends; ops review pass 2 N1: it refuses
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver('( server_up ) || echo boot-failed\n'
                                           'docker ps -q -f "name=^white-whale$" | grep -q . && echo still-up')])
        self.assertIn("boot-failed", r.stdout)
        self.assertIn("still-up", r.stdout)
        self.assertIn("server_up: refusing to stop production in a subshell", r.stderr)
        self.assertNotIn("docker stop", (self.d / "state" / "calls").read_text()
                         if (self.d / "state" / "calls").exists() else "")
        self.assertEqual(self.restores(), 0)

    def test_server_up_in_an_armed_subshell_runs(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver('install_restore_trap\n( server_up ) || echo boot-failed\nexit 0')])
        self.assertIn("boot-failed", r.stdout)
        self.assert_restored(r, rc=0)

    # Ops review pass 2, N1: the fallback used to be skipped by any EXIT trap, including the auth_cleanup trap the key
    # convention asks for and lib.sh's own measure_clear trap in benchmarks/harness/.
    def test_server_up_chains_a_session_scripts_exit_trap(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver('load_key\nauth_header_file\necho "hdr=$AUTH_HDR"\n'
                                           'trap auth_cleanup EXIT\nserver_up || exit 1\necho unreachable')])
        self.assert_restored(r)
        hdr = next(l[4:] for l in r.stdout.splitlines() if l.startswith("hdr="))
        self.assertTrue(hdr)
        self.assertFalse(Path(hdr).exists(), "auth_cleanup did not run")

    def test_a_chained_trap_runs_first_with_the_status_and_cannot_skip_the_restore(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver("trap 'echo prev-trap-$?; exit 9' EXIT\nserver_up || exit 1")])
        self.assertIn("prev-trap-1", r.stdout)
        self.assert_restored(r)

    def test_server_up_in_a_harness_directory_script_without_its_own_trap(self):
        # a script in benchmarks/harness/ gets lib.sh's measure_clear EXIT trap at source time
        h = self.d / "repo" / "benchmarks" / "harness"
        h.mkdir(parents=True)
        for name in ("lib.sh", "production.env", "override.yml"):
            (h / name).symlink_to(HARNESS / name)
        (self.d / "repo" / "tools").symlink_to(REPO / "tools")
        (self.d / "repo" / "compose.yml").symlink_to(REPO / "compose.yml")
        (h / "session.sh").write_text('source "$(dirname "$0")/lib.sh"\n[ -n "$(trap -p EXIT)" ] && echo has-trap\n'
                                      'server_up || exit 1\n')
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([h / "session.sh"])
        self.assertIn("has-trap", r.stdout)
        self.assert_restored(r)

    def test_own_handler_drivers_arm_the_rule(self):
        # drivers whose own EXIT handler applies the rule tell server_up so (it would otherwise chain a second trap)
        for name in ("verify_rows.sh", "prefix_share.sh", "prefix_grid.sh", "warm_bracket.sh", "turn_ttft.sh",
                     "vllm_reference.sh"):
            text = (HARNESS / name).read_text()
            self.assertRegex(text, r"(?m)^trap (on_exit|finish) EXIT; HARNESS_RESTORE_ARMED=1\b", name)


    def test_keep_leaves_the_harness_engine_and_production_down(self):
        (self.d / "state" / "serving").touch()
        r = self.run_sh([self.write_driver("install_restore_trap\nserver_up || exit 1\nexit 0")], {"KEEP": "1"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.d / "state" / "run.white-whale-bench").exists())
        self.assertEqual(self.restores(), 0)
        self.assertIn("KEEP=1 left white-whale-bench running", self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN")

    def test_a_signal_restores_production(self):
        import signal
        import time
        (self.d / "state" / "serving").touch()
        p = subprocess.Popen(["bash", str(self.write_driver("install_restore_trap\nserver_up || exit 1\nsleep 60"))],
                             env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        deadline = time.monotonic() + 60
        while not (self.d / "state" / "run.white-whale-bench").exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(4)  # server_up's settle sleep
        os.killpg(p.pid, signal.SIGTERM)
        out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 130)
        self.assertEqual(self.restores(), 1)
        self.assertFalse((self.d / "state" / "run.white-whale-bench").exists())
        self.assertEqual(out.strip().splitlines()[-1], "production: up")

    def test_a_stale_owner_is_not_an_ancestor(self):
        (self.d / "state" / "compose_fail").touch()
        self.assert_restored(self.run_sh([HARNESS / "mixed.sh", "x"], {"WW_RESTORE_OWNER": "1"}))

    # Ops review pass 3, R2 (probe P2): the script could still skip the restore.
    def test_an_exit_trap_set_after_server_up_is_chained(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver(
            "server_up || true\n"
            "trap 'echo own-cleanup' EXIT\n"
            "harness_at_exit 'echo added-cleanup'\n"
            "( trap 'echo subshell-exit' EXIT; true )\n"
            'echo "armed=$HARNESS_RESTORE_ARMED pid=$([ "$HARNESS_RESTORE_PID" = $$ ] && echo self) $(trap -p EXIT)"\n'
            "exit 1")])
        self.assertIn("armed=1 pid=self trap -- 'harness_on_exit' EXIT", r.stdout)
        self.assertIn("subshell-exit", r.stdout)
        self.assertIn("own-cleanup", r.stdout)
        self.assertIn("added-cleanup", r.stdout)
        self.assert_restored(r)

    def test_set_e_with_a_finished_background_pid_restores(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver("set -euo pipefail\ntrue & HARNESS_BG_PIDS=$!\nwait\n"
                                           "server_up || exit 1")])
        self.assert_restored(r)

    def test_an_exiting_err_trap_with_a_finished_background_pid_restores(self):
        (self.d / "state" / "compose_fail").touch()
        # `|| exit 1`: an ERR trap that ends the script itself runs no ERR trap in the handler; this one would
        r = self.run_sh([self.write_driver("set -E\ntrap 'exit 3' ERR\ntrue & HARNESS_BG_PIDS=$!\nwait\n"
                                           "server_up || exit 1")])
        self.assert_restored(r)   # exit 3 would mean the ERR trap ended the handler


# The drivers that boot through lib.sh server_up (or stop_production first) and used to take no GPU job lock (ops
# review pass 6, U1), with the arguments that reach their first boot.
LIB_BOOT_DRIVERS = (["agent_tail.sh", "x"], ["decode.sh", "x"], ["long_ctx.sh", "x"],
                    ["confidence_trace_boot.sh", "OUT="], ["prompts.sh", "x"], ["mixed.sh", "x"], ["repro196.sh", "x", "2"], ["quality.sh", "x"],
                    ["perf_capture.sh", "x"], ["vllm_reference.sh", "OUT"], ["profile.sh", "x"])


class GpuJobLock(StubFixture):
    """Ops review pass 6, U1 / U2: every lib.sh boot holds the GPU job lock (WW_GPU_LOCK), reentrant within a session:
    held by an unrelated process, a driver refuses (exit 75) before it stops production or boots, takes no engine down
    and restores nothing; an inherited descriptor or an ancestor that holds it (the kernel's lock table, pass 7 V1)
    lets it proceed."""

    def setUp(self):
        super().setUp()
        self.lock = self.d / "gpu.lock"
        self.env["WW_GPU_LOCK"] = str(self.lock)
        self.env.pop("WW_GPU_LOCK_FD", None)
        (self.d / "vllm.yml").write_text("services: {}\n")
        self.env["VLLM_COMPOSE"] = str(self.d / "vllm.yml")

    def hold(self):
        """An unrelated process (a sibling of the drivers, not an ancestor) takes the lock with the library call and
        keeps it; returns (Popen, its pid)."""
        p = subprocess.Popen(["bash", "-c", 'source "$1"; ww_gpu_lock "$2" || exit 1; echo held; exec sleep 120',
                              "holder", str(REPO / "tools" / "ww_env.sh"), str(self.lock)],
                             env=self.env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "held")
        return p

    def calls(self):
        p = self.d / "state" / "calls"
        return p.read_text() if p.exists() else ""

    def argv(self, drv):
        out = {"OUT": str(self.d / "vout"), "OUT=": f"OUT={self.d / 'ctb'}"}   # never the repo's results/
        return [HARNESS / drv[0]] + [out.get(a, a) for a in drv[1:]]

    def test_each_lib_driver_refuses_while_another_process_holds_the_lock(self):
        for drv in LIB_BOOT_DRIVERS:
            with self.subTest(driver=drv[0]):
                self.setUp()
                holder = self.hold()
                (self.d / "state" / "compose_fail").touch()
                r = self.run_sh(self.argv(drv), {"STOP_PRODUCTION": "1"})
                self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
                self.assertIn("one GPU job at a time", r.stderr)
                self.assertIn(f"held by pid {holder.pid} (sleep)", r.stderr)   # pid and command name, no arguments
                self.assertNotIn("sleep 120", r.stderr)
                calls = self.calls()
                for bad in ("docker stop", "docker rm", " compose "):
                    self.assertNotIn(bad, calls)
                self.assertTrue((self.d / "state" / "run.white-whale").exists(), "production was stopped")
                self.assertEqual(self.restores(), 0)
                self.assertFalse((self.d / "out" / "RESTORE-FAILED").exists())
                holder.kill()
                self.tearDown()

    def test_a_child_driver_with_the_inherited_descriptor_proceeds(self):
        import fcntl
        (self.d / "state" / "compose_fail").touch()
        with open(self.lock, "a") as fh:   # the session: takes the lock once, its drivers inherit the descriptor
            fcntl.flock(fh, fcntl.LOCK_EX)
            r = subprocess.run(["bash", str(HARNESS / "decode.sh"), "x"], pass_fds=[fh.fileno()],
                               env=self.env | {"WW_GPU_LOCK_FD": str(fh.fileno())}, capture_output=True, text=True,
                               timeout=180)
            self.assert_restored(r)
            # without the descriptor, a child of the holder still proceeds (the kernel's lock table names this
            # process, its ancestor: pass 7, V1), so the boot runs and restores again
            r = self.run_sh([HARNESS / "decode.sh", "x"])
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertEqual(self.restores(), 2, self.restore_log())
        # the lock held by a sibling (not an ancestor): refused
        holder = self.hold()
        r = self.run_sh([HARNESS / "decode.sh", "x"])
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn(f"held by pid {holder.pid} (sleep)", r.stderr)

    def test_a_session_that_holds_the_lock_runs_its_drivers_and_the_python_wrapped_ones(self):
        # the documented session pattern, and a driver started through Python (whose subprocess closes descriptors):
        # the recorded owner is its ancestor
        (self.d / "state" / "compose_fail").touch()
        session = self.d / "session.sh"
        session.write_text(
            f'source "{REPO}/tools/ww_env.sh"\nww_gpu_lock "$WW_GPU_LOCK" || exit 75\n'
            f'bash "{HARNESS}/decode.sh" x; echo "direct=$?"\n'
            f'python3 -c \'import subprocess, sys; sys.exit(subprocess.run(["bash", "{HARNESS}/mixed.sh", "y"],'
            f' env=dict(__import__("os").environ, WW_GPU_LOCK_FD="")).returncode)\'; echo "python=$?"\n')
        r = self.run_sh([session])
        self.assertIn("direct=1", r.stdout, r.stderr)
        self.assertIn("python=1", r.stdout, r.stderr)
        self.assertEqual(self.restores(), 2, self.restore_log())
        self.assertNotIn("refused", r.stderr)

    def test_two_unrelated_drivers_cannot_both_boot(self):
        import signal
        import time
        a = subprocess.Popen(["bash", str(HARNESS / "decode.sh"), "a"], env=self.env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(lambda: a.poll() is None and os.killpg(a.pid, signal.SIGKILL))
        deadline = time.monotonic() + 60
        while " up " not in self.calls() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertIn(" up ", self.calls(), "the first driver did not boot")
        r = self.run_sh([HARNESS / "quality.sh", "b"])
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn(f"held by pid {a.pid}", r.stderr)
        self.assertEqual(self.calls().count(" up "), 1, "the second driver booted too")
        self.assertTrue((self.d / "state" / "run.white-whale-bench").exists(), self.calls() + r.stderr + self.restore_log())
        self.assertIn("refused", self.restore_log())
        os.killpg(a.pid, signal.SIGTERM)
        out, _ = a.communicate(timeout=60)
        self.assertEqual(out.strip().splitlines()[-1], "production: up")
        self.assertEqual(self.restores(), 1)

    def test_the_lock_is_taken_in_lib_sh_not_per_driver(self):
        # one mechanism (lib.sh gpu_lock_take -> tools/ww_env.sh ww_gpu_lock): no driver opens the lock itself
        for p in sorted(HARNESS.rglob("*.sh")):
            for n, line in code_lines(p):
                self.assertNotRegex(line, r"exec 9>|flock (-\S+ )*(9|\"?\$\{?WW_GPU_LOCK)|WW_GPU_LOCK=|wait_gpu_lock",
                                    f"{p.name}:{n}")
        self.assertIn("gpu_lock_take || exit 75", (HARNESS / "lib.sh").read_text())

    # Ops review pass 7, V1: the ancestor rule reads the kernel (pass 8, W5: the holders' fdinfo), never the owner line.
    def test_a_stale_owner_line_never_admits_a_boot_beside_another_holder(self):
        # probe_ancestor.py A: the session took the lock (its owner line stays) and released it; an unrelated flock(1)
        # holder has it now; the session's driver is refused, the holder named, production untouched
        (self.d / "state" / "compose_fail").touch()
        session = self.d / "session.sh"
        session.write_text(
            f'source "{REPO}/tools/ww_env.sh"\nww_gpu_lock "$WW_GPU_LOCK" || exit 75\nflock -u "$WW_GPU_LOCK_FD"\n'
            'flock "$WW_GPU_LOCK" sleep 60 & hp=$!\nsleep 0.5\necho "record=[$(head -c 4 "$WW_GPU_LOCK")]"\n'
            f'bash "{HARNESS}/decode.sh" x; echo "direct=$?"\n'
            'kill $(cat /proc/$hp/task/$hp/children) $hp 2>/dev/null\n')
        r = self.run_sh([session], {"STOP_PRODUCTION": "1"})
        self.assertIn("record=[pid=]", r.stdout, r.stderr)   # the stale line names the session, an ancestor
        self.assertIn("direct=75", r.stdout, r.stderr)
        self.assertRegex(r.stderr, r"held by pid \d+ \(flock\)")
        self.assertNotIn(" up ", self.calls())
        self.assertTrue((self.d / "state" / "run.white-whale").exists(), "production was stopped")
        self.assertEqual(self.restores(), 0)

    def test_a_siblings_truncating_open_does_not_break_the_sessions_drivers(self):
        # probe_ancestor.py B: a second script's `exec 9>` empties the owner line and is refused; the session's
        # Python-launched driver still proceeds (the lock table names the session)
        (self.d / "state" / "compose_fail").touch()
        session = self.d / "session.sh"
        session.write_text(
            f'source "{REPO}/tools/ww_env.sh"\nww_gpu_lock "$WW_GPU_LOCK" || exit 75\n'
            'bash -c \'exec 9>"$WW_GPU_LOCK"; flock -n 9 || exit 2\'; echo "sibling=$?"\n'
            'echo "record=[$(cat "$WW_GPU_LOCK")]"\n'
            f'python3 -c \'import subprocess, sys; sys.exit(subprocess.run(["bash", "{HARNESS}/mixed.sh", "y"],'
            f' env=dict(__import__("os").environ, WW_GPU_LOCK_FD="")).returncode)\'; echo "python=$?"\n')
        r = self.run_sh([session])
        self.assertIn("sibling=2", r.stdout, r.stderr)
        self.assertIn("record=[]", r.stdout, r.stderr)
        self.assertIn("python=1", r.stdout, r.stderr)
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertNotIn("refused", r.stderr)

    def test_the_refusal_names_a_live_holder_when_the_acquirer_is_gone(self):
        # pass 7, V3: a process that inherited the descriptor from a dead taker (an orphaned watchdog) is named by pid
        # and command name, instead of "another process"
        subprocess.run(["bash", "-c", 'exec 9>>"$WW_GPU_LOCK"; flock 9; sleep 60 & echo $! > "$1"', "_",
                        str(self.d / "sleep.pid")], env=self.env, check=True, timeout=30)
        pid = int((self.d / "sleep.pid").read_text())
        self.addCleanup(lambda: subprocess.run(["kill", str(pid)], capture_output=True))
        r = self.run_sh([HARNESS / "decode.sh", "x"], {"STOP_PRODUCTION": "1"})
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn(f"held by pid {pid} (sleep)", r.stderr)
        self.assertNotIn("another process", r.stderr)


    # Ops review pass 8, W5 (test_harness_measuring's WrapperFreeze flake on CI): the ancestor rule read the pid
    # /proc/locks records, which is only the process that TOOK the lock. Here the test process takes it and passes the
    # open file description to a sibling, then closes its own descriptor: the sibling holds the lock, and a child of
    # the test process used to count its (lock-less) parent as the holder and proceed beside the sibling.
    def lock_probe(self, *pre):
        """`ww_gpu_lock` in a child bash (after the shell lines `pre`): its stdout `rc=… how=…` and `why=…`."""
        script = 'source "$1"; ' + "".join(pre) + 'ww_gpu_lock "$2"; echo "rc=$? how=$WW_GPU_LOCK_HOW"; echo "why=$WW_GPU_LOCK_WHY"'
        return subprocess.run(["bash", "-c", script, "probe", str(REPO / "tools" / "ww_env.sh"), str(self.lock)],
                              env=self.env, capture_output=True, text=True, timeout=60).stdout

    def test_a_lock_taker_that_closed_its_descriptor_is_no_holder(self):
        import fcntl
        with open(self.lock, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            sib = subprocess.Popen(["bash", "-c", "echo ready; exec sleep 120"], pass_fds=[fh.fileno()],
                                   stdout=subprocess.PIPE, text=True)
            self.addCleanup(sib.stdout.close)
            self.addCleanup(sib.wait)
            self.addCleanup(sib.kill)
            self.assertEqual(sib.stdout.readline().strip(), "ready")
        # /proc/locks still names this (live, ancestor) test process; the lock is the sibling's now
        out = self.lock_probe()
        self.assertIn("rc=1", out)
        self.assertIn(f"pid {sib.pid} (sleep)", out)
        self.assertNotIn(f"pid {os.getpid()} ", out)
        sib.kill()
        sib.wait()
        self.assertIn("rc=0 how=taken", self.lock_probe())

    def test_an_exited_flock_child_leaves_the_ancestor_rule_deterministic(self):
        # `exec 9>>FILE; flock 9`: /proc/locks records the flock(1) child, gone at once; the session shell holds the
        # lock through fd 9 and a child without the descriptor (closed here, as Python's subprocess does) proceeds;
        # a process that only opened the file without the lock (fd 8 of the session) is never a holder
        out = subprocess.run(
            ["bash", "-c", 'exec 9>>"$2"; flock 9; exec 8>>"$2"; for i in 1 2 3 4 5; do '
             'bash -c \'source "$1"; exec 9>&- 8>&-; ww_gpu_lock "$2"; echo "rc=$? how=$WW_GPU_LOCK_HOW"\' x "$1" "$2"; '
             'done; bash -c \'exec 9>&- 8>&-; source "$1"; echo "holders=$(ww_gpu_lock_holders "$2" | tr "\\n" " ")"\' x "$1" "$2"; '
             'echo "self=$$"',
             "session", str(REPO / "tools" / "ww_env.sh"), str(self.lock)],
            env=self.env, capture_output=True, text=True, timeout=60).stdout
        self.assertEqual(out.count("rc=0 how=ancestor"), 5, out)
        lines = out.strip().splitlines()
        self.assertEqual(lines[-2].removeprefix("holders=").split(), [lines[-1].removeprefix("self=")], out)

    # Ops review pass 8, W3 (probe_sampler.py): a background loop started under the lock used to keep the lock
    # descriptor, so a driver killed by pid (SIGKILL: no trap) left the lock held by a `while true` loop forever.
    def killed_driver(self, start):
        """A lib.sh driver takes the lock, starts vram_sampler with `start`, and is SIGKILLed once the sampler wrote
        a sample. Returns (sampler pid, `ww_gpu_lock` status and how/why of a fresh unrelated process)."""
        import signal
        import time
        vram = self.d / "vram"
        vram.unlink(missing_ok=True)
        drv = self.d / "drv.sh"
        drv.write_text(f'#!/bin/bash\nsource "{LIB}"\ngpu_lock_take || exit 75\n{start}\necho "bg=$sampler"\n'
                       'exec sleep 120\n')   # exec: the driver's pid is the one killed, no child keeps the lock
        p = subprocess.Popen(["bash", str(drv)], env=self.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        sampler = int(p.stdout.readline().strip().removeprefix("bg="))
        self.addCleanup(lambda: subprocess.run(["kill", "-9", str(sampler)], capture_output=True))
        deadline = time.monotonic() + 30
        while not (vram.exists() and vram.read_text()) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(vram.read_text(), "the sampler wrote nothing")
        os.kill(p.pid, signal.SIGKILL)
        p.wait(timeout=30)
        self.assertTrue(Path(f"/proc/{sampler}").exists(), "the orphaned sampler should still run")
        r = subprocess.run(["bash", "-c", 'source "$1"; ww_gpu_lock "$2"; echo "rc=$? how=$WW_GPU_LOCK_HOW"; '
                            'echo "why=$WW_GPU_LOCK_WHY"', "probe", str(REPO / "tools" / "ww_env.sh"), str(self.lock)],
                           env=self.env, capture_output=True, text=True, timeout=60)
        return sampler, r.stdout

    def test_a_killed_driver_leaves_no_background_helper_holding_the_lock(self):
        sampler, out = self.killed_driver('harness_bg vram_sampler "$STUB_DIR/../vram"; sampler=$HARNESS_BG_PID')
        self.assertIn("rc=0 how=taken", out)
        # the reviewer's probe, the bare `&` the helper replaces: the orphaned loop holds the lock
        sampler, out = self.killed_driver('vram_sampler "$STUB_DIR/../vram" & sampler=$!')
        self.assertIn("rc=1", out)
        self.assertIn(f"pid {sampler} (bash)", out)

    def test_no_harness_script_backgrounds_a_loop_with_a_bare_ampersand(self):
        # every background loop goes through lib.sh harness_bg (closes the inherited descriptors, registers the pid):
        # a function whose body has a loop, or an inline `while/for ... done`, may not be followed by a bare `&`
        files = sorted(HARNESS.rglob("*.sh"))
        loops = set()
        for p in files:
            lines = p.read_text().splitlines()
            for i, line in enumerate(lines):
                m = re.match(r"\s*([A-Za-z_][\w-]*)\s*\(\)\s*\{(.*)", line)
                if not m:
                    continue
                body, j = [m.group(2)], i + 1
                if not m.group(2).rstrip().endswith("}"):
                    while j < len(lines) and not re.match(r"\s*\}\s*$", lines[j]):
                        body.append(lines[j])
                        j += 1
                if re.search(r"\b(while|until|for)\b", "\n".join(body)):
                    loops.add(m.group(1))
        self.assertIn("vram_sampler", loops)
        self.assertIn("poller", loops)
        bare = re.compile(r"(?<![&>|])&(?![&>])\s*(\S+=\$!)?\s*(;|#|$)")
        bad = []
        for p in files:
            for n, line in code_lines(p):
                if not bare.search(line) or re.match(r"\s*harness_bg\b", line):
                    continue
                words = set(re.findall(r"[A-Za-z_][\w-]*", line.split("&")[0]))
                if words & loops or re.search(r"\bdone\b", line):
                    bad.append(f"{p.relative_to(HARNESS)}:{n}: {line.strip()}")
        self.assertEqual(bad, [], "start background loops with lib.sh harness_bg")
        for rel, call in (("decode.sh", "harness_bg vram_sampler"), ("vllm_reference.sh", "harness_bg vram_sampler"),
                          ("verify_rows.sh", "harness_bg poller")):
            self.assertIn(call, (HARNESS / rel).read_text(), rel)

# Ops review pass 6, U3: WW_TEST_SANDBOX=1 leaked into a real shell (no live sandbox directory) refuses the run first;
# with a sandbox directory, a refused `tools/ww down` ends the run before the docker fallback.
class LeakedSandboxFlag(StubFixture):
    def calls(self):
        p = self.d / "state" / "calls"
        return p.read_text() if p.exists() else ""

    def assert_untouched(self, r):
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("unset WW_TEST_SANDBOX to run for real", r.stderr)
        for bad in ("docker stop", "docker rm", " up "):
            self.assertNotIn(bad, self.calls())
        self.assertTrue((self.d / "state" / "run.white-whale").exists(), "production was stopped")
        self.assertFalse((self.d / "out" / "RESTORE-FAILED").exists())
        self.assertNotIn("RESTORE FAILED", r.stderr)
        self.assertEqual(self.restores(), 0)

    def test_the_reviewers_probe_refuses_before_any_stop(self):
        # probe_leak.py: production running, STOP_PRODUCTION=1, no WW_RESTORE_CMD, a failing boot
        (self.d / "state" / "compose_fail").touch()
        env = {k: v for k, v in self.env.items() if k not in ("WW_RESTORE_CMD", "WW_TEST_SANDBOX_DIR")}
        for drv in (["decode.sh", "x"], ["warm_bracket.sh", "C"]):
            with self.subTest(driver=drv[0]):
                r = subprocess.run(["bash", str(HARNESS / drv[0])] + drv[1:],
                                   env=env | {"WW_TEST_SANDBOX": "1", "STOP_PRODUCTION": "1"},
                                   capture_output=True, text=True, timeout=120)
                self.assert_untouched(r)
                self.assertEqual(len([l for l in r.stderr.splitlines() if "WW_TEST_SANDBOX" in l]), 1, r.stderr)
                self.assertNotIn("compose", self.calls())

    def test_a_refused_ww_down_never_falls_back_to_docker(self):
        # a sandbox directory exists (a leftover, or a test), so lib.sh lets the run start; tools/ww down refuses
        live = _sandbox.SETTINGS["WW_TEST_SANDBOX_DIR"]
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([HARNESS / "decode.sh", "x"], {"WW_TEST_SANDBOX": "1", "STOP_PRODUCTION": "1",
                                                       "WW_TEST_SANDBOX_DIR": live})
        self.assert_untouched(r)
        self.assertIn("refused (exit 3)", self.restore_log())


class TurnTtftEndOfStep(StubFixture):
    """Ops review pass 2, N2: turn_ttft.sh restores production after a step that leaves no held boot, unless CHAIN=1,
    an explicit opt-out that holds it down for the next step (pass 3, R3 / R4: no idle restorer)."""

    def setUp(self):
        super().setUp()
        (self.d / "state" / "run.white-whale").unlink()   # an earlier guard / cold step stopped production
        out = self.d / "out"
        out.mkdir()
        (out / "production-stopped").write_text("x turn_ttft.sh 1: stopped white-whale\n")
        self.env["WW_SESSION_DIR"] = str(out)

    def step(self, *args, **extra):
        return self.run_sh([HARNESS / "turn_ttft.sh", *args], extra)

    def calls(self):
        p = self.d / "state" / "calls"
        return p.read_text() if p.exists() else ""

    def test_a_step_without_a_held_boot_restores(self):
        r = self.step("STEP=release")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertIn("restoring: production was stopped earlier in this session", self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")
        self.assertNotIn(self.SECRET, r.stdout + r.stderr)

    def test_chain_holds_production_down_until_the_next_step(self):
        r = self.step("STEP=release", "CHAIN=1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHAIN=1: production stays down", r.stdout)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN (CHAIN=1)")
        self.assertEqual(self.restores(), 0)
        self.assertEqual(sorted(p.name for p in (self.d / "out").glob("idle-restore*")), [])
        r = self.step("STEP=release")
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")

    def test_a_refused_step_stops_nothing(self):
        # R3: refused before any production stop; no session state written
        (self.d / "state" / "run.white-whale").touch()   # production runs
        (self.d / "out" / "used").mkdir()
        (self.d / "out" / "used" / "meta").write_text("arm=B\n")
        for args, extra in ((("STEP=release",), {"WW_IMAGE": ""}),
                            (("STEP=cold", "ARM=K", "PICK=1"), {}),   # no select-turn.json
                            (("STEP=boot", "ARM=B", "BOOT=used"), {})):   # <out>/used/meta exists
            with self.subTest(args=args):
                r = self.step(*args, **extra)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertNotIn("docker stop", self.calls())
                self.assertNotRegex(self.calls(), r"compose -p models .* down")
                self.assertTrue((self.d / "state" / "run.white-whale").exists())
                self.assertEqual(self.restores(), 0)
                self.assertFalse((self.d / "out" / "last-step").exists())

    # Ops review pass 4, S3: every exit prints the production line; a refused step after CHAIN=1 keeps production
    # down and says so; STEP=end needs no WW_IMAGE and restores even when refused.
    def test_a_refused_step_after_chain_says_production_is_down(self):
        (self.d / "state" / "serving").touch()   # the end smoke's wait for `serving`
        r = self.step("STEP=release", "CHAIN=1")
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN (CHAIN=1)")
        self.assertTrue((self.d / "out" / "CHAIN-DOWN").exists())
        for args, extra in ((("STEP=release",), {"WW_IMAGE": ""}),        # no image
                            (("STEP=release",),                           # no session directory
                             {"WW_IMAGE": "", "WW_BENCH_OUT": "", "TMPDIR": str(self.d)}),
                            (("STEP=g1",), {}),                           # no held boot
                            (("STEP=release", "BAD"), {}),               # a bad argument
                            (("STEP=release", "CHAIN=1"), {"WW_IMAGE": ""}),
                            (("STEP=report",), {})):
            with self.subTest(args=args, extra=extra):
                r = self.step(*args, **extra)
                if args != ("STEP=report",):
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                last = r.stdout.strip().splitlines()[-1]
                self.assertEqual(self.restores(), 0, self.restore_log())   # a refused step never starts production
                if "WW_BENCH_OUT" in extra:   # no session directory: no CHAIN-DOWN to read, the bare state
                    self.assertEqual(last, "production: DOWN")
                    self.assertEqual(list(self.d.glob("turn_ttft-refused.*")), [])   # and nothing written
                    continue
                self.assertEqual(last, "production: DOWN (CHAIN=1 from the previous step)")
                self.assertEqual(self.restores(), 0, self.restore_log())
                self.assertNotIn(self.SECRET, r.stdout + r.stderr)
        # STEP=end without WW_IMAGE: not refused, restores once, CHAIN-DOWN gone
        r = self.step("STEP=end", WW_IMAGE="")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")
        self.assertFalse((self.d / "out" / "CHAIN-DOWN").exists())
        self.assertNotIn(self.SECRET, r.stdout + r.stderr)

    def test_a_refused_step_never_starts_production(self):
        # production down for another reason (another session's boot): a refused step must not restore it
        for args, extra in ((("STEP=release",), {"WW_IMAGE": ""}), (("STEP=g1",), {}), (("STEP=nope",), {})):
            with self.subTest(args=args):
                r = self.step(*args, **extra)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertEqual(self.restores(), 0, self.restore_log())
                self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN")

    def test_a_refused_end_still_restores(self):
        self.step("STEP=release", "CHAIN=1")
        r = self.step("STEP=end", "BAD")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("unknown argument BAD", r.stderr)
        self.assertEqual(self.restores(), 1, self.restore_log())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")
        self.assertFalse((self.d / "out" / "CHAIN-DOWN").exists())

    # Ops review pass 7, V2 (probe_orphan.py / probe_orphan2.py): a hold died without its trap (no HELD, white-whale-bench
    # still running); the restore takes the orphan down first, never starting production beside it
    def test_an_orphaned_harness_engine_goes_down_before_the_restore(self):
        for step in ("STEP=release", "STEP=end"):
            with self.subTest(step=step):
                self.setUp()
                (self.d / "state" / "run.white-whale-bench").touch()
                (self.d / "state" / "serving").touch()   # STEP=end's wait for production's `serving` line
                r = self.step(step)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual(self.restores(), 1, self.restore_log())
                self.assertIn("an orphaned harness engine (white-whale-bench) runs under no live GPU job", self.restore_log())
                self.assertRegex(self.calls(), r"compose -p white-whale-bench .* down")
                self.assertFalse((self.d / "state" / "restored-beside-bench").exists(), "production started beside the orphan")
                self.assertFalse((self.d / "state" / "run.white-whale-bench").exists())
                self.assertEqual(r.stdout.strip().splitlines()[-1], "production: up")
                self.tearDown()

    def test_an_orphan_that_stays_up_leaves_production_down_with_the_reason(self):
        (self.d / "state" / "run.white-whale-bench").touch()
        (self.d / "state" / "keep_bench").touch()   # the stub's compose down cannot remove it
        r = self.step("STEP=release")
        self.assertEqual(self.restores(), 0, self.restore_log())
        self.assertIn("white-whale-bench still runs after compose down", self.restore_log())
        self.assertIn("orphaned harness engine white-whale-bench is still running", r.stderr)
        self.assertTrue((self.d / "out" / "RESTORE-FAILED").exists())
        self.assertEqual(r.stdout.strip().splitlines()[-1], "production: DOWN")

    def test_dry_run_states_the_rule(self):
        r = self.run_sh([HARNESS / "turn_ttft.sh", "--dry-run", "STEP=guard", "ARM=B", "PHASE=c1", "CHAIN=1"])
        self.assertIn("CHAIN=1: production stays down (next step or tools/ww up)", r.stdout)
        r = self.run_sh([HARNESS / "turn_ttft.sh", "--dry-run", "STEP=cold", "ARM=K", "PICK=1"])
        self.assertIn("else production restored (restore rule; CHAIN=1 holds it down)", r.stdout)
        self.assertNotEqual(self.run_sh([HARNESS / "turn_ttft.sh", "--dry-run", "STEP=end", "CHAIN=2"]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
