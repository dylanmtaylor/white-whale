"""CPU tests for the harness restore rule (AGENTS.md "Benchmarking rules"; benchmarks/harness/README.md "Restore
rule"): every driver that can stop production (lib.sh server_up / stop_production) restores it at its end, whatever
its exit path, through the common trap (lib.sh install_restore_trap -> restore_at_exit -> production_postcheck).
Ops review H2 (docs/notes/code-review-ops-2026-12-13.md): seven drivers used to stop production and never restore it.

Static part: every *.sh under benchmarks/harness that calls server_up or stop_production installs the trap before
the first such call. Stub part: the drivers run against a fake docker whose harness boot fails; production must be
restored and the last stdout line must be `production: up`."""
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


# Fake docker: records every call, keeps container state as files (run.<name>); `compose up` fails with compose_fail,
# `logs` prints the serving line with `serving`.
DOCKER_STUB = r"""#!/bin/bash
S=$STUB_DIR; echo "docker $*" >> $S/calls
name() { for a in "$@"; do case $a in name=*) n=${a#name=^}; echo ${n%\$};; esac; done; }
case $1 in
image) if [ "$3" = -f ]; then echo WW_; exit 0; fi
       echo sha256:0123456789abcdef0123456789abcdef; exit 0;;
ps) n=$(name "$@"); if [ -n "$n" ]; then [ -e $S/run.$n ] && echo id$n; else ls $S | sed -n 's/^run\.//p'; fi; exit 0;;
stop) rm -f $S/run.$4; exit 0;;
rm) exit 0;;
compose) case " $* " in *" -p models "*" down "*) rm -f $S/run.white-whale;;
         *" down "*) rm -f $S/run.white-whale-bench;;
         *" up "*) [ -e $S/compose_fail ] && exit 1; touch $S/run.white-whale-bench;; esac; exit 0;;
logs) [ -e $S/serving ] && echo serving; exit 0;;
inspect) n=${@: -1}; [ -e $S/run.$n ] && echo "running|img:prod||sha256:0"; exit 0;;
*) exit 0;;
esac
"""


class StubRunTests(unittest.TestCase):
    SECRET = "stub-secret-not-a-key-0123456789"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        (d / "bin").mkdir()
        (d / "state").mkdir()
        for name, body in (("docker", DOCKER_STUB), ("nvidia-smi", "#!/bin/bash\nexit 0\n"),
                           ("journalctl", "#!/bin/bash\nexit 0\n"),
                           ("restore", "#!/bin/bash\necho x >> $STUB_DIR/restores; touch $STUB_DIR/run.white-whale\n")):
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

    def test_server_up_in_a_subshell_does_not_restore_when_the_subshell_ends(self):
        (self.d / "state" / "compose_fail").touch()
        r = self.run_sh([self.write_driver('( server_up ) || echo boot-failed\n'
                                           'docker ps -q -f "name=^white-whale$" | grep -q . || echo still-down')])
        self.assertIn("still-down", r.stdout)
        self.assertEqual(self.restores(), 0)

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


if __name__ == "__main__":
    unittest.main()
