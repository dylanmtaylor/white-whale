"""The test sandbox (tests/_sandbox.py; docs/testing.md "Test sandbox"; ops review pass 5, I1-I3). Static part: every
test module imports it first, and every subprocess / Command call that names docker, nvidia-smi, systemctl, systemd-run,
journalctl, tools/ww or build-image.sh carries a `sandbox:` marker comment saying why it is safe. Runtime part: the
deny stubs, env(), the stub engine URL and the second belt (tools/ww and deploy/build-image.sh refuse under
WW_TEST_SANDBOX=1)."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import ast
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.request import urlopen

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
CALLS = {"run", "Popen", "check_output", "check_call", "call"}
# what a test may only run with a marker: the host's docker / GPU / systemd tools, production's tools/ww, the image build
SENSITIVE = re.compile(r"\b(docker|nvidia-smi|systemctl|systemd-run|journalctl)\b|tools\W+ww\b(?!_)|build-image\.sh")
MARKER_PY = re.compile(r"#.*\bsandbox:")
MARKER_RS = re.compile(r"//.*\bsandbox:")


def first_import(tree):
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return node
    return None


def subprocess_calls(tree):
    """(call node, command node) of every subprocess.run / Popen / check_output / check_call / call and os.system."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        base = node.func.value
        if isinstance(base, ast.Name) and ((base.id == "subprocess" and node.func.attr in CALLS)
                                           or (base.id == "os" and node.func.attr == "system")):
            cmd = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "args"), None)
            if cmd is not None:
                yield node, cmd


def assignments(tree):
    """name -> [(line, value node)] of every plain assignment, for a command held in a variable."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out.setdefault(t.id, []).append((node.lineno, node.value))
    return out


def unmarked_calls(path):
    src = path.read_text()
    tree = ast.parse(src)
    lines = src.splitlines()
    names = assignments(tree)
    bad = []
    for call, cmd in subprocess_calls(tree):
        text = ast.get_source_segment(src, cmd) or ""
        if isinstance(cmd, ast.Name):   # the latest assignment before the call
            prior = [v for n, v in names.get(cmd.id, []) if n <= call.lineno]
            if prior:
                text += " " + (ast.get_source_segment(src, prior[-1]) or "")
        if not SENSITIVE.search(text):
            continue
        span = lines[max(call.lineno - 2, 0):call.end_lineno]
        if not any(MARKER_PY.search(line) for line in span):
            bad.append(f"{path.relative_to(REPO)}:{call.lineno}: {text.strip()[:100]}")
    return bad


def unmarked_rust(path):
    lines = path.read_text().splitlines()
    bad = []
    for i, line in enumerate(lines):
        if "Command::new" not in line:
            continue
        window = lines[max(i - 1, 0):i + 4]
        if SENSITIVE.search("\n".join(lines[i:i + 4])) and not any(MARKER_RS.search(w) for w in window):
            bad.append(f"{path.relative_to(REPO)}:{i + 1}: {line.strip()[:100]}")
    return bad


class Static(unittest.TestCase):
    def test_every_test_module_imports_the_sandbox_first(self):
        bad = []
        for p in sorted(TESTS.glob("test_*.py")):
            node = first_import(ast.parse(p.read_text()))
            if not (isinstance(node, ast.Import) and [a.name for a in node.names] == ["_sandbox"]):
                bad.append(f"{p.name}:{getattr(node, 'lineno', 0)}")
        self.assertEqual(bad, [], "the first import must be `import _sandbox` (tests/_sandbox.py): " + ", ".join(bad))

    def test_sensitive_commands_carry_a_sandbox_marker(self):
        bad = []
        for p in sorted(TESTS.glob("*.py")):
            if p.name != "_sandbox.py":
                bad += unmarked_calls(p)
        for p in sorted(list(TESTS.glob("*.rs")) + list((REPO / "ww-top" / "tests").glob("*.rs"))):
            bad += unmarked_rust(p)
        self.assertEqual(bad, [], "a subprocess call names docker / nvidia-smi / systemctl / systemd-run / journalctl / "
                         "tools/ww / build-image.sh without a `sandbox: <why it is safe>` comment:\n" + "\n".join(bad))

    def test_the_checker_finds_an_unmarked_call(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=TESTS) as d:
            p = Path(d) / "probe.py"
            p.write_text('import subprocess\nsubprocess.run(["docker", "ps"])\n'
                         'cmd = [str(ROOT / "tools" / "ww"), "up"]\nsubprocess.run(cmd)\n'
                         'subprocess.run(["docker", "ps"])  # sandbox: probe\n'
                         'subprocess.run([str(ROOT / "tools" / "ww_build.sh"), "--status"])\n')
            self.assertEqual([b.split(":")[1] for b in unmarked_calls(p)], ["2", "4"])


class Runtime(unittest.TestCase):
    @_sandbox.expect_blocked(*_sandbox.BLOCKED)
    def test_the_deny_stubs_log_and_refuse(self):
        mark = _sandbox.log_size()
        for name in _sandbox.BLOCKED:
            r = subprocess.run([name, "--probe", "x y"], capture_output=True, text=True)  # sandbox: the deny stubs
            self.assertEqual(r.returncode, _sandbox.DENY_RC, name)
            self.assertIn(f"test sandbox: {name} is blocked", r.stderr)
        self.assertEqual(_sandbox.blocked_since(mark), [f"{n} --probe x y" for n in _sandbox.BLOCKED])

    def test_the_settings_are_private(self):
        d = str(_sandbox.DIR)
        for name in ("WW_MEASURING_FILE", "WW_MEASURING_PROTOCOL", "WW_GPU_LOCK", "WW_BUILD_LOCK",
                     "WW_BUILD_STATE_DIR", "WW_BUILD_TARGET", "WW_PROD_REPO", "WW_RESTORE_CMD"):
            self.assertTrue(os.environ[name].startswith(d + os.sep), name)
            self.assertNotIn(os.environ[name], ("/tmp/ww-measuring", "/tmp/ww-measuring-protocol",
                                                "/tmp/ds4-gpu-job.lock", "/tmp/ww-cargo.lock", "/tmp/ww-build.d"))
        self.assertEqual(os.environ["WW_TEST_SANDBOX"], "1")
        self.assertEqual(os.environ["PATH"].split(os.pathsep)[0], str(_sandbox.BIN))
        self.assertFalse((Path(os.environ["WW_PROD_REPO"]) / "deploy" / ".env").exists())

    def test_env_strips_then_reapplies(self):
        e = _sandbox.env(base={"PATH": "/usr/bin", "SHELLOPTS": "x", "WW_GPU_LOCK": "/tmp/ds4-gpu-job.lock",
                               "WW_PROD_REPO": "/home/x/white-whale", "WW_FOO": "1", _sandbox.LEGACY + "BAR": "1",
                               "KEEP": "k", "DROP": "d"}, drop=("DROP",), EXTRA="e")
        self.assertEqual(e["WW_GPU_LOCK"], _sandbox.SETTINGS["WW_GPU_LOCK"])
        self.assertEqual(e["WW_PROD_REPO"], _sandbox.SETTINGS["WW_PROD_REPO"])
        for gone in ("SHELLOPTS", "WW_FOO", _sandbox.LEGACY + "BAR", "DROP"):
            self.assertNotIn(gone, e)
        self.assertEqual((e["KEEP"], e["EXTRA"], e["WW_TEST_SANDBOX"]), ("k", "e", "1"))
        self.assertEqual(e["PATH"], f"{_sandbox.BIN}{os.pathsep}/usr/bin")
        self.assertNotIn("WW_TEST_SANDBOX", _sandbox.env(ww=True))

    def test_default_engine_urls_point_at_the_stub(self):
        sys.path.insert(0, str(REPO / "tools"))
        import ww_env
        self.assertEqual(ww_env.base_url(), _sandbox.BASE)
        self.assertEqual(ww_env.base_url({"WW_PORT": "9", "WW_TEST_SANDBOX_BASE": _sandbox.BASE}),
                         "http://127.0.0.1:9")
        with urlopen(_sandbox.BASE + "/health", timeout=5) as r:
            self.assertEqual(json.load(r)["status"], "ok")
        r = subprocess.run(["bash", "-c", f'source {REPO / "benchmarks/harness/lib.sh"} >/dev/null 2>&1; echo "$BASE"'],
                           env=_sandbox.env(WW_BENCH_OUT=str(_sandbox.DIR / "out")), capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), _sandbox.BASE)

    @_sandbox.expect_blocked("docker")
    def test_tools_ww_status_probes_the_stub_engine(self):
        # the restore / warm-bracket post-check (`tools/ww status` under lib.sh production_env) never reaches :8001
        mark = _sandbox.log_size()
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "ww"), "status", "--json"],  # sandbox: read-only
                           env=_sandbox.env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(r.stdout)["base"], _sandbox.BASE, r.stderr)
        self.assertTrue(all(c.startswith("docker ") for c in _sandbox.blocked_since(mark)))

    @_sandbox.expect_blocked("docker")
    def test_tools_ww_refuses_to_change_production(self):
        mark = _sandbox.log_size()
        for args in (["up"], ["down"], ["switch-image", "white-whale:x"], ["unpin"], ["rollback"]):
            r = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "ww"), *args],  # sandbox: the refusal
                               env=_sandbox.env(), capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 3, (args, r.stderr))
            self.assertIn("refused", r.stderr)
        self.assertEqual(_sandbox.blocked_since(mark), [], "refused before any docker call")
        # the dry run is allowed: it reads image tags (white-whale:previous, ops review pass 7 V4) and changes nothing
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "ww"), "rollback", "--dry-run"],  # sandbox: read
                           env=_sandbox.env(), capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 3, r.stderr)
        self.assertTrue(all(c.startswith("docker image inspect") for c in _sandbox.blocked_since(mark)),
                        _sandbox.blocked_since(mark))

    def test_production_env_keeps_the_sandbox_marker(self):
        # lib.sh production_env strips every WW_* name before tools/ww, except the sandbox's (the second belt) and the
        # GPU job lock file (`tools/ww up` takes the run's own lock; ops review pass 8, W4): the sandbox's private one
        r = subprocess.run(["bash", "-c", f'source {REPO / "benchmarks/harness/lib.sh"} >/dev/null 2>&1; '
                                          'production_env env | grep "^WW_" | cut -d= -f1 | sort'],
                           env=_sandbox.env(WW_BENCH_OUT=str(_sandbox.DIR / "out"), WW_GPUS="0,1"),
                           capture_output=True, text=True)
        self.assertEqual(r.stdout.split(), ["WW_GPU_LOCK", "WW_TEST_SANDBOX", "WW_TEST_SANDBOX_BASE",
                                            "WW_TEST_SANDBOX_DIR"])


if __name__ == "__main__":
    unittest.main()
