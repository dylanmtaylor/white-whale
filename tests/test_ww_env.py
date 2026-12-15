"""CPU tests for the WW_* environment prefix in the tooling (tools/ww_env.py, tools/ww_env.sh) and the converter for
historical DS4_* files (tools/env_rename.py). The pre-rename DS4_* alias was retired on 2026-12-15 (docs/names.md):
these tests check that nothing reads it any more. The Rust side is tested by `cargo test env` (src/env.rs,
src/env_registry/tests.rs)."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import io
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import env_rename  # noqa: E402  # type: ignore
import ww_env  # noqa: E402  # type: ignore

OLD_PROD = REPO / "tests" / "fixtures" / "production.ds4.env"
NEW_PROD = REPO / "benchmarks" / "harness" / "production.env"
L = ww_env.RETIRED_PREFIX


class Helper(unittest.TestCase):
    def test_the_retired_prefix_is_not_read(self):
        env = {L + "A": "1", "WW_B": "2", L + "B": "3"}
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertIsNone(ww_env.get("WW_A", environ=env))
            self.assertEqual(ww_env.get("WW_A", "dflt", environ=env), "dflt")
            self.assertEqual(ww_env.get("WW_B", environ=env), "2")
        self.assertEqual(err.getvalue(), "")
        for gone in ("legacy_name", "canonical_name", "normalize", "resolve", "LEGACY_PREFIX"):
            self.assertFalse(hasattr(ww_env, gone), gone)


class Harness(unittest.TestCase):
    def test_arm_specs_and_mock_posts_refuse_retired_names(self):
        sys.path.insert(0, str(REPO / "benchmarks" / "harness"))
        import mock_engine  # pyright: ignore[reportMissingImports]
        import warm_bracket as wb  # pyright: ignore[reportMissingImports]
        self.assertEqual(wb.parse_arm("X:WW_A=1,WW_U=attn,route")["set"], {"WW_A": "1", "WW_U": "attn,route"})
        with self.assertRaisesRegex(wb.PlanError, f"{L}A uses the retired {L} prefix \\(use WW_A\\)"):
            wb.parse_arm(f"X:{L}A=1")
        flag = next(iter(sorted(mock_engine.SWITCHABLE)))
        engine = mock_engine.State.__new__(mock_engine.State)  # refused before any state is touched
        code, body = engine.set_flags({L + flag[len("WW_"):]: ""})
        self.assertEqual(code, 400, body)
        self.assertIn("unknown flag", body["error"])

    def test_apply_env_refuses_a_retired_name(self):
        lib = REPO / "benchmarks" / "harness" / "lib.sh"
        env = _sandbox.env(WW_BENCH_OUT=str(Path(__import__("tempfile").mkdtemp()) / "out"))
        r = subprocess.run(["bash", "-c", f"source {lib}; export WW_IMAGE=x; apply_env {L}SPEC_K=3; echo rc=$?"],
                           capture_output=True, text=True, env=env)
        self.assertIn("rc=2", r.stdout, r.stderr)
        self.assertIn(f"{L}SPEC_K=3: the {L} prefix is retired; use WW_SPEC_K", r.stderr)


class GateScript(unittest.TestCase):
    FILES = "session.sh arm.sh watchdog.sh check.py nsys-light.yml core-compose.yml analyze_gate.sh cmp_gate.sh".split()

    def run_gate(self, with_tool):
        import tempfile
        sys.path.insert(0, str(REPO / "benchmarks" / "harness"))
        import warm_bracket as wb  # pyright: ignore[reportMissingImports]
        d = Path(tempfile.mkdtemp())
        tpl, wt, out = d / "r75-20261207", d / "wt", d / "sess"
        tpl.mkdir(); (wt / "tools").mkdir(parents=True); out.mkdir()
        for f in self.FILES:
            (tpl / f).write_text(f"echo {f} {L}IMAGE=$1\n")
        if with_tool:
            (wt / "tools" / "env_rename.py").symlink_to(REPO / "tools" / "env_rename.py")
        script = d / "gate.sh"
        script.write_text(wb.gate_script(out, [("GX", {"WW_A": "1"})], "img:x", str(wt), template=tpl))
        # the gate counts kernel Xids (journalctl -k -b): a private stub, not the host's journal or the sandbox's deny
        # stub (ops review pass 5)
        (d / "bin").mkdir()
        (d / "bin" / "journalctl").write_text("#!/bin/sh\nexit 0\n")
        (d / "bin" / "journalctl").chmod(0o755)
        env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS"} | {"PATH": f"{d / 'bin'}:{os.environ['PATH']}"}
        r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
        return r, wt / "benchmarks" / "results" / "agents" / "sess-gate"

    def test_copies_are_converted(self):
        r, g = self.run_gate(True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((g / "arm.sh").read_text(), "echo arm.sh WW_IMAGE=$1\n")

    def test_a_pre_rename_checkout_fails_loudly(self):
        r, g = self.run_gate(False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("predates the WW_* env prefix", r.stderr)
        self.assertFalse((g / "arm.sh").exists())


class Rename(unittest.TestCase):
    # production settings added after the rename: in production.env only (the fixture is a verbatim pre-rename copy;
    # src/env_registry/tests.rs ADDED_AFTER_RENAME)
    ADDED_AFTER_RENAME = ("WW_THINK_STYLE", "WW_PREFIX_SHARE", "WW_COLD_RESIDENT_FIRST", "WW_PREFIX_TURN_STEPS",
                          "WW_SPEC_VERIFY_SPLIT", "WW_IDLE_OWN_OUTPUT", "WW_PDL",
                          "WW_PREFIX_SHARE_EXTENT", "WW_PREFIX_EVICT", "WW_PREFIX_RESTORE_ASYNC", "WW_TOKENIZER",
                          "WW_SPEC_VERIFY_PREFETCH", "WW_DECODE_FUSE",
                          "WW_PREFIX_QUEUE_PIN")

    # production values changed after the rename: (name, fixture value, production.env value)
    CHANGED_AFTER_RENAME = (("WW_COLD_PLAN", "/plans/cold-local.json", "/plans/cold-planning-1214.json"),
                            ("WW_SPEC_K_SOLO", "9", "6"),   # the 1214 pack's released drafter (2026-12-15)
                            ("WW_MOE_HEADROOM_MIB", "1024", "1536"))  # v0.2.1 (session transient-headroom found the drift)

    def test_production_env_round_trip(self):
        old, full = OLD_PROD.read_text(), NEW_PROD.read_text()
        new = "".join(line for line in full.splitlines(keepends=True)
                      if line.split("=", 1)[0] not in self.ADDED_AFTER_RENAME)
        for name in self.ADDED_AFTER_RENAME:
            self.assertIn(f"\n{name}=", full)
        for name, before, now in self.CHANGED_AFTER_RENAME:
            self.assertIn(f"\n{name}={now}\n", full)
            new = new.replace(f"\n{name}={now}\n", f"\n{name}={before}\n")
        self.assertEqual(env_rename.convert(old), new)
        self.assertEqual(env_rename.convert(new, reverse=True), old)

    def test_shapes(self):
        compose = f'      {L}SPEC_K: "${{{L}SPEC_K:-5}}"\n'
        self.assertEqual(env_rename.convert(compose), '      WW_SPEC_K: "${WW_SPEC_K:-5}"\n')
        self.assertEqual(env_rename.convert(f"export {L}A=1 {L}B=2\n"), "export WW_A=1 WW_B=2\n")
        self.assertEqual(env_rename.convert(f"X1:{L}A=1,{L}B=x,y"), "X1:WW_A=1,WW_B=x,y")
        self.assertEqual(env_rename.convert(f"docker run -e{L}A=1 -e {L}B=2"), "docker run -eWW_A=1 -e WW_B=2")
        self.assertEqual(env_rename.convert(f"-D{L}RECIPE_PREFILL x-e{L}A"), f"-D{L}RECIPE_PREFILL x-e{L}A")
        self.assertEqual(env_rename.convert(f"the {L}* family, grep '^{L}'"), "the WW_* family, grep '^WW_'")

    def test_untouched(self):
        keep = ("ds4-flash-rs libds4.a ds4_attn_flash DS4KV004 dsv41-flash-rust ~/.cache/ds4-flash-rs "
                f"ds4-gdb:local X_{L}Y {L}MXFP8_TILES_ONLY {L}SELECTION_FIXTURE -D{L}RECIPE_PREFILL")
        self.assertEqual(env_rename.convert(keep), keep)
        c = f"#ifdef {L}RECIPE_PREFILL\n#endif  // {L}RECIPE_PREFILL\nds_getenv_flag(\"{L}X\");\n"
        self.assertEqual(env_rename.convert(c, c_like=True),
                         f"#ifdef {L}RECIPE_PREFILL\n#endif  // {L}RECIPE_PREFILL\nds_getenv_flag(\"WW_X\");\n")
        self.assertEqual(env_rename.convert(f"{L}A=1  # ww-env: legacy\n"), f"{L}A=1  # ww-env: legacy\n")

    def test_tree_is_clean(self):
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "env_rename.py"), "--check", str(REPO)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class Sources(unittest.TestCase):
    HISTORICAL = ("benchmarks/reports/", "benchmarks/results/")

    def files(self, *suffixes):
        out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard"],
                             capture_output=True, text=True, check=True).stdout.split()
        return [f for f in out if f.endswith(suffixes) and not f.startswith(self.HISTORICAL)
                and (REPO / f).is_file()]

    def test_python_reads_go_through_ww_env(self):
        direct = re.compile(r"""(os\.environ\.get\(|os\.environ\[|os\.getenv\()\s*["'](WW_|""" + L + ")")
        own = ("tools/ww_env.py", "tests/_sandbox.py", "tests/test_sandbox.py")   # the sandbox reads the raw env
        bad = [f"{f}:{i}" for f in self.files(".py") if f not in own
               for i, line in enumerate((REPO / f).read_text().splitlines(), 1) if direct.search(line)]
        self.assertEqual(bad, [], "read WW_* names with ww_env.get (tools/ww_env.py)")

    def test_bash_helpers_no_longer_map_the_retired_prefix(self):
        script = (f'source {REPO}/tools/ww_env.sh; export {L}Z=old; '
                  'type ww_env_import ww_env_kv >/dev/null 2>&1 && echo defined; '
                  f'bash -c \'echo "child=${{WW_Z:-}}/${{{L}Z:-}}"\'')
        env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS"}
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
        self.assertEqual(r.stdout.strip(), "child=/old", r.stderr)
        self.assertEqual(r.stderr, "")


if __name__ == "__main__":
    unittest.main()
