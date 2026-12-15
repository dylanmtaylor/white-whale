"""CPU tests for the WW_* environment prefix and its legacy DS4_* alias in the tooling
(tools/ww_env.py, tools/ww_env.sh, tools/env_rename.py; docs/notes/rename-white-whale-2026-12-09.md, "Stage 1b").
The Rust and native helpers are tested by `cargo test env` (src/env.rs, src/env_registry/tests.rs)."""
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
L = ww_env.LEGACY_PREFIX


class Helper(unittest.TestCase):
    def setUp(self):
        ww_env._reported.clear()

    def test_names(self):
        self.assertEqual(ww_env.legacy_name("WW_SPEC_K"), L + "SPEC_K")
        self.assertIsNone(ww_env.legacy_name("HOME"))
        self.assertEqual(ww_env.canonical_name(L + "SPEC_K"), "WW_SPEC_K")
        self.assertEqual(ww_env.canonical_name("CUDA_VISIBLE_DEVICES"), "CUDA_VISIBLE_DEVICES")

    def test_resolution_and_one_line_per_variable(self):
        env = {L + "A": "1", "WW_B": "2", L + "B": "3", "WW_C": "4", L + "C": "4", "WW_D": "5"}
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(ww_env.get("WW_A", environ=env), "1")
            self.assertEqual(ww_env.get("WW_A", environ=env), "1")
            self.assertEqual(ww_env.get("WW_B", environ=env), "2")
            self.assertEqual(ww_env.get("WW_C", environ=env), "4")
            self.assertEqual(ww_env.get("WW_D", environ=env), "5")
            self.assertEqual(ww_env.get("WW_E", "dflt", environ=env), "dflt")
        lines = err.getvalue().splitlines()
        self.assertEqual(lines, [f"env: {L}A is deprecated, use WW_A",
                                 f"env: warning: WW_B and {L}B are both set and differ; using WW_B ({L}B is deprecated)",
                                 f"env: {L}C is deprecated, use WW_C"])

    def test_normalize_keeps_order_and_ww_wins(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(ww_env.normalize({L + "A": "1", "X": "2"}), {"WW_A": "1", "X": "2"})
            self.assertEqual(ww_env.normalize({L + "A": "1", "WW_A": "2"}), {"WW_A": "2"})
            self.assertEqual(ww_env.normalize({"WW_A": "2", L + "A": "1"}), {"WW_A": "2"})


class Harness(unittest.TestCase):
    def test_arm_specs_and_mock_posts_take_legacy_names(self):
        sys.path.insert(0, str(REPO / "benchmarks" / "harness"))
        import mock_engine  # pyright: ignore[reportMissingImports]  # noqa: F401 (imports warm_bracket)
        import warm_bracket as wb  # pyright: ignore[reportMissingImports]
        with redirect_stderr(io.StringIO()):
            self.assertEqual(wb.parse_arm(f"X:{L}A=1,{L}U=attn,route")["set"], {"WW_A": "1", "WW_U": "attn,route"})
            with self.assertRaisesRegex(wb.PlanError, "twice"):
                wb.parse_arm(f"X:{L}A=1,WW_A=2")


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
                            ("WW_SPEC_K_SOLO", "9", "6"))   # the 1214 pack's released drafter (2026-12-15)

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

    def test_bash_drivers_import_the_alias(self):
        reads = re.compile(r"\$\{?WW_")
        bad = []
        for f in self.files(".sh"):
            text = (REPO / f).read_text()
            if f == "tools/ww_env.sh" or not reads.search(text):
                continue
            if "ww_env_import" not in text and "lib.sh" not in text:
                bad.append(f)
        self.assertEqual(bad, [], "scripts that read WW_* must source tools/ww_env.sh (or lib.sh)")

    def test_bash_helper_exports_an_unexported_ww_value(self):
        script = (f'source {REPO}/tools/ww_env.sh; WW_Z=shell; export {L}Z=old; ww_env_import; '
                  f'bash -c \'echo "child=${{WW_Z:-}}/${{{L}Z:-}}"\'')
        env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS"}
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
        self.assertEqual(r.stdout.strip(), "child=shell/", r.stderr)

    def test_bash_helper(self):
        script = (f'source {REPO}/tools/ww_env.sh; export {L}FOO=1 WW_BAR=2 {L}BAR=3; ww_env_import; ww_env_import; '
                  f'env | grep -E "^(WW|{L[:-1]})_(FOO|BAR)=" | sort; echo "kept=${L}FOO"; ww_env_kv {L}Q=a=b; ww_env_kv X=1')
        env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS"}
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), ["WW_BAR=2", "WW_FOO=1", "kept=1", "WW_Q=a=b", "X=1"])
        self.assertEqual(r.stderr.splitlines(), [
            f"env: warning: WW_BAR and {L}BAR are both set and differ; using WW_BAR ({L}BAR is deprecated)",
            f"env: {L}FOO is deprecated, use WW_FOO", f"env: {L}Q is deprecated, use WW_Q"])


if __name__ == "__main__":
    unittest.main()
