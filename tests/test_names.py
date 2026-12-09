"""White Whale rename, stages 2 and 3 (docs/notes/rename-white-whale-2026-12-09.md): image tags, compose service and
container names, the historical-copy service conversion."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import env_rename  # noqa: E402


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k != "SHELLOPTS" and not k.startswith(("WW_", "DS4_"))}
    return env | extra


class ServiceConversion(unittest.TestCase):
    def test_historical_compose_copies_get_the_new_service_key_and_the_bench_container(self):
        src = ("services:\n  dsv41-flash-exl3:  # engine\n    volumes:\n"
               "      - /mnt/models/dsv41-flash-exl3:/mnt/models/dsv41-flash-exl3:ro\n"
               "docker logs dsv41-flash-exl3 2>&1 | grep -q serving\nmodel-cli switch dsv41-flash-exl3\n"
               "export DS4_FOO=1\n")
        out = env_rename.convert_services(env_rename.convert(src))
        self.assertIn("  white-whale:  # engine\n", out)
        self.assertIn("/mnt/models/dsv41-flash-exl3:/mnt/models/dsv41-flash-exl3:ro", out)  # model pack path kept
        self.assertIn("docker logs white-whale-bench 2>&1", out)
        self.assertIn("model-cli switch dsv41-flash-exl3", out)  # the vLLM recipe's model-cli id is not ours
        self.assertIn("export WW_FOO=1", out)

    def test_cli_flag(self):
        r = subprocess.run([sys.executable, "-I", str(REPO / "tools/env_rename.py"), "--services", "-"],
                           input="services:\n  dsv41-flash-exl3:\n", capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout, "services:\n  white-whale:\n")


class ComposeNames(unittest.TestCase):
    def test_every_engine_compose_file_overlays_the_white_whale_service(self):
        files = [REPO / "compose.yml", *sorted((REPO / "deploy/profiles").glob("*.yml")),
                 *(REPO / "benchmarks/harness" / f for f in ("override.yml", "core-compose.yml", "nsys.yml"))]
        for f in files:
            text = f.read_text()
            self.assertIn("\n  white-whale:\n", text, f)
            self.assertNotIn("\n  dsv41-flash-exl3:", text, f)
        base = (REPO / "compose.yml").read_text()
        self.assertIn("image: white-whale:local", base)
        self.assertIn("container_name: white-whale\n", base)
        self.assertIn("${WW_TP2_IMAGE:-white-whale:latest}", (REPO / "deploy/profiles/tp2-prefill.yml").read_text())
        self.assertIn("container_name: white-whale-bench", (REPO / "benchmarks/harness/override.yml").read_text())

    def test_harness_names(self):
        lib = (REPO / "benchmarks/harness/lib.sh").read_text()
        self.assertIn("SERVICE=white-whale-bench", lib)
        self.assertIn('PROD_CONTAINERS=("${WW_PROD_CONTAINER:-white-whale}")', lib)
        self.assertIn("PROD_CONTAINERS+=(dsv41-flash-rust)", lib)
        self.assertIn('cmd="model-cli switch white-whale"', lib)
        self.assertIn('service = "white-whale-bench"', (REPO / "benchmarks/harness/warm_bracket.py").read_text())

    def test_production_containers_include_the_pre_rename_name_once(self):
        def prods(**env):
            r = subprocess.run(["bash", "-c", f'source {REPO}/benchmarks/harness/lib.sh; echo "${{PROD_CONTAINERS[*]}}"'],
                               env=clean_env(WW_BENCH_OUT=tempfile.mkdtemp(), **env), capture_output=True, text=True)
            return r.stdout.split()
        self.assertEqual(prods(), ["white-whale", "dsv41-flash-rust"])
        self.assertEqual(prods(WW_PROD_CONTAINER="dsv41-flash-rust"), ["dsv41-flash-rust"])
        self.assertEqual(prods(WW_PROD_CONTAINER="other"), ["other", "dsv41-flash-rust"])


class ImageTags(unittest.TestCase):
    def dry(self, *args, **env):
        with tempfile.TemporaryDirectory() as t:
            k = Path(t) / "kernels/xmoe_do_i8"
            k.mkdir(parents=True)
            (k / "dof_gemm.cu").touch()
            r = subprocess.run(["bash", str(REPO / "deploy/build-image.sh"), *args],
                               env=clean_env(DRY_RUN="1", WW_RECIPE_DIR=t, WW_FLASHINFER_DIR=t, **env),
                               capture_output=True, text=True, cwd=REPO)
        self.assertEqual(r.returncode, 0, r.stderr)
        line = next(l for l in r.stdout.splitlines() if "docker build" in l)
        toks = line.split()
        return [toks[i + 1] for i, t in enumerate(toks) if t == "-t"]

    def test_default_build_tags_the_primary_name_and_the_moving_tags(self):
        if (REPO / "deploy/.env").exists():
            self.skipTest("a local deploy/.env may set WW_TP2_IMAGE")
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        self.assertEqual(self.dry("source"), [f"white-whale:{sha}", "white-whale:latest", "ds4-flash-rs:ww-env-latest"])

    def test_explicit_tag_is_the_only_tag_unless_latest(self):
        self.assertEqual(self.dry("source", "white-whale:cand"), ["white-whale:cand"])
        self.assertEqual(self.dry("host", "white-whale:cand", LATEST="1"),
                         ["white-whale:cand", "white-whale:latest", "ds4-flash-rs:ww-env-latest"])
        self.assertEqual(self.dry("source", WW_TP2_IMAGE="mine:x"), ["mine:x"])

    def test_alias_script_tags_the_pre_rename_alias_from_white_whale(self):
        r = subprocess.run(["bash", str(REPO / "deploy/tag-alias.sh")], env=clean_env(DRY_RUN="1"),
                           capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip(), "+ docker tag white-whale:latest ds4-flash-rs:ww-env-latest")

    def test_dockerfiles_label_the_image_name(self):
        for f in ("Dockerfile", "deploy/Dockerfile.source"):
            text = (REPO / f).read_text()
            self.assertIn('io.whitewhale.image="white-whale"', text, f)
            self.assertIn('io.whitewhale.env-prefix="WW_"', text, f)


if __name__ == "__main__":
    unittest.main()
