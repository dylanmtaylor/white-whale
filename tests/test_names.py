"""White Whale rename, stages 2 and 3 (docs/notes/rename-white-whale-2026-12-09.md): image tags, compose service and
container names, the historical-copy service conversion, and the retirement of every pre-rename alias on 2026-12-15
(docs/names.md): no alias tag, binary symlink or legacy production container is left."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import check_names  # noqa: E402
import env_rename  # noqa: E402


def clean_env(**extra):
    """The sandbox environment (tests/_sandbox.py env) without CARGO_TARGET_DIR and LATEST."""
    return _sandbox.env(drop=("CARGO_TARGET_DIR", "LATEST"), **extra)


class ServiceConversion(unittest.TestCase):
    def test_historical_compose_copies_get_the_new_service_key_and_the_bench_container(self):
        src = ("services:\n  dsv41-flash-exl3:  # engine\n    volumes:\n"
               "      - /mnt/models/dsv41-flash-exl3:/mnt/models/dsv41-flash-exl3:ro\n"
               "docker logs dsv41-flash-exl3 2>&1 | grep -q serving\nlauncher switch dsv41-flash-exl3\n"
               "export DS4_FOO=1\n")
        out = env_rename.convert_services(env_rename.convert(src))
        self.assertIn("  white-whale:  # engine\n", out)
        self.assertIn("/mnt/models/dsv41-flash-exl3:/mnt/models/dsv41-flash-exl3:ro", out)  # model pack path kept
        self.assertIn("docker logs white-whale-bench 2>&1", out)
        self.assertIn("launcher switch dsv41-flash-exl3", out)  # the vLLM recipe's model id is not ours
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
        self.assertIn('PROD_CONTAINERS=("${WW_PROD_CONTAINER:-$PROD_DEFAULT}")', lib)
        self.assertNotIn("dsv41-flash-rust", lib)  # the retired pre-rename container is not production
        self.assertIn('local cmd="${WW_RESTORE_CMD:-$PROD_REPO/tools/ww up}"', lib)
        self.assertIn('production_env "$PROD_REPO/tools/ww" down', lib)
        self.assertIn('service = "white-whale-bench"', (REPO / "benchmarks/harness/warm_bracket.py").read_text())

    def test_production_containers_are_only_the_configured_one(self):
        def prods(**env):
            r = subprocess.run(["bash", "-c", f'source {REPO}/benchmarks/harness/lib.sh; echo "${{PROD_CONTAINERS[*]}}"'],
                               env=clean_env(WW_BENCH_OUT=tempfile.mkdtemp(), **env), capture_output=True, text=True)
            return r.stdout.split()
        self.assertEqual(prods(), ["white-whale"])
        self.assertEqual(prods(WW_PROD_CONTAINER="other"), ["other"])
        for f in ("tools/ww", "benchmarks/harness/warm_bracket.sh"):
            self.assertNotIn("dsv41-flash-rust", (REPO / f).read_text(), f)


class HarnessProject(unittest.TestCase):
    """The harness engine runs in its own compose project: compose.yml (and tools/ww, which runs it) uses project
    `models` and service `white-whale`, and compose addresses containers by project + service."""

    def scripts(self):
        r = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard", "benchmarks/harness",
                            "tools", "tests"], capture_output=True, text=True, check=True)
        return [REPO / f for f in r.stdout.split() if f.endswith((".sh", ".py")) and (REPO / f).is_file()]

    def test_every_harness_docker_compose_call_names_the_project(self):
        for f in self.scripts():
            for i, line in enumerate(f.read_text().splitlines(), 1):
                code = line.split("#", 1)[0] if f.suffix == ".sh" else line
                if "docker compose" in code and f.name not in ("test_names.py", "gen_configuration.py"):
                    self.assertIn("-p ", code, f"{f.relative_to(REPO)}:{i}: docker compose without -p")

    def test_compose_function_passes_the_project_to_every_subcommand(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "docker").write_text('#!/bin/sh\necho "$@" >> "$CALLS"\n')
            (t / "docker").chmod(0o755)
            env = clean_env(PATH=f"{t}:{os.environ['PATH']}", CALLS=str(t / "calls"), WW_BENCH_OUT=str(t / "out"))
            subprocess.run(["bash", "-c", f"source {REPO}/benchmarks/harness/lib.sh; server_down; compose up -d; "
                            "compose config"], env=env, check=True, capture_output=True)
            calls = (t / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 3)
            for c in calls:
                self.assertTrue(c.startswith("compose -p white-whale-bench "), c)

    def test_warm_bracket_shows_the_project_in_its_dry_run_command(self):
        self.assertIn('COMPOSE_TXT="docker compose -p white-whale-bench',
                      (REPO / "benchmarks/harness/warm_bracket.sh").read_text())


class ImageTags(unittest.TestCase):
    def dry(self, *args, **env):
        with tempfile.TemporaryDirectory() as t:
            k = Path(t) / "kernels/xmoe_do_i8"
            k.mkdir(parents=True)
            (k / "dof_gemm.cu").touch()
            # a LATEST=1 build asks docker for the image white-whale:latest names (it keeps it as white-whale:previous,
            # ops review pass 7 V4): a private fake docker without one, first on PATH, ahead of the deny stubs
            bin_ = Path(t) / "bin"
            bin_.mkdir()
            (bin_ / "docker").write_text("#!/bin/bash\n[ \"$1 $2\" = 'image inspect' ] && exit 1\nexit 0\n")
            (bin_ / "docker").chmod(0o755)
            # sandbox: DRY_RUN=1 under WW_TEST_SANDBOX=1 (a real build refuses with exit 3), a private fake docker
            r = subprocess.run(["bash", str(REPO / "deploy/build-image.sh"), *args],
                               env=clean_env(DRY_RUN="1", WW_RECIPE_DIR=t, WW_FLASHINFER_DIR=t,
                                             PATH=f"{bin_}:{os.environ['PATH']}", **env),
                               capture_output=True, text=True, cwd=REPO)
        self.assertEqual(r.returncode, 0, r.stderr)
        line = next(l for l in r.stdout.splitlines() if "docker build" in l)
        toks = line.split()
        # the build's -t names, then the moving tags LATEST=1 moves once it succeeded (ops review pass 8, W1)
        return [toks[i + 1] for i, t in enumerate(toks) if t == "-t"] + [
            l.split()[-1] for l in r.stdout.splitlines()
            if l.startswith("+ docker tag ") and l.split()[-1] != "white-whale:previous"]

    def test_default_build_tags_the_primary_name_and_latest_1_the_moving_tags(self):
        if (REPO / "deploy/.env").exists():
            self.skipTest("a local deploy/.env may set WW_TP2_IMAGE")
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        # the tag rule (ops review pass 4, S1): only LATEST=1 moves the moving tags, from any checkout
        self.assertEqual(self.dry("source"), [f"white-whale:{sha}"])
        # the pre-rename alias ds4-flash-rs:ww-env-latest is retired (2026-12-15): white-whale:latest moves alone
        self.assertEqual(self.dry("source", LATEST="1"), [f"white-whale:{sha}", "white-whale:latest"])

    def test_explicit_tag_is_the_only_tag_unless_latest(self):
        self.assertEqual(self.dry("source", "white-whale:cand"), ["white-whale:cand"])
        self.assertEqual(self.dry("host", "white-whale:cand", LATEST="1"), ["white-whale:cand", "white-whale:latest"])
        # WW_TP2_IMAGE is the production selection, never retagged by a default build (ops review M10)
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        self.assertEqual(self.dry("source", WW_TP2_IMAGE="mine:x"), [f"white-whale:{sha}"])

    def test_the_pre_rename_alias_tag_is_retired(self):
        self.assertFalse((REPO / "deploy/tag-alias.sh").exists())
        self.assertNotIn("ww-env-latest", (REPO / "deploy/build-image.sh").read_text().split("set -euo pipefail")[1])

    def test_dockerfiles_label_the_image_name(self):
        for f in ("Dockerfile", "deploy/Dockerfile.source"):
            text = (REPO / f).read_text()
            self.assertIn('io.whitewhale.image="white-whale"', text, f)
            self.assertIn('io.whitewhale.env-prefix="WW_"', text, f)


class NameChecker(unittest.TestCase):
    def test_the_tree_has_no_live_pre_rename_names(self):
        self.assertEqual(check_names.check(REPO), [])

    def test_rules(self):
        h = check_names.hits
        self.assertEqual(h("cargo build --bin ds4-flash-rs"), [(1, "ds4-flash-rs")])
        self.assertEqual(h("image: ds4-flash-rs:tp2-r82-20261208"), [])  # historical image tags stay valid
        # the former deprecated sites are live pre-rename names since the aliases were retired (2026-12-15)
        self.assertEqual(h("source: ${HOME}/.cache/ds4-flash-rs/prefix"), [(1, "ds4-flash-rs")])
        self.assertEqual(h("ln -s white-whale /usr/local/bin/ds4-flash-rs"), [(1, "ds4-flash-rs")])
        self.assertEqual(h("a libds4.a\nb ds4_flash_rs::x\nc dsv41-flash-rust"),
                         [(1, "libds4"), (2, "ds4_flash_rs"), (3, "dsv41-flash-rust")])
        self.assertEqual(h("ds4_flash_launch ds_getenv_flag DS4KV004 /mnt/models/dsv41-flash-exl3"), [])

    def test_a_new_mention_fails_outside_the_allow_list_and_history(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            subprocess.run(["git", "init", "-q", str(t)], check=True)
            (t / "docs/notes").mkdir(parents=True)
            (t / "docs/notes/old.md").write_text("ran ds4-flash-rs\n")
            (t / "CHANGELOG.md").write_text("| img | removed the ds4-flash-rs symlink |\n")
            (t / "docs/names.md").write_text("ok dsv41-flash-rust\n")
            (t / "run.sh").write_text("docker logs dsv41-flash-rust\n")
            self.assertEqual(check_names.check(t), ["run.sh:1: dsv41-flash-rust"])
            r = subprocess.run([sys.executable, str(REPO / "tools/check_names.py"), str(t)], capture_output=True,
                               text=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn("run.sh:1: dsv41-flash-rust", r.stdout)

    def test_suite_runs_the_checker(self):
        self.assertIn("step names python3 tools/check_names.py .", (REPO / "tools/test_all.sh").read_text())


class Stage3(unittest.TestCase):
    def test_crate_binary_library(self):
        cargo = (REPO / "Cargo.toml").read_text()
        self.assertIn('name = "white-whale"', cargo.split("[workspace]")[0])
        self.assertIn('name = "white-whale"', (REPO / "Cargo.lock").read_text())
        build = (REPO / "build.rs").read_text()
        self.assertIn('out.join("libwhitewhale.a")', build)
        self.assertIn("cargo:rustc-link-lib=static=whitewhale", build)
        self.assertIn("!target/release/white-whale", (REPO / ".dockerignore").read_text())
        for f in ("Dockerfile", "deploy/Dockerfile.source"):
            text = (REPO / f).read_text()
            self.assertIn('ENTRYPOINT ["/usr/local/bin/white-whale"]', text, f)
            # the pre-rename binary symlink is retired (2026-12-15): no symlink in the final stage
            final = text.rsplit("\nFROM ", 1)[-1]
            self.assertNotIn("ln -s", final, f)
            self.assertNotIn("ds4-flash-rs", text.replace("ds4-flash-rs:", ""), f)
        self.assertIn('concat!(env!("CARGO_CRATE_NAME"), "::")', (REPO / "src/runtime.rs").read_text())

    def test_tools_name_only_the_current_binary(self):
        self.assertIn('b=/usr/local/bin/white-whale; exec', (REPO / "benchmarks/harness/nsys.yml").read_text())
        for f in ("benchmarks/harness/nsys.yml", "benchmarks/harness/perf_capture.sh",
                  "benchmarks/harness/hang/hang_stacks.sh", "benchmarks/harness/hang/sidecar_dump.sh",
                  "benchmarks/harness/analysis/nsys_callchains.py", "src/main.rs", "ww-top/src/config.rs"):
            text = (REPO / f).read_text()
            self.assertNotIn("ds4-flash-rs", text, f)
            self.assertNotIn("ds4_flash_rs", text, f)


if __name__ == "__main__":
    unittest.main()
