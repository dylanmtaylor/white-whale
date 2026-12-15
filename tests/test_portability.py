"""CPU tests for the machine-setup plumbing (docs/notes/portability-2026-12-09.md): the harness never leaks its
settings into the production stack, and every key lookup (lib.sh, the watchdog, warm_bracket.py, the tools)
resolves the same token in the same order."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import ww_env  # noqa: E402  # type: ignore

LIB = REPO / "benchmarks" / "harness" / "lib.sh"
WW_SH = REPO / "tools" / "ww_env.sh"
REVIEW_LIST = ["WW_HOST_PREFIX_DIR", "WW_PLANS_DIR", "WW_GPUS", "WW_PORT", "WW_MODEL_DIR", "WW_CUDA_DIR",
               "WW_API_KEY", "WW_TP2_IMAGE", "WW_EXTRA_COMPOSE"]
L = ww_env.RETIRED_PREFIX


def clean_env(home, ww=False, **extra):
    """The sandbox environment (tests/_sandbox.py env) without the keys and RAYON_NUM_THREADS, HOME = home. ww=True:
    the test runs tools/ww up / down on purpose against its own fake docker (first on PATH): no WW_TEST_SANDBOX=1."""
    return _sandbox.env(drop=("API_KEY", "LITELLM_MASTER_KEY", "DSV41_API_KEY", "RAYON_NUM_THREADS"), ww=ww,
                        HOME=str(home), **extra)


DOCKER_DUMP = """#!/bin/sh
echo "docker $*" >> "$STUB_DUMP.calls"
case "$1" in
compose) env > "$STUB_DUMP"; echo "$@" > "$STUB_DUMP.args" ;;
image) echo sha256:stub ;;
esac
exit 0
"""


class RestoreProduction(unittest.TestCase):
    def test_production_start_sees_no_harness_setting(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            stub = t / "bin"
            stub.mkdir()
            dump = t / "compose.env"
            (stub / "docker").write_text(DOCKER_DUMP)
            (stub / "docker").chmod(0o755)
            (t / "bridge.env").write_text("LITELLM_MASTER_KEY=bridge-token\n")
            script = f"""
                export WW_BENCH_OUT={t}/out
                source {LIB}
                printf '%s\\n' "${{SETUP_VARS[@]}}" > {t}/setup_vars
                export WW_IMAGE=engine:test API_KEY=test-token
                apply_env WW_GPUS=0,1 WW_PORT=9999 WW_MODEL_DIR=/x WW_CUDA_DIR=/y WW_HOST_CUDA_TARGET=/z \\
                    WW_API_KEY=test-token RAYON_NUM_THREADS=3
                export WW_EXTRA_COMPOSE="-f extra.yml" WW_HOST_PREFIX_DIR={t}/prefix
                env | grep -c '^WW_' > {t}/exported
                echo "$WW_THINK_STYLE" > {t}/style
                echo "[${{WW_DEFAULT_MAX_TOKENS-unset}}]" > {t}/max_tokens
                apply_env WW_THINK_STYLE=terse; echo "$WW_THINK_STYLE" > {t}/style_arg
                apply_env
                restore_production
            """
            # sandbox: this checkout's tools/ww up against the dumping fake docker (first on PATH); its health probe
            # goes to the sandbox's stub server (WW_TEST_SANDBOX_BASE); WW_RESTORE_CMD= selects the default, tools/ww up
            env = clean_env(t, ww=True, PATH=f"{stub}:{os.environ['PATH']}", STUB_DUMP=str(dump),
                            WW_ENV_FILE=str(t / "bridge.env"), WW_PROD_REPO=str(REPO), WW_RESTORE_CMD="")
            r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
            self.assertTrue(dump.exists(), r.stderr)
            args = (t / "compose.env.args").read_text().split()
            # tools/ww up: compose.yml's project, the env file, the TP2 profile, up --wait
            self.assertEqual(args[:3], ["compose", "-p", "models"])
            self.assertIn(str(t / "bridge.env"), args)
            self.assertIn(str(REPO / "deploy/profiles/tp2-prefill.yml"), args)
            self.assertEqual(args[args.index("up"):args.index("up") + 4], ["up", "--no-build", "-d", "--wait"])
            self.assertGreater(int((t / "exported").read_text()), 100, "apply_env exported production.env")
            # Identity pin over production.env's terse style; an ENV=VAL argument still wins.
            self.assertEqual((t / "style").read_text().strip(), "none")
            self.assertEqual((t / "max_tokens").read_text().strip(), "[]")  # deploy/.env's client cap pinned off
            self.assertEqual((t / "style_arg").read_text().strip(), "terse")
            setup = (t / "setup_vars").read_text().split()
            for name in REVIEW_LIST:
                self.assertIn(name, setup)
            seen = {line.split("=", 1)[0] for line in dump.read_text().splitlines() if "=" in line}
            leaked = sorted(n for n in seen if (n.startswith(("WW_", L)) or n in setup) and n != "WW_ENV_FILE"
                            and not n.startswith("WW_TEST_SANDBOX"))   # the sandbox's own names (tests/_sandbox.py)
            self.assertEqual(leaked, [], "harness settings reached the production compose")
            self.assertIn("WW_ENV_FILE", seen, "the env file pointer must reach production")
            self.assertIn("PATH", seen)

    def test_a_linked_worktree_restores_from_the_main_checkout(self):
        """A harness run from a linked worktree (no deploy/.env there) restores production with the main worktree's
        tools/ww; output goes to $OUT/restore.log; a failed restore says so on stderr."""
        import shutil
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            main = t / "main"
            for rel in ("benchmarks/harness/lib.sh", "benchmarks/harness/production.env", "tools/ww_env.sh",
                        "compose.yml"):
                (main / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO / rel, main / rel)
            (main / "tools" / "ww").write_text('#!/bin/sh\necho "$0 $*" >> "$CALLS"\nexit ${STUB_RC:-0}\n')
            (main / "tools" / "ww").chmod(0o755)
            git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(main)]
            subprocess.run(["git", "init", "-q", str(main)], check=True)
            subprocess.run(git + ["add", "-A"], check=True)
            subprocess.run(git + ["commit", "-qm", "x"], check=True)
            subprocess.run(git + ["worktree", "add", "-q", str(t / "wt")], check=True)
            (main / "deploy").mkdir()
            (main / "deploy" / ".env").write_text("WW_DEFAULT_MAX_TOKENS=65536\n")  # gitignored in the real repo
            calls = t / "calls"
            # sandbox: the main worktree's tools/ww is a stub that logs; WW_PROD_REPO= and WW_RESTORE_CMD= select the
            # worktree fallback under test
            env = clean_env(t, CALLS=str(calls), WW_BENCH_OUT=str(t / "out"), WW_PROD_REPO="", WW_RESTORE_CMD="")
            lib = t / "wt" / "benchmarks/harness/lib.sh"

            def run(rc):
                return subprocess.run(["bash", "-c", f"source {lib}; restore_production"],
                                      env=env | {"STUB_RC": rc}, capture_output=True, text=True)
            run("0")
            self.assertEqual(calls.read_text().split()[:2], [str(main / "tools" / "ww"), "up"])
            self.assertIn("tools/ww up", (t / "out" / "restore.log").read_text())
            self.assertIn("restore_production FAILED (exit 3)", run("3").stderr)

    def test_stop_production_runs_ww_down_then_removes_leftovers(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            stub = t / "bin"
            stub.mkdir()
            (stub / "docker").write_text('#!/bin/sh\necho "docker $*" >> "$CALLS"\n'
                                         'case "$1 $2" in "ps -aq") case "$*" in *"name=^white-whale$"*) echo id ;; esac ;; esac\n')
            (stub / "docker").chmod(0o755)
            # sandbox: this checkout's tools/ww down against the logging fake docker (first on PATH)
            env = clean_env(t, ww=True, PATH=f"{stub}:{os.environ['PATH']}", CALLS=str(t / "calls"),
                            WW_BENCH_OUT=str(t / "out"), WW_PROD_REPO=str(REPO))
            subprocess.run(["bash", "-c", f"source {LIB}; WW_PORT=1 stop_production"], env=env, check=True,
                           capture_output=True)
            calls = (t / "calls").read_text().splitlines()
            # the existence probes (session marker, lib.sh restore_at_exit) come first; then ww down, then leftovers
            acts = [c for c in calls if not c.startswith("docker ps ")]
            self.assertTrue(acts[0].startswith("docker compose -p models "), calls)
            self.assertTrue(acts[0].endswith(" down --timeout 240"), calls)
            # a production container still listed after ww down is a leftover: stopped and removed
            self.assertIn("stopped white-whale", (t / "out" / "production-stopped").read_text())
            self.assertIn("docker stop -t 240 white-whale", calls)
            self.assertIn("docker rm white-whale", calls)
            # the retired pre-rename container (2026-12-15, docs/names.md) is neither probed nor stopped
            self.assertFalse([c for c in calls if "dsv41-flash-rust" in c], calls)


class KeyResolution(unittest.TestCase):
    CASES = [
        # (bridged file content or None, deploy/.env extra content, shell WW_ENV_FILE content or None, process env,
        #  expected). The bridged file is named by deploy/.env's own WW_ENV_FILE line.
        ("WW_API_KEY=\nLITELLM_MASTER_KEY=from-bridge\n", "", None, {}, "from-bridge"),  # empty WW_API_KEY skipped
        ("LITELLM_MASTER_KEY=lm\nWW_API_KEY=ww\n", "", None, {}, "ww"),                     # WW_API_KEY first
        ("LITELLM_MASTER_KEY=bridge\n", "WW_API_KEY=deploy\n", None, {}, "deploy"),         # WW_API_KEY first, as Compose
        ("WW_API_KEY=bridge\n", "WW_API_KEY=deploy\n", None, {}, "bridge"),                 # same name: the bridge wins
        (None, "WW_API_KEY=deploy\n", None, {}, "deploy"),
        ("LITELLM_MASTER_KEY=bridge\n", "", "WW_API_KEY=explicit\n", {}, "explicit"),       # shell WW_ENV_FILE alone
        ("LITELLM_MASTER_KEY=file\n", "", None, {"WW_API_KEY": "from-env"}, "from-env"),
        ("LITELLM_MASTER_KEY=file\n", "", None, {"WW_API_KEY": "", "LITELLM_MASTER_KEY": "env-lm"}, "env-lm"),
        ("WW_API_KEY=\n", "", None, {}, None),
    ]

    def fake_repo(self, t):
        """A checkout copy with tools/ww_env.{py,sh}: deploy/.env is read from the repo the helpers live in."""
        import shutil
        repo = t / "repo"
        (repo / "tools").mkdir(parents=True)
        (repo / "deploy").mkdir()
        for name in ("ww_env.py", "ww_env.sh"):
            shutil.copy(REPO / "tools" / name, repo / "tools" / name)
        return repo

    def test_bash_and_python_agree(self):
        import importlib.util
        for bridge, deploy, explicit, penv, want in self.CASES:
            with self.subTest(bridge=bridge, deploy=deploy, explicit=explicit, env=penv), \
                    tempfile.TemporaryDirectory() as t:
                t = Path(t)
                repo = self.fake_repo(t)
                extra = dict(penv)
                text = deploy
                if bridge is not None:
                    (t / "llm" / "models").mkdir(parents=True)
                    (t / "llm" / "models" / ".env").write_text(bridge)
                    text = "WW_ENV_FILE=~/llm/models/.env\n" + text   # ~/ expanded against HOME
                (repo / "deploy" / ".env").write_text(text)
                if explicit is not None:
                    (t / "explicit.env").write_text(explicit)
                    extra["WW_ENV_FILE"] = str(t / "explicit.env")
                env = clean_env(t, **extra)
                r = subprocess.run(["bash", "-c", f"source {repo}/tools/ww_env.sh; ww_api_key"], env=env,
                                   capture_output=True, text=True)
                got_sh = r.stdout.strip() if r.returncode == 0 else None
                spec = importlib.util.spec_from_file_location("ww_env_copy", repo / "tools" / "ww_env.py")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                old_home = os.environ.get("HOME")
                try:
                    os.environ["HOME"] = str(t)
                    got_py = mod.api_key(environ=env)
                finally:
                    os.environ["HOME"] = old_home
                self.assertEqual(got_sh, want)
                self.assertEqual(got_py, want)

    def test_nothing_outside_the_checkout_is_read_by_default(self):
        for f in ("tools/ww_env.py", "tools/ww_env.sh", "tools/ww", "benchmarks/harness/lib.sh",
                  "benchmarks/harness/warm_bracket.sh", "ww-top/src/config.rs"):
            text = (REPO / f).read_text()
            self.assertNotIn("llm/models", text.replace("~/llm/models/.env: docs/workstation.md", ""), f)

    def test_watchdog_and_warm_bracket_use_the_helpers(self):
        self.assertIn("KEY=$(ww_api_key)", (REPO / "benchmarks/harness/hang/hang_watchdog.sh").read_text())
        self.assertIn("ww_env.client_key(base)", (REPO / "benchmarks/harness/warm_bracket.py").read_text())
        self.assertIn("k=$(ww_api_key)", LIB.read_text())
        self.assertIn("done < <(ww_env_files)", LIB.read_text())


class OpenServer(unittest.TestCase):
    """No key configured means an open server (API.md "Auth"): clients send no header; a key is only
    demanded when the server answers an unauthenticated GET /v1/models with 401."""

    def serve(self, status):
        import http.server
        import threading

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(status)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def load_key(self, base, home):
        env = clean_env(home, WW_BASE=base, WW_BENCH_OUT=str(home / "out"))
        return subprocess.run(["bash", "-c", f'source {LIB}; load_key && printf "[%s]" "$API_KEY"'], env=env,
                              capture_output=True, text=True)

    def test_open_or_down_server_gets_an_empty_key_and_a_401_server_an_error(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            if (REPO / "deploy" / ".env").exists():
                self.skipTest("a local deploy/.env would add a key")
            for base, ok in [(self.serve(200), True), ("http://127.0.0.1:9", True), (self.serve(401), False)]:
                r = self.load_key(base, t)
                self.assertEqual(r.returncode == 0, ok, r.stderr)
                if ok:
                    self.assertEqual(r.stdout, "[]")
                else:
                    self.assertIn("requires one", r.stderr)
                env = clean_env(t)
                old_home = os.environ.get("HOME")
                try:
                    os.environ["HOME"] = str(t)  # env_files() expands ~ through os.environ
                    if ok:
                        self.assertTrue(ww_env.client_key(base, environ=env) == "", "a key was resolved")
                    else:
                        with self.assertRaises(SystemExit):
                            ww_env.client_key(base, environ=env)
                finally:
                    os.environ["HOME"] = old_home

    def test_auth_headers_and_model_id(self):
        self.assertEqual(ww_env.auth_headers(""), {})
        self.assertEqual(ww_env.auth_headers("k"), {"Authorization": "Bearer k"})
        self.assertEqual(ww_env.model_id(environ={}), "DeepSeek V4.1 Flash")
        self.assertEqual(ww_env.model_id(environ={"WW_MODEL_ID": "deepseek-flash"}), "deepseek-flash")


class Defaults(unittest.TestCase):
    def test_url_and_pack_defaults(self):
        self.assertEqual(ww_env.base_url(environ={}), "http://127.0.0.1:8001")
        self.assertEqual(ww_env.base_url(environ={"WW_PORT": "8123"}), "http://127.0.0.1:8123")
        self.assertEqual(ww_env.base_url(environ={"WW_BASE": "http://h:1", "WW_PORT": "9"}), "http://h:1")
        self.assertEqual(ww_env.model_file("tokenizer.json", environ={}),
                         "/mnt/models/dsv41-flash-1214-exl3/tokenizer.json")
        self.assertEqual(ww_env.model_file("tokenizer.json", environ={"WW_MODEL_DIR": "/data/p"}),
                         "/data/p/tokenizer.json")


if __name__ == "__main__":
    unittest.main()
