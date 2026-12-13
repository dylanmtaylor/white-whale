"""CPU tests for tools/ww (docs/operate.md): every subcommand against a fake `docker` on PATH (calls recorded) and,
for status / client, benchmarks/harness/mock_engine.py. Each test runs ww from a scratch copy of the checkout
(compose files, CHANGELOG.md, tools/ww, tools/ww_env.py), so deploy/.env writes never touch this checkout."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
KEY = "ww-test-token"

FAKE_DOCKER = """#!{python}
import json, os, sys
a = sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(a) + "\\n")
if a[:2] == ["image", "inspect"]:
    if a[-1] in os.environ.get("MISSING_IMAGES", "").split(","):
        sys.exit(1)
    print("sha256:stub" + ("|bundled-13.5" if a[-1] in os.environ.get("BUNDLED_IMAGES", "").split(",") else "|"))
elif a[0] == "inspect":
    if not os.environ.get("INSPECT"):
        sys.exit(1)
    print(os.environ["INSPECT"])
elif a[0] == "ps":
    for c in os.environ.get("RUNNING", "").split(","):
        if c and any(x == "name=^" + c + "$" for x in a):
            print("id-" + c)
elif a[0] == "compose":
    sys.exit(int(os.environ.get("COMPOSE_RC", "0")))
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WwTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.t = Path(self.tmp.name)
        repo = self.repo = t / "repo"
        for rel in ("compose.yml", "CHANGELOG.md", "deploy/profiles/tp2-prefill.yml", "deploy/bundled-cuda.env",
                    "tools/ww", "tools/ww_env.py"):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, repo / rel)
        (t / "bin").mkdir()
        docker = t / "bin" / "docker"
        docker.write_text(FAKE_DOCKER.replace("{python}", sys.executable))
        docker.chmod(0o755)
        (t / "home").mkdir()
        self.env = {"PATH": str(t / "bin"), "HOME": str(t / "home"), "CALLS": str(t / "calls"),
                    "XDG_CACHE_HOME": str(t / "cache"), "LANG": "C.UTF-8"}

    def tearDown(self):
        self.tmp.cleanup()

    def ww(self, *args, env=None, check=True):
        r = subprocess.run([sys.executable, "-I", str(self.repo / "tools" / "ww"), *args],
                           env=self.env | (env or {}), capture_output=True, text=True, timeout=60)
        if check:
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r

    def calls(self):
        p = self.t / "calls"
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def compose_calls(self):
        return [c for c in self.calls() if c[0] == "compose"]

    def deploy_env(self, text):
        (self.repo / "deploy" / ".env").write_text(text)

    def mock_engine(self):
        port = free_port()
        log = self.t / "engine.log"
        p = subprocess.Popen([sys.executable, "-I", str(REPO / "benchmarks/harness/mock_engine.py"), "--port",
                              str(port), "--key", KEY, "--log", str(log), "--prefix-dir", str(self.t / "pfx")],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.terminate)
        for _ in range(100):
            try:
                urlopen(f"http://127.0.0.1:{port}/health", timeout=1).close()
                return port
            except OSError:
                time.sleep(0.05)
        self.fail("mock engine did not start")


class Up(WwTestCase):
    def test_up_runs_compose_with_the_profile_env_files_and_wait(self):
        port = self.mock_engine()
        bridge = self.t / "bridge.env"
        bridge.write_text(f"LITELLM_MASTER_KEY={KEY}\n")
        self.deploy_env(f"WW_ENV_FILE={bridge}\nWW_PORT={port}\nWW_TP2_IMAGE=white-whale:test\n")
        r = self.ww("up")
        self.assertIn(f"serving on http://127.0.0.1:{port} (image white-whale:test)", r.stdout)
        (up,) = self.compose_calls()
        repo = self.repo
        self.assertEqual(up, ["compose", "-p", "models", "--env-file", str(repo / "deploy/.env"), "--env-file",
                              str(bridge), "-f", str(repo / "compose.yml"), "-f",
                              str(repo / "deploy/profiles/tp2-prefill.yml"), "up", "--no-build", "-d", "--wait",
                              "--wait-timeout", "900"])
        self.assertEqual([c[-1] for c in self.calls() if c[:2] == ["image", "inspect"]], ["white-whale:test"])
        prefix = self.t / "home/.cache/ds4-flash-rs/prefix"
        self.assertTrue(prefix.is_dir())
        self.assertEqual(prefix.stat().st_mode & 0o777, 0o700)

    def test_no_env_file_refuses_unless_asked(self):
        r = self.ww("up", check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("no env file", r.stderr)
        self.assertEqual(self.calls(), [])
        self.ww("up", "--no-env-file", "--no-wait")
        self.assertEqual(len(self.compose_calls()), 1)

    def test_missing_image_refuses_before_compose(self):
        r = self.ww("up", "--no-env-file", env={"MISSING_IMAGES": "white-whale:latest"}, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("white-whale:latest is not present locally", r.stderr)
        self.assertEqual(self.compose_calls(), [])

    def test_base_profile_bundled_cuda_overlay_and_no_wait(self):
        overlay = self.t / "extra.yml"
        overlay.write_text("services: {}\n")
        self.ww("up", "--profile", "base", "--bundled-cuda", "-f", str(overlay), "--no-wait", "--no-env-file",
                env={"WW_HOST_PREFIX_DIR": str(self.t / "p")})
        (up,) = self.compose_calls()
        self.assertEqual(up, ["compose", "-p", "models", "--env-file", str(self.repo / "deploy/bundled-cuda.env"),
                              "-f", str(self.repo / "compose.yml"), "-f", str(overlay), "up", "--no-build", "-d"])
        self.assertEqual([c[-1] for c in self.calls() if c[:2] == ["image", "inspect"]], ["white-whale:local"])
        self.assertTrue((self.t / "p").is_dir())

    def test_a_self_contained_image_gets_bundled_cuda_env(self):
        self.ww("up", "--no-wait", "--no-env-file", env={"BUNDLED_IMAGES": "white-whale:latest"})
        self.assertIn(str(self.repo / "deploy/bundled-cuda.env"), self.compose_calls()[0])
        self.ww("up", "--no-wait", "--no-env-file", "--host-cuda", env={"BUNDLED_IMAGES": "white-whale:latest"})
        self.assertNotIn(str(self.repo / "deploy/bundled-cuda.env"), self.compose_calls()[1])

    def test_the_pre_rename_container_is_replaced(self):
        self.ww("up", "--no-wait", "--no-env-file", env={"RUNNING": "dsv41-flash-rust"})
        self.assertIn(["stop", "-t", "240", "dsv41-flash-rust"], self.calls())
        self.assertIn(["rm", "dsv41-flash-rust"], self.calls())

    def test_compose_failure_is_reported(self):
        r = self.ww("up", "--no-env-file", env={"COMPOSE_RC": "3"}, check=False)
        self.assertEqual(r.returncode, 3)
        self.assertIn("compose up failed", r.stderr)

    def test_down(self):
        self.ww("down")
        (down,) = self.compose_calls()
        self.assertEqual(down[-3:], ["down", "--timeout", "240"])
        self.assertEqual(down[:3], ["compose", "-p", "models"])


class StatusLogsTop(WwTestCase):
    def test_status_reads_container_health_and_models(self):
        port = self.mock_engine()
        r = self.ww("status", "--json", env={"WW_PORT": str(port), "WW_API_KEY": KEY,
                                             "INSPECT": "running|white-whale:abc|healthy|sha256:1"})
        doc = json.loads(r.stdout)
        self.assertEqual(doc["container"], "white-whale")
        self.assertEqual((doc["state"], doc["image"], doc["health"]), ("running", "white-whale:abc", "healthy"))
        self.assertEqual(doc["health_endpoint"], 200)
        self.assertEqual(doc["models"], ["DeepSeek V4.1 Flash"])
        self.assertEqual(doc["key"], "$WW_API_KEY")
        self.assertNotIn(KEY, r.stdout)
        text = self.ww("status", env={"WW_PORT": str(port), "WW_API_KEY": KEY}).stdout
        self.assertIn("container  white-whale: absent", text)
        self.assertIn("/v1/models DeepSeek V4.1 Flash", text)

    def test_status_without_key_and_without_server(self):
        port = self.mock_engine()
        r = self.ww("status", "--json", env={"WW_PORT": str(port)})
        self.assertEqual(json.loads(r.stdout)["models"], "HTTP 401")
        r = self.ww("status", env={"WW_PORT": str(free_port())}, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("unreachable", r.stdout)

    def test_status_tells_starting_from_down(self):
        """A 503 /health while the engine loads is `starting` (not ready, not down); after a fault it is `down`
        with the reason (src/api/startup.rs, src/api/liveness.rs)."""
        import http.server
        import threading
        answers = {"body": {}}

        class Health(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                raw = json.dumps(answers["body"]).encode()
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        port = str(server.server_address[1])
        answers["body"] = {"status": "starting", "phase": "warming"}
        r = self.ww("status", "--json", env={"WW_PORT": port}, check=False)
        doc = json.loads(r.stdout)
        self.assertEqual((r.returncode, doc["health_endpoint"], doc["health_state"], doc["health_detail"]),
                         (1, 503, "starting", "warming"))
        answers["body"] = {"status": "down", "reason": "inference thread panicked: boom"}
        r = self.ww("status", env={"WW_PORT": port}, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("/health: 503 (down: inference thread panicked: boom)", r.stdout)

    def test_logs(self):
        self.ww("logs", "-f", "--tail", "5")
        self.assertEqual(self.calls(), [["logs", "-f", "--tail", "5", "white-whale"]])

    def test_top_prefers_a_host_binary_else_docker_exec(self):
        r = self.ww("top", "--interval", "2")
        self.assertIn("docker exec -it white-whale white-whale top", r.stderr)
        self.assertEqual(self.calls(), [["exec", "-it", "white-whale", "white-whale", "top", "--interval", "2"]])
        host = self.t / "bin" / "white-whale"
        host.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        host.chmod(0o755)
        self.assertEqual(json.loads(self.ww("top", "--json").stdout), ["top", "--json"])


class Env(WwTestCase):
    def test_env_follows_compose_order_and_never_prints_the_key(self):
        bridge = self.t / "bridge.env"
        bridge.write_text(f"WW_PORT=9001\nLITELLM_MASTER_KEY={KEY}\n")
        self.deploy_env(f"WW_ENV_FILE={bridge}\nWW_PORT=9000\nWW_GPUS=3,4\nWW_MODEL_DIR=\n")
        r = self.ww("env", "--json", env={"WW_TP2_IMAGE": "img:shell"})
        doc = json.loads(r.stdout)
        s = doc["settings"]
        self.assertEqual(s["WW_PORT"], {"value": "9001", "source": str(bridge)})          # the bridge wins
        self.assertEqual(s["WW_GPUS"], {"value": "3,4", "source": str(self.repo / "deploy/.env")})
        self.assertEqual(s["WW_MODEL_DIR"]["source"], "default")                            # empty = default
        self.assertEqual(s["WW_TP2_IMAGE"], {"value": "img:shell", "source": "environment"})
        self.assertEqual(s["WW_HOST_PREFIX_DIR"]["value"], str(self.t / "home/.cache/ds4-flash-rs/prefix"))
        self.assertEqual(doc["key"], {"set": True, "source": f"LITELLM_MASTER_KEY in {bridge}"})
        self.assertEqual(doc["WW_ENV_FILE"], str(bridge))
        self.assertEqual(doc["base"], "http://127.0.0.1:9001")
        self.assertNotIn(KEY, r.stdout + self.ww("env").stdout)

    def test_no_file_outside_the_checkout_without_ww_env_file(self):
        llm = self.t / "home" / "llm" / "models"
        llm.mkdir(parents=True)
        (llm / ".env").write_text("WW_PORT=7777\nLITELLM_MASTER_KEY=elsewhere\n")
        doc = json.loads(self.ww("env", "--json").stdout)
        self.assertEqual(doc["settings"]["WW_PORT"], {"value": "8001", "source": "default"})
        self.assertEqual(doc["key"]["set"], False)
        self.assertEqual(doc["env_files"], [])


class Client(WwTestCase):
    def launch(self, name, *extra, env=None):
        return json.loads(self.ww("client", name, "--json", *extra, env=env).stdout)

    def test_claude_against_the_engine(self):
        port = self.mock_engine()
        c = self.launch("claude", env={"WW_PORT": str(port), "WW_API_KEY": KEY})
        e = c["env"]
        self.assertEqual(c["argv"], ["claude"])
        self.assertEqual(e["ANTHROPIC_BASE_URL"], f"http://127.0.0.1:{port}")
        self.assertEqual(e["ANTHROPIC_MODEL"], "deepseek-flash")
        self.assertEqual(e["ANTHROPIC_DEFAULT_SONNET_MODEL"], "deepseek-flash")
        self.assertEqual((e["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], e["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]),
                         ("524288", "400000"))
        req = Request(e["ANTHROPIC_BASE_URL"] + "/v1/models",
                      headers={"Authorization": "Bearer " + e["ANTHROPIC_AUTH_TOKEN"]})
        with urlopen(req, timeout=5) as r:
            self.assertEqual(json.load(r)["data"][0]["id"], "DeepSeek V4.1 Flash")

    def test_codex_uses_the_responses_wire(self):
        c = self.launch("codex", "--base", "http://h:1/", env={"WW_API_KEY": KEY})
        conf = dict(c["argv"][i + 1].split("=", 1) for i, a in enumerate(c["argv"]) if a == "-c")
        self.assertEqual(c["argv"][0], "codex")
        self.assertEqual(conf["model_providers.whitewhale.wire_api"], '"responses"')
        self.assertEqual(conf["model_providers.whitewhale.base_url"], '"http://h:1/v1"')
        self.assertEqual(conf["model_providers.whitewhale.env_key"], '"WW_API_KEY"')
        self.assertEqual(conf["web_search"], '"disabled"')
        self.assertEqual(c["env"], {"WW_API_KEY": KEY})

    def test_pi_and_omp_register_a_launch_scoped_provider(self):
        pi = self.launch("pi", env={"WW_PORT": "8123"})
        cfg = json.loads(pi["env"]["WW_PI_CONFIG"])
        self.assertEqual(cfg["connection"]["baseUrl"], "http://127.0.0.1:8123/v1")
        self.assertEqual(cfg["connection"]["api"], "openai-completions")
        self.assertEqual(cfg["connection"]["models"][0]["compat"]["thinkingFormat"], "deepseek")
        self.assertEqual(pi["env"]["WW_PI_API_KEY"], "none")  # open server: any non-empty string
        ext = Path(pi["argv"][pi["argv"].index("--extension") + 1])
        self.assertIn("chat_template_kwargs", ext.read_text())
        self.assertEqual(ext.parent, self.t / "cache" / "white-whale")
        omp = self.launch("omp", "--model", "DeepSeek V4.1 Flash")
        self.assertIn("white-whale/DeepSeek V4.1 Flash", omp["argv"])
        cfg = json.loads(omp["env"]["WW_OMP_CONFIG"])
        self.assertEqual(cfg["connection"]["models"][0]["thinking"]["effortMap"]["max"], "max")

    def test_opencode_and_the_served_id_without_aliases(self):
        oc = self.launch("opencode", env={"WW_MODEL_ALIASES": "", "WW_MODEL_ID": "my-model"})
        self.assertEqual(oc["argv"], ["opencode", "-m", "whitewhale/my-model"])
        cfg = json.loads(Path(oc["env"]["OPENCODE_CONFIG"]).read_text())
        self.assertEqual(cfg["provider"]["whitewhale"]["options"]["baseURL"], "http://127.0.0.1:8001/v1/")
        self.assertIn("my-model", cfg["provider"]["whitewhale"]["models"])

    def test_shell_form_is_one_command(self):
        out = self.ww("client", "claude", env={"WW_API_KEY": KEY}).stdout
        self.assertTrue(out.rstrip().endswith("\\\nclaude"), out)
        self.assertIn(f"ANTHROPIC_AUTH_TOKEN={KEY}", out)


class Images(WwTestCase):
    def test_switch_image_then_rollback_from_history(self):
        self.deploy_env("WW_PORT=8001\nWW_TP2_IMAGE=white-whale:old\n")
        r = self.ww("switch-image", "white-whale:new")
        self.assertIn("was white-whale:old", r.stdout)
        text = (self.repo / "deploy/.env").read_text()
        self.assertIn("WW_TP2_IMAGE=white-whale:new\n", text)
        self.assertIn("# ww: previous WW_TP2_IMAGE=white-whale:old", text)
        self.assertIn("WW_PORT=8001", text)
        self.assertEqual(self.ww("rollback", "--dry-run").stdout.strip(), "white-whale:old (from deploy/.env history)")
        self.ww("rollback")
        text = (self.repo / "deploy/.env").read_text()
        self.assertIn("WW_TP2_IMAGE=white-whale:old\n", text)
        self.assertNotIn("# ww: previous", text)
        self.assertEqual(text.count("WW_TP2_IMAGE="), 1)

    def test_switch_image_warns_when_the_bridge_or_the_shell_overrides_it(self):
        bridge = self.t / "bridge.env"
        bridge.write_text("WW_TP2_IMAGE=white-whale:pinned\n")
        self.deploy_env(f"WW_ENV_FILE={bridge}\n")
        r = self.ww("switch-image", "white-whale:new")
        self.assertIn(f"still resolves to white-whale:pinned ({bridge})", r.stderr)
        r = self.ww("switch-image", "white-whale:new", env={"WW_TP2_IMAGE": "white-whale:shell"})
        self.assertIn("still resolves to white-whale:shell (environment)", r.stderr)
        bridge.write_text("")
        self.assertNotIn("still resolves", self.ww("switch-image", "white-whale:new").stderr)

    def test_switch_image_creates_deploy_env_and_warns_on_a_missing_tag(self):
        r = self.ww("switch-image", "ghcr.io/x/white-whale:1", env={"MISSING_IMAGES": "ghcr.io/x/white-whale:1"})
        self.assertIn("not present locally", r.stderr)
        self.assertIn("WW_TP2_IMAGE=ghcr.io/x/white-whale:1",
                      (self.repo / "deploy/.env").read_text().splitlines())
        self.assertEqual((self.repo / "deploy/.env").stat().st_mode & 0o777, 0o600)

    def test_rollback_without_history_uses_the_changelog(self):
        (self.repo / "CHANGELOG.md").write_text(
            "| Image | Since |\n|---|---|\n| `white-whale:c` (= `latest`) | x |\n| `white-whale:b` | x |\n"
            "| `ds4-flash-rs:a`, `ds4-flash-rs:a2` | x |\n")
        self.assertEqual(self.ww("rollback", "--dry-run").stdout.strip(), "white-whale:b (from CHANGELOG.md)")
        self.deploy_env("WW_TP2_IMAGE=white-whale:b\n")
        self.assertEqual(self.ww("rollback", "--dry-run").stdout.strip(), "ds4-flash-rs:a (from CHANGELOG.md)")
        self.deploy_env("WW_TP2_IMAGE=ds4-flash-rs:a\n")
        r = self.ww("rollback", check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("oldest image", r.stderr)

    def test_the_real_changelog_parses(self):
        out = subprocess.run([sys.executable, "-I", str(REPO / "tools/ww"), "rollback", "--dry-run"],
                             env={"PATH": os.environ["PATH"], "HOME": str(self.t / "home"),
                                  "WW_TP2_IMAGE": "white-whale:latest", "WW_ENV_FILE": str(self.t / "none")},
                             capture_output=True, text=True)
        if (REPO / "deploy/.env").exists():
            self.skipTest("a local deploy/.env may hold rollback history")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(out.stdout.endswith("(from CHANGELOG.md)\n"), out.stdout)


class Packaging(unittest.TestCase):
    def test_ww_is_an_executable_regular_file(self):
        ww = REPO / "tools" / "ww"
        self.assertFalse(ww.is_symlink())
        self.assertTrue(os.access(ww, os.X_OK))
        self.assertTrue(ww.read_text().startswith("#!/usr/bin/env python3\n"))

    def test_model_cli_is_mentioned_only_in_the_workstation_doc_and_records(self):
        r = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard"], capture_output=True,
                           text=True, check=True)
        records = ("benchmarks/reports/", "benchmarks/results/", "docs/notes/", "benchmarks/experiment-ledger.md")
        # Benchmark fixtures: source files of the workstation's setup repo at a pinned revision (paths, not the tool).
        fixtures = {"tools/placement_bench.py", "benchmarks/pi-edit/tool_gaps.py", "benchmarks/pi-edit/provider.json"}
        allowed = {"docs/workstation.md", "tests/test_ww.py"} | fixtures
        live = []
        for rel in r.stdout.split():
            p = REPO / rel
            if rel.startswith(records) or rel in allowed or not p.is_file():
                continue
            try:
                if "model-cli" in p.read_text():
                    live.append(rel)
            except UnicodeDecodeError:
                continue
        self.assertEqual(live, [])


if __name__ == "__main__":
    unittest.main()
