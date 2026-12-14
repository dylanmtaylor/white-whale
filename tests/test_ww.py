"""CPU tests for tools/ww (docs/operate.md): every subcommand against a fake `docker` on PATH (calls recorded) and,
for status / client, benchmarks/harness/mock_engine.py. Each test runs ww from a scratch copy of the checkout
(compose files, CHANGELOG.md, tools/ww, tools/ww_env.py), so deploy/.env writes never touch this checkout."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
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
    ids = json.loads(os.environ.get("IMAGE_IDS", "{}"))
    if any("RepoTags" in x for x in a):   # `{{.Id}} {{join .RepoTags ","}}`: IMAGE_INFO maps a name to "id tag,tag"
        info = json.loads(os.environ.get("IMAGE_INFO", "{}"))
        if a[-1] in info:
            print(info[a[-1]])
            sys.exit(0)
        sys.exit(1)
    if "{{.Id}}" in a and a[-1] in ids:
        print(ids[a[-1]])
        sys.exit(0)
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
    with open(os.environ["CALLS"] + ".prefix", "a") as f:
        f.write(dict(os.environ).get("WW_HOST_PREFIX_DIR", "<unset>") + "\\n")  # the stub's own read
    import fcntl   # is the GPU job lock held while compose runs (a new open file description conflicts)?
    with open(os.environ["CALLS"] + ".lock", "a") as f:
        if not os.path.exists(os.environ["LOCK_FILE"]):
            f.write("absent\\n")
        else:
            with open(os.environ["LOCK_FILE"], "a") as lk:
                try:
                    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    f.write("free\\n")
                except BlockingIOError:
                    f.write("held\\n")
        f.write(" ".join(sorted(k for k in os.environ if k.startswith("WW_GPU_LOCK"))) + "\\n")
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
                    "tools/ww", "tools/ww_env.py", "tools/ww_env.sh"):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, repo / rel)
        (t / "bin").mkdir()
        docker = t / "bin" / "docker"
        docker.write_text(FAKE_DOCKER.replace("{python}", sys.executable))
        docker.chmod(0o755)
        (t / "home").mkdir()
        # PATH: the fake docker first, the sandbox's deny stubs, then the system (bash and flock for the GPU job lock
        # of `ww up`); WW_GPU_LOCK: a private lock file, never the host's
        self.lock = t / "gpu.lock"
        self.lock.touch()
        self.env = {"PATH": f"{t / 'bin'}:{_sandbox.sandbox_path(os.defpath)}", "HOME": str(t / "home"),
                    "CALLS": str(t / "calls"), "XDG_CACHE_HOME": str(t / "cache"), "LANG": "C.UTF-8",
                    "WW_GPU_LOCK": str(self.lock), "LOCK_FILE": str(self.lock)}

    def tearDown(self):
        self.tmp.cleanup()

    def ww(self, *args, env=None, check=True):
        # sandbox: a scratch copy of tools/ww, PATH = a private bin with a fake docker only, HOME private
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
        bridge.write_text(f"LITELLM_MASTER_KEY={KEY}\nWW_TP2_IMAGE=white-whale:test\n")   # the pin file
        self.deploy_env(f"WW_ENV_FILE={bridge}\nWW_PORT={port}\n")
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
        # no extra setting reaches compose outside sudo (compose's own default is the same directory)
        self.assertEqual((self.t / "calls.prefix").read_text(), "<unset>\n")

    # Ops review pass 2, N3: under sudo, ~ and $HOME are the invoking user's (SUDO_USER), and a bridge that names a
    # missing file refuses the start instead of starting an open server without the bridged settings.
    def test_up_refuses_when_the_bridged_env_file_is_missing(self):
        self.deploy_env(f"WW_ENV_FILE={self.t / 'gone.env'}\n")
        r = self.ww("up", "--no-wait", check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn(f"env file {self.t / 'gone.env'} not found (the WW_ENV_FILE line of", r.stderr)
        self.assertEqual(self.compose_calls(), [])
        self.assertIn("does not exist", self.ww("env").stderr)
        r = self.ww("up", "--no-wait", env={"WW_ENV_FILE": str(self.t / "gone2.env")}, check=False)
        self.assertIn("(WW_ENV_FILE in the environment)", r.stderr)
        self.assertEqual(self.compose_calls(), [])

    def test_sudo_resolves_home_against_the_invoking_user(self):
        import pwd
        me = pwd.getpwuid(os.getuid())
        name = f".ww-test-missing-{os.getpid()}.env"
        self.assertFalse(Path(me.pw_dir, name).exists())
        self.deploy_env(f"WW_ENV_FILE=~/{name}\n")
        sudo = {"HOME": str(self.t / "root-home"), "SUDO_USER": me.pw_name}
        doc = json.loads(self.ww("env", "--json", env=sudo).stdout)
        self.assertEqual(doc["WW_ENV_FILE"], f"{me.pw_dir}/{name}")
        self.assertEqual(doc["settings"]["WW_HOST_PREFIX_DIR"]["value"], f"{me.pw_dir}/.cache/ds4-flash-rs/prefix")
        r = self.ww("up", "--no-wait", env=sudo, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn(f"env file {me.pw_dir}/{name} not found", r.stderr)
        self.assertEqual(self.compose_calls(), [])
        self.assertFalse((self.t / "root-home").exists())
        # SUDO_USER=root (a root shell) and no SUDO_USER: HOME as before
        for env in ({"SUDO_USER": "root"}, {}):
            doc = json.loads(self.ww("env", "--json", env=env).stdout)
            self.assertEqual(doc["WW_ENV_FILE"], f"{self.t / 'home'}/{name}")
        # compose up gets the tier ww resolved: compose's own ${HOME} default would be root's home under sudo
        probe = ("import importlib.machinery as m, importlib.util as u, json, pathlib, sys\n"
                 "spec = u.spec_from_loader('ww_cli', m.SourceFileLoader('ww_cli', sys.argv[1]))\n"
                 "ww = u.module_from_spec(spec); spec.loader.exec_module(ww)\n"
                 "print(json.dumps(ww.compose_overrides(pathlib.Path('/p'))))\n")
        for extra, want in ((sudo, {"WW_HOST_PREFIX_DIR": "/p"}), ({"HOME": me.pw_dir}, {}),
                            (sudo | {"WW_HOST_PREFIX_DIR": "/q"}, {})):
            # sandbox: a scratch copy of tools/ww, read-only probe in a private environment
            r = subprocess.run([sys.executable, "-I", "-c", probe, str(self.repo / "tools" / "ww")],
                               env=self.env | extra, capture_output=True, text=True)
            self.assertEqual(json.loads(r.stdout or "null"), want, (extra, r.stderr))
        # the shell side (tools/ww_env.sh ww_env_files, used by lib.sh and build-image.sh) agrees
        shutil.copy2(REPO / "tools/ww_env.sh", self.repo / "tools/ww_env.sh")
        r = subprocess.run(["bash", "-c", f'source "{self.repo}/tools/ww_env.sh"; ww_env_files'],
                           env=self.env | sudo | {"PATH": os.environ["PATH"]}, capture_output=True, text=True)
        self.assertEqual(r.stdout.splitlines(), [f"{me.pw_dir}/{name}", str(self.repo / "deploy/.env")], r.stderr)

    # Ops review M9: the container runs as WW_RUN_UID:WW_RUN_GID and the engine fails its boot on a prefix tier it
    # cannot write, so `ww up` creates the tier for the run ids (chown as root) or warns when they cannot write it.
    def test_up_prefix_tier_for_the_caller_needs_no_warning(self):
        self.deploy_env(f"WW_TP2_IMAGE=white-whale:test\nWW_RUN_UID={os.getuid()}\nWW_RUN_GID={os.getgid()}\n")
        r = self.ww("up", "--no-wait")
        self.assertIn("created the prefix tier directory", r.stderr)
        self.assertNotIn("warning", r.stderr)

    def test_up_warns_when_the_run_uid_cannot_write_the_prefix_tier(self):
        if os.geteuid() == 0:
            self.skipTest("SKIPPED: as root ww chowns the tier to the run ids instead of warning")
        other = os.getuid() + 1
        self.deploy_env(f"WW_TP2_IMAGE=white-whale:test\nWW_RUN_UID={other}\nWW_RUN_GID={other}\n")
        r = self.ww("up", "--no-wait")
        self.assertIn(f"the container runs as {other}:{other} (WW_RUN_UID:WW_RUN_GID), which cannot write", r.stderr)
        self.assertIn(f"sudo chown {other}:{other}", r.stderr)
        self.assertIn(f"WW_RUN_UID={os.getuid()}", r.stderr)
        self.assertEqual(len(self.compose_calls()), 1)  # a warning, not a refusal: the engine reports the failure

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

    # Ops review pass 8, W4 (probe_ww_up.py): `ww up`, the manual restore every harness failure names, used to start
    # production beside a running harness engine; it now refuses (exit 75) unless --force, and holds the GPU job lock
    # (the harness's reentrant rule) while compose runs
    def test_up_refuses_beside_a_running_harness_engine_unless_forced(self):
        r = self.ww("up", "--no-wait", "--no-env-file", env={"RUNNING": "white-whale-bench"}, check=False)
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn("the harness engine white-whale-bench is running", r.stderr)
        self.assertIn("docker compose -p white-whale-bench down", r.stderr)
        self.assertEqual(self.compose_calls(), [])
        self.assertIn(["ps", "-q", "-f", "name=^white-whale-bench$"], self.calls())
        r = self.ww("up", "--no-wait", "--no-env-file", "--force", env={"RUNNING": "white-whale-bench"})
        self.assertEqual(len(self.compose_calls()), 1, r.stderr)
        self.assertEqual((self.t / "calls.lock").read_text(), "free\n\n")   # --force: no lock either

    def test_up_holds_the_gpu_job_lock_while_compose_runs(self):
        self.ww("up", "--no-wait", "--no-env-file")
        # held during compose; neither lock name reaches compose
        self.assertEqual((self.t / "calls.lock").read_text(), "held\n\n")
        self.assertRegex(self.lock.read_text(), r"^pid=\d+ comm=bash ")
        # no lock file: nobody holds it, none is created
        self.lock.unlink()
        self.ww("up", "--no-wait", "--no-env-file")
        self.assertFalse(self.lock.exists())
        self.assertEqual(len(self.compose_calls()), 2)

    def test_up_refuses_while_another_gpu_job_holds_the_lock(self):
        holder = subprocess.Popen(["bash", "-c", 'source "$1"; ww_gpu_lock "$2" || exit 1; echo held; exec sleep 120',
                                   "holder", str(REPO / "tools" / "ww_env.sh"), str(self.lock)],
                                  env=self.env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.stdout.close)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        r = self.ww("up", "--no-wait", "--no-env-file", check=False)
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn(f"held by pid {holder.pid} (sleep)", r.stderr)
        self.assertIn("production was not started", r.stderr)
        self.assertEqual(self.compose_calls(), [])
        # a harness restore: the driver holds the lock and runs `ww up` as its descendant (reentrant)
        holder.kill()
        # sandbox: the scratch copy of tools/ww, the fake docker first on PATH, a private lock file
        r = subprocess.run(["bash", "-c", 'source "$1"; ww_gpu_lock "$2" || exit 9; shift 2; "$@"', "drv",
                            str(REPO / "tools" / "ww_env.sh"), str(self.lock), sys.executable, "-I",
                            str(self.repo / "tools" / "ww"), "up", "--no-wait", "--no-env-file"],
                           env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.compose_calls()), 1)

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

    def test_the_image_resolves_from_the_shell_then_the_pin_file_then_latest(self):
        # ops review pass 4, S2: one pin file (the bridge when there is one, else deploy/.env)
        def image(env=None):
            doc = json.loads(self.ww("env", "--json", env=env).stdout)
            return doc["settings"]["WW_TP2_IMAGE"], doc["pin_file"]
        deploy = str(self.repo / "deploy/.env")
        self.assertEqual(image(), ({"value": "white-whale:latest", "source": "default"}, deploy))
        self.deploy_env("WW_TP2_IMAGE=white-whale:a\n")
        self.assertEqual(image(), ({"value": "white-whale:a", "source": deploy}, deploy))
        self.assertEqual(image({"WW_TP2_IMAGE": "img:shell"})[0], {"value": "img:shell", "source": "environment"})
        bridge = self.t / "bridge.env"
        bridge.write_text("WW_TP2_IMAGE=white-whale:b\n")
        self.deploy_env(f"WW_ENV_FILE={bridge}\n")
        self.assertEqual(image(), ({"value": "white-whale:b", "source": str(bridge)}, str(bridge)))
        self.assertEqual(image({"WW_TP2_IMAGE": "img:shell"})[0], {"value": "img:shell", "source": "environment"})
        bridge.write_text("WW_PORT=9001\n")
        self.assertEqual(image(), ({"value": "white-whale:latest", "source": "default"}, str(bridge)))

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
    # Pin rule (ops review pass 4, S2): WW_TP2_IMAGE lives in ONE file, the pin file: the bridged env file when
    # deploy/.env bridges one (WW_ENV_FILE), else deploy/.env. switch-image / unpin / rollback rewrite it atomically.
    def test_switch_image_then_rollback_from_history(self):
        self.deploy_env("WW_PORT=8001\nWW_TP2_IMAGE=white-whale:old\n")
        env_file = self.repo / "deploy/.env"
        env_file.chmod(0o640)
        inode = env_file.stat().st_ino
        r = self.ww("switch-image", "white-whale:new")
        self.assertIn(f"WW_TP2_IMAGE=white-whale:new in {env_file} (was white-whale:old)", r.stdout)
        text = env_file.read_text()
        self.assertIn("WW_TP2_IMAGE=white-whale:new\n", text)
        self.assertIn("# ww: previous WW_TP2_IMAGE=white-whale:old", text)
        self.assertIn("WW_PORT=8001", text)
        self.assertEqual(text.count("WW_TP2_IMAGE="), 2)   # the pin and the history line
        self.assertNotEqual(env_file.stat().st_ino, inode)   # temp file + rename
        self.assertEqual(env_file.stat().st_mode & 0o777, 0o640)   # mode kept
        self.assertEqual(sorted(p.name for p in env_file.parent.iterdir()), [".env", "bundled-cuda.env", "profiles"])
        self.assertEqual(self.ww("rollback", "--dry-run").stdout.strip(),
                         f"white-whale:old (from {env_file} history)")
        self.ww("rollback")
        text = env_file.read_text()
        self.assertIn("WW_TP2_IMAGE=white-whale:old\n", text)
        self.assertNotIn("# ww: previous", text)
        self.assertEqual(text.count("WW_TP2_IMAGE="), 1)

    def test_latest_and_unpin_remove_the_pin(self):
        self.deploy_env("WW_PORT=8001\nWW_TP2_IMAGE=white-whale:old\n")
        env_file = self.repo / "deploy/.env"
        for args in (("switch-image", "latest"), ("unpin",), ("switch-image", "white-whale:latest")):
            with self.subTest(args=args):
                r = self.ww(*args)
                self.assertIn(f"WW_TP2_IMAGE removed from {env_file}", r.stdout)
                self.assertIn("production follows white-whale:latest", r.stdout)
                self.assertNotRegex(env_file.read_text(), r"(?m)^WW_TP2_IMAGE=")
                s = json.loads(self.ww("env", "--json").stdout)["settings"]["WW_TP2_IMAGE"]
                self.assertEqual(s, {"value": "white-whale:latest", "source": "default"})
        # the first removal recorded the old pin: rollback goes back to it after the later no-op removals' lines
        self.ww("rollback")
        self.ww("rollback")
        self.ww("rollback")
        self.assertIn("WW_TP2_IMAGE=white-whale:old\n", env_file.read_text())

    def test_the_bridged_file_is_the_pin_file(self):
        target = self.t / "models" / "real.env"
        target.parent.mkdir()
        target.write_text(f"LITELLM_MASTER_KEY={KEY}\nWW_THINK_STYLE=none\n")
        target.chmod(0o600)
        bridge = self.t / "bridge.env"
        bridge.symlink_to(target)   # a symlinked env file stays a symlink
        deploy = f"WW_ENV_FILE={bridge}\nWW_DEFAULT_MAX_TOKENS=65536\n"
        self.deploy_env(deploy)
        r = self.ww("switch-image", "white-whale:new")
        self.assertIn(f"WW_TP2_IMAGE=white-whale:new in {target} (was white-whale:latest)", r.stdout)
        self.assertEqual((self.repo / "deploy/.env").read_text(), deploy)   # never carries the pin
        self.assertTrue(bridge.is_symlink())
        lines = target.read_text().splitlines()
        self.assertEqual(lines[:2], [f"LITELLM_MASTER_KEY={KEY}", "WW_THINK_STYLE=none"])
        self.assertEqual(lines[-1], "WW_TP2_IMAGE=white-whale:new")
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(KEY, r.stdout + r.stderr)
        doc = json.loads(self.ww("env", "--json").stdout)
        self.assertEqual(doc["settings"]["WW_TP2_IMAGE"], {"value": "white-whale:new", "source": str(bridge)})
        self.assertEqual(doc["pin_file"], str(bridge))
        status = self.ww("status", env={"WW_BASE": f"http://127.0.0.1:{free_port()}"}, check=False)
        self.assertIn(f"pin        white-whale:new from {bridge}", status.stdout)
        self.assertNotIn(KEY, status.stdout + status.stderr)
        # the shell still wins over the pin file: said so
        r = self.ww("switch-image", "white-whale:new2", env={"WW_TP2_IMAGE": "white-whale:shell"})
        self.assertIn("WW_TP2_IMAGE=white-whale:shell in the shell environment overrides", r.stderr)
        # back to following latest: the line goes from the bridged file
        r = self.ww("switch-image", "latest")
        self.assertIn(f"WW_TP2_IMAGE removed from {target}", r.stdout)
        self.assertNotRegex(target.read_text(), r"(?m)^WW_TP2_IMAGE=")
        self.assertIn(f"LITELLM_MASTER_KEY={KEY}\n", target.read_text())
        status = self.ww("status", env={"WW_BASE": f"http://127.0.0.1:{free_port()}"}, check=False)
        self.assertIn("pin        none: follows white-whale:latest", status.stdout)

    def test_a_shell_bridge_is_the_pin_file(self):
        bridge = self.t / "shell.env"
        bridge.write_text("WW_PORT=9001\n")
        self.ww("switch-image", "white-whale:new", env={"WW_ENV_FILE": str(bridge)})
        self.assertIn("WW_TP2_IMAGE=white-whale:new\n", bridge.read_text())
        self.assertFalse((self.repo / "deploy/.env").exists())

    def test_refusals_change_nothing(self):
        bridge = self.t / "bridge.env"
        content = f"LITELLM_MASTER_KEY={KEY}\n# ww: previous WW_TP2_IMAGE=white-whale:older (x)\nWW_TP2_IMAGE=white-whale:old\n"
        bridge.write_text(content)
        self.deploy_env(f"WW_ENV_FILE={bridge}\n")
        deploy = (self.repo / "deploy/.env").read_text()

        def refused(fragment, *args):
            r = self.ww(*(args or ("switch-image", "white-whale:new")), check=False)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn(fragment, r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertNotIn(KEY, r.stdout + r.stderr)
            self.assertEqual((self.repo / "deploy/.env").read_text(), deploy)

        # a read-only bridged file
        bridge.chmod(0o400)
        refused("is read-only for this user")
        refused("is read-only for this user", "rollback")
        self.assertEqual(bridge.read_text(), content)
        bridge.chmod(0o600)
        # a directory where no temp file can be created
        d = self.t / "ro"
        d.mkdir()
        inside = d / "bridge.env"
        inside.write_text("WW_TP2_IMAGE=white-whale:old\n")
        self.deploy_env(f"WW_ENV_FILE={inside}\n")
        deploy = (self.repo / "deploy/.env").read_text()
        d.chmod(0o500)
        try:
            refused("cannot create a file in")
            self.assertEqual(inside.read_text(), "WW_TP2_IMAGE=white-whale:old\n")
        finally:
            d.chmod(0o700)
        # a missing bridged file is not created
        self.deploy_env(f"WW_ENV_FILE={self.t / 'gone.env'}\n")
        deploy = (self.repo / "deploy/.env").read_text()
        refused("does not exist (WW_ENV_FILE)")
        self.assertFalse((self.t / "gone.env").exists())
        # a root-owned file (a symlink to one: the real file is checked)
        if os.geteuid() != 0 and Path("/etc/passwd").stat().st_uid == 0:
            link = self.t / "root.env"
            link.symlink_to("/etc/passwd")
            self.deploy_env(f"WW_ENV_FILE={link}\n")
            deploy = (self.repo / "deploy/.env").read_text()
            refused("is owned by root")

    def test_a_pin_in_both_files_is_refused_until_deploy_env_drops_it(self):
        bridge = self.t / "bridge.env"
        bridge.write_text(f"LITELLM_MASTER_KEY={KEY}\nWW_TP2_IMAGE=white-whale:bridged\n")
        self.deploy_env(f"WW_ENV_FILE={bridge}\nWW_TP2_IMAGE=white-whale:old\n")
        before = (bridge.read_text(), (self.repo / "deploy/.env").read_text())
        for args in (("up", "--no-wait"), ("env",), ("switch-image", "white-whale:new"), ("unpin",),
                     ("rollback", "--dry-run")):
            with self.subTest(args=args):
                r = self.ww(*args, check=False)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                err = r.stderr.strip().splitlines()
                self.assertEqual(len(err), 1, r.stderr)   # one line, with the fix
                self.assertIn(f"WW_TP2_IMAGE is in {self.repo / 'deploy/.env'} (white-whale:old), but deploy/.env "
                              f"bridges {bridge}, which holds the image pin (white-whale:bridged): delete the "
                              "WW_TP2_IMAGE line", err[0])
                self.assertEqual((bridge.read_text(), (self.repo / "deploy/.env").read_text()), before)
                self.assertNotIn(KEY, r.stdout + r.stderr)
        self.assertEqual(self.compose_calls(), [])
        status = self.ww("status", env={"WW_BASE": f"http://127.0.0.1:{free_port()}"}, check=False)
        self.assertIn("pin        CONFLICT: WW_TP2_IMAGE is in", status.stdout)
        # a pin only in deploy/.env next to a bridge is misplaced too
        bridge.write_text(f"LITELLM_MASTER_KEY={KEY}\n")
        self.assertIn("which holds the image pin (none)", self.ww("env", check=False).stderr)
        # the documented fix: drop the line, then pin through ww
        self.deploy_env(f"WW_ENV_FILE={bridge}\n")
        self.ww("switch-image", "white-whale:old")
        self.assertEqual(json.loads(self.ww("env", "--json").stdout)["settings"]["WW_TP2_IMAGE"],
                         {"value": "white-whale:old", "source": str(bridge)})
        # a bridge set in the shell: compose never reads deploy/.env, so its line is no conflict
        self.deploy_env(f"WW_ENV_FILE={bridge}\nWW_TP2_IMAGE=white-whale:x\n")
        self.ww("env", env={"WW_ENV_FILE": str(bridge)})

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

    # Ops review pass 6, U4 and pass 7, V4: every move of white-whale:latest (`deploy/build-image.sh promote`, a
    # LATEST=1 build) first tags the image it names white-whale:previous; while production follows latest, rollback
    # reads that tag before the pin file's history and the CHANGELOG guess.
    PREVIOUS_HOW = "white-whale:previous: the image production ran before the last move of white-whale:latest"

    def scenario(self, previous="sha256:aaa white-whale:aaa,white-whale:previous", latest="sha256:ccc"):
        # probe_rb.py: CHANGELOG rows aaa (= latest) and bbb; production ran aaa; ccc was promoted before its row landed
        (self.repo / "CHANGELOG.md").write_text(
            "| Image | Since |\n|---|---|\n| `white-whale:aaa` (= `latest`) | x |\n| `white-whale:bbb` | x |\n")
        env = {"IMAGE_IDS": json.dumps({"white-whale:latest": latest})}
        if previous:
            env["IMAGE_INFO"] = json.dumps({"white-whale:previous": previous})
        return env

    def test_rollback_after_a_move_of_latest_goes_back_to_the_image_it_replaced(self):
        # without the tag: the CHANGELOG guess, one image too far back (the finding)
        env = self.scenario(previous=None)
        self.assertEqual(self.ww("rollback", "--dry-run", env=env).stdout.strip(), "white-whale:bbb (from CHANGELOG.md)")
        env = self.scenario()
        r = self.ww("rollback", "--dry-run", env=env)
        self.assertEqual(r.stdout.strip(), f"white-whale:aaa (from {self.PREVIOUS_HOW})")
        r = self.ww("rollback", env=env)
        self.assertIn("WW_TP2_IMAGE=white-whale:aaa", r.stdout)
        self.assertIn("from white-whale:previous", r.stdout)
        self.assertIn("WW_TP2_IMAGE=white-whale:aaa\n", (self.repo / "deploy/.env").read_text())
        # a stable tag of the image, never a moving tag; white-whale:<sha> first
        self.deploy_env("")   # following latest again
        env = self.scenario(previous="sha256:aaa ds4-flash-rs:ww-env-latest,white-whale:previous,ds4-flash-rs:old,white-whale:aaa")
        self.assertEqual(self.ww("rollback", "--dry-run", env=env).stdout.strip(), f"white-whale:aaa (from {self.PREVIOUS_HOW})")
        env = self.scenario(previous="sha256:aaa white-whale:previous,ds4-flash-rs:old")
        self.assertEqual(self.ww("rollback", "--dry-run", env=env).stdout.strip(), f"ds4-flash-rs:old (from {self.PREVIOUS_HOW})")

    def test_a_stale_or_pinned_previous_tag_is_ignored(self):
        # a rebuild that changed nothing: white-whale:previous names the image latest names
        env = self.scenario(previous="sha256:ccc white-whale:ccc,white-whale:previous")
        r = self.ww("rollback", "--dry-run", env=env)
        self.assertEqual(r.stdout.strip(), "white-whale:bbb (from CHANGELOG.md)")
        self.assertIn("names the same image as white-whale:latest", r.stderr)
        # a pin: production follows the pin, not latest; the tag does not apply
        env = self.scenario()
        self.deploy_env("WW_TP2_IMAGE=white-whale:aaa\n")
        self.assertEqual(self.ww("rollback", "--dry-run", env=env).stdout.strip(),
                         "white-whale:bbb (from CHANGELOG.md)")

    def test_following_latest_the_previous_tag_comes_before_pin_history(self):
        # one source per state: pinned reads the pin file's history; following latest reads white-whale:previous
        # (an unpin after the move still leaves its history line for a later, pinned rollback)
        env = self.scenario()
        self.deploy_env("# ww: previous WW_TP2_IMAGE=white-whale:p (2026-12-13T11:00:00Z)\n")
        self.assertEqual(self.ww("rollback", "--dry-run", env=env).stdout.strip(), f"white-whale:aaa (from {self.PREVIOUS_HOW})")
        # no previous tag: the history
        env = self.scenario(previous=None)
        self.assertEqual(self.ww("rollback", "--dry-run", env=env).stdout.strip(),
                         f"white-whale:p (from {self.repo / 'deploy/.env'} history)")

    def test_a_previous_image_without_a_stable_tag_asks_for_one(self):
        env = self.scenario(previous="sha256:aaa white-whale:previous")
        r = self.ww("rollback", "--dry-run", env=env, check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("has no other tag", r.stderr)
        self.assertIn("docker tag white-whale:previous white-whale:<name>", r.stderr)

    def test_the_real_changelog_parses(self):
        # sandbox: rollback --dry-run prints the target and changes nothing; the fake docker has no previous tag
        out = subprocess.run([sys.executable, "-I", str(REPO / "tools/ww"), "rollback", "--dry-run"],
                             env={"PATH": str(self.t / "bin"), "HOME": str(self.t / "home"), "CALLS": str(self.t / "calls"),
                                  "WW_TP2_IMAGE": "white-whale:latest", "WW_ENV_FILE": str(self.t / "none")},
                             capture_output=True, text=True)
        if (REPO / "deploy/.env").exists():
            self.skipTest("a local deploy/.env may hold rollback history")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(out.stdout.endswith("(from CHANGELOG.md)\n"), out.stdout)


class BuildImage(unittest.TestCase):
    """deploy/build-image.sh DRY_RUN=1 (prints the commands). The tag rule (ops review pass 4, S1): only LATEST=1
    moves white-whale:latest; a default build is white-whale:<sha>, never the pinned name (ops review M10)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.t = Path(self.tmp.name)
        repo = self.repo = t / "repo"
        for rel in ("deploy/build-image.sh", "tools/ww_env.sh"):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, repo / rel)
        (repo / ".gitignore").write_text("deploy/.env\n")
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "t"], check=True)
        self.sha = subprocess.run(git[:3] + ["rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        kernel = t / "recipe" / "kernels" / "xmoe_do_i8" / "dof_gemm.cu"
        kernel.parent.mkdir(parents=True)
        kernel.write_text("")
        # a private fake docker first on PATH (tests/_sandbox.py deny stubs behind it): `image inspect` only, honouring
        # the format. white-whale:latest names sha256:aaa111 (tags: the two moving ones and white-whale:aaa) unless
        # NO_LATEST; LATEST_ID overrides its id; MISSING fails every inspect; every other image is sha256:0123abcd with
        # revision 89abcdef0123
        bin_ = t / "bbin"
        bin_.mkdir()
        docker = bin_ / "docker"
        docker.write_text(f'#!/bin/bash\necho "docker $*" >> {t}/pcalls\n'
                          'case "$1 $2" in "image inspect") [ -n "$MISSING" ] && exit 1\n'
                          '  fmt=$4; name=${@: -1}\n'
                          '  case $name in white-whale:latest) [ -n "$NO_LATEST" ] && exit 1\n'
                          '    id=${LATEST_ID:-sha256:aaa111}; tags="white-whale:latest,ds4-flash-rs:ww-env-latest,white-whale:aaa"; rev="" ;;\n'
                          '  *) id=sha256:0123abcd; tags=$name; rev=89abcdef0123 ;; esac\n'
                          '  case $fmt in *RepoTags*) echo "$id $tags" ;; *revision*) echo "$id $rev" ;; *) echo "$id" ;; esac\n'
                          '  exit 0 ;; esac\nexit 0\n')
        docker.chmod(0o755)
        self.env = _sandbox.env() | {
            "DRY_RUN": "1", "WW_RECIPE_DIR": str(t / "recipe")}
        self.env["PATH"] = f"{bin_}:{self.env['PATH']}"
        self.env.pop("LATEST", None)
        self.env.pop("FORCE", None)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, *args, deploy_env=None, env=None):
        if deploy_env is not None:
            (self.repo / "deploy" / ".env").write_text(deploy_env)
        # sandbox: a scratch checkout copy, DRY_RUN=1 under WW_TEST_SANDBOX=1
        return subprocess.run(["bash", str(self.repo / "deploy" / "build-image.sh"), "source", *args],
                              env=self.env | (env or {}), capture_output=True, text=True, timeout=60)

    def tags(self, r):
        """Every name the run gives the build: its -t names, then the moving tags move_latest moves after it."""
        (line,) = [l for l in r.stdout.splitlines() if l.startswith("+ docker build")]
        words = line.split()
        out = [words[i + 1] for i, w in enumerate(words) if w == "-t"]
        return out + [l.split()[-1] for l in r.stdout.splitlines()
                      if l.startswith("+ docker tag ") and l.split()[-1] in self.MOVING]

    # Tag rule (ops review pass 4, S1): white-whale:latest and its alias move ONLY with LATEST=1. No clean-checkout,
    # production-checkout or FORCE condition; a dirty checkout only warns; a pin is named, never a reason.
    MOVING = ["white-whale:latest", "ds4-flash-rs:ww-env-latest"]

    def test_without_latest_1_the_build_gets_its_sha_only(self):
        only = [f"white-whale:{self.sha}"]
        for deploy_env, env in (("", {}), ("WW_TP2_IMAGE=white-whale:latest\n", {}), (None, {"FORCE": "1"}),
                                ("", {"WW_PROD_REPO": str(self.t)}), ("", {"LATEST": "0"})):
            with self.subTest(deploy_env=deploy_env, env=env):
                if deploy_env is None:
                    (self.repo / "deploy" / ".env").unlink(missing_ok=True)
                r = self.build(deploy_env=deploy_env, env=env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.tags(r), only)
                self.assertIn("white-whale:latest not moved (only LATEST=1 moves it)", r.stderr)
                self.assertIn("`LATEST=1 deploy/build-image.sh source` (production follows white-whale:latest)",
                              r.stderr)
                self.assertIn(f"`tools/ww switch-image white-whale:{self.sha}` (pins it)", r.stderr)
                self.assertNotIn("warning", r.stderr)
        # an explicit TAG: only that name
        self.assertEqual(self.tags(self.build("white-whale:cand")), ["white-whale:cand"])

    def test_latest_1_moves_the_moving_tags_from_any_checkout(self):
        r = self.build(env={"LATEST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.tags(r), [f"white-whale:{self.sha}"] + self.MOVING)
        self.assertNotIn("not moved", r.stderr)
        self.assertEqual(self.tags(self.build("white-whale:cand", env={"LATEST": "1"})),
                         ["white-whale:cand"] + self.MOVING)
        (self.repo / "deploy" / ".env").unlink(missing_ok=True)   # a linked worktree (no deploy/.env)
        self.assertEqual(self.tags(self.build(env={"LATEST": "1"})), [f"white-whale:{self.sha}"] + self.MOVING)
        r = self.build(env={"LATEST": "yes"})
        self.assertEqual(r.returncode, 1)
        self.assertIn("LATEST=yes is not a value", r.stderr)
        self.assertNotIn("docker build", r.stdout)

    def docker_lines(self, r):
        return [l for l in r.stdout.splitlines() if l.startswith("+ docker")]

    # Ops review pass 7, V4 and pass 8, W1: a LATEST=1 build moves white-whale:latest too, so it keeps the image
    # production runs as white-whale:previous (the one record, host-wide; `tools/ww rollback` reads it), only after
    # the build succeeded, right before the moving tags move
    def test_a_latest_1_build_keeps_the_previous_image_after_the_build(self):
        for mode in ("source", "host"):
            with self.subTest(mode=mode):
                env = {"LATEST": "1"}
                if mode == "host":
                    env["WW_FLASHINFER_DIR"] = str(self.t)
                (self.t / "pcalls").unlink(missing_ok=True)
                r = subprocess.run(["bash", str(self.repo / "deploy" / "build-image.sh"), mode],   # sandbox: DRY_RUN=1, fake docker
                                   env=self.env | env, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                lines = self.docker_lines(r)
                self.assertTrue(lines[0].startswith("+ docker build"), lines)
                self.assertEqual(lines[1:], ["+ docker tag sha256:aaa111 white-whale:previous",   # by id
                                             f"+ docker tag white-whale:{self.sha} white-whale:latest",
                                             f"+ docker tag white-whale:{self.sha} ds4-flash-rs:ww-env-latest"])
                self.assertIn("white-whale:previous now names the image production runs (white-whale:latest, id aaa111)",
                              r.stderr)
                self.assertIn("`tools/ww rollback` goes back to it", r.stderr)
        # no white-whale:latest yet: nothing to keep, the build still runs and moves the moving tags
        r = self.build(env={"LATEST": "1", "NO_LATEST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self.docker_lines(r)), 3, r.stdout)
        self.assertNotIn("white-whale:previous", r.stdout)
        self.assertIn("white-whale:latest (the image production runs) is not present locally: white-whale:previous "
                      "unchanged", r.stderr)
        # without LATEST=1 nothing moves, so nothing is kept (and docker is never asked)
        (self.t / "pcalls").unlink(missing_ok=True)
        r = self.build()
        self.assertEqual(len(self.docker_lines(r)), 1, r.stdout)
        self.assertNotIn("white-whale:previous", r.stdout + r.stderr)
        self.assertFalse((self.t / "pcalls").exists())

    def test_a_dirty_checkout_only_warns_and_names_the_paths(self):
        # S1: session results are untracked in the production checkout during every session
        results = self.repo / "benchmarks" / "results" / "agents" / "session-zz"
        results.mkdir(parents=True)
        (results / "run.log").write_text("x\n")
        (self.repo / "native").mkdir()
        (self.repo / "native" / "new.cu").write_text("// untracked kernel\n")
        (self.repo / "tools" / "ww_env.sh").write_text((self.repo / "tools" / "ww_env.sh").read_text() + "\n# edit\n")
        r = self.build(deploy_env="")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.tags(r), [f"white-whale:{self.sha}"])
        (warning,) = [l for l in r.stderr.splitlines() if "warning" in l]
        for path in ("benchmarks/", "native/", "tools/ww_env.sh"):
            self.assertIn(path, warning)
        r = self.build(env={"LATEST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.tags(r), [f"white-whale:{self.sha}"] + self.MOVING)
        self.assertIn("warning: uncommitted changes or untracked files", r.stderr)
        # rebuilding a pinned name from a dirty checkout: the operator named it, so it is built
        sel = f"white-whale:{self.sha}x"
        r = self.build(sel, deploy_env=f"WW_TP2_IMAGE={sel}\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.tags(r), [sel])

    def test_a_pin_is_named_but_decides_nothing(self):
        bridge = self.t / "bridge.env"
        bridge.write_text("WW_TP2_IMAGE=white-whale:bridged\n")
        for deploy_env, pin in (("WW_TP2_IMAGE=white-whale:bccab1e8\n", "white-whale:bccab1e8"),
                                (f"WW_ENV_FILE={bridge}\n", "white-whale:bridged")):
            with self.subTest(pin=pin):
                r = self.build(deploy_env=deploy_env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.tags(r), [f"white-whale:{self.sha}"])
                self.assertIn(f"production is pinned to {pin} (WW_TP2_IMAGE) and follows white-whale:latest only "
                              "after `tools/ww switch-image latest`", r.stderr)
                r = self.build(env={"LATEST": "1"})
                self.assertEqual(self.tags(r), [f"white-whale:{self.sha}"] + self.MOVING)
                self.assertIn(f"white-whale:latest moved; production is pinned to {pin}", r.stderr)
        r = self.build(env={"WW_TP2_IMAGE": "x:y"})   # the shell environment too
        self.assertEqual(self.tags(r), [f"white-whale:{self.sha}"])
        self.assertIn("pinned to x:y", r.stderr)

    # Ops review pass 5, T2: the roll promotes the image a session tested (a retag, nothing is built)
    def promote(self, image, env=None, repo=None):
        e = self.env | {"LATEST": "1"} | (env or {})
        # sandbox: a scratch checkout copy, the private fake docker of setUp, DRY_RUN=1 under WW_TEST_SANDBOX=1
        return subprocess.run(["bash", str((repo or self.repo) / "deploy" / "build-image.sh"), "promote", image],
                              env=e, capture_output=True, text=True, timeout=60)

    def pcalls(self):
        p = self.t / "pcalls"
        return p.read_text().splitlines() if p.exists() else []

    def test_promote_retags_an_existing_image_only(self):
        r = self.promote("white-whale:abc1234")
        self.assertEqual(r.returncode, 0, r.stderr)
        tags = [l for l in r.stdout.splitlines() if l.startswith("+ docker")]
        # by image id (pass 8, W1): the image production runs first, then the tested image resolved once
        self.assertEqual(tags, ["+ docker tag sha256:aaa111 white-whale:previous",
                                "+ docker tag sha256:0123abcd white-whale:latest",
                                "+ docker tag sha256:0123abcd ds4-flash-rs:ww-env-latest"])
        self.assertIn("revision 89abcdef0123", r.stdout)
        self.assertNotIn("docker build", r.stdout + r.stderr)
        self.assertNotIn("cargo", r.stdout)
        self.assertIn("tools/ww down && tools/ww up", r.stderr)
        # the tested image, then the image white-whale:latest names now (kept as white-whale:previous)
        self.assertEqual([c.split()[:3] for c in self.pcalls()], [["docker", "image", "inspect"]] * 2)
        self.assertEqual(self.pcalls()[1].split()[-1], "white-whale:latest")
        # a pin is named (production follows white-whale:latest only once unpinned)
        r = self.promote("white-whale:abc1234", env={"WW_TP2_IMAGE": "white-whale:old"})
        self.assertIn("production is pinned to white-whale:old (WW_TP2_IMAGE): production follows the pin, not latest",
                      r.stderr)

    # Ops review pass 6, U4 and pass 7, V4: promote keeps the image it replaces as white-whale:previous (the one record,
    # a host-wide docker tag read by tools/ww rollback); the file record deploy/.previous-latest is gone
    def test_promote_keeps_the_image_it_replaces_as_white_whale_previous(self):
        r = self.promote("white-whale:ccc")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.docker_lines(r)[0], "+ docker tag sha256:aaa111 white-whale:previous")
        self.assertIn("white-whale:previous now names the image production runs (white-whale:latest, id aaa111)", r.stderr)
        # production runs the promoted image already: nothing to keep
        r = self.promote("white-whale:ccc", env={"LATEST_ID": "sha256:0123abcd"})
        self.assertNotIn("white-whale:previous", r.stdout)
        self.assertIn("production already runs that image (white-whale:latest): white-whale:previous unchanged", r.stderr)
        # no white-whale:latest yet
        r = self.promote("white-whale:ccc", env={"NO_LATEST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("white-whale:previous", r.stdout)
        self.assertIn("is not present locally: white-whale:previous unchanged", r.stderr)
        # one mechanism: no file record anywhere
        for rel in ("deploy/build-image.sh", "tools/ww", ".gitignore", "docs/operate.md", "AGENTS.md"):
            self.assertNotIn(".previous-latest", (REPO / rel).read_text(), rel)

    def test_promote_warns_outside_the_production_checkout(self):
        # pass 7, V4: the pin check reads the invoking checkout's env files, so a worktree or a checkout without
        # deploy/.env can miss the production pin; the tags themselves move host-wide
        r = self.promote("white-whale:ccc")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("warning: this is not the production checkout (no deploy/.env)", r.stderr)
        (self.repo / "deploy" / ".env").write_text("WW_PORT=8001\n")
        r = self.promote("white-whale:ccc")
        self.assertNotIn("warning", r.stderr)
        # a linked worktree of the checkout, even with a deploy/.env of its own
        wt = self.t / "wt"
        subprocess.run(["git", "-C", str(self.repo), "worktree", "add", "-q", str(wt)], check=True,
                       capture_output=True)
        (wt / "deploy" / ".env").write_text("WW_PORT=8001\n")
        r = self.promote("white-whale:ccc", repo=wt)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("warning: this is a linked worktree, not the production checkout", r.stderr)
        self.assertIn("+ docker tag sha256:0123abcd white-whale:latest", r.stdout)

    def test_promote_refusals(self):
        for image, env, rc, msg in (
                ("white-whale:abc1234", {"LATEST": ""}, 1, "run it with LATEST=1"),
                ("white-whale:gone", {"MISSING": "1"}, 1, "image white-whale:gone is not present locally"),
                ("white-whale:latest", {}, 1, "is a moving tag"),
                ("ds4-flash-rs:ww-env-latest", {}, 1, "is a moving tag"),
                ("white-whale:previous", {}, 1, "is the rollback record, not a tested image"),
                ("", {}, 1, "name the tested image"),
                ("white-whale:abc1234", {"DRY_RUN": "0"}, 3, "refused under WW_TEST_SANDBOX=1")):
            with self.subTest(image=image, env=env):
                (self.t / "pcalls").unlink(missing_ok=True)
                r = self.promote(image, env=env)
                self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
                self.assertIn(msg, r.stderr)
                self.assertFalse([c for c in self.pcalls() if " tag " in f" {c} "], "nothing may be tagged")
        self.assertEqual(self.pcalls(), [], "the sandbox refusal comes before any docker call")

    def test_the_sandbox_refuses_every_real_build(self):
        # second belt (ops review pass 5, I1): WW_TEST_SANDBOX=1 without DRY_RUN=1 never reaches docker or cargo
        for mode in ("source", "host"):
            # sandbox: asserts the WW_TEST_SANDBOX=1 refusal (exit 3, before any docker or cargo call)
            r = subprocess.run(["bash", str(self.repo / "deploy" / "build-image.sh"), mode],
                               env=self.env | {"DRY_RUN": "0"}, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn("refused under WW_TEST_SANDBOX=1", r.stderr)


# Ops review pass 8, W1 / W2 (probe_promote.py S1-S3): a stateful fake docker (tags in a JSON file) shared by
# deploy/build-image.sh (DRY_RUN=1; its `+ docker tag` lines are replayed onto the state, as the reviewer did) and
# tools/ww (switch-image, rollback --dry-run). Images: A (white-whale:aaa), B (white-whale:bbb), C (white-whale:ccc).
STATE_DOCKER = """#!{python}
import json, os, sys
a = sys.argv[1:]
state = json.load(open(os.environ["DOCKER_STATE"]))
if a[:2] == ["image", "inspect"]:
    fmt, names = a[3], a[4:]
    out = []
    for n in names:
        i = n if n.startswith("sha256:") else state.get(n)
        if i is None:
            sys.exit(1)
        tags = ",".join(sorted(t for t, v in state.items() if v == i))
        out.append(f"{i} {tags}" if "RepoTags" in fmt else f"{i} rev-{i[7:]}" if "revision" in fmt
                   else f"{i}|" if "cuda" in fmt else i)
    print("\\n".join(out))
elif a[:1] == ["tag"]:
    state[a[2]] = a[1] if a[1].startswith("sha256:") else state[a[1]]
    json.dump(state, open(os.environ["DOCKER_STATE"], "w"))
"""
BASE_IMAGES = {"white-whale:aaa": "sha256:A", "white-whale:bbb": "sha256:B", "white-whale:ccc": "sha256:C"}
LATEST_B_PREVIOUS_A = {"white-whale:latest": "sha256:B", "ds4-flash-rs:ww-env-latest": "sha256:B",
                       "white-whale:previous": "sha256:A"}


class PreviousTag(WwTestCase):
    def setUp(self):
        super().setUp()
        repo = self.repo
        for rel in ("deploy/build-image.sh", "tools/ww_env.sh"):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, repo / rel)
        (repo / ".gitignore").write_text("deploy/.env\n")
        (repo / "CHANGELOG.md").write_text("| Image | Since |\n|---|---|\n| `white-whale:aaa` (= `latest`) | x |\n")
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "t"], check=True)
        kernel = self.t / "recipe" / "kernels" / "xmoe_do_i8" / "dof_gemm.cu"
        kernel.parent.mkdir(parents=True)
        kernel.write_text("")
        (self.t / "bin" / "docker").write_text(STATE_DOCKER.replace("{python}", sys.executable))
        self.state_file = self.t / "docker-state.json"
        self.env["DOCKER_STATE"] = str(self.state_file)
        self.state_file.write_text(json.dumps(BASE_IMAGES | LATEST_B_PREVIOUS_A))

    def state(self):
        return json.loads(self.state_file.read_text())

    def build_image(self, *args, **extra):
        # sandbox: a scratch checkout copy, DRY_RUN=1 under WW_TEST_SANDBOX=1, the stateful fake docker first on PATH;
        # the printed tag lines are then replayed onto the fake state
        env = _sandbox.env() | {"DRY_RUN": "1", "LATEST": "1", "WW_RECIPE_DIR": str(self.t / "recipe"),
                                "DOCKER_STATE": str(self.state_file)} | extra
        env["PATH"] = f"{self.t / 'bin'}:{env['PATH']}"
        # sandbox: DRY_RUN=1 under WW_TEST_SANDBOX=1, a scratch checkout, the stateful fake docker
        r = subprocess.run(["bash", str(self.repo / "deploy" / "build-image.sh"), *args], env=env,
                           capture_output=True, text=True, timeout=60)
        state = self.state()
        for line in r.stdout.splitlines():
            if line.startswith("+ docker tag "):
                _, _, _, src, dst = line.split()
                state[dst] = src if src.startswith("sha256:") else state.get(src, src)   # a dry-run build: its name
        self.state_file.write_text(json.dumps(state))
        return r

    def test_promote_from_previous_or_latest_is_refused_before_any_tag(self):
        # S1: latest = B, previous = A; `promote white-whale:previous` used to be a silent no-op that lost A's tag
        before = self.state()
        for src, msg in (("white-whale:previous", "is the rollback record, not a tested image"),
                         ("white-whale:latest", "is a moving tag")):
            with self.subTest(src=src):
                r = self.build_image("promote", src)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(msg, r.stderr)
                self.assertNotIn("docker tag", r.stdout)
                self.assertEqual(self.state(), before)
        # promoting A by its stable tag rolls back and swaps: previous = B (what production ran), latest = A
        r = self.build_image("promote", "white-whale:aaa")
        self.assertEqual(r.returncode, 0, r.stderr)
        st = self.state()
        self.assertEqual((st["white-whale:latest"], st["white-whale:previous"]), ("sha256:A", "sha256:B"))

    def test_a_failed_latest_1_build_leaves_previous_intact(self):
        # S2: the build fails after the point where the tag used to move (a missing recipe; a shared target directory
        # last built by another checkout, after the cargo step): previous still names A, nothing moved
        before = self.state()
        target = self.t / "target"
        target.mkdir()
        (target / ".ww-source").write_text("path=/elsewhere rev=x\n")
        for args, extra, msg in ((("source",), {"WW_RECIPE_DIR": str(self.t / "none")}, "dof_gemm.cu not found"),
                                 (("host",), {"WW_FLASHINFER_DIR": str(self.t), "CARGO_TARGET_DIR": str(target)},
                                  "was last built for /elsewhere")):
            with self.subTest(mode=args[0]):
                r = self.build_image(*args, **extra)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(msg, r.stderr)
                self.assertNotIn("docker tag", r.stdout)
                self.assertEqual(self.state(), before)
        # a build that succeeds: the build line first, then previous, then the moving tags
        r = self.build_image("source", "white-whale:new")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [l for l in r.stdout.splitlines() if l.startswith("+ docker")]
        self.assertTrue(lines[0].startswith("+ docker build"), lines)
        self.assertEqual(lines[1:], ["+ docker tag sha256:B white-whale:previous",
                                     "+ docker tag white-whale:new white-whale:latest",
                                     "+ docker tag white-whale:new ds4-flash-rs:ww-env-latest"])
        # TAG may not be a moving tag or the rollback record (it would move one outside the ordered step)
        for tag in ("white-whale:latest", "white-whale:previous"):
            r = self.build_image("source", tag, LATEST="0")
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("is a moving tag or the rollback record", r.stderr)

    def test_pinned_production_previous_is_the_pinned_image_and_rollback_selects_it(self):
        # S3: B regressed, production rolled back to a pin on A; C promoted while pinned, then unpinned. previous used
        # to keep B (latest's history), so the next rollback restarted the regressed image
        self.deploy_env("# ww: previous WW_TP2_IMAGE=white-whale:latest (2026-12-13T10:00:00Z)\n"
                        "WW_TP2_IMAGE=white-whale:aaa\n")
        r = self.build_image("promote", "white-whale:ccc")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("white-whale:previous now names the image production runs (white-whale:aaa, id A)", r.stderr)
        self.assertIn("production is pinned to white-whale:aaa", r.stderr)
        st = self.state()
        self.assertEqual((st["white-whale:latest"], st["white-whale:previous"]), ("sha256:C", "sha256:A"))
        self.ww("switch-image", "latest")
        self.assertEqual(self.ww("rollback", "--dry-run").stdout.strip(),
                         "white-whale:aaa (from white-whale:previous: the image production ran before the last move "
                         "of white-whale:latest)")
        # following latest (no pin): previous = the image latest named, as before
        r = self.build_image("promote", "white-whale:bbb")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.state()["white-whale:previous"], "sha256:C")
        self.assertEqual(self.ww("rollback", "--dry-run").stdout.split()[0], "white-whale:ccc")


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
