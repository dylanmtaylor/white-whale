"""Test sandbox: no test reaches docker, the GPUs, systemd, production or the real markers and locks (docs/testing.md,
"Test sandbox"; ops review pass 5, I1-I3).

Every test module imports it first (tests/test_sandbox.py enforces it):

    import _sandbox  # noqa: F401  (first import: the test sandbox, tests/_sandbox.py)

At import, once per test run (child processes inherit the settings through the environment):

1. A private directory with bin/ deny stubs for docker, nvidia-smi, systemctl, systemd-run and journalctl: each appends
   its argv to blocked.log and exits 97. bin/ goes first on PATH, so a script that reaches one of them fails at once
   instead of touching the host. A test that needs a working fake puts its own stub before it on PATH.
2. Sandbox settings in os.environ (SETTINGS): the timed-window and protocol markers, the GPU and build locks, the
   build state directory and target, WW_PROD_REPO (a scratch checkout whose tools/ww is a deny stub),
   WW_RESTORE_CMD (a deny stub), WW_BUILD_SCOPE=0, WW_TEST_SANDBOX=1 (tools/ww up / down / switch-image / rollback
   and deploy/build-image.sh refuse with exit 3) and WW_TEST_SANDBOX_BASE (a stub HTTP server on a free loopback
   port: engine URLs that default to 127.0.0.1:8001 point there).
3. env(**extra): the one environment helper. It strips SHELLOPTS and every WW_* / retired-prefix name, then re-applies
   the sandbox settings, then extra.
4. A test whose run adds a line to blocked.log fails, unless it is decorated with expect_blocked(NAME, ...) for every
   blocked command it reached. A blocked call outside any test (module import, a leftover process) fails the run at
   exit (exit status 1, the log printed).
"""
import atexit
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

BLOCKED = ("docker", "nvidia-smi", "systemctl", "systemd-run", "journalctl")
# opt-in for tests that create real user systemd scopes (tests/test_harness_measuring.py WrapperFreezeScope): a human
# sets WW_TEST_REAL_SCOPES=1 outside a GPU session
REAL_SCOPES = os.environ.get("WW_TEST_REAL_SCOPES") == "1"
DENY_RC = 97
REPO = Path(__file__).resolve().parents[1]
LEGACY = "DS4_"  # the engine's retired prefix (tools/ww_env.py RETIRED_PREFIX), stripped like WW_*

STUB = """#!/bin/sh
# test sandbox deny stub (tests/_sandbox.py): log the call, refuse it
printf '%s %s\\n' "{name}" "$*" >> "{log}"
echo "test sandbox: {name} is blocked (tests/_sandbox.py; exit {rc})" >&2
exit {rc}
"""


class _Health(http.server.BaseHTTPRequestHandler):
    """The sandbox engine: GET /health 200, /v1/models one model; every request logged."""

    def do_GET(self):  # noqa: N802
        with open(LOG_HTTP, "a") as f:
            f.write(f"GET {self.path}\n")
        body = {"/health": {"status": "ok", "sandbox": True},
                "/v1/models": {"object": "list", "data": [{"id": "sandbox", "object": "model"}]}}.get(
                    self.path.split("?")[0])
        data = json.dumps(body if body is not None else {"error": "not found"}).encode()
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _stub(path, name, log):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STUB.format(name=name, log=log, rc=DENY_RC))
    path.chmod(0o755)


def _create():
    d = Path(tempfile.mkdtemp(prefix="ww-test-sandbox."))
    log = d / "blocked.log"
    log.touch()
    for name in BLOCKED:
        _stub(d / "bin" / name, name, log)
    _stub(d / "bin" / "ww-restore", "WW_RESTORE_CMD", log)
    # WW_PROD_REPO: compose.yml (lib.sh reads the production container name there), tools/ww a deny stub, no
    # deploy/.env (not the production host)
    prod = d / "prod"
    (prod / "deploy").mkdir(parents=True)
    shutil.copy(REPO / "compose.yml", prod / "compose.yml")
    _stub(prod / "tools" / "ww", "tools/ww", log)
    (d / "state").mkdir()
    (d / "target").mkdir()
    return d


OWNER = False
_inherited = os.environ.get("WW_TEST_SANDBOX_DIR", "")
if _inherited and (Path(_inherited) / "blocked.log").is_file() and (Path(_inherited) / "bin").is_dir():
    DIR = Path(_inherited)
else:
    DIR = _create()
    OWNER = True
BIN = DIR / "bin"
LOG = DIR / "blocked.log"
LOG_HTTP = DIR / "http.log"

if OWNER:
    _server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Health)
    threading.Thread(target=_server.serve_forever, name="sandbox-http", daemon=True).start()
    BASE = f"http://127.0.0.1:{_server.server_address[1]}"
else:
    BASE = os.environ.get("WW_TEST_SANDBOX_BASE", "http://127.0.0.1:9")

SETTINGS = {
    "WW_TEST_SANDBOX": "1",
    "WW_TEST_SANDBOX_DIR": str(DIR),
    "WW_TEST_SANDBOX_BASE": BASE,
    "WW_MEASURING_FILE": str(DIR / "ww-measuring"),
    "WW_MEASURING_PROTOCOL": str(DIR / "ww-measuring-protocol"),
    "WW_GPU_LOCK": str(DIR / "ds4-gpu-job.lock"),
    "WW_BUILD_LOCK": str(DIR / "ww-cargo.lock"),
    "WW_BUILD_STATE_DIR": str(DIR / "state"),
    "WW_BUILD_TARGET": str(DIR / "target"),
    "WW_BUILD_SCOPE": "0",
    "WW_PROD_REPO": str(DIR / "prod"),
    "WW_RESTORE_CMD": str(BIN / "ww-restore"),
}


def sandbox_path(path):
    """PATH with the deny stubs first (once)."""
    parts = [p for p in (path or "").split(os.pathsep) if p and p != str(BIN)]
    return os.pathsep.join([str(BIN)] + parts)


def real_path(path=None):
    """PATH without the deny stubs: only for a test a human opts into (WW_TEST_REAL_SCOPES=1)."""
    path = os.environ.get("PATH", "") if path is None else path
    return os.pathsep.join(p for p in path.split(os.pathsep) if p and p != str(BIN))


def env(*, drop=(), ww=False, base=None, **extra):
    """os.environ without SHELLOPTS, the names in drop and every WW_* / retired-prefix name, plus the sandbox settings,
    plus extra. ww=True leaves WW_TEST_SANDBOX out: the test drives tools/ww up / down / switch-image / rollback on
    purpose, against its own fake docker first on PATH (the deny stubs stay behind it)."""
    e = {k: v for k, v in (os.environ if base is None else base).items()
         if k != "SHELLOPTS" and k not in drop and not k.startswith(("WW_", LEGACY))}
    e.update(SETTINGS)
    if ww:
        e.pop("WW_TEST_SANDBOX")
    e["PATH"] = sandbox_path(e.get("PATH", os.defpath))
    e.update(extra)
    return e


def expect_blocked(*names):
    """Decorator: the test may reach these blocked commands (BLOCKED, tools/ww, WW_RESTORE_CMD); it should assert
    what it reached with blocked_since()."""
    def wrap(f):
        f._sandbox_expect = tuple(names)
        return f
    return wrap


def log_size():
    try:
        return LOG.stat().st_size
    except OSError:
        return 0


def blocked_since(offset=0):
    """The blocked calls logged after byte offset (log_size() before the call): `NAME ARGS` lines."""
    try:
        with open(LOG, "rb") as f:
            f.seek(offset)
            return f.read().decode(errors="replace").splitlines()
    except OSError:
        return []


class SandboxViolation(AssertionError):
    pass


_seen = 0          # bytes of blocked.log attributed to a test
_unexpected = []   # blocked calls no test expected


def _install_hook():
    orig = unittest.TestCase.run
    if getattr(orig, "_sandbox_hook", False):
        return

    def run(self, result=None):
        global _seen
        start = log_size()
        if start > _seen:   # logged between tests (a module import, a process a previous test left behind)
            with open(LOG, "rb") as f:
                f.seek(_seen)
                stray = f.read(start - _seen).decode(errors="replace").splitlines()
            _unexpected.extend(f"(outside any test, before {self.id()}): {line}" for line in stray)
            _seen = start
        try:
            return orig(self, result)
        finally:
            lines = blocked_since(start)
            _seen = max(_seen, log_size())
            if lines:
                method = getattr(self, getattr(self, "_testMethodName", ""), None)
                allowed = set(getattr(method, "_sandbox_expect", ()))
                bad = [line for line in lines if line.split(" ", 1)[0] not in allowed]
                if bad:
                    _unexpected.extend(f"{self.id()}: {line}" for line in bad)
                    if result is not None:
                        msg = (f"blocked command(s) reached in the test sandbox (tests/_sandbox.py; stub them or use "
                               f"_sandbox.expect_blocked): {bad}")
                        result.addFailure(self, (SandboxViolation, SandboxViolation(msg), None))
    run._sandbox_hook = True
    unittest.TestCase.run = run


def _at_exit():
    stray = blocked_since(_seen)
    bad = _unexpected + [f"(outside any test): {line}" for line in stray]
    sys.stdout.flush()
    if bad:
        print(f"test sandbox: {len(bad)} blocked command(s) reached (log {LOG}):", file=sys.stderr)
        for line in bad:
            print(f"  {line}", file=sys.stderr)
        sys.stderr.flush()
        os._exit(1)
    print(f"test sandbox: blocked-command log empty ({len(blocked_since(0))} expected calls)", file=sys.stderr)
    sys.stderr.flush()
    shutil.rmtree(DIR, ignore_errors=True)


os.environ.update(SETTINGS)
os.environ["PATH"] = sandbox_path(os.environ.get("PATH", os.defpath))
_install_hook()
if OWNER:
    atexit.register(_at_exit)
