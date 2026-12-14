"""CPU tests for key handling (CONTRIBUTING.md, "Secrets"; benchmarks/harness/README.md, "Key handling"): no script or
current doc puts the engine key on a command line, and the shell helpers (tools/ww_env.sh auth_header_file, ww_curl,
auth_cleanup; lib.sh scrub_key) keep it in a private file that curl reads."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WW_SH = REPO / "tools" / "ww_env.sh"
LIB = REPO / "benchmarks" / "harness" / "lib.sh"
HARNESS = REPO / "benchmarks" / "harness"

# A key variable expanded into an argument list (curl -H, an --api-key / --key option, grep / sed patterns).
KEYVAR = r"\$\{?(?:[A-Z_]*API_KEY|KEY|LITELLM_MASTER_KEY|TOKEN)\b"
FORBIDDEN = [
    ("curl Authorization header from a variable", re.compile(r"""-H\s*\\?["']Authorization:\s*Bearer\s+\$""")),
    ("curl x-api-key header from a variable", re.compile(r"""-H\s*\\?["']x-api-key:\s*\$""", re.I)),
    ("--api-key with a variable", re.compile(r"""--api-key[ =]\\?["']?\$""")),
    ("--key with a key variable", re.compile(r"""--key[ =]\\?["']?""" + KEYVAR)),
    ("key variable as a grep / sed argument", re.compile(r"""\b(?:grep|sed)\b[^\n|;]*["']?[^\n|;]*""" + KEYVAR)),
]
# Dated records (never rewritten: AGENTS.md, "Records") and raw session data keep the commands they ran.
RECORDS = ("benchmarks/results/", "benchmarks/reports/", "docs/notes/", "benchmarks/harness/plans/",
           "benchmarks/experiment-ledger.md", "CHANGELOG.md", "FINDINGS.md")
SKIP_DIRS = {".git", "target", "__pycache__", "node_modules", ".run", ".claude"}
SUFFIXES = {".sh", ".py", ".md", ".yml", ".yaml", ".toml", ".env", ".rs", ".mjs", ".js"}
# Documentation examples that use a placeholder (path, exact line content). Keep it short; never a real command.
ALLOW = set()


def scanned_files():
    for root, dirs, files in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            p = Path(root) / name
            rel = p.relative_to(REPO).as_posix()
            if rel.startswith(RECORDS) or p == Path(__file__).resolve():
                continue
            if p.suffix in SUFFIXES or (p.suffix == "" and p.parent.name == "tools"):
                yield rel, p


class ForbiddenPatterns(unittest.TestCase):
    def test_no_key_on_command_lines(self):
        hits = []
        for rel, p in scanned_files():
            try:
                text = p.read_text(errors="replace")
            except OSError:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                for what, rx in FORBIDDEN:
                    if rx.search(line) and (rel, line.strip()) not in ALLOW:
                        hits.append(f"{rel}:{n}: {what}: {line.strip()[:160]}")
        self.assertEqual(hits, [], "the key would be visible in ps; use ww_curl / auth_header_file "
                                   "(tools/ww_env.sh) or read it from the environment:\n" + "\n".join(hits))

    def test_patterns_catch_the_old_forms(self):
        old = ['curl -s ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "$BASE/metrics"',
               'curl -s -H "Authorization: Bearer $KEY" localhost:8001/metrics',
               "curl -s -H 'x-api-key: $WW_API_KEY' x",
               'ww-top --api-key "$WW_API_KEY"', "ww-top --api-key $KEY",
               'python3 mock_engine.py --key "$API_KEY"',
               'grep -qF "$API_KEY" "$f" && sed -i "s|$API_KEY|x|g" "$f"',
               'c = f"curl -X {m} ${{API_KEY:+-H \\"Authorization: Bearer $API_KEY\\"}}"']
        for line in old:
            self.assertTrue(any(rx.search(line) for _, rx in FORBIDDEN), line)
        ok = ['ww_curl -s -m 20 "$BASE/metrics"', 'curl -s -H @"$AUTH_HDR" x', "--key env:API_KEY",
              'resend --src "$OUT/$src" --step "$s" --key "$k"', "Authorization: Bearer <key>"]
        for line in ok:
            self.assertFalse(any(rx.search(line) for _, rx in FORBIDDEN), line)

    def test_curl_drivers_create_and_remove_the_header_file(self):
        for p in sorted(HARNESS.rglob("*.sh")):
            text = p.read_text()
            if "ww_curl" not in text or p == LIB:
                continue
            self.assertIn("auth_header_file", text, p.name)
            self.assertIn("auth_cleanup", text, p.name)
            self.assertNotRegex(text, r"(?m)^[^#\n]*\bcurl\b(?!.*ww_curl)[^\n]*\bAPI_KEY\b", p.name)


class Recorder(BaseHTTPRequestHandler):
    """Records the request headers and, while the request is open, the argv of every descendant of the test's bash
    (only those processes: other users' command lines are never read)."""
    def do_GET(self):
        srv = self.server
        srv.headers_seen.append({k.lower(): v for k, v in self.headers.items()})
        srv.argv_seen.extend(descendant_argv(srv.root_pid))
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def descendant_argv(root):
    parent = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                stat_line = (d / "stat").read_text()
                parent[int(d.name)] = int(stat_line.rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
    out = []
    for pid in parent:
        p, seen = pid, 0
        while p and p != root and seen < 64:
            p, seen = parent.get(p, 0), seen + 1
        if p == root and pid != root:
            try:
                out.append((Path("/proc") / str(pid) / "cmdline").read_bytes())
            except OSError:
                pass
    return out


@unittest.skipUnless(Path("/proc/self/stat").exists(), "needs /proc")
class ShellHelpers(unittest.TestCase):
    KEY = "test-secret-" + os.urandom(6).hex()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
        self.srv.headers_seen, self.srv.argv_seen, self.srv.root_pid = [], [], 0
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def env(self, key):
        return {"API_KEY": key, "XDG_RUNTIME_DIR": str(self.run_dir), "BASE": self.base}

    def run_bash(self, script, key):
        e = {k: v for k, v in os.environ.items() if k not in ("SHELLOPTS", "API_KEY", "AUTH_HDR", "AUTH_HDR_OWNER")}
        e.update(self.env(key))
        p = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e)
        self.srv.root_pid = p.pid
        out, err = p.communicate(timeout=60)
        return p.returncode, out, err

    def test_keyed_server(self):
        script = f"""source {WW_SH}
auth_header_file || exit 9
echo "file=$AUTH_HDR"
stat -c '%a' "$AUTH_HDR"; stat -c '%a' "${{AUTH_HDR%/*}}"
ww_curl -s -m 10 "$BASE/x" >/dev/null || exit 8
bash -c 'ww_curl -s -m 10 "$BASE/nested" >/dev/null' || exit 7
d=${{AUTH_HDR%/*}}; auth_cleanup; [ -e "$d" ] && exit 6; echo cleaned
"""
        rc, out, err = self.run_bash(script, self.KEY)
        self.assertEqual(rc, 0, out + err)
        lines = out.split()
        self.assertTrue(lines[0].startswith(f"file={self.run_dir}/ww-auth."), out)
        self.assertEqual(lines[1:3], ["600", "700"], out)
        self.assertIn("cleaned", out)
        self.assertEqual(len(self.srv.headers_seen), 2)
        for h in self.srv.headers_seen:
            self.assertEqual(h.get("authorization"), f"Bearer {self.KEY}")
            self.assertEqual(h.get("x-api-key"), self.KEY)
        self.assertTrue(self.srv.argv_seen, "no descendant process seen during the request")
        for argv in self.srv.argv_seen:
            self.assertNotIn(self.KEY.encode(), argv)
        self.assertEqual(list(self.run_dir.iterdir()), [])
        self.assertNotIn(self.KEY, out + err)

    def test_open_server_sends_no_header_and_writes_no_file(self):
        rc, out, err = self.run_bash(f"""source {WW_SH}
auth_header_file || exit 9; [ -z "$AUTH_HDR" ] || exit 8
ww_curl -s -m 10 "$BASE/x" >/dev/null || exit 7; auth_cleanup""", "")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(self.srv.headers_seen), 1)
        self.assertNotIn("authorization", self.srv.headers_seen[0])
        self.assertNotIn("x-api-key", self.srv.headers_seen[0])
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_nested_driver_owns_its_own_file(self):
        rc, out, err = self.run_bash(f"""source {WW_SH}
auth_header_file; parent=$AUTH_HDR; auth_header_file; [ "$AUTH_HDR" = "$parent" ] || exit 9
child=$(bash -c 'source {WW_SH}; auth_header_file; echo "$AUTH_HDR"; auth_cleanup')
[ "$child" != "$parent" ] || exit 8
[ -f "$parent" ] || exit 7          # the child's cleanup left the caller's file
[ -e "$child" ] && exit 6           # and removed its own
auth_cleanup; [ -e "$parent" ] && exit 5; exit 0""", self.KEY)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_scrub_key(self):
        f = self.run_dir / "out.json"
        f.write_text(f'{{"auth": "Bearer {self.KEY}"}}\n')
        g = self.run_dir / "clean.txt"
        g.write_text("nothing\n")
        rc, out, err = self.run_bash(f"""eval "$(sed -n '/^scrub_key() {{/,/^}}/p' {LIB})"
scrub_key {f} {g} {self.run_dir}/missing""", self.KEY)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(f.read_text(), '{"auth": "Bearer $API_KEY"}\n')
        self.assertEqual(g.read_text(), "nothing\n")


class MockEngineKey(unittest.TestCase):
    def test_secret_forms(self):
        sys.path.insert(0, str(HARNESS))
        try:
            import mock_engine  # type: ignore
        finally:
            sys.path.remove(str(HARNESS))
        with tempfile.TemporaryDirectory() as d:
            kf = Path(d) / "key"
            kf.write_text("from-file\n")
            os.environ["MOCK_ENGINE_TEST_KEY"] = "from-env"
            try:
                self.assertEqual(mock_engine.secret("env:MOCK_ENGINE_TEST_KEY"), "from-env")
            finally:
                del os.environ["MOCK_ENGINE_TEST_KEY"]
            self.assertEqual(mock_engine.secret(f"file:{kf}"), "from-file")
            self.assertEqual(mock_engine.secret("literal"), "literal")

    def test_warm_bracket_passes_the_mock_key_by_name(self):
        text = (HARNESS / "warm_bracket.sh").read_text()
        self.assertIn("mock_engine.py\" --key env:API_KEY", text)


if __name__ == "__main__":
    unittest.main()
