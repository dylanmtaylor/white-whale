"""White Whale environment flags for the Python tools: `WW_*` names, legacy `DS4_*` as an alias.

The one place in the Python tooling that knows about the alias (src/env.rs is the Rust twin,
native/env_flag.cuh the native one, tools/ww_env.sh the bash one; docs/notes/rename-white-whale-2026-12-09.md,
"Stage 1b"). `get("WW_X")` reads WW_X first and falls back to the deprecated DS4_X, logging
`env: DS4_X is deprecated, use WW_X` once per variable; when both are set and differ, WW_X wins and a
warning is logged once. `canonical_name` / `normalize` map flag names in arm specs and POST bodies.

Import from a script that may run under `python3 -I`:
    sys.path.insert(0, str(Path(__file__).resolve().parents[N] / "tools")); import ww_env
"""
import os
import sys

PREFIX = "WW_"
LEGACY_PREFIX = "DS4_"
_reported: set[str] = set()


def legacy_name(name: str) -> str | None:
    """WW_X -> DS4_X; None for names outside the prefix."""
    return LEGACY_PREFIX + name[len(PREFIX):] if name.startswith(PREFIX) and len(name) > len(PREFIX) else None


def canonical_name(name: str) -> str:
    """DS4_X -> WW_X; every other name unchanged."""
    return PREFIX + name[len(LEGACY_PREFIX):] if name.startswith(LEGACY_PREFIX) and len(name) > len(LEGACY_PREFIX) else name


def resolve(name: str, environ=None) -> tuple[str | None, str]:
    """(value, source); source is unset, canonical, legacy, both-same or both-differ."""
    env = os.environ if environ is None else environ
    value, legacy = env.get(name), None
    old = legacy_name(name)
    if old is not None:
        legacy = env.get(old)
    if legacy is None:
        return value, ("unset" if value is None else "canonical")
    if value is None:
        return legacy, "legacy"
    return value, ("both-same" if value == legacy else "both-differ")


def message(name: str, source: str) -> str | None:
    old = legacy_name(name)
    if old is None or source in ("unset", "canonical"):
        return None
    if source == "both-differ":
        return f"env: warning: {name} and {old} are both set and differ; using {name} ({old} is deprecated)"
    return f"env: {old} is deprecated, use {name}"


def report(name: str, source: str, stream=None) -> None:
    line = message(name, source)
    if line and name not in _reported:
        _reported.add(name)
        print(line, file=stream or sys.stderr)


def get(name: str, default=None, environ=None):
    """The value of a WW_* name with the legacy fallback (drop-in for os.environ.get)."""
    value, source = resolve(name, environ)
    report(name, source)
    return default if value is None else value


def normalize(assignments: dict) -> dict:
    """Map the keys of a flag assignment (an arm, a POST `set` body) to WW_* names, keeping order;
    a legacy key is reported once, and when both spellings are given the WW_* entry wins."""
    out: dict = {}
    for key, value in assignments.items():
        name = canonical_name(key)
        if name != key:
            report(name, "both-differ" if name in assignments and assignments[name] != value else "legacy")
            if name in assignments:
                continue
        out[name] = value
    return out


# --- Machine setup (docs/notes/portability-2026-12-09.md): one resolution for the key, the URL and the pack. ---
REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
KEY_NAMES = ("WW_API_KEY", "LITELLM_MASTER_KEY", "DSV41_API_KEY")
DEFAULT_MODEL_DIR = "/mnt/models/dsv41-flash-1214-exl3"


def invoking_home(environ=None):
    """The home directory of the user who runs the tool: under sudo (SUDO_USER set and not root) that user's home
    from the password database, never root's (ops review pass 2, N3: `sudo tools/ww up` used to look for the
    bridged file under /root, drop it silently and start an open server on a new tier under /root); else HOME."""
    env = os.environ if environ is None else environ
    user = env.get("SUDO_USER")
    if user and user != "root":
        import pwd
        try:
            return pwd.getpwnam(user).pw_dir
        except KeyError:
            pass
    return env.get("HOME") or os.path.expanduser("~")


def expand_home(path, environ=None):
    """A leading ~/, $HOME/ or ${HOME}/ of `path` expanded with invoking_home()."""
    for prefix in ("~", "$HOME", "${HOME}"):
        if path == prefix or path.startswith(prefix + "/"):
            return invoking_home(environ) + path[len(prefix):]
    return path


def bridge_file(environ=None):
    """The extra env file: WW_ENV_FILE from the environment, else the WW_ENV_FILE line of deploy/.env (the one way
    to bridge a file outside the checkout, e.g. a workstation's ~/llm/models/.env: docs/workstation.md); None.
    A leading ~/ in the line is the invoking user's home (expand_home), also under sudo."""
    explicit = get("WW_ENV_FILE", environ=environ)
    if explicit:
        return explicit
    named = _file_values(REPO / "deploy" / ".env").get("WW_ENV_FILE")
    return expand_home(named, environ) if named else None


def missing_bridge(environ=None):
    """The bridged env file (bridge_file) when it names a file that does not exist, else None. Callers that start a
    server refuse then: the bridge holds the key and the host's settings."""
    bridge = bridge_file(environ)
    return bridge if bridge and not os.path.isfile(bridge) else None


def env_files(environ=None):
    """Env files in lookup order (first non-empty value wins): WW_ENV_FILE when the environment sets it (alone);
    else the file deploy/.env names in its WW_ENV_FILE line, then deploy/.env (the order tools/ww_env.sh uses).
    Compose gets them reversed (later --env-file wins), so the bridged file wins there too."""
    if get("WW_ENV_FILE", environ=environ):
        return [get("WW_ENV_FILE", environ=environ)]
    bridge = bridge_file(environ)
    return ([bridge] if bridge else []) + [str(REPO / "deploy" / ".env")]


def _file_values(path):
    out = {}
    try:
        with open(path) as fh:
            for line in fh:
                k, sep, v = line.strip().partition("=")
                if sep and not k.startswith("#"):
                    out.setdefault(k.strip(), v.strip())
    except OSError:
        pass
    return out


def api_key(environ=None):
    """The engine's bearer token: API_KEY, then the first NON-EMPTY of WW_API_KEY, LITELLM_MASTER_KEY,
    DSV41_API_KEY from the environment, then the same names in the env files, name by name (each name in every file,
    the bridge first, before the next name): the key Compose gives the server, ${WW_API_KEY:-${LITELLM_MASTER_KEY}}
    over all env files. None when nothing is set."""
    env = os.environ if environ is None else environ
    for name in ("API_KEY",) + KEY_NAMES:
        if env.get(name):
            return env[name]
    files = [_file_values(path) for path in env_files(environ)]
    for name in KEY_NAMES:
        for values in files:
            if values.get(name):
                return values[name]
    return None


DEFAULT_MODEL_ID = "DeepSeek V4.1 Flash"


def model_id(environ=None):
    """The served model id clients send: WW_MODEL_ID, else "DeepSeek V4.1 Flash" (src/api.rs DEFAULT_MODEL_ID)."""
    return get("WW_MODEL_ID", environ=environ) or DEFAULT_MODEL_ID


def server_requires_key(base, timeout=5):
    """True when the engine at `base` answers 401 to an unauthenticated GET /v1/models. A server that is
    down counts as open: one started from the same env files has no key either."""
    from urllib.error import HTTPError, URLError
    from urllib.request import urlopen
    try:
        urlopen(base.rstrip("/") + "/v1/models", timeout=timeout).close()
    except HTTPError as e:
        return e.code == 401
    except (URLError, OSError):
        return False
    return False


def client_key(base=None, environ=None):
    """api_key(), or "" when none is configured and the server needs none (open server: send no header).
    Raises SystemExit when the server requires a key and none is configured."""
    key = api_key(environ)
    if key:
        return key
    if server_requires_key(base or base_url(environ)):
        raise SystemExit("no API key: the server requires one; put WW_API_KEY=<token> in deploy/.env (or in the "
                         "file its WW_ENV_FILE line names), or set WW_ENV_FILE / API_KEY")
    return ""


def auth_headers(key):
    """Authorization header for `key`; none for an empty key (open server)."""
    return {"Authorization": "Bearer " + key} if key else {}


def base_url(environ=None):
    """Engine URL: WW_BASE, else http://127.0.0.1:<WW_PORT, default 8001>. In the test sandbox (tests/_sandbox.py,
    WW_TEST_SANDBOX_BASE) the default points at its stub server instead, never at a real engine."""
    base, port = get("WW_BASE", environ=environ), get("WW_PORT", environ=environ)
    sandbox = (os.environ if environ is None else environ).get("WW_TEST_SANDBOX_BASE")
    if sandbox and not base and not port:
        return sandbox
    return base or f"http://127.0.0.1:{port or '8001'}"


def model_file(name, environ=None):
    """A file of the model pack: $WW_MODEL_DIR/<name> (default /mnt/models/dsv41-flash-1214-exl3)."""
    return os.path.join(get("WW_MODEL_DIR", environ=environ) or DEFAULT_MODEL_DIR, name)
