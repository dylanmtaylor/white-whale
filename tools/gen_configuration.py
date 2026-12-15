#!/usr/bin/env python3
"""Render CONFIGURATION.md and deploy/.env.example from tools/configuration.toml and the code.

    python3 tools/gen_configuration.py           rewrite CONFIGURATION.md and deploy/.env.example
    python3 tools/gen_configuration.py --check   exit 1 if either file is stale or the metadata is incomplete

Hand-written metadata (defaults, effects) lives in tools/configuration.toml. Everything the code can answer is
computed here: read-site lines (`source` file + the quoted flag literal), runtime switchability and accepted values
(src/runtime_flags.rs), production values (compose.yml + deploy/profiles/tp2-prefill.yml), the files each setup
variable appears in, the HTTP routes and their auth (src/api.rs; request/response details live in API.md), and the
line numbers of `path@@<source line>@@` references in doc/note text.
"""
import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import overload

REPO = Path(__file__).resolve().parents[1]
META = REPO / "tools" / "configuration.toml"
OUT = REPO / "CONFIGURATION.md"
EXAMPLE = REPO / "deploy" / ".env.example"
EXAMPLE_MODES = {"set", "commented", "mention"}
GENERATED = {}  # path -> generated text, read instead of the file on disk (appearances of setup names)

GROUPS = [
    ("server", "Server, scheduler and API"),
    ("prefill", "Prefill and prompt path"),
    ("decode", "Decode, MoE and expert cache"),
    ("attention", "Attention and indexer"),
    ("draft", "Drafter and speculation"),
    ("prefix", "Prefix tier and live KV swap"),
    ("transfer", "TP2 transfers, hop fusion and streams"),
    ("memory", "Memory, arena and allocation"),
    ("observability", "Observability, tracing and verification"),
    ("build", "Build-time (build.rs)"),
    ("test", "Test hooks (test programs only)"),
]
KINDS = {"bool", "int", "float", "string", "path", "list", "enum"}
STATUSES = {"active", "experimental", "legacy", "test", "build"}
FLAG_FIELDS = {"group", "kind", "values", "default", "status", "source", "doc", "note", "ambiguous", "example", "example_value",
               "example_mode"}
SETUP_SCAN = ["compose.yml", "deploy/profiles/*.yml", "deploy/compose.published.yml", "deploy/.env.example",
              "deploy/bundled-cuda.env", "deploy/build-image.sh", "benchmarks/harness/override.yml", "benchmarks/harness/lib.sh",
              "benchmarks/harness/production.env", "benchmarks/harness/gen_override.py"]
COMPOSE_FILES = ["compose.yml", "deploy/profiles/*.yml", "deploy/compose.published.yml",
                 "benchmarks/harness/override.yml", "benchmarks/harness/core-compose.yml", "benchmarks/harness/nsys.yml"]


class Fail(Exception):
    pass


def rel(p: Path) -> str:
    return p.relative_to(REPO).as_posix()


def files(patterns):
    out = []
    for pat in patterns:
        out += sorted(REPO.glob(pat))
    return out


def cell(text) -> str:
    """One Markdown table cell."""
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def code(text) -> str:
    text = str(text)
    if text == "":
        return ""
    tick = "``" if "`" in text else "`"
    pad = " " if tick == "``" else ""
    return f"{tick}{pad}{cell(text)}{pad}{tick}"


# ---- Code parsers ---------------------------------------------------------------------------------------------

def registry():
    text = (REPO / "src/env_registry.rs").read_text()
    flags_src = text.split("pub(crate) static FLAGS")[1].split("];")[0]
    unread_src = text.split("pub(crate) static UNREAD")[1].split("];")[0]
    flags = re.findall(r'"(WW_[A-Z0-9_]+)"', flags_src)
    unread = re.findall(r'"(WW_[A-Z0-9_]+)"', "\n".join(l.split("//")[0] for l in unread_src.splitlines()))
    return flags, unread


def switchable():
    """{name: (accepts, idle_only)} from src/runtime_flags.rs FLAGS."""
    text = (REPO / "src/runtime_flags.rs").read_text()
    body = text.split("pub(crate) static FLAGS: [Flag;")[1].split("];")[0]
    out = {}
    for m in re.finditer(r'Flag \{ name: "(WW_[A-Z0-9_]+)", accepts: "([^"]*)"(.*?)idle_only: (true|false)', body, re.S):
        out[m.group(1)] = (m.group(2), m.group(4) == "true")
    size = re.search(r"pub\(crate\) static FLAGS: \[Flag; (\d+)\]", text)
    if size is None:
        raise Fail("src/runtime_flags.rs: no `static FLAGS: [Flag; N]` array length")
    n = int(size.group(1))
    if len(out) != n:
        raise Fail(f"src/runtime_flags.rs: parsed {len(out)} switchable flags, the array has {n}")
    return out


@overload
def interpolate(value: None) -> None: ...
@overload
def interpolate(value: str) -> str: ...
def interpolate(value):
    """Compose's ${VAR:-default} with the default taken (the value when nothing is exported)."""
    if value is None:
        return None
    value = str(value)
    pat = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::?([-?])((?:[^{}]|\{[^{}]*\})*))?\}")
    for _ in range(5):
        new = pat.sub(lambda m: m.group(3) if m.group(2) == "-" else "${" + m.group(1) + "}", value)
        if new == value:
            break
        value = new
    return value


def environment(path: str):
    """The service's environment block as {name: raw value or None}, in file order (simple YAML subset)."""
    try:
        import yaml  # type: ignore
        doc = yaml.safe_load((REPO / path).read_text())
        env = doc["services"]["white-whale"].get("environment") or {}
        return {k: (None if v is None else str(v)) for k, v in env.items()}
    except ImportError:
        pass
    env, inside = {}, False
    for line in (REPO / path).read_text().splitlines():
        if re.match(r"^    environment:\s*$", line):
            inside = True
            continue
        if inside:
            if re.match(r"^      #", line) or not line.strip():
                continue
            m = re.match(r"^      ([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
            if not m:
                break
            v = m.group(2).strip()
            if v.startswith('"') and v.endswith('"'):
                v = v[1:-1]
            env[m.group(1)] = v if v != "" else None
    return env


def production():
    base = environment("compose.yml")
    base.update(environment("deploy/profiles/tp2-prefill.yml"))
    return base


def read_site(name: str, source: str) -> int:
    path = REPO / source
    if not path.is_file():
        raise Fail(f"{name}: source {source} does not exist")
    for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        s = line.strip()
        comment = s.startswith(("//", "/*", "#")) or re.match(r"\*(\s|/|$)", s)
        if f'"{name}"' in line and not comment:
            return i
    raise Fail(f"{name}: no non-comment line in {source} names \"{name}\"")


def routes():
    """[(method, path, auth)] from src/api.rs: the admin routes and fn router; routes added before
    `.route_layer(` are behind the key check."""
    text = (REPO / "src/api.rs").read_text()

    def body(fn):
        m = re.search(rf"\nfn {fn}\b[^{{]*\{{", text)
        if not m:
            raise Fail(f"src/api.rs: fn {fn} not found")
        start, depth, i = m.end(), 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        return text[start:i]

    def parse(src, auth_before_layer):
        out = []
        layer = src.find(".route_layer(")
        for m in re.finditer(r'\.route\(\s*"([^"]+)"', src):
            nxt = re.search(r"\.route(_layer)?\(", src[m.end():])
            seg = src[m.end(): m.end() + nxt.start()] if nxt else src[m.end():]
            methods = re.findall(r"\b(get|post|put|delete|patch)\(", seg)
            if not methods:
                raise Fail(f"src/api.rs: route {m.group(1)} has no method")
            auth = "key" if (auth_before_layer and (layer < 0 or m.start() < layer)) else "none"
            out += [(meth.upper(), m.group(1), auth) for meth in methods]
        return out

    router = body("router")
    if "admin_routes(private" not in router:
        raise Fail("src/api.rs: fn router no longer adds the admin routes to the authenticated router")
    return parse(body("admin_routes"), True) + parse(router, True)


REF = re.compile(r"([A-Za-z0-9_./-]+)@@((?:[^@]|@(?!@))+)@@")
SEP = " \u23ce "


def refs(text: str) -> str:
    """Render `path@@line[ ⏎ line...]@@` as path:N, N = the (unique) line where those stripped lines start."""
    def sub(m):
        path, want = m.group(1), m.group(2).split(SEP)
        p = REPO / path
        if not p.is_file():
            raise Fail(f"reference to missing file {path}")
        lines = [l.strip() for l in p.read_text(errors="replace").splitlines()]
        hits = [i for i in range(len(lines)) if lines[i:i + len(want)] == want]
        if len(hits) != 1:
            raise Fail(f"{path}: anchored line {want[0]!r} found {len(hits)} times (expected once): update the note")
        return f"{path}:{hits[0] + 1}"
    return REF.sub(sub, text)


# ---- Validation -------------------------------------------------------------------------------------------------

def validate(meta, flags, unread, switch):
    errors = []
    fm = meta.get("flags", {})
    missing = [n for n in flags if n not in fm]
    extra = [n for n in fm if n not in flags]
    if missing:
        errors.append(f"flags without metadata: {missing}")
    if extra:
        errors.append(f"metadata for unregistered flags: {extra}")
    groups = {g for g, _ in GROUPS}
    for name, f in fm.items():
        for k in ("group", "kind", "default", "status", "source", "doc"):
            if k not in f:
                errors.append(f"{name}: missing {k}")
        bad = set(f) - FLAG_FIELDS
        if bad:
            errors.append(f"{name}: unknown fields {sorted(bad)}")
        if f.get("example_mode", "commented") not in {"set", "commented"}:
            errors.append(f"{name}: example_mode {f.get('example_mode')!r} (flags: set or commented)")
        if f.get("group") not in groups:
            errors.append(f"{name}: group {f.get('group')!r}")
        if f.get("kind") not in KINDS:
            errors.append(f"{name}: kind {f.get('kind')!r}")
        if f.get("status") not in STATUSES:
            errors.append(f"{name}: status {f.get('status')!r}")
    for n in switch:
        if n not in flags:
            errors.append(f"switchable {n} is not a registered flag")
    covered = set(meta.get("setup", {})) | set(meta.get("retired", {}))
    for n in unread:
        if n not in covered:
            errors.append(f"UNREAD {n} has no [setup] or [retired] entry")
    for n in meta.get("retired", {}):
        if n not in unread:
            errors.append(f"[retired.{n}] is not in src/env_registry.rs UNREAD")
    if not routes():
        errors.append("src/api.rs: no routes found")
    compose = {rel(p) for p in files(COMPOSE_FILES)}
    if compose != set(meta.get("compose", {})):
        errors.append(f"compose entries differ: missing {sorted(compose - set(meta['compose']))}, "
                      f"stale {sorted(set(meta['compose']) - compose)}")
    # Every name Compose interpolates is a setup variable or an engine flag.
    for p in files(COMPOSE_FILES):
        for n in re.findall(r"\$\{([A-Z][A-Z0-9_]*)", p.read_text()):
            if n not in flags and n not in meta.get("setup", {}) and n not in meta.get("retired", {}) \
                    and n not in ("HOME", "NSYS_DIR", "WW_BENCH_OUT") \
                    and n not in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES"):
                errors.append(f"{rel(p)} interpolates {n}, which has no [setup] entry")
    for n, e in meta.get("setup", {}).items():
        if not e.get("example"):
            errors.append(f"[setup.{n}]: missing example (the deploy/.env.example comment)")
        if e.get("example_mode", "commented") not in EXAMPLE_MODES:
            errors.append(f"[setup.{n}]: example_mode {e.get('example_mode')!r}")
    example = GENERATED[EXAMPLE] = render_example(meta)
    for n in meta.get("setup", {}):
        if not re.search(rf"(?<![A-Za-z0-9_]){n}(?![A-Za-z0-9_])", example):
            errors.append(f"setup variable {n} is not mentioned in deploy/.env.example")
    for n, e in meta.get("process", {}).items():
        try:
            path = REPO / e["source"]
            if f'"{n}"' not in path.read_text():
                errors.append(f"[process.{n}]: {e['source']} does not name it")
        except (KeyError, FileNotFoundError) as x:
            errors.append(f"[process.{n}]: {x}")
    for name, f in fm.items():
        for k in ("doc", "note"):
            try:
                refs(f.get(k, ""))
            except Fail as x:
                errors.append(f"{name}.{k}: {x}")
    if errors:
        raise Fail("\n".join(sorted(set(errors))))


# ---- Rendering --------------------------------------------------------------------------------------------------

def appearances(name):
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    return [rel(p) for p in files(SETUP_SCAN) if pat.search(GENERATED.get(p) or p.read_text())]


def render(meta, flags, switch):
    prod = production()
    fm = meta["flags"]
    L = []
    w = L.append
    w("# White Whale configuration")
    w("")
    w("Every setup variable, engine environment flag, runtime flag, route and CLI flag of the engine, in one place (request/response details of the HTTP API: [API.md](API.md)).")
    w("Generated by `python3 tools/gen_configuration.py` from `tools/configuration.toml` (defaults and effects, written from the read sites) and the code (read-site lines, runtime switchability, production values, routes); do not edit it by hand.")
    w("Regenerate after changing a flag, route, CLI argument or deploy file: `tests/test_configuration.py` (`--check`) fails when this file is stale or a referenced source line moved away, and `cargo test` (src/env_registry/tests.rs) fails when a flag or CLI argument has no metadata or a route is undocumented.")
    w("Precedence: a runtime flag set through `POST /admin/flags` overrides the environment until `POST /admin/flags/reset`; CLI `--drafter` / `--spec-k` overwrite `WW_DRAFTER` / `WW_SPEC_K`.")
    w("The pre-rename `DS4_` spelling of a name is not read (retired 2026-12-15, [names](docs/names.md)); the boot reports it like any unknown name (fatal with `WW_STRICT_ENV=1`).")
    w("Setup variables are read by Docker Compose (and the build/harness scripts) on the host; engine variables are read by the engine process in the container. \"Production\" below is the value `compose.yml` + `deploy/profiles/tp2-prefill.yml` give when nothing is exported (the shell environment and `--env-file` can override any `${WW_X:-...}` entry).")
    w("")
    w("Contents: [Setup variables](#setup-variables) · [Engine variables](#engine-variables) · [Runtime flags endpoint](#runtime-flags-endpoint) · [HTTP endpoints](#http-endpoints) · [Binary CLI flags](#binary-cli-flags) · [Compose files and profiles](#compose-files-and-profiles) · [Harness variables](#harness-variables)")
    w("")

    # 2. Setup variables
    w("## Setup variables")
    w("")
    w("Read by Docker Compose on the host (interpolation in the compose files), by `deploy/build-image.sh` and by the benchmark harness. Put them in `deploy/.env` (from `deploy/.env.example`) and pass `--env-file deploy/.env`.")
    w("")
    w("| Name | Default | Appears in | Effect | Notes |")
    w("|---|---|---|---|---|")
    for n, e in meta["setup"].items():
        where = ", ".join(code(f) for f in appearances(n))
        w(f"| {code(n)} | {code(e['default'])} | {where} | {cell(e['effect'])} | {cell(e.get('notes', ''))} |")
    w("")
    w("Fixed container environment (`compose.yml`, not interpolated):")
    w("")
    w("| Name | Value |")
    w("|---|---|")
    for n, v in environment("compose.yml").items():
        if n.startswith("WW_") or v is None or "${" in v:
            continue
        w(f"| {code(n)} | {code(v)} |")
    w("")
    w("Retired names: still set in some deploy files, read by nothing in the engine (`UNREAD` in `src/env_registry.rs`); setting them has no effect.")
    w("")
    w("| Name | Still appears in |")
    w("|---|---|")
    for n in meta["retired"]:
        w(f"| {code(n)} | {', '.join(code(f) for f in appearances(n)) or '(nowhere)'} |")
    w("")

    # 3. Engine variables
    w("## Engine variables")
    w("")
    counts = {g: sum(1 for f in fm.values() if f["group"] == g) for g, _ in GROUPS}
    w(f"{len(flags)} names (`FLAGS` in `src/env_registry.rs`), every one read through `crate::env` (Rust), `ds_getenv_flag` (native) or `build_var` (build.rs). Columns: **Runtime** = switchable through `/admin/flags` (with the accepted values), else boot-only; **Production** = value in `compose.yml` + `deploy/profiles/tp2-prefill.yml` (blank = not set there; `(unset)` = listed without a value, so passed through from the shell only); **Source** = the primary read site. Tags: *experimental* (default off, an experiment arm), *legacy* (keeps an old path), *ambiguous default* (read sites disagree; see the note).")
    w("")
    w(" · ".join(f"[{title}](#{anchor(title)}) ({counts[g]})" for g, title in GROUPS if counts[g]))
    w("")
    for g, title in GROUPS:
        names = sorted(n for n, f in fm.items() if f["group"] == g)
        if not names:
            continue
        w(f"### {title}")
        w("")
        w("| Name | Type | Default | Runtime | Production | Effect | Source |")
        w("|---|---|---|---|---|---|---|")
        for n in names:
            f = fm[n]
            tag = {"experimental": " *experimental*", "legacy": " *legacy*"}.get(f["status"], "")
            kind = f["kind"] + (f": {f['values']}" if f.get("values") else "")
            default = code(f["default"]) + (" *ambiguous default*" if f.get("ambiguous") else "")
            rt = f"yes: {cell(switch[n][0])}" + (" (idle only)" if switch[n][1] else "") if n in switch else "no"
            if n in prod:
                v = interpolate(prod[n])
                pv = "(unset)" if v is None else (code(v) if v != "" else "(empty)")
            else:
                pv = ""
            effect = refs(f["doc"]) + (f" {refs(f['note'])}" if f.get("note") else "")
            src = f"{f['source']}:{read_site(n, f['source'])}"
            w(f"| {code(n)}{tag} | {cell(kind)} | {default} | {rt} | {pv} | {cell(effect)} | {code(src)} |")
        w("")
    w("Other process variables the engine reads (no `WW_` prefix):")
    w("")
    w("| Name | Default | Effect | Source |")
    w("|---|---|---|---|")
    for n, e in meta["process"].items():
        w(f"| {code(n)} | {cell(e['default'])} | {cell(e['effect'])} | {code(e['source'] + ':' + str(read_site(n, e['source'])))} |")
    w("")

    # 4. Runtime flags endpoint
    w("## Runtime flags endpoint")
    w("")
    w(f"{len(switch)} flags (`FLAGS` in `src/runtime_flags.rs`) pick kernel variants or host policies that are re-decided at a step boundary (the next decode step or prompt chunk) or at a request's admission, so they can change on a running server; every other flag is boot-only, with the reason in its note ([runtime flags 2026-12-11](docs/notes/runtime-flags-2026-12-11.md)). Wire details (bodies, replies, status codes): [API.md](API.md).")
    w("")
    w("- `GET /admin/flags` shows the effective values, the switchable list and the generation (0 = boot values); `POST /admin/flags` with `{\"set\": {\"WW_X\": \"value\"}}` (`\"\"` unsets) is adopted at the next step boundary, all-or-nothing; `POST /admin/flags/reset` returns every switchable flag to its boot value. All three need the API key.")
    w("- Changes are refused while `WW_DECODE_GRAPH` is on or `WW_MOE_CUDA_GRAPH=1` (captured graphs keep their kernel variants) and when the decode-arena-v2 audit would fail.")
    w("- Where a `WW_CONFIDENCE_POLICY` side covers a step (every step in production), the policy replaces the threshold rule: overrides of `WW_CONFIDENCE_THRESHOLD` / `WW_CONFIDENCE_BATCH_DELTA` are accepted and bump the generation but change nothing on those steps. The policy itself (`WW_CONFIDENCE_POLICY`, `WW_CONFIDENCE_POLICY_SOLO`) is switchable too and applies from the next decode step.")
    w("- When a value takes effect: kernel and gate flags from the next step; the lookup knobs (`WW_PROMPT_LOOKUP`, `WW_LOOKUP_K`, `WW_ADAPTIVE_LOOKUP`, `WW_OUTPUT_LOOKUP`, `WW_C1_OUTPUT_CONSENSUS`, `WW_EXTEND_REPETITION`) and `WW_THINK_STYLE` from the next admitted request (a running request keeps its own); `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` from the next finished turn. Flags marked *idle only* answer 409 while a session is resident or waiting.")
    w("- Cross-flag refusals (400): a confidence policy on a boot with `WW_ADAPTIVE_DRAFT_BUDGET=1` or `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`; `WW_PROMPT_LOOKUP=1` on a boot without lookup, or `WW_LOOKUP_K` above the boot's; `WW_PREFIX_SHARE=1` where the boot's sharing would be inert (no active grid or RAM tier).")
    w("- `WW_ADMIN_FLAGS=0` (boot-only; default 1; any other value fails the boot) removes the routes (404) and every flag stays at its boot value.")
    w("- Precedence: an applied value overrides the environment for that flag until a reset or another `POST`; a restart returns to the environment. `/metrics` reports `runtime_flags_generation`.")
    w("")
    w("```bash")
    w("# the server API key in a header file (mktemp: mode 0600); never on curl's command line, which every user can read")
    w("AUTH=$(mktemp); printf 'Authorization: Bearer %s\\n' \"$WW_API_KEY\" > \"$AUTH\"")
    w("curl -s -H @\"$AUTH\" http://127.0.0.1:8001/admin/flags")
    w("curl -s -H @\"$AUTH\" -H 'content-type: application/json' \\")
    w("     -d '{\"set\": {\"WW_SPLIT_ARGMAX\": \"0\"}}' http://127.0.0.1:8001/admin/flags")
    w("curl -s -X POST -H @\"$AUTH\" http://127.0.0.1:8001/admin/flags/reset")
    w("```")
    w("")
    w("| Flag | Accepts | Idle only | Production |")
    w("|---|---|---|---|")
    for n, (acc, idle) in switch.items():
        v = interpolate(prod[n]) if n in prod else None
        w(f"| {code(n)} | {cell(acc)} | {'yes' if idle else 'no'} | {code(v) if v else ''} |")
    w("")

    # 5. HTTP endpoints
    w("## HTTP endpoints")
    w("")
    w("Endpoints: see [API.md](API.md). Routes of `src/api.rs` (`fn router`, `fn admin_routes`); auth `key` = `Authorization: Bearer <key>` or `x-api-key: <key>` equal to the server key, else 401.")
    w("")
    w("| Method | Path | Auth |")
    w("|---|---|---|")
    for m, p, auth in routes():
        w(f"| {m} | {code(p)} | {auth} |")
    w("")

    # 6. CLI
    w("## Binary CLI flags")
    w("")
    w("`white-whale [global flags] <infer|bench|verify|serve|top> [flags]` (`src/main.rs`, clap). Global flags apply to every subcommand except `top`. Production runs `serve` (see the `command:` of the compose files). `top` is the dashboard ([docs/dashboard.md](docs/dashboard.md)): it needs no GPU or model, only HTTP to a running server, and takes the `ww-top` flags (`ww-top/src/cli.rs`).")
    w("")
    w("| Scope | Flag | Default | Effect |")
    w("|---|---|---|---|")
    for k, e in meta["cli"].items():
        scope, flag = k.split(" ", 1)
        w(f"| {scope} | {code(flag)} | {code(e['default'])} | {cell(e['effect'])} |")
    w("")

    # 7. Compose
    w("## Compose files and profiles")
    w("")
    w("Combine with `-f` in the order shown (later files win per key): `docker compose --env-file deploy/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml up -d`. Older overlays and their measurements: `deploy/profiles/README.md`.")
    w("")
    w("| File | Image | Sets | Purpose | How to combine |")
    w("|---|---|---|---|---|")
    for k, e in meta["compose"].items():
        image, sets = compose_summary(k)
        w(f"| {code(k)} | {code(image) if image else ''} | {cell(sets)} | {cell(e['purpose'])} | {cell(e['combine'])} |")
    w("")

    # 8. Harness
    w("## Harness variables")
    w("")
    w("Driver variables of `benchmarks/harness/` (`lib.sh`, `warm_bracket.sh`). Engine settings come from `benchmarks/harness/production.env` through `override.yml`; every driver also takes `ENV=VAL` arguments, applied last. Arm syntax (`C`, `NAME:FLAG=VAL[,FLAG=VAL]`, `GATE:...`) and phases: `benchmarks/harness/README.md`, \"Warm bracket mode\".")
    w("")
    w("| Variable | Default | Meaning |")
    w("|---|---|---|")
    for n, e in meta["harness"].items():
        w(f"| {code(n)} | {cell(e['default'])} | {cell(e['meaning'])} |")
    w("")
    return "\n".join(L)


def render_example(meta) -> str:
    """deploy/.env.example: one short comment per setup variable, defaults commented out."""
    L = ["# White Whale setup: copy to deploy/.env (gitignored) and pass it to Compose with --env-file:",
         "#   docker compose --env-file deploy/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml up -d",
         "# The published image's single file reads deploy/.env by itself (the .env beside it):",
         "#   docker compose -f deploy/compose.published.yml up -d",
         "# Generated by python3 tools/gen_configuration.py from tools/configuration.toml; do not edit by hand.",
         "# Full table (defaults, effects, where each name is used): CONFIGURATION.md, \"Setup variables\".",
         "# A commented line shows the default unless its comment says otherwise; set only what differs.",
         "# No quotes, no ~ (Compose does not expand it); an empty value means \"use the default\" unless its comment says otherwise.",
         ""]
    mentions = []
    for n, e in meta["setup"].items():
        mode = e.get("example_mode", "commented")
        if mode == "mention":
            mentions.append(f"# {n}: {e['example']}")
            continue
        value = e.get("example_value", e["default"])
        L.append(f"# {e['example']}")
        L.append(f"{'' if mode == 'set' else '#'}{n}={value}")
        L.append("")
    flags = [(n, f) for n, f in meta.get("flags", {}).items() if f.get("example")]
    if flags:
        L.append("# ---- Engine settings (optional; read by the engine) ----")
        L.append("")
        for n, f in flags:
            L.append(f"# {f['example']}")
            L.append(f"{'' if f.get('example_mode') == 'set' else '#'}{n}={f.get('example_value', '')}")
            L.append("")
    L.append("# Also recognised (not set in this template):")
    L += mentions
    return "\n".join(L) + "\n"


def anchor(title: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")


def compose_summary(path):
    text = (REPO / path).read_text()
    m = re.search(r"^    image: (.+)$", text, re.M)
    image = interpolate(m.group(1).strip()) if m else ""
    env = environment(path)
    parts = []
    if env:
        names = list(env)
        parts.append(f"{len(names)} environment {'entry' if len(names) == 1 else 'entries'}" + (f": {', '.join(names)}" if len(names) <= 8 else ""))
    cm = re.search(r"^    command: (.+)$", text, re.M)
    if cm:
        parts.append("command: " + interpolate(cm.group(1)).replace('"', "").strip("[]").replace(", ", " "))
    if re.search(r"^    entrypoint:", text, re.M):
        parts.append("entrypoint")
    if re.search(r"^    volumes:", text, re.M):
        parts.append("volumes")
    return image, "; ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if CONFIGURATION.md is stale")
    args = ap.parse_args()
    try:
        meta = tomllib.loads(META.read_text())
        flags, unread = registry()
        switch = switchable()
        validate(meta, flags, unread, switch)
        text = render(meta, flags, switch)
    except Fail as e:
        print(f"gen_configuration: {e}", file=sys.stderr)
        return 2
    example = render_example(meta)
    if args.check:
        stale = [p.name for p, body in ((OUT, text), (EXAMPLE, example)) if not p.exists() or p.read_text() != body]
        if stale:
            print(f"{' and '.join(stale)} stale: run python3 tools/gen_configuration.py", file=sys.stderr)
            return 1
        return 0
    EXAMPLE.write_text(example)
    OUT.write_text(text)
    print(f"CONFIGURATION.md: {len(flags)} engine flags, {len(switch)} switchable, {len(meta['setup'])} setup variables, "
          f"{len(routes())} routes, {len(meta['cli'])} CLI flags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
