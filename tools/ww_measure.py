#!/usr/bin/env python3
"""Timed-window markers for Python drivers and session scripts (the same protocol as benchmarks/harness/lib.sh
measure_begin / measure_end; read by tools/ww_build.sh, which freezes builds while a window is open).

Library:  import ww_measure; with ww_measure.window("arm-1 c6"): run_the_timed_client()
CLI:      python3 tools/ww_measure.py run LABEL -- CMD [ARGS...]   mark a window around CMD (exit status: CMD's)
          python3 tools/ww_measure.py status                       live windows and protocol lines

Marker files (one line per process, `pid=<pid> session=<name> label=<label> driver=<name> since=<time>`):
WW_MEASURING_FILE (default /tmp/ww-measuring) and WW_MEASURING_PROTOCOL (default /tmp/ww-measuring-protocol).
A line counts while its pid lives. Nested windows in one process only count: the outermost begin / end edit the file.
begin() waits (<= WW_MEASURE_ACK_S, 30 s) until no build in WW_BUILD_STATE_DIR (default /tmp/ww-build.d) is running.
"""
import contextlib
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # runs under python3 -I
import ww_env  # noqa: E402  (WW_* names, legacy-prefix alias)

_depth = 0


def measuring_file() -> Path:
    return Path(ww_env.get("WW_MEASURING_FILE") or "/tmp/ww-measuring")


def protocol_file() -> Path:
    return Path(ww_env.get("WW_MEASURING_PROTOCOL") or "/tmp/ww-measuring-protocol")


def _alive(pid: str) -> bool:
    return pid.isdigit() and Path(f"/proc/{pid}").is_dir()


def _pid_of(line: str) -> str:
    return line.split(" ", 1)[0].removeprefix("pid=") if line.startswith("pid=") else ""


def line(label: str, driver: str | None = None) -> str:
    session = Path(ww_env.get("WW_SESSION_DIR") or ww_env.get("WW_BENCH_OUT") or "harness").name
    driver = driver or Path(sys.argv[0] or "python").name
    build = ww_env.get("WW_BUILD_INSIDE")
    return (f"pid={os.getpid()} session={session.replace(' ', '_')} label={label.replace(' ', '_')} "
            f"driver={driver.replace(' ', '_')}" + (f" build={build}" if build else "")
            + f" since={datetime.now().astimezone().isoformat(timespec='seconds')}")


def _edit(path: Path, new_line: str | None) -> None:
    """Replace (new_line) or remove (None) this process's line; drop dead pids; remove an empty file."""
    with open(f"{path}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            old = path.read_text().splitlines()
        except OSError:
            old = []
        me = str(os.getpid())
        keep = [l for l in old if _pid_of(l) != me and _alive(_pid_of(l))]
        if new_line:
            keep.append(new_line)
        if keep:
            tmp = Path(f"{path}.tmp.{me}")
            tmp.write_text("".join(l + "\n" for l in keep))
            tmp.replace(path)
        else:
            with contextlib.suppress(OSError):
                path.unlink()


def live(path: Path) -> list[str]:
    try:
        return [l for l in path.read_text().splitlines() if _alive(_pid_of(l))]
    except OSError:
        return []


def wait_builds(ack_s: float | None = None) -> float:
    """Wait until every build in WW_BUILD_STATE_DIR reports frozen (or waiting); returns the seconds waited."""
    d = Path(ww_env.get("WW_BUILD_STATE_DIR") or "/tmp/ww-build.d")
    limit = float(ww_env.get("WW_MEASURE_ACK_S") or 30) if ack_s is None else ack_s
    me = ww_env.get("WW_BUILD_INSIDE", "")
    t0 = time.monotonic()
    while True:
        busy = []
        for f in (sorted(d.iterdir()) if d.is_dir() else []):
            try:
                l = f.read_text().splitlines()[0]
            except (OSError, IndexError):
                continue
            p = _pid_of(l)
            if p != me and _alive(p) and " state=running " in f" {l} ":
                busy.append(p)
        waited = time.monotonic() - t0
        if not busy:
            if waited >= 1:
                print(f"measure_begin: waited {waited:.0f} s for builds to freeze", file=sys.stderr)
            return waited
        if waited >= limit:
            print(f"measure_begin: build {busy[0]} still running after {waited:.0f} s; measuring anyway",
                  file=sys.stderr)
            return waited
        time.sleep(0.5)


def begin(label: str) -> None:
    global _depth
    _depth += 1
    if _depth == 1:
        _edit(measuring_file(), line(label))
        wait_builds()


def end() -> None:
    global _depth
    if _depth <= 0:
        return
    _depth -= 1
    if _depth == 0:
        _edit(measuring_file(), None)


def clear() -> None:
    global _depth
    _depth = 0
    _edit(measuring_file(), None)


@contextlib.contextmanager
def window(label: str, enabled: bool = True):
    """Mark a timed window around the block (no-op when enabled is false: mock and dry runs)."""
    if not enabled:
        yield
        return
    begin(label)
    try:
        yield
    finally:
        end()


def gpu_lock_fds() -> tuple[int, ...]:
    """The session's GPU job lock descriptor (WW_GPU_LOCK_FD, benchmarks/harness/README.md "GPU job lock") when it is
    open here: passed down to CMD, which subprocess would otherwise close, so the drivers CMD runs inherit the lock."""
    try:
        fd = int(ww_env.get("WW_GPU_LOCK_FD", ""))
        os.fstat(fd)
    except (ValueError, OSError):
        return ()
    return (fd,) if fd > 2 else ()


def main(argv: list[str]) -> int:
    if argv[:1] == ["status"]:
        for name, path in (("windows", measuring_file()), ("protocol", protocol_file())):
            rows = live(path)
            print(f"{name} ({path}): {'; '.join(rows) if rows else 'none'}")
        return 0
    if len(argv) >= 3 and argv[0] == "run" and "--" in argv:
        i = argv.index("--")
        label, cmd = " ".join(argv[1:i]) or "window", argv[i + 1:]
        if not cmd:
            print("ww_measure: run LABEL -- CMD [ARGS...]", file=sys.stderr)
            return 64
        with window(label):
            return subprocess.run(cmd, pass_fds=gpu_lock_fds()).returncode
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
