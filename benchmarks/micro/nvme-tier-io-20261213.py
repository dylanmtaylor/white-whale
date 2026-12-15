#!/usr/bin/env python3
"""NVMe paths of the PCIe audit (docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md, section 5).

Model-free and GPU-free. Three groups, each a few minutes:

  tier    the prefix / live-KV disk tier on /home (Samsung 9100 PRO, Gen5 x4): one 722.8 MB snapshot file
          written and read the way src/prefix.rs does it today (single-thread buffered write_all / read_exact,
          SHA-256 on the same thread) against O_DIRECT parallel 16 MiB I/O and per-16 MiB-chunk parallel hashing
          (the E1b file-format model; BLAKE3 too if the `blake3` module is importable).
  seq     sequential reads of one checkpoint shard on /mnt/models (boot load: cold plan + hot set read
          ~200 GB at ~3 GB/s today): buffered single thread vs O_DIRECT at queue depth 1/4/8/16. Read-only.
  random  Engram-like random 4 KiB reads on the two Engram shards (47/48) with O_DIRECT at queue depth
          1..64 (a small C helper, compiled with cc; falls back to Python threads). Read-only.

Run with production stopped (the disks are shared with the engine), e.g.:
  python3 -I benchmarks/micro/nvme-tier-io-20261213.py all | tee nvme-io.txt
Options: --tier-dir (default ~/.cache/white-whale/pcie-audit-scratch, removed afterwards; needs ~7.5 GB free),
         --model-dir (default /mnt/models/dsv41-flash-1214-exl3), --threads (default 8), --size-mb (default 722.8).
No root needed: cold reads use O_DIRECT or POSIX_FADV_DONTNEED on the test's own file.
"""
import argparse
import concurrent.futures as cf
import hashlib
import mmap
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PIECE = 16 << 20
ALIGN = 4096


def aligned(n):
    return mmap.mmap(-1, (n + ALIGN - 1) // ALIGN * ALIGN)


def gbps(nbytes, s):
    return f"{nbytes / s / 1e9:6.2f} GB/s"


def line(name, s, nbytes):
    print(f"{name:<64} {s * 1e3:9.1f} ms  {gbps(nbytes, s)}", flush=True)


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd) if os.access(path, os.W_OK) else None
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def odirect_read(path, size, threads, piece=PIECE, offset=0):
    """Read [offset, offset+size) with O_DIRECT, `threads` pieces in flight."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    bufs = [aligned(piece) for _ in range(threads)]
    starts = list(range(offset, offset + size, piece))

    def work(i):
        buf = bufs[i % threads]
        total = 0
        for off in starts[i::threads]:
            n = os.preadv(fd, [buf], off)
            total += n
        return total

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(threads) as ex:
        got = sum(ex.map(work, range(threads)))
    s = time.perf_counter() - t0
    os.close(fd)
    return s, got


def tier(args):
    size = int(args.size_mb * 1e6) // ALIGN * ALIGN
    root = Path(args.tier_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < 10 * size:
        sys.exit(f"tier: {root} has {free / 1e9:.1f} GB free, need {10 * size / 1e9:.1f}")
    data = os.urandom(size)
    print(f"== tier: {size / 1e6:.1f} MB snapshot in {root}")
    try:
        # --- writes: today's persist thread = SHA-256 of the image, then buffered write_all, rename (no fsync).
        for rep in range(2):
            p = root / f"today-{rep}.kv"
            t0 = time.perf_counter(); digest = hashlib.sha256(data).digest(); h = time.perf_counter() - t0
            t0 = time.perf_counter()
            with open(p, "wb") as f:
                f.write(b"WWKV0001" + bytes(32) + digest)
                f.write(data)
            w = time.perf_counter() - t0
            t0 = time.perf_counter(); fd = os.open(p, os.O_RDONLY); os.fsync(fd); os.close(fd); fs = time.perf_counter() - t0
            line(f"write today: SHA-256 (1 thread)", h, size)
            line(f"write today: buffered write_all (page cache, no fsync)", w, size)
            line(f"write today: later writeback (fsync)", fs, size)
        # O_DIRECT parallel write (no page-cache copy left behind)
        p = root / "direct.kv"
        buf = aligned(size); buf.write(data)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o600)
        os.ftruncate(fd, size)
        starts = list(range(0, size, PIECE))
        mv = memoryview(buf)
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(args.threads) as ex:
            list(ex.map(lambda off: os.pwritev(fd, [mv[off:off + PIECE]], off), starts))
        os.fsync(fd)
        w = time.perf_counter() - t0
        os.close(fd)
        line(f"write O_DIRECT 16 MiB x {args.threads} threads + fsync", w, size)
        mv.release()
        buf.close()

        # --- reads: today's read_blob = File::open, read_exact into a fresh Vec, SHA-256 on the same thread.
        p = root / "today-0.kv"
        for state in ("cold", "warm"):
            if state == "cold":
                drop_cache(p)
            t0 = time.perf_counter()
            with open(p, "rb", buffering=0) as f:
                out = bytearray(size + 72)
                n = f.readinto(out)
            r = time.perf_counter() - t0
            t0 = time.perf_counter(); hashlib.sha256(memoryview(out)[72:n]).digest(); h = time.perf_counter() - t0
            line(f"read today ({state}): buffered read_exact (1 thread)", r, size)
            line(f"read today ({state}): SHA-256 (1 thread)", h, size)
            del out
        for th in (1, 4, args.threads, 16):
            drop_cache(p)
            s, got = odirect_read(str(p), size, th)
            line(f"read O_DIRECT 16 MiB pieces, {th} in flight (cold)", s, got)
        # --- hashing: per-16 MiB chunk SHA-256 on N threads (hashlib releases the GIL), BLAKE3 if present.
        view = memoryview(data)
        for th in (1, 4, args.threads, 16):
            t0 = time.perf_counter()
            with cf.ThreadPoolExecutor(th) as ex:
                list(ex.map(lambda off: hashlib.sha256(view[off:off + PIECE]).digest(), range(0, size, PIECE)))
            line(f"SHA-256 per 16 MiB chunk on {th} threads (E1b model)", time.perf_counter() - t0, size)
        try:
            import blake3  # noqa: PLC0415  (optional)
            for th in (1, args.threads):
                t0 = time.perf_counter()
                blake3.blake3(data, max_threads=th).digest()
                line(f"BLAKE3 whole image, max_threads={th}", time.perf_counter() - t0, size)
        except ImportError:
            print("BLAKE3: module not installed (pip install blake3 in a venv to include it)")
        # --- six snapshots read + hashed in parallel (E1 model: one worker per restore), cold.
        for i in range(6):
            q = root / f"six-{i}.kv"
            if not q.exists():
                shutil.copyfile(p, q)
            drop_cache(q)

        def restore(i):
            q = root / f"six-{i}.kv"
            with open(q, "rb", buffering=0) as f:
                b = bytearray(size + 72)
                n = f.readinto(b)
            hashlib.sha256(memoryview(b)[72:n]).digest()
            return n

        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(6) as ex:
            got = sum(ex.map(restore, range(6)))
        line("six cold restores in parallel, today's read+SHA per worker", time.perf_counter() - t0, got)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def seq(args):
    shard = Path(args.model_dir) / "model-00010-of-00048.safetensors"
    size = min(os.path.getsize(shard), 4 << 30) // ALIGN * ALIGN
    print(f"== seq: {size / 1e9:.2f} GB of {shard}")
    drop_cache(shard)
    t0 = time.perf_counter()
    with open(shard, "rb", buffering=0) as f:
        buf = bytearray(8 << 20)
        left = size
        while left > 0:
            left -= f.readinto(buf)
    line("buffered 8 MiB reads, 1 thread (cold)", time.perf_counter() - t0, size)
    drop_cache(shard)
    for th in (1, 4, 8, 16):
        s, got = odirect_read(str(shard), size, th, piece=8 << 20)
        line(f"O_DIRECT 8 MiB reads, {th} in flight", s, got)


C_HELPER = r"""
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
static int fd[2]; static long long len[2]; static int ops;
static void *run(void *arg) {
    unsigned s = (unsigned)(long)arg * 2654435761u + 1;
    void *b; if (posix_memalign(&b, 4096, 4096)) return 0;
    for (int i = 0; i < ops; ++i) {
        s = s * 1103515245u + 12345u; int f = s & 1;
        long long page = ((long long)rand_r(&s) << 16 ^ rand_r(&s)) % (len[f] / 4096);
        if (pread(fd[f], b, 4096, page * 4096) != 4096) { perror("pread"); exit(1); }
    }
    free(b); return 0;
}
int main(int c, char **v) {
    int qd = atoi(v[3]); ops = atoi(v[4]);
    for (int i = 0; i < 2; ++i) { fd[i] = open(v[1 + i], O_RDONLY | O_DIRECT); len[i] = lseek(fd[i], 0, SEEK_END); }
    pthread_t t[256]; struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    for (long i = 0; i < qd; ++i) pthread_create(&t[i], 0, run, (void *)i);
    for (int i = 0; i < qd; ++i) pthread_join(t[i], 0);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
    printf("%d %.6f\n", qd, s); return 0;
}
"""


def random_reads(args):
    shards = [str(Path(args.model_dir) / f"model-000{i}-of-00048.safetensors") for i in (47, 48)]
    print(f"== random: O_DIRECT 4 KiB reads over the two Engram shards ({', '.join(Path(s).name for s in shards)})")
    tmp = Path(tempfile.mkdtemp(prefix="ww-nvme-"))
    try:
        exe = None
        if shutil.which("cc"):
            src = tmp / "rr.c"
            src.write_text(C_HELPER)
            exe = tmp / "rr"
            if subprocess.run(["cc", "-O2", "-pthread", "-o", str(exe), str(src)]).returncode:
                exe = None
        for qd in (1, 4, 8, 24, 32, 64):
            ops = 20000 if qd >= 8 else 5000
            if exe:
                out = subprocess.run([str(exe), *shards, str(qd), str(ops)], capture_output=True, text=True, check=True)
                s = float(out.stdout.split()[1])
            else:
                fds = [os.open(p, os.O_RDONLY | os.O_DIRECT) for p in shards]
                sizes = [os.fstat(f).st_size // 4096 for f in fds]

                def work(seed):
                    rng = random.Random(seed); b = aligned(4096)
                    for _ in range(ops):
                        f = rng.randrange(2)
                        os.preadv(fds[f], [b], rng.randrange(sizes[f]) * 4096)

                t0 = time.perf_counter()
                with cf.ThreadPoolExecutor(qd) as ex:
                    list(ex.map(work, range(qd)))
                s = time.perf_counter() - t0
                for f in fds:
                    os.close(f)
            n = qd * ops
            print(f"QD {qd:3d}: {n / s / 1e3:8.1f} k IOPS  {n * 4096 / s / 1e9:6.2f} GB/s  "
                  f"mean latency {s / ops * 1e6:7.1f} us{'' if exe else '  (python threads: lower bound)'}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", choices=["tier", "seq", "random", "all"])
    ap.add_argument("--tier-dir", default="~/.cache/white-whale/pcie-audit-scratch")
    ap.add_argument("--model-dir", default="/mnt/models/dsv41-flash-1214-exl3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--size-mb", type=float, default=722.8)
    args = ap.parse_args()
    if args.group in ("tier", "all"):
        tier(args)
    if args.group in ("seq", "all"):
        seq(args)
    if args.group in ("random", "all"):
        random_reads(args)


if __name__ == "__main__":
    main()
