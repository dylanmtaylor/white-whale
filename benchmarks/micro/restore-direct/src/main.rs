//! WW_PREFIX_RESTORE_DIRECT micro-benchmark: one prefix snapshot read + verified per run, cold
//! (`posix_fadvise(DONTNEED)` on the file before each run; no root needed), ms per file.
//!
//! - `sync`: today's synchronous restore (src/prefix.rs `read_file_with`, no pipeline): header, `read_exact` of the
//!   payload into a fresh `Vec`, then the digest on the same thread.
//! - `pipelined`: today's `WW_PREFIX_RESTORE_ASYNC` reader (`read_hashed`, 64 MiB pieces on a scoped reader thread,
//!   hashed on the calling thread as they arrive).
//! - `direct C xN`: the engine's `prefix_direct_io::read` (O_DIRECT, C-byte pieces, N workers, in-order digest).
//! - six at once: six files read concurrently (six async readers), pipelined vs direct.
//! - `REGIMES=1` adds two non-cold regimes on the XXH3 file (review 2026-12-13): `warm` (the file resident in the
//!   page cache, as for a snapshot read again soon after an earlier read) and `dirty` (rewritten buffered without
//!   fsync right before the read, as the persist thread leaves a just-stored snapshot; `O_DIRECT` must write the
//!   range back first). The rewrite is outside the timed region.
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[allow(dead_code)]
#[path = "../../../../src/prefix_direct_io.rs"]
mod prefix_direct_io;

const HEADER: usize = 72;
const MIB: usize = 1 << 20;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Sha256,
    Xxh3,
}
enum Hasher {
    Sha(Sha256),
    X(Box<twox_hash::XxHash3_128>),
}
impl Kind {
    fn of(magic: &[u8]) -> Option<Kind> {
        match magic {
            b"DS4KV004" => Some(Kind::Sha256),
            b"DS4KV4X3" => Some(Kind::Xxh3),
            _ => None,
        }
    }
    fn magic(self) -> &'static [u8; 8] {
        match self {
            Kind::Sha256 => b"DS4KV004",
            Kind::Xxh3 => b"DS4KV4X3",
        }
    }
    fn hasher(self) -> Hasher {
        match self {
            Kind::Sha256 => Hasher::Sha(Sha256::new()),
            Kind::Xxh3 => Hasher::X(Box::new(twox_hash::XxHash3_128::new())),
        }
    }
}
impl Hasher {
    fn update(&mut self, d: &[u8]) {
        match self {
            Hasher::Sha(h) => h.update(d),
            Hasher::X(h) => h.write(d),
        }
    }
    fn finish(self) -> [u8; 32] {
        match self {
            Hasher::Sha(h) => h.finalize().into(),
            Hasher::X(h) => {
                let mut o = [0u8; 32];
                o[..16].copy_from_slice(&h.finish_128().to_be_bytes());
                o
            }
        }
    }
}
fn digest(kind: Kind, d: &[u8]) -> [u8; 32] {
    let mut h = kind.hasher();
    h.update(d);
    h.finish()
}

fn drop_cache(path: &Path) -> Result<()> {
    let f = File::open(path)?;
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    ensure!(rc == 0, "posix_fadvise failed: {rc}");
    Ok(())
}

/// Today's synchronous path; returns the payload length.
fn sync_read(path: &Path) -> Result<usize> {
    let mut f = File::open(path)?;
    let total = f.metadata()?.len() as usize;
    let mut header = [0u8; HEADER];
    f.read_exact(&mut header)?;
    let kind = Kind::of(&header[..8]).context("magic")?;
    let mut data = vec![0u8; total - HEADER];
    f.read_exact(&mut data)?;
    ensure!(digest(kind, &data)[..] == header[40..], "damaged");
    Ok(data.len())
}

/// Today's async reader (`read_hashed`).
fn pipelined_read(path: &Path, chunk: usize) -> Result<usize> {
    let mut f = File::open(path)?;
    let total = f.metadata()?.len() as usize;
    let mut header = [0u8; HEADER];
    f.read_exact(&mut header)?;
    let kind = Kind::of(&header[..8]).context("magic")?;
    let mut data = vec![0u8; total - HEADER];
    let mut hasher = kind.hasher();
    std::thread::scope(|scope| -> Result<()> {
        let (filled, pieces) = std::sync::mpsc::sync_channel::<&[u8]>(2);
        let targets = data.chunks_mut(chunk);
        let f = &mut f;
        let reader = scope.spawn(move || -> std::io::Result<()> {
            for piece in targets {
                f.read_exact(piece)?;
                let piece: &[u8] = piece;
                if filled.send(piece).is_err() {
                    break;
                }
            }
            Ok(())
        });
        for piece in pieces {
            hasher.update(piece);
        }
        reader.join().unwrap()?;
        Ok(())
    })?;
    ensure!(hasher.finish()[..] == header[40..], "damaged");
    Ok(data.len())
}

/// The engine's direct read.
fn direct_read(path: &Path, chunk: usize, threads: usize) -> Result<usize> {
    let total = std::fs::metadata(path)?.len() as usize;
    let mut want = [0u8; 32];
    let out = prefix_direct_io::read(
        path,
        total,
        HEADER,
        chunk,
        threads,
        |h| {
            want.copy_from_slice(&h[40..72]);
            Kind::of(&h[..8]).map(|k| k.hasher()).context("magic")
        },
        |s, d| s.update(d),
    )?;
    match out {
        prefix_direct_io::Outcome::Read { data, state, .. } => {
            ensure!(state.finish() == want, "damaged");
            Ok(data.len() - HEADER)
        }
        prefix_direct_io::Outcome::Unsupported(e) => anyhow::bail!("O_DIRECT unsupported: {e}"),
    }
}

fn copy_as(src: &[u8], kind: Kind, path: &Path) -> Result<()> {
    write_as(src, kind, path, true)
}

/// `copy_as`; `sync` = false leaves the pages dirty (the engine's persist path does not fsync).
fn write_as(src: &[u8], kind: Kind, path: &Path, sync: bool) -> Result<()> {
    let payload = &src[HEADER..];
    let mut f = File::create(path)?;
    f.write_all(kind.magic())?;
    f.write_all(&src[8..40])?;
    f.write_all(&digest(kind, payload))?;
    f.write_all(payload)?;
    if sync {
        f.sync_all()?;
    }
    Ok(())
}

fn stats(mut v: Vec<f64>) -> String {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    format!("{:8.1} {:8.1} {:8.1}", v[0], v[v.len() / 2], v[v.len() - 1])
}

type Case<'a> = (String, Box<dyn Fn() -> Result<usize> + 'a>);

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: restore-direct-bench SNAPSHOT.kv SCRATCH_DIR");
    let src = PathBuf::from(&args[1]);
    let dir = PathBuf::from(&args[2]);
    let runs: usize = std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    std::fs::create_dir(&dir).context("SCRATCH_DIR must be new")?;
    let result = (|| -> Result<()> {
        let image = std::fs::read(&src)?;
        let kind = Kind::of(&image[..8]).context("source magic")?;
        ensure!(digest(kind, &image[HEADER..])[..] == image[40..72], "source snapshot does not verify");
        println!("source: {} ({} bytes, {:?}); scratch {}", src.display(), image.len(), kind, dir.display());
        let files = [(Kind::Sha256, dir.join("sha256.kv")), (Kind::Xxh3, dir.join("xxh3.kv"))];
        for (k, p) in &files {
            copy_as(&image, *k, p)?;
        }
        let six: Vec<PathBuf> = (0..6).map(|i| dir.join(format!("six-{i}.kv"))).collect();
        for p in &six {
            copy_as(&image, Kind::Xxh3, p)?;
        }
        let regimes = std::env::var("REGIMES").is_ok_and(|v| v == "1");
        let image = regimes.then_some(image);
        println!("{:<34} {:>8} {:>8} {:>8}   (ms per file, cold, {runs} runs)", "path", "min", "median", "max");
        for (k, p) in &files {
            let mut cases: Vec<Case> = vec![
                ("sync (today, sync restore)".into(), Box::new(|| sync_read(p))),
                ("pipelined 64 MiB (today, async)".into(), Box::new(|| pipelined_read(p, 64 * MIB))),
            ];
            for t in [1usize, 2, 4, 8] {
                cases.push((format!("direct 64 MiB x{t}"), Box::new(move || direct_read(p, 64 * MIB, t))));
            }
            for t in [4usize, 8] {
                cases.push((format!("direct 16 MiB x{t}"), Box::new(move || direct_read(p, 16 * MIB, t))));
            }
            println!("-- {:?} file", k);
            for (name, f) in &cases {
                let mut v = vec![];
                for _ in 0..runs {
                    drop_cache(p)?;
                    let t0 = Instant::now();
                    f()?;
                    v.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                println!("{:<34} {}", name, stats(v));
            }
        }
        if let Some(image) = &image {
            let p = &files[1].1;
            let cases: Vec<Case> = vec![
                ("sync (today, sync restore)".into(), Box::new(|| sync_read(p))),
                ("pipelined 64 MiB (today, async)".into(), Box::new(|| pipelined_read(p, 64 * MIB))),
                ("direct 64 MiB x4".into(), Box::new(|| direct_read(p, 64 * MIB, 4))),
            ];
            for regime in ["warm", "dirty"] {
                println!("-- Xxh3 file, {regime} (ms per file, {runs} runs)");
                for (name, f) in &cases {
                    let mut v = vec![];
                    for _ in 0..runs {
                        if regime == "warm" {
                            sync_read(p)?; // resident in the page cache
                        } else {
                            write_as(image, Kind::Xxh3, p, false)?;
                        }
                        let t0 = Instant::now();
                        f()?;
                        v.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    println!("{:<34} {}", name, stats(v));
                }
            }
            copy_as(image, Kind::Xxh3, p)?;
        }
        drop(image);
        println!("-- six XXH3 files at once (six readers), wall ms for all six");
        for (name, t) in [("pipelined 64 MiB, six", 0usize), ("direct 64 MiB x4 each, six", 4), ("direct 64 MiB x2 each, six", 2)] {
            let mut v = vec![];
            for _ in 0..runs {
                for p in &six {
                    drop_cache(p)?;
                }
                let t0 = Instant::now();
                std::thread::scope(|s| -> Result<()> {
                    let hs: Vec<_> = six
                        .iter()
                        .map(|p| {
                            s.spawn(move || if t == 0 { pipelined_read(p, 64 * MIB) } else { direct_read(p, 64 * MIB, t) })
                        })
                        .collect();
                    for h in hs {
                        h.join().unwrap()?;
                    }
                    Ok(())
                })?;
                v.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("{:<34} {}", name, stats(v));
        }
        Ok(())
    })();
    std::fs::remove_dir_all(&dir)?;
    result
}
