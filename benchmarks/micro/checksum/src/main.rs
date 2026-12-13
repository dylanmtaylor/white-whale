//! Prefix snapshot checksum micro-benchmark (docs/notes/context-restore-400k-2026-12-13.md §8.3).
//!
//! A 722.8 MB payload, the size of a ~401k-token `last_prefix` snapshot. Prints, per hash:
//! 1. in memory, one thread (and BLAKE3 / chunked SHA-256 on several threads);
//! 2. a file read from the page cache (zero-filled buffer vs `read_to_end`);
//! 3. a cold file (dropped from the page cache with `posix_fadvise(DONTNEED)` before each run, only this file),
//!    read end to end: sequential (read, then hash) and pipelined (64 MiB pieces hashed while the next one is
//!    read: the engine's `WW_PREFIX_RESTORE_ASYNC` reader path, `PrefixCache::read_hashed`).
//!
//! Build it twice (see Cargo.toml): portable (what the default image runs) and native (`-C target-cpu`,
//! `--features native` adds gxhash, which only builds with AES/AVX2 target features).
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{io::Read, os::fd::AsRawFd, path::Path, time::Instant};

const N: usize = 722_805_848 - 72;
const PIECE: usize = 64 << 20;

enum H {
    Sha256(Sha256),
    Blake3(Box<blake3::Hasher>),
    /// XXH3-128, `twox-hash`: AVX2 / SSE2 picked at run time.
    Xxh3(Box<twox_hash::XxHash3_128>),
    /// XXH3-128, `xxhash-rust`: the path is chosen at compile time (SSE2 on a portable build).
    Xxh3Rust(Box<xxhash_rust::xxh3::Xxh3>),
    /// CRC32C, SSE4.2 at run time. 32 bits: a speed reference, a weaker guard.
    Crc32c(u32),
    /// gxhash 128 (native builds only).
    #[cfg(feature = "native")]
    Gx(Box<gxhash::GxHasher>),
    None,
}

impl H {
    fn new(name: &str) -> Self {
        match name {
            "sha256" => H::Sha256(Sha256::new()),
            "blake3" => H::Blake3(Box::new(blake3::Hasher::new())),
            "xxh3" => H::Xxh3(Box::new(twox_hash::XxHash3_128::new())),
            "xxh3-rust" => H::Xxh3Rust(Box::new(xxhash_rust::xxh3::Xxh3::new())),
            "crc32c" => H::Crc32c(0),
            #[cfg(feature = "native")]
            "gxhash" => H::Gx(Box::new(gxhash::GxHasher::with_seed(0))),
            _ => H::None,
        }
    }
    fn update(&mut self, d: &[u8]) {
        match self {
            H::Sha256(h) => h.update(d),
            H::Blake3(h) => {
                h.update(d);
            }
            H::Xxh3(h) => h.write(d),
            H::Xxh3Rust(h) => h.update(d),
            H::Crc32c(c) => *c = crc32c::crc32c_append(*c, d),
            #[cfg(feature = "native")]
            H::Gx(h) => std::hash::Hasher::write(h.as_mut(), d),
            H::None => (),
        }
    }
    fn finish(self) -> Vec<u8> {
        match self {
            H::Sha256(h) => h.finalize().to_vec(),
            H::Blake3(h) => h.finalize().as_bytes().to_vec(),
            H::Xxh3(h) => h.finish_128().to_be_bytes().to_vec(),
            H::Xxh3Rust(h) => h.digest128().to_be_bytes().to_vec(),
            H::Crc32c(c) => c.to_be_bytes().to_vec(),
            #[cfg(feature = "native")]
            H::Gx(h) => h.finish_u128().to_be_bytes().to_vec(),
            H::None => vec![0],
        }
    }
}

fn algos() -> Vec<&'static str> {
    let mut v = vec!["sha256", "blake3", "xxh3", "xxh3-rust", "crc32c"];
    if cfg!(feature = "native") {
        v.push("gxhash");
    }
    v
}

/// Runs `f` `rounds` times; prints each run; returns the best ms.
fn time(name: &str, rounds: usize, f: &dyn Fn() -> Vec<u8>) -> f64 {
    let mut best = f64::MAX;
    for round in 0..rounds {
        let t = Instant::now();
        let digest = f();
        let s = t.elapsed().as_secs_f64();
        best = best.min(s * 1e3);
        println!(
            "  {name:<36} run {round}: {:8.1} ms {:6.2} GB/s  {:02x?}",
            s * 1e3,
            N as f64 / s / 1e9,
            &digest[..digest.len().min(4)]
        );
    }
    best
}

fn evict(path: &Path) {
    let f = std::fs::File::open(path).unwrap();
    f.sync_all().unwrap();
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    assert_eq!(rc, 0, "posix_fadvise");
}

/// Read `path` (N bytes) into a zero-filled buffer and hash it with `name`, sequentially or pipelined.
fn read_and_hash(path: &Path, name: &str, pipelined: bool) -> Vec<u8> {
    let mut f = std::fs::File::open(path).unwrap();
    let mut v = vec![0u8; N];
    let mut h = H::new(name);
    if pipelined {
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<&[u8]>(2);
            let targets = v.chunks_mut(PIECE);
            let f = &mut f;
            s.spawn(move || {
                for t in targets {
                    f.read_exact(t).unwrap();
                    let t: &[u8] = t;
                    tx.send(t).unwrap();
                }
            });
            for c in rx {
                h.update(c);
            }
        });
    } else {
        f.read_exact(&mut v).unwrap();
        h.update(&v);
    }
    h.finish()
}

fn main() {
    // MODE: `memory` (section 1 only: no disk I/O) or `all`; DIR: where the test file goes.
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let dir = std::env::args().nth(2).unwrap_or_else(|| "target".into());
    let build = if cfg!(feature = "native") { "native" } else { "portable" };
    println!(
        "build: {build}; compiled with avx512f={} avx2={} aes={} sse4.2={}; run time avx512f={} avx2={} sha={}",
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "aes"),
        cfg!(target_feature = "sse4.2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("sha"),
    );
    let data: Vec<u8> = (0..N).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let mut summary = Vec::new();

    println!("== 1. in memory, {N} bytes, one thread");
    for name in algos() {
        let ms = time(name, 3, &|| {
            let mut h = H::new(name);
            h.update(&data);
            h.finish()
        });
        summary.push((format!("memory {name}"), ms));
    }
    // Streaming = one-shot for the two engine candidates (the file digest is over the whole payload).
    assert_eq!(H::new("xxh3").finish(), twox_hash::XxHash3_128::oneshot(&[]).to_be_bytes().to_vec());
    for threads in [4usize, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let ms = time(&format!("blake3 update_rayon x{threads}"), 3, &|| {
            pool.install(|| {
                let mut h = blake3::Hasher::new();
                h.update_rayon(&data);
                h.finalize().as_bytes().to_vec()
            })
        });
        summary.push((format!("memory blake3 x{threads}"), ms));
        let ms = time(&format!("sha256 12 chunks x{threads}"), 3, &|| {
            let leaves: Vec<[u8; 32]> =
                pool.install(|| data.par_chunks(N.div_ceil(12)).map(|c| Sha256::digest(c).into()).collect());
            Sha256::digest(leaves.concat()).to_vec()
        });
        summary.push((format!("memory sha256-12chunks x{threads}"), ms));
    }

    if mode == "memory" {
        println!("== summary ({build}, best of the runs, ms)");
        for (k, ms) in summary {
            println!("  {k:<40} {ms:8.1}");
        }
        return;
    }
    let d = tempfile::tempdir_in(&dir).unwrap();
    let path = d.path().join("payload.kv");
    std::fs::write(&path, &data).unwrap();
    drop(data);
    println!("== 2. page-cache read, {}", path.display());
    let ms = time("read: vec![0] + read_exact", 3, &|| {
        let mut f = std::fs::File::open(&path).unwrap();
        let mut v = vec![0u8; N];
        f.read_exact(&mut v).unwrap();
        v[..4].to_vec()
    });
    summary.push(("warm read vec0+read_exact".into(), ms));
    let ms = time("read: read_to_end", 3, &|| {
        let mut f = std::fs::File::open(&path).unwrap();
        let mut v = Vec::with_capacity(N);
        f.read_to_end(&mut v).unwrap();
        v[..4].to_vec()
    });
    summary.push(("warm read read_to_end".into(), ms));

    println!("== 3. cold file end to end (evicted before each run)");
    let mut cold = vec!["none"];
    cold.extend(algos());
    for name in cold {
        for pipelined in [false, true] {
            let label = format!("cold {name} {}", if pipelined { "pipelined" } else { "sequential" });
            let ms = time(&label, 2, &|| {
                evict(&path);
                read_and_hash(&path, name, pipelined)
            });
            summary.push((label, ms));
        }
    }
    println!("== summary ({build}, best of the runs, ms)");
    for (k, ms) in summary {
        println!("  {k:<40} {ms:8.1}");
    }
}
