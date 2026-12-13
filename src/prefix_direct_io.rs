//! The O_DIRECT snapshot read of `WW_PREFIX_RESTORE_DIRECT` (src/prefix_direct.rs):
//! std, `bytes`, `memmap2` and `anyhow` only, so the standalone micro-benchmark
//! (`benchmarks/micro/restore-direct`) runs this exact code.
//!
//! - The whole file is read into one page-aligned anonymous mapping (zero
//!   pages until written, so no 0.7 GB memset; transparent huge pages
//!   advised) with `O_DIRECT`: no page-cache copy and no page-cache pollution.
//! - `threads` workers read `chunk`-byte pieces concurrently (`pread` at queue
//!   depth `threads`); the calling thread runs the checksum over each piece in
//!   file order as soon as it and every piece before it have landed. The
//!   digest is the sequential digest of the payload (XXH3-128 and SHA-256 are
//!   sequential: a piece is hashed only after the one before it), so the
//!   file format and its verification are unchanged.
//! - `Outcome::Unsupported`: the file system refused `O_DIRECT` (`EINVAL` at
//!   open or at the first read, e.g. tmpfs). The caller reads buffered.
use anyhow::{bail, ensure, Result};
use bytes::Bytes;
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Buffer and offset alignment of every `O_DIRECT` request: the page size,
/// a multiple of every logical block size Linux supports.
pub(crate) const ALIGN: usize = 4096;
/// `O_DIRECT` on Linux x86-64 and aarch64 (`<fcntl.h>`).
#[cfg(target_arch = "aarch64")]
const O_DIRECT: i32 = 0o200000;
#[cfg(not(target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o40000;
const EINVAL: i32 = 22;

#[cfg(test)]
thread_local! {
    /// Tests: this thread's direct reads find `O_DIRECT` unsupported.
    pub(crate) static FORCE_UNSUPPORTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: a worker reading piece `.1` of file `.0` fails with OS error `.2`
/// (0: the worker panics). Keyed by path: tests run in parallel.
#[cfg(test)]
pub(crate) static FAIL_PIECE: Mutex<Vec<(std::path::PathBuf, usize, i32)>> = Mutex::new(Vec::new());
#[cfg(test)]
fn injected(path: &Path, piece: usize) -> std::io::Result<()> {
    let fail = FAIL_PIECE.lock().unwrap().iter().find(|(p, i, _)| p == path && *i == piece).map(|f| f.2);
    match fail {
        Some(0) => panic!("injected direct reader panic"),
        Some(code) => Err(std::io::Error::from_raw_os_error(code)),
        None => Ok(()),
    }
}

/// The result of a direct read.
pub(crate) enum Outcome<S> {
    /// The whole file (header included) and the checksum state after the
    /// payload; `file` stays open for the caller (e.g. `set_modified`).
    Read { data: Bytes, state: S, file: File },
    /// `O_DIRECT` is not supported here; read buffered instead.
    Unsupported(std::io::Error),
}

/// One piece's state, set by a worker.
#[derive(Clone, Copy)]
enum Piece {
    Pending,
    Done,
    Failed,
}

struct Shared {
    pieces: Mutex<(Vec<Piece>, Option<std::io::Error>)>,
    landed: Condvar,
}

fn unsupported(e: &std::io::Error) -> bool {
    e.raw_os_error() == Some(EINVAL) || e.kind() == std::io::ErrorKind::Unsupported
}

/// Read `path` (expected `total` bytes, `header` of them before the payload)
/// with `O_DIRECT` in `chunk`-byte pieces on `threads` workers. `begin` sees
/// the header once the first piece landed and returns the checksum state (or
/// refuses the file); `update` runs over the payload in file order.
pub(crate) fn read<S>(
    path: &Path,
    total: usize,
    header: usize,
    chunk: usize,
    threads: usize,
    begin: impl FnOnce(&[u8]) -> Result<S>,
    mut update: impl FnMut(&mut S, &[u8]),
) -> Result<Outcome<S>> {
    ensure!(total >= header && header <= chunk, "invalid direct read size");
    ensure!(chunk > 0 && chunk.is_multiple_of(ALIGN), "direct read chunk must be a multiple of {ALIGN}");
    #[cfg(test)]
    if FORCE_UNSUPPORTED.with(|f| f.get()) {
        return Ok(Outcome::Unsupported(std::io::Error::from_raw_os_error(EINVAL)));
    }
    let file = match std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
        Ok(f) => f,
        Err(e) if unsupported(&e) => return Ok(Outcome::Unsupported(e)),
        Err(e) => return Err(e.into()),
    };
    let len = file.metadata()?.len() as usize;
    ensure!(len == total, "KV file changed size while opened");
    let aligned = total.div_ceil(ALIGN) * ALIGN;
    let mut map = memmap2::MmapMut::map_anon(aligned.max(ALIGN))?;
    #[cfg(target_os = "linux")]
    let _ = map.advise(memmap2::Advice::HugePage);
    let base = map.as_mut_ptr() as usize;
    let n = aligned.div_ceil(chunk);
    let shared = Shared { pieces: Mutex::new((vec![Piece::Pending; n], None)), landed: Condvar::new() };
    let next = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let threads = threads.clamp(1, n.max(1));
    let result = std::thread::scope(|scope| -> Result<Option<S>> {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n || abort.load(Ordering::Relaxed) {
                    return;
                }
                let start = i * chunk;
                let want = (total - start).min(chunk);
                let request = (aligned - start).min(chunk);
                // SAFETY: piece `i` is `[start, start + request)` of the
                // mapping, written only by this worker; the reader of the
                // piece looks at it only after it is marked `Done` (under the
                // mutex, which orders the writes before the read).
                let buf = unsafe { std::slice::from_raw_parts_mut((base + start) as *mut u8, request) };
                // A panic here must still mark the piece (review 2026-12-13):
                // otherwise the reading thread waits for it forever and the
                // scope never joins.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    #[cfg(test)]
                    injected(path, i)?;
                    let mut got = 0;
                    loop {
                        if got >= want {
                            break Ok(());
                        }
                        match file.read_at(&mut buf[got..], (start + got) as u64) {
                            Ok(0) => {
                                break Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "KV file truncated"))
                            }
                            Ok(k) => got += k,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                            Err(e) => break Err(e),
                        }
                    }
                }))
                .unwrap_or_else(|_| Err(std::io::Error::other("prefix direct reader panicked")));
                let mut st = shared.pieces.lock().unwrap();
                match outcome {
                    Ok(()) => st.0[i] = Piece::Done,
                    Err(e) => {
                        st.0[i] = Piece::Failed;
                        st.1.get_or_insert(e);
                        abort.store(true, Ordering::Relaxed);
                    }
                }
                drop(st);
                shared.landed.notify_all();
            });
        }
        let mut state = None;
        let mut begin = Some(begin);
        for i in 0..n {
            let start = i * chunk;
            if start >= total {
                break;
            }
            {
                let mut st = shared.pieces.lock().unwrap();
                loop {
                    match st.0[i] {
                        Piece::Done => break,
                        Piece::Failed => {
                            abort.store(true, Ordering::Relaxed);
                            return Ok(None);
                        }
                        Piece::Pending if st.1.is_some() => {
                            // A later piece failed: stop waiting.
                            abort.store(true, Ordering::Relaxed);
                            return Ok(None);
                        }
                        Piece::Pending => st = shared.landed.wait(st).unwrap(),
                    }
                }
            }
            let end = (start + chunk).min(total);
            // SAFETY: piece `i` landed (see the worker); no worker writes it again.
            let piece = unsafe { std::slice::from_raw_parts((base + start) as *const u8, end - start) };
            let payload = if i == 0 {
                match (begin.take().unwrap())(&piece[..header]) {
                    Ok(s) => state = Some(s),
                    Err(e) => {
                        abort.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                }
                &piece[header..]
            } else {
                piece
            };
            update(state.as_mut().unwrap(), payload);
        }
        if state.is_none() {
            // An empty payload: `total == header` lands in piece 0 above;
            // only `total == 0` gets here.
            let header_bytes = unsafe { std::slice::from_raw_parts(base as *const u8, header) };
            state = Some((begin.take().unwrap())(header_bytes)?);
        }
        Ok(state)
    });
    let error = shared.pieces.into_inner().unwrap().1;
    match (result?, error) {
        (Some(state), None) => {
            let data = Bytes::from_owner(map).slice(..total);
            Ok(Outcome::Read { data, state, file })
        }
        (_, Some(e)) if unsupported(&e) => Ok(Outcome::Unsupported(e)),
        (_, Some(e)) => Err(e.into()),
        (None, None) => bail!("direct read stopped without an error"),
    }
}
