//! Parallel nvcc with a content-addressed object cache, used by `build.rs` (docs/setup.md, "Native build").
//!
//! - Every translation unit is compiled with exactly the arguments `build.rs` gives it; only the scheduling changes.
//!   `run` keeps the unit order for messages, and the caller archives the objects in that order.
//! - nvcc writes its temporary file name (`tmpxft_<pid>_...`) into each object's symbol table, so two compiles of the
//!   same inputs differ in those eight hex digits. `normalise_tmpxft` zeroes them (same length, a local file-symbol
//!   name; code and data are untouched), which makes objects, the archive and the binary reproducible.
//! - Cache: `<dir>/<key>.o`, `key` = SHA-256 over the toolchain identity, the full argument list and every file
//!   `nvcc -M` lists (path and content). Checkout-specific paths (`OUT_DIR`) are written as a placeholder, so other
//!   checkouts of the same sources hit; `portable_out_dir` refuses that when an object could embed the path.
//! - Nothing here may depend on the wall clock or the checkout path for its output; mtimes only order eviction.
//!
//! No environment reads: `build.rs` resolves every setting and passes it in. Tests: `tests/nvcc_cache.rs`.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

/// Bump when the key layout or the object post-processing changes.
pub const CACHE_FORMAT: &str = "white-whale-nvcc-cache v1";

/// One translation unit: `nvcc <args> -o <object>` (`args` ends with the source path).
pub struct Unit {
    pub source: PathBuf,
    pub args: Vec<OsString>,
    pub object: PathBuf,
}

/// The shared object cache.
pub struct Cache {
    pub dir: PathBuf,
    pub limit_bytes: u64,
}

/// What `run` did, for the build log.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Stats {
    pub compiled: usize,
    pub hits: usize,
    pub stored: usize,
    pub evicted: usize,
}

/// `min(cargo's job count (NUM_JOBS, from -j / CARGO_BUILD_JOBS) or the CPU count, 8)`, or the explicit value.
pub fn worker_count(explicit: Option<&str>, num_jobs: Option<&str>, cpus: usize) -> Result<usize, String> {
    if let Some(v) = explicit {
        return match v.trim().parse::<usize>() {
            Ok(n) if n >= 1 => Ok(n),
            _ => Err(format!("WW_NVCC_JOBS={v:?}: expected an integer >= 1")),
        };
    }
    let base = num_jobs.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n >= 1).unwrap_or(cpus.max(1));
    Ok(base.min(8))
}

/// The cache size limit in bytes from `WW_NVCC_CACHE_MIB` (default 4096).
pub fn cache_limit(mib: Option<&str>) -> Result<u64, String> {
    match mib {
        None => Ok(4096 << 20),
        Some(v) => match v.trim().parse::<u64>() {
            Ok(n) if n >= 1 => Ok(n << 20),
            _ => Err(format!("WW_NVCC_CACHE_MIB={v:?}: expected an integer >= 1")),
        },
    }
}

/// The cache directory: `WW_NVCC_CACHE` when set (empty = disabled), else `$HOME/.cache/white-whale-nvcc`
/// (no `HOME` = disabled).
pub fn cache_dir(setting: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    match setting {
        Some(v) if v.is_empty() => None,
        Some(v) => Some(PathBuf::from(v)),
        None => home.filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join(".cache/white-whale-nvcc")),
    }
}

/// The file list of `nvcc -M` output (make syntax: `target : dep dep \` continuation lines, `\ ` escapes).
pub fn parse_make_deps(text: &str) -> Vec<String> {
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let body = match joined.find(": ") {
        Some(i) => &joined[i + 2..],
        None => return Vec::new(),
    };
    let mut deps = Vec::new();
    let mut cur = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&' ') {
            cur.push(' ');
            chars.next();
        } else if c.is_whitespace() {
            if !cur.is_empty() {
                deps.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        deps.push(cur);
    }
    deps
}

/// `bytes` with every occurrence of `from` replaced by `to`.
fn replace_bytes(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    if from.is_empty() {
        return bytes.to_vec();
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(from) {
            out.extend_from_slice(to);
            i += from.len();
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

/// Flags that put source paths into an object (debug or line info); with them `OUT_DIR` stays literal in the key.
const PATH_EMBEDDING_FLAGS: &[&str] =
    &["-g", "-G", "-lineinfo", "--generate-line-info", "--device-debug", "--debug", "-src-in-ptx", "--source-in-ptx"];

/// Whether `OUT_DIR` may be written as a placeholder in this unit's key: no flag that embeds paths, and no file
/// under `OUT_DIR` that uses `__FILE__` (whose expansion would be the absolute, checkout-specific path).
pub fn portable_out_dir(args: &[OsString], out_dir_files: &[&[u8]]) -> bool {
    let flags_ok = !args.iter().any(|a| PATH_EMBEDDING_FLAGS.iter().any(|f| a.as_encoded_bytes() == f.as_bytes()));
    flags_ok && !out_dir_files.iter().any(|b| b.windows(8).any(|w| w == b"__FILE__"))
}

/// The cache key (lower-case hex SHA-256). Each field is tagged and length-prefixed, so no two different inputs
/// serialise alike. `deps` are `(path as nvcc listed it, SHA-256 of the content)`. When `out_dir` is `Some`, its
/// bytes are replaced by `$OUT_DIR` in arguments and dependency paths.
pub fn cache_key(toolchain: &[u8], args: &[OsString], deps: &[(Vec<u8>, [u8; 32])], out_dir: Option<&[u8]>) -> String {
    let norm = |b: &[u8]| match out_dir {
        Some(o) => replace_bytes(b, o, b"$OUT_DIR"),
        None => b.to_vec(),
    };
    let mut h = Sha256::new();
    let mut field = |tag: &[u8], b: &[u8]| {
        h.update(tag);
        h.update((b.len() as u64).to_le_bytes());
        h.update(b);
    };
    field(b"format", CACHE_FORMAT.as_bytes());
    field(b"toolchain", toolchain);
    field(b"out_dir_placeholder", if out_dir.is_some() { b"1" } else { b"0" });
    for a in args {
        field(b"arg", &norm(a.as_encoded_bytes()));
    }
    for (path, digest) in deps {
        field(b"dep", &norm(path));
        field(b"sha256", digest);
    }
    hex(&h.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Zero the process-id field of nvcc's temporary file names (`tmpxft_XXXXXXXX_`) in an object. Returns how many
/// names were rewritten. Same length, so offsets and sizes do not move.
pub fn normalise_tmpxft(obj: &mut [u8]) -> usize {
    const TAG: &[u8] = b"tmpxft_";
    let mut n = 0;
    let mut i = 0;
    while i + TAG.len() + 9 <= obj.len() {
        if obj[i..].starts_with(TAG) {
            let f = i + TAG.len();
            if obj[f..f + 8].iter().all(u8::is_ascii_hexdigit) && obj[f + 8] == b'_' {
                obj[f..f + 8].fill(b'0');
                n += 1;
                i = f + 9;
                continue;
            }
        }
        i += 1;
    }
    n
}

/// What identifies the compiler for the key: nvcc's path and `--version`, its `nvcc.profile`, the host compiler
/// nvcc runs (`NVCC_CCBIN` or `gcc` on PATH: `--version` and its `cc1plus`), and nvcc's own flag variables.
pub fn toolchain_identity(nvcc: &Path, nvcc_env: &[(&str, Option<OsString>)]) -> Result<Vec<u8>, String> {
    let mut id = Vec::new();
    let mut put = |tag: &str, b: &[u8]| {
        id.extend_from_slice(tag.as_bytes());
        id.extend_from_slice(&(b.len() as u64).to_le_bytes());
        id.extend_from_slice(b);
    };
    let canon = fs::canonicalize(nvcc).unwrap_or_else(|_| nvcc.to_path_buf());
    put("nvcc", canon.as_os_str().as_encoded_bytes());
    put("nvcc --version", &checked(Command::new(nvcc).arg("--version"))?.stdout);
    if let Some(dir) = canon.parent() {
        put("nvcc.profile", &fs::read(dir.join("nvcc.profile")).unwrap_or_default());
    }
    let host = nvcc_env
        .iter()
        .find(|(n, _)| *n == "NVCC_CCBIN")
        .and_then(|(_, v)| v.clone())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "gcc".into());
    put("host --version", &checked(Command::new(&host).arg("--version"))?.stdout);
    put("host cc1plus", &checked(Command::new(&host).arg("-print-prog-name=cc1plus"))?.stdout);
    for (name, value) in nvcc_env {
        put(name, value.as_ref().map(|v| v.as_encoded_bytes()).unwrap_or(b"<unset>"));
    }
    Ok(id)
}

fn checked(cmd: &mut Command) -> Result<Output, String> {
    let out = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!("{cmd:?} failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(out)
}

/// Per-build memo of dependency digests (CUDA headers are shared by every unit).
#[derive(Default)]
struct Digests(Mutex<HashMap<PathBuf, [u8; 32]>>);

impl Digests {
    fn get(&self, path: &Path) -> std::io::Result<[u8; 32]> {
        if let Some(d) = self.0.lock().unwrap().get(path) {
            return Ok(*d);
        }
        let d: [u8; 32] = Sha256::digest(fs::read(path)?).into();
        self.0.lock().unwrap().insert(path.to_path_buf(), d);
        Ok(d)
    }
}

enum Outcome {
    Hit,
    Compiled { stored: bool },
}

struct Done {
    outcome: Result<Outcome, String>,
    /// nvcc's stdout + stderr (warnings on success, the error on failure).
    log: Vec<u8>,
}

/// The key of one unit, or `None` when it can not be derived (then the unit is compiled uncached).
fn unit_key(nvcc: &Path, unit: &Unit, toolchain: &[u8], out_dir: &Path, digests: &Digests) -> Option<String> {
    let dep = Command::new(nvcc).args(&unit.args).arg("-M").output().ok().filter(|o| o.status.success())?;
    let paths = parse_make_deps(&String::from_utf8_lossy(&dep.stdout));
    if paths.is_empty() {
        return None;
    }
    let out_bytes = out_dir.as_os_str().as_encoded_bytes();
    let mut deps = Vec::with_capacity(paths.len());
    let mut generated = Vec::new();
    for p in &paths {
        let path = PathBuf::from(p);
        let digest = digests.get(&path).ok()?;
        if path.starts_with(out_dir) {
            generated.push(fs::read(&path).ok()?);
        }
        deps.push((p.as_bytes().to_vec(), digest));
    }
    let generated: Vec<&[u8]> = generated.iter().map(Vec::as_slice).collect();
    let portable = portable_out_dir(&unit.args, &generated);
    Some(cache_key(toolchain, &unit.args, &deps, portable.then_some(out_bytes)))
}

/// Write `bytes` to `dest` atomically (temporary file in the same directory, then rename).
fn write_atomic(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let tmp = dest.with_extension(format!("tmp-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let res = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, dest)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn is_elf(bytes: &[u8]) -> bool {
    bytes.len() > 64 && bytes.starts_with(b"\x7fELF")
}

fn build_one(
    nvcc: &Path,
    unit: &Unit,
    toolchain: &[u8],
    cache: Option<&Cache>,
    out_dir: &Path,
    digests: &Digests,
) -> Done {
    let key = cache.and_then(|_| unit_key(nvcc, unit, toolchain, out_dir, digests));
    let entry = cache.zip(key.as_ref()).map(|(c, k)| c.dir.join(format!("{k}.o")));
    if let Some(entry) = &entry {
        if let Ok(bytes) = fs::read(entry) {
            if is_elf(&bytes) && fs::write(&unit.object, &bytes).is_ok() {
                // LRU order only: the entry's mtime is its last use.
                let _ = fs::File::options().append(true).open(entry).and_then(|f| f.set_modified(SystemTime::now()));
                return Done { outcome: Ok(Outcome::Hit), log: Vec::new() };
            }
        }
    }
    let out = match Command::new(nvcc).args(&unit.args).arg("-o").arg(&unit.object).output() {
        Ok(o) => o,
        Err(e) => return Done { outcome: Err(format!("could not run {}: {e}", nvcc.display())), log: Vec::new() },
    };
    let mut log = out.stdout;
    log.extend_from_slice(&out.stderr);
    if !out.status.success() {
        return Done { outcome: Err(format!("nvcc failed for {} ({})", unit.source.display(), out.status)), log };
    }
    let mut bytes = match fs::read(&unit.object) {
        Ok(b) => b,
        Err(e) => return Done { outcome: Err(format!("{}: {e}", unit.object.display())), log },
    };
    if normalise_tmpxft(&mut bytes) > 0 {
        if let Err(e) = fs::write(&unit.object, &bytes) {
            return Done { outcome: Err(format!("{}: {e}", unit.object.display())), log };
        }
    }
    let stored = entry.is_some_and(|e| is_elf(&bytes) && write_atomic(&e, &bytes).is_ok());
    Done { outcome: Ok(Outcome::Compiled { stored }), log }
}

/// Compile every unit with `jobs` workers (cache hits are copied). Unit output (warnings) is written to stderr in
/// unit order; on a failure no new unit starts, and the error names the first failing unit in unit order after its
/// full nvcc output.
pub fn run(
    nvcc: &Path,
    units: &[Unit],
    jobs: usize,
    toolchain: &[u8],
    cache: Option<&Cache>,
    out_dir: &Path,
) -> Result<Stats, String> {
    // An unusable cache directory is not an error: the cache is off and every unit compiles.
    let cache = cache.filter(|c| fs::create_dir_all(&c.dir).is_ok());
    let digests = Digests::default();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let done: Vec<Mutex<Option<Done>>> = units.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, units.len().max(1)) {
            s.spawn(|| loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(unit) = units.get(i) else { break };
                let d = build_one(nvcc, unit, toolchain, cache, out_dir, &digests);
                if d.outcome.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
                *done[i].lock().unwrap() = Some(d);
            });
        }
    });
    let mut stats = Stats::default();
    let mut first_error = None;
    let stderr = std::io::stderr();
    for (unit, slot) in units.iter().zip(done) {
        let Some(d) = slot.into_inner().unwrap() else { continue };
        if !d.log.is_empty() {
            let mut e = stderr.lock();
            let _ = writeln!(e, "--- nvcc {} ---", unit.source.display());
            let _ = e.write_all(&d.log);
        }
        match d.outcome {
            Ok(Outcome::Hit) => stats.hits += 1,
            Ok(Outcome::Compiled { stored }) => {
                stats.compiled += 1;
                stats.stored += stored as usize;
            }
            Err(msg) => {
                first_error.get_or_insert(msg);
            }
        }
    }
    if let Some(msg) = first_error {
        return Err(msg);
    }
    if let Some(c) = cache {
        stats.evicted = trim(&c.dir, c.limit_bytes);
    }
    Ok(stats)
}

/// Evict least-recently-used `*.o` entries until the cache is within `limit` bytes; also drop temporary files that
/// an interrupted build left behind (older than a day). Returns the number of evicted objects.
pub fn trim(dir: &Path, limit: u64) -> usize {
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    let mut objects = Vec::new();
    let mut total = 0u64;
    for e in rd.flatten() {
        let Ok(meta) = e.metadata() else { continue };
        let path = e.path();
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".o") {
            total += meta.len();
            objects.push((mtime, path, meta.len()));
        } else if name.contains(".tmp-")
            && SystemTime::now().duration_since(mtime).unwrap_or_default() > Duration::from_secs(86_400)
        {
            let _ = fs::remove_file(path);
        }
    }
    objects.sort();
    let mut evicted = 0;
    for (_, path, len) in objects {
        if total <= limit {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total -= len;
            evicted += 1;
        }
    }
    evicted
}
