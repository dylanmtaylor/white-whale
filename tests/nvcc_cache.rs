//! The nvcc object cache of build.rs (build_support/nvcc.rs): key derivation, object normalisation, eviction, and
//! with the CUDA toolkit (CUDA_HOME, default /usr/local/cuda; no GPU) an end-to-end compile/hit/miss check.

#[allow(dead_code)]
#[path = "../build_support/nvcc.rs"]
mod nvcc;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn dep(path: &str, content: &[u8]) -> (Vec<u8>, [u8; 32]) {
    use sha2::{Digest, Sha256};
    (path.as_bytes().to_vec(), Sha256::digest(content).into())
}

const BASE: &[&str] = &["-std=c++17", "-O3", "-arch=sm_120f", "-Xcompiler", "-fPIC", "-c", "native/moe.cu"];

fn key(a: &[&str], deps: &[(Vec<u8>, [u8; 32])]) -> String {
    nvcc::cache_key(b"nvcc 13.5", &args(a), deps, None)
}

#[test]
fn make_deps_are_parsed_with_continuations_and_escaped_spaces() {
    let text = concat!(
        "moe.o : native/moe.cu \\\n    /usr/include/stdio.h \\\n",
        "    /opt/my\\ dir/a.cuh \\\r\n    native/pdl.cuh\n"
    );
    assert_eq!(
        nvcc::parse_make_deps(text),
        ["native/moe.cu", "/usr/include/stdio.h", "/opt/my dir/a.cuh", "native/pdl.cuh"]
    );
    assert!(nvcc::parse_make_deps("garbage").is_empty());
}

#[test]
fn every_input_changes_the_key() {
    let deps = [dep("native/moe.cu", b"kernel"), dep("native/pdl.cuh", b"header")];
    let k = key(BASE, &deps);
    assert_eq!(k.len(), 64);
    assert_eq!(k, key(BASE, &deps), "deterministic");
    // Flags: an ISA, a feature define, an extra flag, a different order.
    let mut arch = BASE.to_vec();
    arch[2] = "-arch=sm_120a";
    let mut define = BASE.to_vec();
    define.insert(6, "-DWW_PDL_CHECK");
    let mut order = BASE.to_vec();
    order.swap(0, 1);
    for other in [arch, define, order] {
        assert_ne!(k, key(&other, &deps), "{other:?}");
    }
    // Argument boundaries are part of the key.
    assert_ne!(key(&["-DA", "B"], &deps), key(&["-DAB"], &deps));
    // Toolchain identity (another nvcc or host compiler).
    assert_ne!(k, nvcc::cache_key(b"nvcc 13.6", &args(BASE), &deps, None));
    // One header byte, a header's path, a dependency more or less.
    assert_ne!(k, key(BASE, &[dep("native/moe.cu", b"kernel"), dep("native/pdl.cuh", b"headeR")]));
    assert_ne!(k, key(BASE, &[dep("native/moe.cu", b"kernel"), dep("native/pdl2.cuh", b"header")]));
    assert_ne!(k, key(BASE, &deps[..1]));
}

#[test]
fn out_dir_is_a_placeholder_only_when_asked() {
    let with = |out: &str| {
        let a = args(&["-c", &format!("-I{out}"), "native/flash_mla.cu"]);
        let d = [dep(&format!("{out}/flashinfer_launchers.cuh"), b"launchers")];
        (
            nvcc::cache_key(b"t", &a, &d, Some(out.as_bytes())),
            nvcc::cache_key(b"t", &a, &d, None),
        )
    };
    let (a_portable, a_literal) = with("/tmp/one/target/release/build/white-whale-1/out");
    let (b_portable, b_literal) = with("/home/x/wt/target/release/build/white-whale-2/out");
    assert_eq!(a_portable, b_portable, "another checkout hits");
    assert_ne!(a_literal, b_literal);
    assert_ne!(a_portable, a_literal, "the placeholder mode is part of the key");
}

#[test]
fn path_embedding_inputs_keep_out_dir_literal() {
    assert!(nvcc::portable_out_dir(&args(BASE), &[b"int x;"]));
    for flag in ["-g", "-G", "-lineinfo", "--generate-line-info"] {
        let mut a = BASE.to_vec();
        a.insert(1, flag);
        assert!(!nvcc::portable_out_dir(&args(&a), &[]), "{flag}");
    }
    assert!(!nvcc::portable_out_dir(&args(BASE), &[b"printf(\"%s\", __FILE__);"]));
}

#[test]
fn tmpxft_process_ids_are_zeroed_in_place() {
    let mut obj = b"\0tmpxft_0037fde7_00000000-6_confidence.cudafe1.cpp\0tmpxft_zz\0tmpxft_0000abcd_".to_vec();
    let len = obj.len();
    assert_eq!(nvcc::normalise_tmpxft(&mut obj), 2);
    assert_eq!(obj.len(), len);
    assert_eq!(obj, b"\0tmpxft_00000000_00000000-6_confidence.cudafe1.cpp\0tmpxft_zz\0tmpxft_00000000_".to_vec());
}

#[test]
fn settings_parse() {
    assert_eq!(nvcc::worker_count(None, Some("32"), 48), Ok(8));
    assert_eq!(nvcc::worker_count(None, Some("2"), 48), Ok(2));
    assert_eq!(nvcc::worker_count(None, None, 4), Ok(4));
    assert_eq!(nvcc::worker_count(Some("12"), Some("2"), 48), Ok(12));
    assert!(nvcc::worker_count(Some("0"), None, 4).is_err());
    assert_eq!(nvcc::cache_limit(None), Ok(4096 << 20));
    assert_eq!(nvcc::cache_limit(Some("64")), Ok(64 << 20));
    assert!(nvcc::cache_limit(Some("x")).is_err());
    assert_eq!(nvcc::cache_dir(Some("".into()), Some("/h".into())), None);
    assert_eq!(nvcc::cache_dir(Some("/c".into()), Some("/h".into())), Some(PathBuf::from("/c")));
    assert_eq!(nvcc::cache_dir(None, Some("/h".into())), Some(PathBuf::from("/h/.cache/white-whale-nvcc")));
    assert_eq!(nvcc::cache_dir(None, None), None);
}

#[test]
fn trim_evicts_least_recently_used_objects() {
    let dir = tempfile::tempdir().unwrap();
    let now = SystemTime::now();
    for (i, name) in ["old.o", "mid.o", "new.o"].iter().enumerate() {
        let p = dir.path().join(name);
        fs::write(&p, vec![0u8; 1000]).unwrap();
        let f = fs::File::options().append(true).open(&p).unwrap();
        f.set_modified(now - Duration::from_secs(300 - 100 * i as u64)).unwrap();
    }
    assert_eq!(nvcc::trim(dir.path(), 3000), 0);
    assert_eq!(nvcc::trim(dir.path(), 2000), 1);
    assert!(!dir.path().join("old.o").exists());
    assert!(dir.path().join("mid.o").exists() && dir.path().join("new.o").exists());
}

fn nvcc_path() -> Option<PathBuf> {
    let cuda = std::env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into());
    let p = PathBuf::from(cuda).join("bin/nvcc");
    p.exists().then_some(p)
}

fn build(nvcc: &Path, src: &Path, out: &Path, extra: &[&str], cache: Option<&nvcc::Cache>) -> (nvcc::Stats, Vec<u8>) {
    fs::create_dir_all(out).unwrap();
    let mut a = args(&["-std=c++17", "-O3", "-arch=sm_120f", "-Xcompiler", "-fPIC", "-c"]);
    a.extend(args(extra));
    a.push(src.join("k.cu").into());
    let unit = nvcc::Unit { source: src.join("k.cu"), args: a, object: out.join("k.o") };
    let id = nvcc::toolchain_identity(nvcc, &[("NVCC_PREPEND_FLAGS", None)]).unwrap();
    let stats = nvcc::run(nvcc, std::slice::from_ref(&unit), 2, &id, cache, out).unwrap();
    (stats, fs::read(&unit.object).unwrap())
}

/// A cache hit is byte-identical to a fresh compile; a touched but unchanged source still hits; a changed header
/// byte or another define misses.
#[test]
fn cached_objects_equal_fresh_compiles() {
    let Some(nvcc) = nvcc_path() else {
        eprintln!("skip: no nvcc (CUDA_HOME)");
        return;
    };
    let t = tempfile::tempdir().unwrap();
    let src = t.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("k.cuh"), "#pragma once\n#define SCALE 2.0f\n").unwrap();
    fs::write(
        src.join("k.cu"),
        "#include \"k.cuh\"\n__global__ void k(float* x) { x[threadIdx.x] *= SCALE; }\nint unused = 0;\n",
    )
    .unwrap();
    let cache = nvcc::Cache { dir: t.path().join("cache"), limit_bytes: 64 << 20 };
    let (s, fresh) = build(&nvcc, &src, &t.path().join("fresh"), &[], None);
    assert_eq!((s.compiled, s.hits), (1, 0));
    let (s, again) = build(&nvcc, &src, &t.path().join("again"), &[], None);
    assert_eq!(s.compiled, 1);
    assert_eq!(fresh, again, "normalised nvcc output is reproducible");
    let (s, stored) = build(&nvcc, &src, &t.path().join("store"), &[], Some(&cache));
    assert_eq!((s.compiled, s.hits, s.stored), (1, 0, 1));
    assert_eq!(stored, fresh);
    // Touch the source without changing a byte: hit, identical.
    let f = fs::File::options().append(true).open(src.join("k.cu")).unwrap();
    f.set_modified(SystemTime::now() + Duration::from_secs(60)).unwrap();
    let (s, hit) = build(&nvcc, &src, &t.path().join("hit"), &[], Some(&cache));
    assert_eq!((s.compiled, s.hits), (0, 1));
    assert_eq!(hit, fresh);
    // Another define: miss.
    let (s, _) = build(&nvcc, &src, &t.path().join("define"), &["-DOTHER"], Some(&cache));
    assert_eq!((s.compiled, s.hits), (1, 0));
    // One header byte: miss, and the result differs.
    fs::write(src.join("k.cuh"), "#pragma once\n#define SCALE 3.0f\n").unwrap();
    let (s, changed) = build(&nvcc, &src, &t.path().join("header"), &[], Some(&cache));
    assert_eq!((s.compiled, s.hits), (1, 0));
    assert_ne!(changed, fresh);
    // An unusable cache directory (below a regular file): the unit compiles, nothing is stored.
    let blocked = nvcc::Cache { dir: src.join("k.cuh").join("cache"), limit_bytes: 64 << 20 };
    let (s, _) = build(&nvcc, &src, &t.path().join("blocked"), &[], Some(&blocked));
    assert_eq!((s.compiled, s.hits, s.stored), (1, 0, 0));
}

/// A failing unit reports nvcc's message and names the file.
#[test]
fn a_failing_unit_is_an_error() {
    let Some(nvcc) = nvcc_path() else {
        eprintln!("skip: no nvcc (CUDA_HOME)");
        return;
    };
    let t = tempfile::tempdir().unwrap();
    fs::write(t.path().join("bad.cu"), "this is not C++\n").unwrap();
    let unit = nvcc::Unit {
        source: t.path().join("bad.cu"),
        args: vec!["-c".into(), t.path().join("bad.cu").into()],
        object: t.path().join("bad.o"),
    };
    let err = nvcc::run(&nvcc, &[unit], 1, b"", None, t.path()).unwrap_err();
    assert!(err.contains("nvcc failed for") && err.contains("bad.cu"), "{err}");
}
