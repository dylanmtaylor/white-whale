use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// The kernels launched through `ww_launch` (native/pdl.cuh), i.e. the ones
/// that may carry the PDL attribute. The design note's table
/// (docs/notes/pdl-decode-2026-12-12.md §2) lists the same set with the wait
/// placement of each; a new `ww_launch` site must add its kernel here and there.
const CONVERTED: &[&str] = &[
    // Dense family (native/dense.cu, native/mxfp8.cuh, native/dense_grouped.cu).
    "prepare", "mx_project", "mx_sum", "stable_dot",
    // Residual stream / norms (native/residual.cu; `prepare` above covers the residual `prepare` too).
    "prepare_v2", "expand_prepare", "expand_prepare_v2", "mix_update", "hc_proj_parts", "hc_proj_sum",
    // Attention entry and tail (native/attention.cu).
    "normalize_rows_v2", "qkv_prep", "window_out_rot",
    // Hop wires (native/hop.cu).
    "hop_push_kernel", "hop_signal_kernel", "hop_poll_kernel", "hop_interleave_split",
    // MoE entry (native/moe.cu).
    "route_topk_kernel", "build_decode_descriptors", "build_decode_descriptors_fast",
];

/// The accepted first statements: the wait, or the poller's wait without the
/// check-mode early trigger (native/pdl.cuh).
const WAITS: &[&str] = &["ww_pdl_wait();", "ww_pdl_wait<false>();"];

/// Functions that return a kernel pointer, and the kernels they can return.
const SELECTORS: &[(&str, &[&str])] = &[
    ("expand_prepare_kernel", &["expand_prepare", "expand_prepare_v2"]),
    ("prepare_kernel", &["prepare", "prepare_v2"]),
];

/// Source text with comments blanked (strings and character literals kept),
/// so byte offsets stay the same.
fn strip_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'"' | b'\'' => {
                let q = b[i];
                i += 1;
                while i < b.len() && b[i] != q {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    out[i] = b' ';
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                    if b[i] != b'\n' {
                        out[i] = b' ';
                    }
                    i += 1;
                }
                if i < b.len() {
                    out[i] = b' ';
                    out[i + 1] = b' ';
                    i += 2;
                }
            }
            _ => i += 1,
        }
    }
    String::from_utf8(out).unwrap()
}

fn ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Index of the bracket closing the one at `open` (same kind).
fn matching(b: &[u8], open: usize) -> Option<usize> {
    let (o, c) = (b[open], match b[open] {
        b'(' => b')',
        b'{' => b'}',
        _ => return None,
    });
    let mut depth = 0;
    for (k, &x) in b.iter().enumerate().skip(open) {
        if x == o {
            depth += 1;
        } else if x == c {
            depth -= 1;
            if depth == 0 {
                return Some(k);
            }
        }
    }
    None
}

/// A `__global__` definition: its name and body (between the braces).
#[derive(Debug)]
struct Kernel {
    file: String,
    name: String,
    body: String,
}

fn kernels(file: &str, text: &str) -> Vec<Kernel> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find("__global__") {
        let start = from + at;
        from = start + "__global__".len();
        if start > 0 && ident_char(b[start - 1]) || b.get(from).is_some_and(|&c| ident_char(c)) {
            continue;
        }
        // The kernel name: the first identifier followed by `(` that is not a
        // `__x__(...)` attribute (`__launch_bounds__`, `__maxnreg__`,
        // `__cluster_dims__`: parentheses skipped; a missed definition would
        // escape the wait check whenever another overload parses).
        let mut i = from;
        let mut name = None;
        while i < b.len() {
            if ident_char(b[i]) {
                let s = i;
                while i < b.len() && ident_char(b[i]) {
                    i += 1;
                }
                let word = &text[s..i];
                let mut j = i;
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                if b.get(j) == Some(&b'(') {
                    if word.len() > 4 && word.starts_with("__") && word.ends_with("__") {
                        i = matching(b, j).map_or(b.len(), |k| k + 1);
                        continue;
                    }
                    name = Some((word.to_string(), j));
                    break;
                }
            } else if b[i] == b';' || b[i] == b'{' {
                break;
            } else {
                i += 1;
            }
        }
        let Some((name, open)) = name else { continue };
        let Some(close) = matching(b, open) else { continue };
        let mut j = close + 1;
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if b.get(j) != Some(&b'{') {
            continue; // a declaration
        }
        let Some(end) = matching(b, j) else { continue };
        out.push(Kernel { file: file.to_string(), name, body: text[j + 1..end].to_string() });
    }
    out
}

/// The first argument of every `ww_launch(` call (top-level comma; `<...>`
/// after an identifier counts as nesting).
fn launch_sites(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find("ww_launch(") {
        let start = from + at;
        from = start + "ww_launch(".len();
        if start > 0 && ident_char(b[start - 1]) {
            continue;
        }
        let (mut paren, mut angle) = (0i32, 0i32);
        let mut k = from;
        while k < b.len() {
            match b[k] {
                b'(' => paren += 1,
                b')' if paren == 0 => break,
                b')' => paren -= 1,
                b'<' if k > 0 && ident_char(b[k - 1]) => angle += 1,
                b'>' if angle > 0 => angle -= 1,
                b',' if paren == 0 && angle == 0 => break,
                _ => {}
            }
            k += 1;
        }
        out.push(text[from..k].trim().to_string());
    }
    out
}

fn identifiers(expr: &str) -> Vec<&str> {
    expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| !w.is_empty()).collect()
}

/// Every rule of native/pdl.cuh over a set of (file, comment-stripped text)
/// sources. Returns (launched kernels, violations).
fn check(sources: &[(String, String)]) -> (BTreeSet<String>, Vec<String>) {
    let mut defs: BTreeMap<String, Vec<Kernel>> = BTreeMap::new();
    for (file, text) in sources {
        for k in kernels(file, text) {
            defs.entry(k.name.clone()).or_default().push(k);
        }
    }
    let mut launched = BTreeSet::new();
    let mut bad = Vec::new();
    for (file, text) in sources {
        if file.ends_with("pdl.cuh") {
            continue; // the helper's own definition
        }
        for site in launch_sites(text) {
            let mut names: Vec<String> = Vec::new();
            for word in identifiers(&site) {
                if defs.contains_key(word) {
                    names.push(word.to_string());
                }
                if let Some((_, ks)) = SELECTORS.iter().find(|(s, _)| *s == word) {
                    names.extend(ks.iter().map(|k| k.to_string()));
                }
            }
            if names.is_empty() {
                bad.push(format!("{file}: ww_launch({site}, ...) names no __global__ kernel (add a selector?)"));
            }
            launched.extend(names);
        }
    }
    for name in &launched {
        for k in defs.get(name).into_iter().flatten() {
            let body = k.body.trim_start();
            if !WAITS.iter().any(|w| body.starts_with(w)) {
                bad.push(format!(
                    "{}: kernel {} is launched through ww_launch but its body does not begin with ww_pdl_wait();",
                    k.file, k.name
                ));
            }
        }
    }
    for k in defs.values().flatten() {
        let body = k.body.trim();
        let waits = body.matches("ww_pdl_wait").count();
        if waits > 1 || waits == 1 && !WAITS.iter().any(|w| body.starts_with(w)) {
            bad.push(format!("{}: kernel {}: ww_pdl_wait() must be the first statement, once", k.file, k.name));
        }
        let triggers = body.matches("ww_pdl_trigger()").count();
        if triggers > 1 || triggers == 1 && !body.ends_with("ww_pdl_trigger();") {
            bad.push(format!(
                "{}: kernel {}: ww_pdl_trigger() must be the last statement (after the last global write), once",
                k.file, k.name
            ));
        }
    }
    for (file, text) in sources {
        let raw_pdl = text.contains("cudaLaunchAttributeProgrammaticStreamSerialization")
            || text.contains("griddepcontrol")
            || text.contains("cudaGridDependencySynchronize")
            || text.contains("cudaTriggerProgrammaticLaunchCompletion");
        if raw_pdl && !(file.ends_with("pdl.cuh") || file.ends_with("pdl.cu")) {
            bad.push(format!("{file}: PDL attribute or griddepcontrol outside native/pdl.cuh and native/pdl.cu"));
        }
    }
    (launched, bad)
}

fn native_sources() -> Vec<(String, String)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("native");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if matches!(path.extension().and_then(|e| e.to_str()), Some("cu" | "cuh")) {
            let text = std::fs::read_to_string(&path).unwrap();
            out.push((format!("native/{}", path.file_name().unwrap().to_string_lossy()), strip_comments(&text)));
        }
    }
    out.sort();
    out
}

/// The conservative static check of the wait placement (design note §2): every
/// kernel that can carry the attribute begins with `ww_pdl_wait();` in every
/// one of its definitions (so no global read or write precedes the wait on any
/// path, early returns included), a trigger is only ever the last statement,
/// and no other file sets the attribute or uses `griddepcontrol`.
#[test]
fn pdl_wait_placement_static_check() {
    let (launched, bad) = check(&native_sources());
    assert!(bad.is_empty(), "PDL rule violations:\n{}", bad.join("\n"));
    let want: BTreeSet<String> = CONVERTED.iter().map(|s| s.to_string()).collect();
    assert_eq!(launched, want, "the kernels launched through ww_launch differ from the inventory (CONVERTED)");
}

/// The checker itself catches a read before the wait, a missing wait, a
/// trigger before a later write and a stray attribute.
#[test]
fn pdl_static_check_rejects_misplaced_waits() {
    let src = |s: &str| vec![("native/x.cu".to_string(), strip_comments(s))];
    let good = r#"
        template <int N> __global__ void __launch_bounds__(128, 2) k(const float *x, float *y) {
            ww_pdl_wait();  // comment
            y[threadIdx.x] = x[threadIdx.x];
            ww_pdl_trigger();
        }
        void f() { ww_launch(k<4>, 1, 128, 0, ds_stream(), x, y); }
    "#;
    let (launched, bad) = check(&src(good));
    assert!(bad.is_empty(), "{bad:?}");
    assert_eq!(launched.into_iter().collect::<Vec<_>>(), vec!["k".to_string()]);
    for (case, text) in [
        ("read before the wait", "__global__ void k(const float *x, float *y) { float v = x[0]; ww_pdl_wait(); y[0] = v; }\nvoid f() { ww_launch(k, 1, 1, 0, s, x, y); }"),
        ("no wait", "__global__ void k(float *y) { y[0] = 1; }\nvoid f() { ww_launch(static_cast<Fn>(k), 1, 1, 0, s, y); }"),
        ("early return before the wait", "__global__ void k(float *y) { if (threadIdx.x) return; ww_pdl_wait(); y[0] = 1; }\nvoid f() { ww_launch(k, 1, 1, 0, s, y); }"),
        ("trigger before a write", "__global__ void k(float *y) { ww_pdl_wait(); ww_pdl_trigger(); y[0] = 1; }\nvoid f() { ww_launch(k, 1, 1, 0, s, y); }"),
        ("raw attribute", "void f() { cfg.id = cudaLaunchAttributeProgrammaticStreamSerialization; }"),
        ("unknown kernel", "void f() { ww_launch(pick(v2), 1, 1, 0, s, y); }"),
        ("second definition behind another attribute", "__global__ void k(float *y) { ww_pdl_wait(); y[0] = 1; }\n__global__ void __maxnreg__(64) k(int *y) { y[0] = 1; }\nvoid f() { ww_launch(k, 1, 1, 0, s, y); }"),
        ("second definition without the wait", "__global__ void k(float *y) { ww_pdl_wait(); y[0] = 1; }\n__global__ void k(int *y) { y[0] = 1; }\nvoid f() { ww_launch(k, 1, 1, 0, s, y); }"),
    ] {
        let (_, bad) = check(&src(text));
        assert!(!bad.is_empty(), "{case}: not caught");
    }
    // A wait inside a comment does not count.
    let (_, bad) = check(&src("__global__ void k(float *y) { /* ww_pdl_wait(); */ y[0] = 1; }\nvoid f() { ww_launch(k, 1, 1, 0, s, y); }"));
    assert!(!bad.is_empty());
}

#[test]
fn parse_is_strict_and_matches_the_registry_encoding() {
    for (v, want) in [(None, Mode::Off), (Some(""), Mode::Off), (Some("0"), Mode::Off), (Some("1"), Mode::On),
                      (Some("check"), Mode::Check)] {
        assert_eq!(parse(v).unwrap(), want, "{v:?}");
        assert_eq!(encode(v), want.code());
        assert_eq!(Mode::from_code(want.code()), want);
    }
    for bad in ["2", "on", "true", "Check", " 1", "1 ", "dense"] {
        assert!(parse(Some(bad)).is_err(), "{bad:?}");
        assert!(!valid(bad), "{bad:?}");
        assert_eq!(encode(Some(bad)), 0, "{bad:?}: an invalid value reads as off");
    }
}

#[test]
fn graph_boots_refuse_pdl() {
    assert_eq!(refusal(Mode::Off, 2, true), None);
    assert_eq!(refusal(Mode::On, 0, false), None);
    assert!(refusal(Mode::On, 2, false).unwrap().contains("WW_DECODE_GRAPH=2"));
    assert!(refusal(Mode::Check, 1, false).unwrap().contains("WW_DECODE_GRAPH=1"));
    assert!(refusal(Mode::On, 0, true).unwrap().contains("WW_MOE_CUDA_GRAPH=1"));
}

/// The native arming plumbing (no CUDA call): `ds_pdl_arm` sets this thread's
/// mode for `ww_launch`, another thread stays unarmed, and `ds_pdl_disarm`
/// returns the step's launch count (0 here: nothing was launched).
#[test]
fn arming_is_per_thread_and_per_step() {
    unsafe extern "C" {
        fn ds_pdl_armed_mode() -> i32;
    }
    unsafe {
        assert_eq!(ds_pdl_armed_mode(), 0);
        for (mode, want) in [(Mode::On, 1), (Mode::Check, 2), (Mode::Off, 0)] {
            ds_pdl_arm(mode.code() as i32, CHECK_DELAY_NS);
            assert_eq!(ds_pdl_armed_mode(), want);
            let other = std::thread::spawn(|| ds_pdl_armed_mode()).join().unwrap();
            assert_eq!(other, 0, "arming is per thread");
            assert_eq!(ds_pdl_disarm(), 0);
            assert_eq!(ds_pdl_armed_mode(), 0);
        }
        ds_pdl_arm(7, 0);
        assert_eq!(ds_pdl_armed_mode(), 0, "an unknown code arms nothing");
        ds_pdl_disarm();
    }
}


/// Is the attribute honoured? `ds_pdl_probe` (native/pdl.cu) on one GPU: a
/// primary that triggers at entry and spins 200 us, and a secondary launched
/// with the attribute that stamps its entry before its wait. On a fresh
/// non-blocking stream the secondary must start before the primary ends; on
/// the legacy stream (the engine's decode stream) the result is printed: it is
/// the plan's go / no-go for the lever (benchmarks/harness/plans/pdl-decode.md
/// step 1). Review M2 arms (printed): legacy while a blocking stream (a prompt
/// lane) is busy with a kernel enqueued before the primary, and legacy with a
/// blocking-stream kernel enqueued between primary and secondary (serialized by
/// the legacy stream's implicit synchronization, by design). Either way the
/// post-wait stamp must follow the primary's end.
#[test]
#[ignore = "requires one CUDA GPU (tools/test_gpu.sh, PDL section)"]
fn cuda_pdl_probe() {
    unsafe extern "C" {
        fn ds_pdl_probe(device: i32, legacy: i32, spin_ns: u64, out: *mut u64) -> i32;
    }
    // One discarded pass first: with lazy module loading (the CUDA default) the
    // first launch of each probe kernel loads it and serializes the pair, so the
    // non-blocking arm reads "NOT honoured" on a cold context (session R).
    let mut warm = [0u64; 4];
    assert_eq!(unsafe { ds_pdl_probe(0, 0, 1_000, warm.as_mut_ptr()) }, 0);
    assert_eq!(unsafe { ds_pdl_probe(0, 2, 1_000, warm.as_mut_ptr()) }, 0);
    for legacy in [0, 1, 2, 3] {
        let mut t = [0u64; 4];
        assert_eq!(unsafe { ds_pdl_probe(0, legacy, 200_000, t.as_mut_ptr()) }, 0);
        let honoured = t[1] < t[0];
        eprintln!(
            "pdl probe {} stream: secondary entry {} ns {} the primary's end, post-wait +{} ns: {}",
            match legacy {
                0 => "non-blocking",
                1 => "legacy (idle)",
                2 => "legacy (busy blocking stream before the primary)",
                _ => "legacy (blocking-stream kernel between primary and secondary)",
            },
            t[1].abs_diff(t[0]),
            if honoured { "before" } else { "after" },
            t[2].saturating_sub(t[0]),
            if honoured { "honoured" } else { "NOT honoured" }
        );
        assert!(t[2] >= t[0], "the wait returned before the primary finished");
        assert_eq!(t[3], t[0], "the secondary read the primary's stamp after its wait");
        if legacy == 0 {
            assert!(honoured, "the attribute is not honoured on a non-blocking stream");
        }
    }
}
