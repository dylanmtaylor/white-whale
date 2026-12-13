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
    // `WW_DECODE_FUSE=hop` (native/moe.cu): the collect poller folded into the first scatter.
    "scatter_peer_spin",
    // `WW_RESIDENT_DISPATCH` (native/moe.cu): the fast builder with the device-side residency
    // decision (docs/notes/resident-dispatch-2026-12-13.md); the fast builder's wait placement.
    "build_decode_descriptors_dispatch",
];

/// The accepted first statements: the wait, or the poller's wait without the
/// check-mode early trigger (native/pdl.cuh; also every `WW_DECODE_FUSE=hop`
/// consumer with the poller folded in, `!Spin` where the fold is a template
/// parameter). All compile to nothing in the `Pdl = false` instantiation.
const WAITS: &[&str] = &["ww_pdl_wait<Pdl>();", "ww_pdl_wait<Pdl, false>();", "ww_pdl_wait<Pdl, !Spin>();"];
/// The accepted last statement (where a kernel triggers at all).
const TRIGGER: &str = "ww_pdl_trigger<Pdl>();";
/// Kernels annotated to trigger right after their wait instead of at exit
/// (`ww_pdl_wait<Pdl>(); ww_pdl_trigger<Pdl>();` as the leading pair), each
/// with its reason. Exact for any kernel: a dependent's own
/// `griddepcontrol.wait` waits for the whole primary grid to complete and its
/// memory to be visible, wherever the primary triggers (check mode triggers
/// every kernel at entry). The trigger position only moves when a dependent
/// may be scheduled. Listed kernels must use the leading pair (no stale
/// entries); every other kernel keeps the trailing trigger.
const EARLY_TRIGGER: &[(&str, &str)] = &[(
    "mix_update",
    "a trailing trigger keeps the idle warps alive, costing nvcc their early exit (+355 instructions, review pdl-lean F2)",
)];
/// The kernel argument of every `ww_launch` call (native/pdl.cuh).
const PICK: &str = "WW_PDL_KERNEL(";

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

/// A `__global__` definition: its name, body (between the braces) and whether
/// it is a template whose last parameter is `bool Pdl` (the text before
/// `__global__` ends with `bool Pdl>`).
#[derive(Debug)]
struct Kernel {
    file: String,
    name: String,
    body: String,
    pdl_template: bool,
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
        // `template <..., bool Pdl>` right before `__global__` (no statement or
        // block between the `template` keyword and the definition).
        let header = text[..start].trim_end();
        let pdl_template = header.ends_with("bool Pdl>")
            && header.rfind("template").is_some_and(|t| !header[t..].contains([';', '}', '{']));
        out.push(Kernel { file: file.to_string(), name, body: text[j + 1..end].to_string(), pdl_template });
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

/// Byte ranges of the argument of every `WW_PDL_KERNEL(...)` in `text`.
fn pick_spans(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find(PICK) {
        let open = from + at + PICK.len() - 1;
        from = open + 1;
        if let Some(close) = matching(b, open) {
            out.push((open, close));
        }
    }
    out
}

/// Byte ranges of the bodies of the definitions of function `name`
/// (`name(...) {...}`; calls and declarations are skipped).
fn definition_spans(text: &str, name: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find(name) {
        let s = from + at;
        from = s + name.len();
        if s > 0 && ident_char(b[s - 1]) || b.get(from) != Some(&b'(') {
            continue;
        }
        let Some(close) = matching(b, from) else { continue };
        let mut j = close + 1;
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if b.get(j) == Some(&b'{') {
            if let Some(end) = matching(b, j) {
                out.push((j, end));
            }
        }
    }
    out
}

/// Every `name<args>` of one of `names` in `text`: (offset, name, last
/// template argument, trimmed). Comparisons (`a < b`) never follow a kernel
/// name directly, so `<` right after the identifier opens the argument list.
fn template_uses<'a>(text: &'a str, names: &BTreeSet<&str>) -> Vec<(usize, &'a str, &'a str)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !ident_char(b[i]) || i > 0 && ident_char(b[i - 1]) {
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len() && ident_char(b[i]) {
            i += 1;
        }
        let word = &text[s..i];
        if !names.contains(word) || b.get(i) != Some(&b'<') {
            continue;
        }
        let (mut depth, mut paren, mut last) = (0i32, 0i32, i + 1);
        let mut k = i;
        while k < b.len() {
            match b[k] {
                b'<' if paren == 0 => depth += 1,
                b'>' if paren == 0 => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                b'(' => paren += 1,
                b')' => paren -= 1,
                b',' if depth == 1 && paren == 0 => last = k + 1,
                _ => {}
            }
            k += 1;
        }
        out.push((s, word, text[last..k.min(b.len())].trim()));
        i = k;
    }
    out
}

/// Whether the text before a kernel name ends a preload's argument opening:
/// `cudaFuncGetAttributes(&attr,` directly or through one
/// `static_cast<...>(` (an overloaded kernel, e.g. the `WW_DECODE_FUSE`
/// overloads, is named through its function-pointer type).
fn preload_argument(before: &str) -> bool {
    const PRELOAD: &str = "cudaFuncGetAttributes(&attr,";
    let before = before.trim_end();
    if before.ends_with(PRELOAD) {
        return true;
    }
    let Some(cast) = before.strip_suffix('(').map(str::trim_end).and_then(|b| b.strip_suffix('>')) else {
        return false;
    };
    cast.rfind("static_cast<").is_some_and(|at| {
        !cast[at + "static_cast<".len()..].contains(['(', ')', ';']) && cast[..at].trim_end().ends_with(PRELOAD)
    })
}

/// Every rule of native/pdl.cuh over a set of (file, comment-stripped text)
/// sources. Returns (launched kernels, violations).
fn check(sources: &[(String, String)]) -> (BTreeSet<String>, Vec<String>) {
    check_with(sources, &EARLY_TRIGGER.iter().map(|(k, _)| *k).collect::<Vec<_>>())
}

fn check_with(sources: &[(String, String)], early: &[&str]) -> (BTreeSet<String>, Vec<String>) {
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
            if !(site.starts_with(PICK) && site.ends_with(')')) {
                bad.push(format!("{file}: ww_launch({site}, ...) must pass {PICK}...) (both instantiations)"));
            }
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
                    "{}: kernel {} is launched through ww_launch but its body does not begin with ww_pdl_wait<Pdl>();",
                    k.file, k.name
                ));
            }
            if !k.pdl_template {
                bad.push(format!(
                    "{}: kernel {} is launched through ww_launch but is not a template ending in `bool Pdl`",
                    k.file, k.name
                ));
            }
        }
    }
    for k in defs.values().flatten() {
        let body = k.body.trim();
        let waits = body.matches("ww_pdl_wait").count();
        if waits > 1 || waits == 1 && !WAITS.iter().any(|w| body.starts_with(w)) {
            bad.push(format!("{}: kernel {}: ww_pdl_wait<Pdl>() must be the first statement, once", k.file, k.name));
        }
        let triggers = body.matches("ww_pdl_trigger").count();
        if early.contains(&k.name.as_str()) {
            let leading = WAITS.iter().any(|w| {
                body.strip_prefix(w).is_some_and(|rest| rest.trim_start().starts_with(TRIGGER))
            });
            if triggers != 1 || !leading {
                bad.push(format!(
                    "{}: kernel {} is annotated EARLY_TRIGGER: {TRIGGER} must follow its wait directly, once",
                    k.file, k.name
                ));
            }
        } else if triggers > 1 || triggers == 1 && !body.ends_with(TRIGGER) {
            bad.push(format!(
                "{}: kernel {}: {TRIGGER} must be the last statement (after the last global write), once \
                 (or right after the wait with an EARLY_TRIGGER annotation)",
                k.file, k.name
            ));
        }
    }
    // The instantiation rule: inside a `WW_PDL_KERNEL(...)` and inside a kernel
    // selector's body a converted kernel (or selector) takes `Pdl` as its last
    // template argument, so the armed launch gets the PDL instantiation and the
    // plain launch the other; everywhere else (plain `<<<>>>` launches,
    // attribute queries, CPU dispatch tests) it takes `false`, except the
    // preloads of the PDL instantiations (`cudaFuncGetAttributes`, `true`).
    let names: BTreeSet<&str> =
        launched.iter().map(String::as_str).chain(SELECTORS.iter().map(|(s, _)| *s)).collect();
    for (file, text) in sources {
        if file.ends_with("pdl.cuh") {
            continue;
        }
        let mut inside = pick_spans(text);
        for (selector, _) in SELECTORS {
            inside.extend(definition_spans(text, selector));
        }
        for (at, name, last) in template_uses(text, &names) {
            let want: &[&str] = if inside.iter().any(|&(s, e)| s < at && at < e) {
                &["Pdl"]
            } else if preload_argument(&text[..at]) {
                &["true", "false"]
            } else {
                &["false"]
            };
            if !want.contains(&last) {
                let line = text[..at].matches('\n').count() + 1;
                bad.push(format!(
                    "{file}:{line}: {name}<..., {last}>: the last template argument must be {} here",
                    want.join(" or ")
                ));
            }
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

/// The conservative static check of the wait placement (design note §2, §9):
/// every kernel that can carry the attribute is a template ending in
/// `bool Pdl` and begins with `ww_pdl_wait<Pdl>();` in every one of its
/// definitions (so no global read or write precedes the wait on any path,
/// early returns included), a trigger is only ever the last statement, every
/// call site passes both instantiations through `WW_PDL_KERNEL(...)` with
/// `Pdl` as the last template argument (`false` everywhere else), and no other
/// file sets the attribute or uses `griddepcontrol`.
#[test]
fn pdl_wait_placement_static_check() {
    let (launched, bad) = check(&native_sources());
    assert!(bad.is_empty(), "PDL rule violations:\n{}", bad.join("\n"));
    let want: BTreeSet<String> = CONVERTED.iter().map(|s| s.to_string()).collect();
    assert_eq!(launched, want, "the kernels launched through ww_launch differ from the inventory (CONVERTED)");
    for (k, reason) in EARLY_TRIGGER {
        assert!(launched.contains(*k), "EARLY_TRIGGER names {k}, which is not launched through ww_launch");
        assert!(!reason.is_empty(), "EARLY_TRIGGER entry {k} has no reason");
    }
}

/// The early-trigger annotation: an annotated kernel may (and must) put its
/// trigger right after the wait; an unannotated one may not; an annotated one
/// with a trailing trigger, a statement between the pair, or a second trigger
/// is rejected.
#[test]
fn pdl_static_check_early_trigger_annotation() {
    let src = |s: &str| vec![("native/x.cu".to_string(), strip_comments(s))];
    let site = "void f() { ww_launch(WW_PDL_KERNEL(k<Pdl>), 1, 1, 0, s, y); }";
    let early = format!(
        "template <bool Pdl> __global__ void k(float *y) {{ ww_pdl_wait<Pdl>(); /* c */ ww_pdl_trigger<Pdl>(); y[0] = 1; }}\n{site}"
    );
    let (_, bad) = check_with(&src(&early), &["k"]);
    assert!(bad.is_empty(), "{bad:?}");
    let (_, bad) = check_with(&src(&early), &[]);
    assert!(!bad.is_empty(), "unannotated early trigger not caught");
    for (case, body) in [
        ("annotated, trailing trigger", "ww_pdl_wait<Pdl>(); y[0] = 1; ww_pdl_trigger<Pdl>();"),
        ("annotated, statement between", "ww_pdl_wait<Pdl>(); y[0] = 1; ww_pdl_trigger<Pdl>(); y[1] = 1;"),
        ("annotated, two triggers", "ww_pdl_wait<Pdl>(); ww_pdl_trigger<Pdl>(); y[0] = 1; ww_pdl_trigger<Pdl>();"),
        ("annotated, no trigger", "ww_pdl_wait<Pdl>(); y[0] = 1;"),
        ("annotated, trigger before the wait", "ww_pdl_trigger<Pdl>(); ww_pdl_wait<Pdl>(); y[0] = 1;"),
    ] {
        let text = format!("template <bool Pdl> __global__ void k(float *y) {{ {body} }}\n{site}");
        let (_, bad) = check_with(&src(&text), &["k"]);
        assert!(!bad.is_empty(), "{case}: not caught");
    }
}

/// The checker itself catches a read before the wait, a missing wait, a
/// trigger before a later write, a stray attribute, a kernel that is not a
/// two-instantiation template, a call site without `WW_PDL_KERNEL` or with a
/// fixed instantiation, and a plain launch of the PDL instantiation.
#[test]
fn pdl_static_check_rejects_misplaced_waits() {
    let src = |s: &str| vec![("native/x.cu".to_string(), strip_comments(s))];
    let good = r#"
        template <int N, bool Pdl> __global__ void __launch_bounds__(128, 2) k(const float *x, float *y) {
            ww_pdl_wait<Pdl>();  // comment
            y[threadIdx.x] = x[threadIdx.x];
            ww_pdl_trigger<Pdl>();
        }
        template <bool Pdl>
        __global__ void j(float *y) { ww_pdl_wait<Pdl, false>(); y[0] = 1; }
        void f() {
            ww_launch(WW_PDL_KERNEL(k<4, Pdl>), 1, 128, 0, ds_stream(), x, y);
            ww_launch(WW_PDL_KERNEL(static_cast<Fn>(j<Pdl>)), 1, 1, 0, ds_stream(), y);
            j<false><<<1, 1>>>(y);
            HOP_TRY(cudaFuncGetAttributes(&attr, j<true>));
        }
    "#;
    let (launched, bad) = check(&src(good));
    assert!(bad.is_empty(), "{bad:?}");
    assert_eq!(launched.into_iter().collect::<Vec<_>>(), vec!["j".to_string(), "k".to_string()]);
    let ok_kernel = "template <bool Pdl> __global__ void k(float *y) { ww_pdl_wait<Pdl>(); y[0] = 1; }\n";
    let site = "void f() { ww_launch(WW_PDL_KERNEL(k<Pdl>), 1, 1, 0, s, y); }";
    for (case, text) in [
        ("read before the wait", "template <bool Pdl> __global__ void k(const float *x, float *y) { float v = x[0]; ww_pdl_wait<Pdl>(); y[0] = v; }\nvoid f() { ww_launch(WW_PDL_KERNEL(k<Pdl>), 1, 1, 0, s, x, y); }".to_string()),
        ("no wait", format!("template <bool Pdl> __global__ void k(float *y) {{ y[0] = 1; }}\n{site}")),
        ("the pre-template wait", format!("template <bool Pdl> __global__ void k(float *y) {{ ww_pdl_wait(); y[0] = 1; }}\n{site}")),
        ("early return before the wait", format!("template <bool Pdl> __global__ void k(float *y) {{ if (threadIdx.x) return; ww_pdl_wait<Pdl>(); y[0] = 1; }}\n{site}")),
        ("trigger before a write", format!("template <bool Pdl> __global__ void k(float *y) {{ ww_pdl_wait<Pdl>(); ww_pdl_trigger<Pdl>(); y[0] = 1; }}\n{site}")),
        ("trigger of a fixed instantiation", format!("template <bool Pdl> __global__ void k(float *y) {{ ww_pdl_wait<Pdl>(); y[0] = 1; ww_pdl_trigger<true>(); }}\n{site}")),
        ("not a template", format!("__global__ void k(float *y) {{ ww_pdl_wait<Pdl>(); y[0] = 1; }}\n{site}")),
        ("Pdl not the last template parameter", format!("template <bool Pdl, int N> __global__ void k(float *y) {{ ww_pdl_wait<Pdl>(); y[0] = 1; }}\n{site}")),
        ("site without WW_PDL_KERNEL", format!("{ok_kernel}void f() {{ ww_launch(k<Pdl>, 1, 1, 0, s, y); }}")),
        ("site with a fixed instantiation", format!("{ok_kernel}void f() {{ ww_launch(WW_PDL_KERNEL(k<true>), 1, 1, 0, s, y); }}")),
        ("site with the plain instantiation", format!("{ok_kernel}void f() {{ ww_launch(WW_PDL_KERNEL(k<false>), 1, 1, 0, s, y); }}")),
        ("plain launch of the PDL instantiation", format!("{ok_kernel}{site}\nvoid g() {{ k<true><<<1, 1>>>(y); }}")),
        ("plain launch with Pdl outside a site", format!("{ok_kernel}{site}\ntemplate <bool Pdl> void g() {{ k<Pdl><<<1, 1>>>(y); }}")),
        ("raw attribute", "void f() { cfg.id = cudaLaunchAttributeProgrammaticStreamSerialization; }".to_string()),
        ("unknown kernel", "void f() { ww_launch(WW_PDL_KERNEL(pick(v2)), 1, 1, 0, s, y); }".to_string()),
        ("second definition behind another attribute", format!("{ok_kernel}template <bool Pdl> __global__ void __maxnreg__(64) k(int *y) {{ y[0] = 1; }}\n{site}")),
        ("second definition without the wait", format!("{ok_kernel}template <bool Pdl> __global__ void k(int *y) {{ y[0] = 1; }}\n{site}")),
    ] {
        let (_, bad) = check(&src(&text));
        assert!(!bad.is_empty(), "{case}: not caught");
    }
    // A wait inside a comment does not count.
    let (_, bad) = check(&src(&format!("template <bool Pdl> __global__ void k(float *y) {{ /* ww_pdl_wait<Pdl>(); */ y[0] = 1; }}\n{site}")));
    assert!(!bad.is_empty());
}

#[test]
fn parse_is_strict_and_matches_the_registry_encoding() {
    let check = CHECK_BUILT.then_some((Some("check"), Mode::Check));
    for (v, want) in [(None, Mode::Off), (Some(""), Mode::Off), (Some("0"), Mode::Off), (Some("1"), Mode::On)]
        .into_iter()
        .chain(check)
    {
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

/// `check` is a `pdl-check` build's value only: a production build refuses it
/// at boot (`parse`, hence `configured`) and in the runtime registry
/// (`valid`), the cell code 2 reads as off, and the native side was compiled
/// the same way (`-DWW_PDL_CHECK` exactly with the feature).
#[test]
fn check_mode_only_in_pdl_check_builds() {
    assert_eq!(unsafe { ds_pdl_check_built() } != 0, CHECK_BUILT, "build.rs passes -DWW_PDL_CHECK with the feature");
    assert_eq!(valid("check"), CHECK_BUILT);
    assert_eq!(Mode::from_code(2), if CHECK_BUILT { Mode::Check } else { Mode::Off });
    if !CHECK_BUILT {
        let e = parse(Some("check")).unwrap_err().to_string();
        assert!(e.contains("pdl-check"), "{e}");
        assert_eq!(encode(Some("check")), 0);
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
/// returns the step's launch count (0 here: nothing was launched). Code 2
/// (check) arms only in a `pdl-check` build.
#[test]
fn arming_is_per_thread_and_per_step() {
    unsafe extern "C" {
        fn ds_pdl_armed_mode() -> i32;
    }
    unsafe {
        assert_eq!(ds_pdl_armed_mode(), 0);
        let check = if CHECK_BUILT { 2 } else { 0 };
        for (mode, want) in [(Mode::On.code(), 1), (2, check), (Mode::Off.code(), 0)] {
            ds_pdl_arm(mode as i32, CHECK_DELAY_NS);
            assert_eq!(ds_pdl_armed_mode(), want, "code {mode}");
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

/// The launch-time choice between the two instantiations (`ww_pdl_select`,
/// native/pdl.cuh; nothing is launched): the plain instantiation unless this
/// thread is armed, outside a prompt lane, on `ds_stream()`; then the PDL one
/// with the attribute. The two are different functions.
#[test]
fn launch_selects_the_instantiation() {
    unsafe extern "C" {
        fn ds_pdl_select_test(lane: i32, other_stream: i32, out: *mut *const std::ffi::c_void) -> i32;
    }
    let select = |lane: i32, other: i32| {
        let mut out = [std::ptr::null(); 3];
        let attribute = unsafe { ds_pdl_select_test(lane, other, out.as_mut_ptr()) };
        assert!(!out[0].is_null() && !out[1].is_null() && out[0] != out[1], "two instantiations");
        (attribute, out[2] == out[1], out[2] == out[0])
    };
    let plain = (0, false, true);
    let pdl = (1, true, false);
    // Unarmed: plain everywhere.
    for (lane, other) in [(-1, 0), (0, 0), (1, 0), (-1, 1)] {
        assert_eq!(select(lane, other), plain, "unarmed, lane {lane}, other stream {other}");
    }
    for code in [Mode::On.code() as i32, 2] {
        unsafe { ds_pdl_arm(code, CHECK_DELAY_NS) };
        let armed = code == 1 || CHECK_BUILT;
        assert_eq!(select(-1, 0), if armed { pdl } else { plain }, "armed {code}, decode stream");
        assert_eq!(select(0, 0), plain, "armed {code}, prompt lane A");
        assert_eq!(select(1, 0), plain, "armed {code}, prompt lane B");
        assert_eq!(select(-1, 1), plain, "armed {code}, another stream");
        unsafe { ds_pdl_disarm() };
    }
    assert_eq!(select(-1, 0), plain, "disarmed again");
}


/// The PDL preload is keyed by the kernel a call site picks, not by the site
/// (review pdl-lean F1): a runtime selector that switches kernels (as
/// `WW_EXPAND_PREPARE_V2` does) gets a slot per kernel, so a load per kernel
/// and device; more kernels than slots fall back to loading every time.
#[test]
fn preload_slots_follow_the_selected_kernel() {
    unsafe extern "C" {
        fn ds_pdl_preload_slot_test(kernels: *const *const std::ffi::c_void, n: i32, out: *mut i32);
    }
    let k = |i: usize| (0x1000 * i) as *const std::ffi::c_void;
    let seq = [k(1), k(1), k(2), k(1), k(2), k(3), k(4), k(5), k(4)];
    let mut out = [9i32; 9];
    unsafe { ds_pdl_preload_slot_test(seq.as_ptr(), seq.len() as i32, out.as_mut_ptr()) };
    assert_eq!(out, [0, 0, 1, 0, 1, 2, 3, -1, 3]);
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
