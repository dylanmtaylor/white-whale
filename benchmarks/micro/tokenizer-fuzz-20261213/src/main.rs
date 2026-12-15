//! Independent differential fuzzer for `src/tokenizer_fast.rs` (review of 2026-12-13). CPU only.
//!
//! Reference: HF `tokenizers` 0.22.2 on Oniguruma, the added vocabulary removed (the engine's `plain` tokenizer).
//! Every case compares the pre-tokenizer pieces (byte offsets) and the ids of `encode`, `encode_parallel_min` with
//! 1- and 7-byte minimum chunks (a cut at every proven split point) and, for long texts, `encode_parallel`.
//!
//!   ww-tokenizer-fuzz classes                 onig vs the fast class table and the regex crate, every scalar
//!   ww-tokenizer-fuzz scalars                 every scalar value in 24 contexts
//!   ww-tokenizer-fuzz random SEED N           N random strings: 3/4 over class-signature representatives, 1/4 any scalar
//!   ww-tokenizer-fuzz long SEED N             N long documents (parallel cut points, long pieces, cache reuse)
//!   ww-tokenizer-fuzz added                   every added-token literal inside text
//!   ww-tokenizer-fuzz bench FIXTURE.json...   HF vs fast vs parallel wall time
//!   ww-tokenizer-fuzz boot                    boot cost of the fast path
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use tokenizers::{AddedVocabulary, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer};

#[path = "../../../../src/tokenizer_fast.rs"]
#[allow(dead_code)]
mod tokenizer_fast;
use tokenizer_fast::{Classes, FastTokenizer};

fn pack() -> std::path::PathBuf {
    std::env::var_os("WW_PACK").unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into()).into()
}

struct Ctx {
    full: Tokenizer,
    plain: Tokenizer,
    fast: FastTokenizer,
}

fn ctx() -> Result<Ctx> {
    let full = Tokenizer::from_file(pack().join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    // As src/tokenizer_mode.rs `from_served`: the fast path from the served tokenizer's own serialization.
    let json: serde_json::Value = serde_json::from_str(&full.to_string(false).map_err(|e| anyhow!("{e}"))?)?;
    let fast = FastTokenizer::from_json(&json)?;
    let mut plain = full.clone();
    plain.with_added_vocabulary(AddedVocabulary::new());
    Ok(Ctx { full, plain, fast })
}

fn hf_pieces(t: &Tokenizer, s: &str) -> Vec<(usize, usize)> {
    let mut pts = PreTokenizedString::from(s);
    t.get_pre_tokenizer().unwrap().pre_tokenize(&mut pts).unwrap();
    pts.get_splits(OffsetReferential::Original, OffsetType::Byte).into_iter().map(|(_, o, _)| o).collect()
}

fn fast_pieces(s: &str) -> Vec<(usize, usize)> {
    let base = s.as_ptr() as usize;
    let mut v = Vec::new();
    tokenizer_fast::pieces(Classes::shared(), s, &mut |p: &str| {
        let a = p.as_ptr() as usize - base;
        v.push((a, a + p.len()))
    });
    v
}

/// `None` when every path agrees with HF, else a description.
fn check(c: &Ctx, s: &str, parallel: bool) -> Option<String> {
    let hp = hf_pieces(&c.plain, s);
    let fp = fast_pieces(s);
    if hp != fp {
        let k = hp.iter().zip(&fp).take_while(|(a, b)| a == b).count();
        return Some(format!(
            "PIECES {s:?}: first difference at piece {k}: hf {:?} fast {:?}",
            hp.get(k).map(|&(a, b)| &s[a..b]),
            fp.get(k).map(|&(a, b)| &s[a..b])
        ));
    }
    let r = c.plain.encode(s, false).unwrap().get_ids().to_vec();
    let a = c.fast.encode(s);
    if a != r {
        return Some(format!("IDS serial {s:?}: hf {r:?} fast {a:?}"));
    }
    if parallel {
        for chunk in [1usize, 7] {
            let b = c.fast.encode_parallel_min(s, chunk);
            if b != r {
                return Some(format!("IDS parallel(min {chunk}) {s:?}"));
            }
        }
    }
    None
}

struct Tally {
    cases: AtomicUsize,
    bad: AtomicUsize,
}

impl Tally {
    fn new() -> Self {
        Tally { cases: AtomicUsize::new(0), bad: AtomicUsize::new(0) }
    }
    fn run(&self, c: &Ctx, s: &str, parallel: bool) {
        self.cases.fetch_add(1, Relaxed);
        if let Some(d) = check(c, s, parallel) {
            if self.bad.fetch_add(1, Relaxed) < 20 {
                let d: String = d.chars().take(600).collect();
                println!("MISMATCH {d}");
            }
        }
    }
    fn report(&self, what: &str, t: Instant) -> Result<()> {
        let (n, b) = (self.cases.load(Relaxed), self.bad.load(Relaxed));
        println!("{what}: {n} cases, {b} mismatches, {:.1} s", t.elapsed().as_secs_f64());
        if b > 0 {
            bail!("{b} mismatches");
        }
        Ok(())
    }
}

fn classes() -> Result<()> {
    let names = ["N", "L", "M", "P", "S", "s"];
    let pats = [r"\p{N}", r"\p{L}", r"\p{M}", r"\p{P}", r"\p{S}", r"\s"];
    let onig: Vec<onig::Regex> = pats.iter().map(|p| onig::Regex::new(&format!(r"\A{p}\z")).unwrap()).collect();
    // Also the class tests HF really runs: the property inside a negated class, as in the stage-3 pattern.
    let neg = onig::Regex::new(r"\A[^\r\n\p{L}\p{P}\p{S}]\z").unwrap();
    let lm = onig::Regex::new(r"\A[\p{L}\p{M}]\z").unwrap();
    let ps = onig::Regex::new(r"\A[\p{P}\p{S}]\z").unwrap();
    let t = Classes::shared();
    let mut diffs = [0usize; 9];
    let mut buf = [0u8; 4];
    for cp in 0..=0x10FFFFu32 {
        let Some(ch) = char::from_u32(cp) else { continue };
        let s = ch.encode_utf8(&mut buf);
        let k = t.get(ch);
        for (i, re) in onig.iter().enumerate() {
            if re.is_match(s) != (k & (1 << i) != 0) {
                diffs[i] += 1;
                if diffs[i] <= 5 {
                    println!("U+{cp:04X} {} onig={}", names[i], re.is_match(s));
                }
            }
        }
        let want_neg = cp != 0x0D && cp != 0x0A && k & (2 | 8 | 16) == 0;
        if neg.is_match(s) != want_neg {
            diffs[6] += 1;
            println!("U+{cp:04X} negated class onig={}", neg.is_match(s));
        }
        if lm.is_match(s) != (k & (2 | 4) != 0) {
            diffs[7] += 1;
        }
        if ps.is_match(s) != (k & (8 | 16) != 0) {
            diffs[8] += 1;
        }
    }
    println!("class differences N L M P S s neg LM PS: {diffs:?}");
    if diffs.iter().any(|&d| d > 0) {
        bail!("class table differs from Oniguruma");
    }
    Ok(())
}

const CONTEXTS: &[(&str, &str)] = &[
    ("", ""),
    ("a", ""),
    ("", "a"),
    (" ", ""),
    ("", " "),
    ("", "  x"),
    (".", ""),
    ("", "."),
    ("\n", ""),
    ("", "\n"),
    ("1", ""),
    ("", "1"),
    ("", "\u{301}"),
    ("中", ""),
    ("", "中"),
    (" ", "a"),
    ("'", ""),
    ("", "\r\n"),
    ("x ", " \n "),
    ("\t", "\t"),
    ("é", "é"),
    ("12", "34"),
    ("$", "Q"),
    ("", "\u{3000}y"),
];

fn scalars(c: &Ctx) -> Result<()> {
    let t0 = Instant::now();
    let tally = Tally::new();
    (0..=0x10FFFFu32).into_par_iter().for_each(|cp| {
        let Some(ch) = char::from_u32(cp) else { return };
        for (a, b) in CONTEXTS {
            tally.run(c, &format!("{a}{ch}{b}"), false);
        }
        tally.run(c, &format!("{ch}{ch}{ch}"), false);
        tally.run(c, &format!("{ch}{ch}{ch}{ch}{ch}{ch}{ch}"), false);
    });
    tally.report("scalars", t0)
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03 | 1)
    }
    fn next(&mut self) -> u64 {
        // splitmix64 (a different generator from the author's xorshift corpus)
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// One to six members of every class signature the scanners distinguish, plus named edge characters.
fn alphabet() -> Vec<char> {
    let t = Classes::shared();
    let mut groups: std::collections::BTreeMap<(u8, u8), Vec<char>> = Default::default();
    for cp in 0..=0x10FFFFu32 {
        let Some(ch) = char::from_u32(cp) else { continue };
        let cjk = (0x4e00..=0x9fa5).contains(&cp) || (0x3040..=0x309f).contains(&cp) || (0x30a0..=0x30ff).contains(&cp);
        let special = match ch {
            '\r' => 1,
            '\n' => 2,
            ' ' => 3,
            c if c.is_ascii_punctuation() => 4,
            c if c.is_ascii_alphabetic() => 5,
            c if c.is_ascii() => 6,
            _ if cjk => 7,
            _ => 0,
        };
        groups.entry((t.get(ch), special)).or_default().push(ch);
    }
    let mut r = Rng::new(7);
    let mut out = Vec::new();
    for (_, v) in groups {
        out.push(v[0]);
        out.push(*v.last().unwrap());
        for _ in 0..4 {
            out.push(v[r.below(v.len())]);
        }
    }
    out.extend([
        '\u{85}', '\u{a0}', '\u{180e}', '\u{200b}', '\u{200c}', '\u{200d}', '\u{2028}', '\u{2029}', '\u{feff}',
        '\u{3000}', '\u{fe0f}', '\u{1f3fd}', '\u{e0001}', '\u{b}', '\u{c}', '\u{1c}', '\u{1f}', '\u{4e00}',
        '\u{9fa5}', '\u{9fa6}', '\u{3040}', '\u{309f}', '\u{30a0}', '\u{30ff}', '\u{3100}', '\u{303f}', '\u{ac00}',
        '\u{16fe4}', '\u{18cff}', '\u{1e4d0}', '\u{2160}', '\u{b2}', '\u{bc}', '\u{660}', '\u{ff10}', '\u{1d7ce}',
        '_', '\'', '"', '`', '~', '^', '$', '+', '|', '<', '>', '=', '\\',
    ]);
    out.sort();
    out.dedup();
    out
}

fn random_string(r: &mut Rng, alpha: &[char], max: usize) -> String {
    let n = 1 + r.below(max);
    let mut s = String::new();
    // Bias towards a few characters per string so runs form.
    let local: Vec<char> = (0..1 + r.below(6)).map(|_| alpha[r.below(alpha.len())]).collect();
    for _ in 0..n {
        let ch = if r.below(4) == 0 { alpha[r.below(alpha.len())] } else { local[r.below(local.len())] };
        let rep = if r.below(8) == 0 { 1 + r.below(5) } else { 1 };
        for _ in 0..rep {
            s.push(ch);
        }
    }
    s
}

fn random(c: &Ctx, seed: u64, n: usize) -> Result<()> {
    let alpha = alphabet();
    println!("alphabet: {} characters", alpha.len());
    let t0 = Instant::now();
    let tally = Tally::new();
    (0..n as u64).into_par_iter().for_each(|i| {
        let mut r = Rng::new(seed.wrapping_add(i));
        let s = if i % 4 == 3 {
            // any scalar value (weighted to ASCII, two-byte and BMP), mixed with class representatives
            let mut s = String::new();
            for _ in 0..1 + r.below(24) {
                let cp = match r.below(5) {
                    0 => r.below(0x80) as u32,
                    1 => r.below(0x800) as u32,
                    2 => r.below(0x10000) as u32,
                    3 => r.below(0x110000) as u32,
                    _ => alpha[r.below(alpha.len())] as u32,
                };
                s.push(char::from_u32(cp).unwrap_or(' '));
            }
            s
        } else {
            random_string(&mut r, &alpha, 24)
        };
        tally.run(c, &s, true);
    });
    tally.report("random", t0)
}

fn long(c: &Ctx, seed: u64, n: usize) -> Result<()> {
    let alpha = alphabet();
    let t0 = Instant::now();
    let tally = Tally::new();
    let words = ["the", " quick", "\n", "  ", "fn", "(", ")", "{\n", "    ", "x.y", "\"k\":", " 12345", "中文", "é"];
    (0..n as u64).into_par_iter().for_each(|i| {
        let mut r = Rng::new(seed.wrapping_add(i) ^ 0xABCD);
        let mut s = String::new();
        let target = 2_000 + r.below(60_000);
        while s.len() < target {
            match r.below(6) {
                0 => s.push_str(&random_string(&mut r, &alpha, 40)),
                1 => (0..1 + r.below(200)).for_each(|_| s.push_str(words[r.below(words.len())])),
                // long single pieces (over the 64-byte cache bound): letters, marks, spaces, punctuation
                2 => {
                    let ch = ['a', 'é', 'ж', ' ', '-', '\u{301}', 'ア', '\t', '!', 'Z'][r.below(10)];
                    (0..65 + r.below(400)).for_each(|_| s.push(ch));
                }
                3 => {
                    let w: String = (0..65 + r.below(300)).map(|_| (b'a' + r.below(26) as u8) as char).collect();
                    s.push_str(&w);
                }
                4 => s.push_str(["\n", " ", ". ", ".\n", "\r\n", "\n\n  "][r.below(6)]),
                _ => s.push_str(&tokenizer_fast::corpus::sample(r.next())),
            }
        }
        tally.run(c, &s, true);
        // the PARALLEL_MIN_BYTES path on its own heuristics, through a small pool
        let p = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let big = s.repeat(1 + tokenizer_fast::PARALLEL_MIN_BYTES / s.len());
        let r = c.plain.encode(big.as_str(), false).unwrap().get_ids().to_vec();
        tally.cases.fetch_add(1, Relaxed);
        if p.install(|| c.fast.encode_parallel(&big)) != r {
            tally.bad.fetch_add(1, Relaxed);
            println!("MISMATCH encode_parallel seed {}", seed.wrapping_add(i));
        }
    });
    tally.report("long", t0)
}

/// Every added-token literal inside ordinary text: the engine encodes user text with `plain` (no added vocabulary),
/// so the fast path must spell it as ordinary BPE exactly like `plain` does.
fn added(c: &Ctx) -> Result<()> {
    let t0 = Instant::now();
    let tally = Tally::new();
    let toks: Vec<String> = c.full.get_added_tokens_decoder().values().map(|a| a.content.clone()).collect();
    println!("added tokens: {}", toks.len());
    toks.par_iter().for_each(|tok| {
        for s in [tok.clone(), format!("x{tok}y"), format!(" {tok} "), format!("\n{tok}\n1{tok}2"), tok.repeat(3)] {
            tally.run(c, &s, true);
        }
    });
    tally.report("added", t0)
}

fn best<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64() * 1e3);
    }
    b
}

fn bench(c: &Ctx, paths: &[String]) -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    println!("| fixture | MB | HF ms | fast cold ms | fast warm ms | parallel x8 ms | exact |");
    println!("|---|---:|---:|---:|---:|---:|---|");
    for p in paths {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p)?)?;
        let segs: Vec<String> =
            v["segments"].as_array().ok_or_else(|| anyhow!("segments"))?.iter().map(|s| s.as_str().unwrap().into()).collect();
        let mb = segs.iter().map(String::len).sum::<usize>() as f64 / 1e6;
        let exact = segs.iter().all(|s| {
            let r = c.plain.encode(s.as_str(), false).unwrap().get_ids().to_vec();
            r == c.fast.encode(s) && r == pool.install(|| c.fast.encode_parallel(s))
        });
        let hf = best(3, || segs.iter().for_each(|s| drop(std::hint::black_box(c.plain.encode(s.as_str(), false)))));
        let cold = best(3, || {
            FastTokenizer::clear_thread_cache();
            segs.iter().for_each(|s| drop(std::hint::black_box(c.fast.encode(s))))
        });
        let warm = best(3, || segs.iter().for_each(|s| drop(std::hint::black_box(c.fast.encode(s)))));
        let par = best(3, || pool.install(|| segs.iter().for_each(|s| drop(std::hint::black_box(c.fast.encode_parallel(s))))));
        println!("| {} | {mb:.2} | {hf:.1} | {cold:.1} | {warm:.1} | {par:.1} | {exact} |", v["name"].as_str().unwrap_or(p));
    }
    Ok(())
}

/// HF and the fast path on a fresh thread with tokio's default 2 MiB blocking-thread stack (the engine encodes
/// in `spawn_blocking`): files given as arguments, one text each, plus the fixture segments.
fn stack(c: &Ctx, paths: &[String]) -> Result<()> {
    for p in paths {
        let raw = std::fs::read_to_string(p)?;
        let texts: Vec<String> = match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) if v["segments"].is_array() => {
                v["segments"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect()
            }
            _ => vec![raw],
        };
        for t in &texts {
            std::thread::scope(|sc| {
                std::thread::Builder::new()
                    .stack_size(2 << 20)
                    .spawn_scoped(sc, || {
                        let r = c.plain.encode(t.as_str(), false).unwrap().get_ids().len();
                        let f = c.fast.encode(t).len();
                        assert_eq!(r, f);
                    })
                    .unwrap();
            });
        }
        println!("{p}: {} texts ok on 2 MiB stacks", texts.len());
    }
    Ok(())
}

/// Boot cost of the fast path: the class table and the build from the served tokenizer's serialization.
fn boot() -> Result<()> {
    let t = Instant::now();
    let table = Classes::build();
    let classes = t.elapsed().as_secs_f64() * 1e3;
    drop(table);
    let full = Tokenizer::from_file(pack().join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    let t = Instant::now();
    let json: serde_json::Value = serde_json::from_str(&full.to_string(false).map_err(|e| anyhow!("{e}"))?)?;
    let fast = FastTokenizer::from_json(&json)?;
    let build = t.elapsed().as_secs_f64() * 1e3;
    drop(fast);
    println!("Classes::build {classes:.0} ms; from_served (serialize + parse + build, incl. the shared table) {build:.0} ms");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: u64| args.get(i).map_or(Ok(d), |s| s.parse::<u64>());
    match args.first().map(String::as_str) {
        Some("classes") => classes(),
        Some("scalars") => scalars(&ctx()?),
        Some("random") => random(&ctx()?, num(1, 1)?, num(2, 1_000_000)? as usize),
        Some("long") => long(&ctx()?, num(1, 1)?, num(2, 200)? as usize),
        Some("added") => added(&ctx()?),
        Some("bench") => bench(&ctx()?, &args[1..]),
        Some("boot") => boot(),
        Some("stack") => stack(&ctx()?, &args[1..]),
        _ => bail!("usage: classes | scalars | random SEED N | long SEED N | added | bench F..."),
    }
}
