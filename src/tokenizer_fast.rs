// SPDX-License-Identifier: MIT
//! Exact fast path for the pack's plain-text tokenisation (`WW_TOKENIZER=fast`).
//!
//! Reproduces `tokenizers` 0.22 `Tokenizer::encode(text, false)` with the added vocabulary removed, for exactly this
//! tokenizer.json shape (checked at load, anything else is refused):
//! - no normalizer;
//! - pre-tokenizer = Sequence of three `Split(Isolated)` regexes (`STAGE1..3`, run by Oniguruma in HF) + ByteLevel
//!   without its own regex;
//! - byte-level BPE without dropout, unk, byte fallback, prefixes or suffixes.
//!
//! The three splits are hand-written scanners over a per-code-point class table built from the regex crate's
//! Unicode tables; tests compare that table with Oniguruma for every scalar value. The BPE merge loop is a port of
//! HF's `Word::merge_all` (same heap order, same stale-entry check). Large texts are cut only at proven split points
//! (`safe_split`) and encoded in parallel; every path is compared with HF ids in the tests and in
//! `benchmarks/micro/tokenizer-20261213`.
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

pub const STAGE1: &str = r"\p{N}{1,3}";
pub const STAGE2: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
pub const STAGE3: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

const N: u8 = 1;
const L: u8 = 2;
const M: u8 = 4;
const P: u8 = 8;
const S: u8 = 16;
const WS: u8 = 32;

/// Unicode class bits per scalar value (`\p{N}`, `\p{L}`, `\p{M}`, `\p{P}`, `\p{S}`, `\s`).
pub struct Classes(Vec<u8>);

impl Classes {
    pub fn build() -> Self {
        let mut all = String::with_capacity(4 * 0x110000);
        for cp in 0..=0x10FFFFu32 {
            if let Some(c) = char::from_u32(cp) {
                all.push(c);
            }
        }
        let mut t = vec![0u8; 0x110000];
        for (bit, pat) in [
            (N, r"\p{N}+"),
            (L, r"\p{L}+"),
            (M, r"\p{M}+"),
            (P, r"\p{P}+"),
            (S, r"\p{S}+"),
            (WS, r"\s+"),
        ] {
            let re = regex::Regex::new(pat).expect("static class pattern");
            for m in re.find_iter(&all) {
                for c in m.as_str().chars() {
                    t[c as usize] |= bit;
                }
            }
        }
        Classes(t)
    }

    pub fn shared() -> &'static Classes {
        static CLASSES: OnceLock<Classes> = OnceLock::new();
        CLASSES.get_or_init(Classes::build)
    }

    #[inline(always)]
    pub fn get(&self, c: char) -> u8 {
        self.0[c as usize]
    }
}

/// Decodes the scalar value starting at byte `i` of valid UTF-8; returns it and its byte length.
#[inline(always)]
fn decode(b: &[u8], i: usize) -> (u32, usize) {
    let b0 = b[i] as u32;
    if b0 < 0x80 {
        (b0, 1)
    } else if b0 < 0xE0 {
        (((b0 & 0x1F) << 6) | (b[i + 1] as u32 & 0x3F), 2)
    } else if b0 < 0xF0 {
        (
            ((b0 & 0x0F) << 12) | ((b[i + 1] as u32 & 0x3F) << 6) | (b[i + 2] as u32 & 0x3F),
            3,
        )
    } else {
        (
            ((b0 & 0x07) << 18)
                | ((b[i + 1] as u32 & 0x3F) << 12)
                | ((b[i + 2] as u32 & 0x3F) << 6)
                | (b[i + 3] as u32 & 0x3F),
            4,
        )
    }
}

#[inline(always)]
fn cls(t: &Classes, cp: u32) -> u8 {
    t.0[cp as usize]
}

#[inline(always)]
fn is_cjk(cp: u32) -> bool {
    (0x4e00..=0x9fa5).contains(&cp) || (0x3040..=0x309f).contains(&cp) || (0x30a0..=0x30ff).contains(&cp)
}

/// Stage 1, `\p{N}{1,3}` with `Isolated`: matches and the gaps between them, in order.
#[inline]
fn stage1<'a>(t: &Classes, h: &'a str, out: &mut impl FnMut(&'a str)) {
    let b = h.as_bytes();
    let (mut prev, mut i) = (0, 0);
    while i < b.len() {
        let (cp, n) = decode(b, i);
        if cls(t, cp) & N == 0 {
            i += n;
            continue;
        }
        if prev < i {
            out(&h[prev..i]);
        }
        let start = i;
        i += n;
        for _ in 0..2 {
            if i >= b.len() {
                break;
            }
            let (cp, n) = decode(b, i);
            if cls(t, cp) & N == 0 {
                break;
            }
            i += n;
        }
        out(&h[start..i]);
        prev = i;
    }
    if prev < b.len() {
        out(&h[prev..]);
    }
}

/// Stage 2, the CJK / kana run split with `Isolated`.
#[inline]
fn stage2<'a>(h: &'a str, out: &mut impl FnMut(&'a str)) {
    let b = h.as_bytes();
    // Every code point of the class is three bytes starting 0xE3..=0xE9; a text without those bytes has no match.
    if !b.iter().any(|&x| (0xE3..=0xE9).contains(&x)) {
        out(h);
        return;
    }
    let (mut prev, mut i) = (0, 0);
    while i < b.len() {
        let (cp, n) = decode(b, i);
        if !is_cjk(cp) {
            i += n;
            continue;
        }
        if prev < i {
            out(&h[prev..i]);
        }
        let start = i;
        i += n;
        while i < b.len() {
            let (cp, n) = decode(b, i);
            if !is_cjk(cp) {
                break;
            }
            i += n;
        }
        out(&h[start..i]);
        prev = i;
    }
    if prev < b.len() {
        out(&h[prev..]);
    }
}

#[inline(always)]
fn ascii_punct(x: u8) -> bool {
    x.is_ascii_punctuation()
}

/// End of the run of characters whose class has any bit of `mask`, from byte `i`.
#[inline(always)]
fn run(t: &Classes, b: &[u8], mut i: usize, mask: u8) -> usize {
    while i < b.len() {
        let (cp, n) = decode(b, i);
        if cls(t, cp) & mask == 0 {
            break;
        }
        i += n;
    }
    i
}

/// Stage 3 at byte `p` of haystack `b`: the end of the leftmost-first match starting at `p`, as Oniguruma's
/// backtracking finds it, or `None`.
#[inline(always)]
fn stage3_at(t: &Classes, b: &[u8], p: usize) -> Option<usize> {
    let (c0, n0) = decode(b, p);
    let k0 = cls(t, c0);
    let next = p + n0;
    let (c1, k1) = if next < b.len() {
        let (c, _) = decode(b, next);
        (Some(c), cls(t, c))
    } else {
        (None, 0)
    };
    // 1. [!"#...~][A-Za-z]+
    if c0 < 0x80 && ascii_punct(c0 as u8) && matches!(c1, Some(c) if c < 0x80 && (c as u8).is_ascii_alphabetic()) {
        let mut e = next;
        while e < b.len() && b[e].is_ascii_alphabetic() {
            e += 1;
        }
        return Some(e);
    }
    // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if c0 != 0x0D && c0 != 0x0A && k0 & (L | P | S) == 0 && c1.is_some() && k1 & (L | M) != 0 {
        return Some(run(t, b, next, L | M));
    }
    if k0 & (L | M) != 0 {
        return Some(run(t, b, next, L | M));
    }
    // 3. ' '?[\p{P}\p{S}]+[\r\n]*
    let ps_start = if c0 == 0x20 && k1 & (P | S) != 0 {
        Some(next)
    } else if k0 & (P | S) != 0 {
        Some(p)
    } else {
        None
    };
    if let Some(s) = ps_start {
        let mut e = run(t, b, s, P | S);
        while e < b.len() && (b[e] == b'\r' || b[e] == b'\n') {
            e += 1;
        }
        return Some(e);
    }
    if k0 & WS == 0 {
        return None;
    }
    // 4. \s*[\r\n]+: the whitespace run up to and including its last \r or \n.
    let w = run(t, b, p, WS);
    if let Some(q) = b[p..w].iter().rposition(|&x| x == b'\r' || x == b'\n') {
        return Some(p + q + 1);
    }
    // 5. \s+(?!\S) and 6. \s+: the run, minus its last character when a non-space follows and it has two or more.
    if w == b.len() {
        return Some(w);
    }
    let mut last = w - 1;
    while b[last] & 0xC0 == 0x80 {
        last -= 1;
    }
    Some(if last > p { last } else { w })
}

#[inline]
fn stage3<'a>(t: &Classes, h: &'a str, out: &mut impl FnMut(&'a str)) {
    let b = h.as_bytes();
    let (mut prev, mut p) = (0, 0);
    while p < b.len() {
        match stage3_at(t, b, p) {
            Some(e) => {
                if prev < p {
                    out(&h[prev..p]);
                }
                out(&h[p..e]);
                prev = e;
                p = e;
            }
            None => p += decode(b, p).1,
        }
    }
    if prev < b.len() {
        out(&h[prev..]);
    }
}

/// The pre-tokenizer's pieces of `text`, in order (what HF's `pre_tokenize` + `get_splits` returns).
pub fn pieces<'a>(t: &Classes, text: &'a str, out: &mut impl FnMut(&'a str)) {
    stage1(t, text, &mut |a| stage2(a, &mut |b| stage3(t, b, out)));
}

/// A safe cut before byte `i` (0 < i < len): no pre-tokenizer piece crosses it and every piece on either side is
/// the same as in the uncut text (proof in docs/notes/tokenizer-fast-2026-12-13.md §3; tested in the corpus).
#[inline]
pub fn safe_split(b: &[u8], i: usize) -> bool {
    let graphic = |x: u8| (0x21..=0x7E).contains(&x);
    // R: a graphic ASCII byte, then ' ' + an ASCII letter: the letter word starts a new match at the space.
    (b[i] == b' ' && i + 1 < b.len() && b[i + 1].is_ascii_alphabetic() && graphic(b[i - 1]))
    // N: '\n' then a graphic ASCII byte: every match ending in the newline run ends there.
        || (b[i - 1] == b'\n' && graphic(b[i]))
}

#[derive(Default, Clone, Copy)]
struct Fx(u64);

impl Hasher for Fx {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.write_u64(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let mut tail = [0u8; 8];
        let r = chunks.remainder();
        tail[..r.len()].copy_from_slice(r);
        self.write_u64(u64::from_le_bytes(tail) ^ ((r.len() as u64) << 59));
    }
    #[inline(always)]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline(always)]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64)
    }
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// `Fx` started from a per-process random state, for maps keyed by request text (the word cache): the unseeded
/// hash lets a crafted prompt put every cached piece in one probe chain (review 2026-12-13, finding L1).
#[derive(Clone, Copy)]
struct SeededFx(u64);

impl Default for SeededFx {
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        SeededFx(*SEED.get_or_init(|| {
            use std::hash::BuildHasher;
            std::collections::hash_map::RandomState::new().hash_one(0x5757_u64) | 1
        }))
    }
}

impl std::hash::BuildHasher for SeededFx {
    type Hasher = Fx;
    #[inline(always)]
    fn build_hasher(&self) -> Fx {
        Fx(self.0)
    }
}

/// GPT-2 byte-to-unicode table used by the ByteLevel pre-tokenizer.
pub fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let keep = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        out[b as usize] = if keep {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

/// A piece as HF's ByteLevel step spells it (one character per byte).
pub fn byte_level(piece: &str) -> String {
    let t = byte_chars();
    piece.bytes().map(|b| t[b as usize]).collect()
}

#[derive(Clone, Copy)]
struct Sym {
    c: u32,
    prev: i32,
    next: i32,
    len: u32,
}

/// Per-thread scratch: merge heap, symbols and the word cache (pieces of 2..=`CACHE_MAX_PIECE` bytes; cleared when
/// it reaches `CACHE_MAX_WORDS` entries or another tokenizer instance uses the thread). `syms` and `heap` grow to
/// the longest piece seen and are released after a text whose longest piece exceeded `SCRATCH_KEEP` symbols.
#[derive(Default)]
struct Scratch {
    owner: u64,
    syms: Vec<Sym>,
    heap: BinaryHeap<std::cmp::Reverse<(u32, u32, u32)>>,
    words: HashMap<Box<[u8]>, Box<[u32]>, SeededFx>,
}

/// Symbols (16 B each, plus 12 B per heap entry) a thread keeps between texts: 1 MiB of `syms`.
const SCRATCH_KEEP: usize = 1 << 16;

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}
static INSTANCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct FastTokenizer {
    instance: u64,
    classes: &'static Classes,
    byte_ids: [u32; 256],
    merges: FxMap<u64, (u32, u32)>,
}

const CACHE_MAX_PIECE: usize = 64;
const CACHE_MAX_WORDS: usize = 1 << 16;
/// Below this many bytes a text is encoded on the calling thread.
pub const PARALLEL_MIN_BYTES: usize = 256 * 1024;
const PARALLEL_CHUNK: usize = 128 * 1024;

impl FastTokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json(&serde_json::from_slice(&raw)?)
    }

    /// Builds the fast path from tokenizer.json, refusing any shape it does not reproduce exactly.
    pub fn from_json(j: &serde_json::Value) -> Result<Self> {
        let norm = &j["normalizer"];
        ensure!(
            norm.is_null()
                || (norm["type"] == "Sequence" && norm["normalizers"].as_array().is_some_and(|a| a.is_empty())),
            "normalizer {norm} is not supported"
        );
        let pre = &j["pre_tokenizer"];
        let steps = pre["pretokenizers"].as_array().filter(|_| pre["type"] == "Sequence");
        let steps = steps.ok_or_else(|| anyhow!("pre_tokenizer must be a Sequence"))?;
        ensure!(steps.len() == 4, "pre_tokenizer must have 4 steps, has {}", steps.len());
        for (step, pat) in steps.iter().zip([STAGE1, STAGE2, STAGE3]) {
            ensure!(
                step["type"] == "Split"
                    && step["pattern"]["Regex"] == pat
                    && step["behavior"] == "Isolated"
                    && step["invert"] == false,
                "unsupported pre-tokenizer step {step}"
            );
        }
        let bl = &steps[3];
        ensure!(
            bl["type"] == "ByteLevel" && bl["add_prefix_space"] == false && bl["use_regex"] == false,
            "unsupported ByteLevel step {bl}"
        );
        let m = &j["model"];
        ensure!(m["type"] == "BPE", "model must be BPE");
        for key in [
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
        ] {
            ensure!(m[key].is_null(), "BPE {key} must be null");
        }
        for key in ["byte_fallback", "ignore_merges", "fuse_unk"] {
            ensure!(m[key].is_null() || m[key] == false, "BPE {key} must be false");
        }
        let vocab: HashMap<&str, u32> = m["vocab"]
            .as_object()
            .ok_or_else(|| anyhow!("BPE vocab missing"))?
            .iter()
            .map(|(k, v)| Ok((k.as_str(), v.as_u64().ok_or_else(|| anyhow!("vocab id"))? as u32)))
            .collect::<Result<_>>()?;
        let chars = byte_chars();
        let mut byte_ids = [0u32; 256];
        for (b, c) in chars.iter().enumerate() {
            byte_ids[b] = *vocab
                .get(c.to_string().as_str())
                .ok_or_else(|| anyhow!("byte {b:#04x} has no vocab entry"))?;
        }
        let list = m["merges"].as_array().ok_or_else(|| anyhow!("BPE merges missing"))?;
        let mut merges = FxMap::with_capacity_and_hasher(list.len(), Default::default());
        for (rank, mv) in list.iter().enumerate() {
            let (a, b) = match mv {
                serde_json::Value::String(s) => s.split_once(' ').ok_or_else(|| anyhow!("merge {s:?}"))?,
                serde_json::Value::Array(p) if p.len() == 2 => (
                    p[0].as_str().ok_or_else(|| anyhow!("merge {mv}"))?,
                    p[1].as_str().ok_or_else(|| anyhow!("merge {mv}"))?,
                ),
                _ => bail!("merge {mv}"),
            };
            let id = |s: &str| {
                vocab
                    .get(s)
                    .copied()
                    .ok_or_else(|| anyhow!("merge part {s:?} not in vocab"))
            };
            let new_id = id(&format!("{a}{b}"))?;
            // Later duplicates overwrite earlier ones, as HF's collect() does.
            merges.insert(((id(a)? as u64) << 32) | id(b)? as u64, (rank as u32, new_id));
        }
        Ok(Self {
            instance: INSTANCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            classes: Classes::shared(),
            byte_ids,
            merges,
        })
    }

    #[inline(always)]
    fn merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        self.merges.get(&(((a as u64) << 32) | b as u64)).copied()
    }

    /// HF `Word::merge_all` on the bytes of one piece, appending the ids to `out`.
    fn bpe(
        &self,
        piece: &[u8],
        syms: &mut Vec<Sym>,
        heap: &mut BinaryHeap<std::cmp::Reverse<(u32, u32, u32)>>,
        out: &mut Vec<u32>,
    ) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        syms.clear();
        let n = piece.len();
        for (i, &x) in piece.iter().enumerate() {
            syms.push(Sym {
                c: self.byte_ids[x as usize],
                prev: i as i32 - 1,
                next: if i + 1 < n { i as i32 + 1 } else { -1 },
                len: 1,
            });
        }
        heap.clear();
        for i in 0..n - 1 {
            if let Some((rank, new_id)) = self.merge(syms[i].c, syms[i + 1].c) {
                heap.push(std::cmp::Reverse((rank, i as u32, new_id)));
            }
        }
        while let Some(std::cmp::Reverse((_, pos, new_id))) = heap.pop() {
            let pos = pos as usize;
            if syms[pos].len == 0 || syms[pos].next == -1 {
                continue;
            }
            let next_pos = syms[pos].next as usize;
            let right = syms[next_pos];
            if self.merge(syms[pos].c, right.c).is_none_or(|(_, id)| id != new_id) {
                continue;
            }
            syms[pos].c = new_id;
            syms[pos].len += right.len;
            syms[pos].next = right.next;
            syms[next_pos].len = 0;
            if right.next > -1 && (right.next as usize) < n {
                syms[right.next as usize].prev = pos as i32;
            }
            let cur = syms[pos];
            if cur.prev >= 0 {
                if let Some((rank, id)) = self.merge(syms[cur.prev as usize].c, cur.c) {
                    heap.push(std::cmp::Reverse((rank, cur.prev as u32, id)));
                }
            }
            if cur.next >= 0 && (cur.next as usize) < n {
                if let Some((rank, id)) = self.merge(cur.c, syms[cur.next as usize].c) {
                    heap.push(std::cmp::Reverse((rank, pos as u32, id)));
                }
            }
        }
        out.extend(syms.iter().filter(|s| s.len != 0).map(|s| s.c));
    }

    fn encode_into(&self, text: &str, sc: &mut Scratch, out: &mut Vec<u32>) {
        if sc.owner != self.instance {
            sc.words.clear();
            sc.owner = self.instance;
        }
        pieces(self.classes, text, &mut |p: &str| {
            let b = p.as_bytes();
            if b.len() > 1 && b.len() <= CACHE_MAX_PIECE {
                if let Some(ids) = sc.words.get(b) {
                    out.extend_from_slice(ids);
                    return;
                }
                let start = out.len();
                self.bpe(b, &mut sc.syms, &mut sc.heap, out);
                if sc.words.len() >= CACHE_MAX_WORDS {
                    sc.words.clear();
                }
                sc.words.insert(b.into(), out[start..].into());
            } else {
                self.bpe(b, &mut sc.syms, &mut sc.heap, out);
            }
        });
    }

    /// Empties the calling thread's word cache (benchmarks of the cold path).
    pub fn clear_thread_cache() {
        SCRATCH.with(|sc| sc.borrow_mut().words.clear());
    }

    /// Ids of `text` on the calling thread.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            self.encode_into(text, &mut sc, &mut out);
            // One huge piece (a long letter or whitespace run) must not pin tens of MiB per thread (finding L2).
            if sc.syms.capacity() > SCRATCH_KEEP {
                sc.syms = Vec::new();
                sc.heap = BinaryHeap::new();
            }
        });
        out
    }

    /// Ids of `text`, cut at safe split points into chunks of at least `min_chunk` bytes and encoded on the current
    /// rayon pool. Identical to `encode` for every text.
    pub fn encode_parallel_min(&self, text: &str, min_chunk: usize) -> Vec<u32> {
        use rayon::prelude::*;
        let b = text.as_bytes();
        let mut cuts = vec![0];
        let mut at = min_chunk.max(1);
        while at < b.len() {
            match (at..b.len()).find(|&i| safe_split(b, i)) {
                Some(i) => {
                    cuts.push(i);
                    at = i + min_chunk.max(1);
                }
                None => break,
            }
        }
        cuts.push(b.len());
        if cuts.len() == 2 {
            return self.encode(text);
        }
        let parts: Vec<Vec<u32>> = cuts.par_windows(2).map(|w| self.encode(&text[w[0]..w[1]])).collect();
        let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }

    /// `encode`, in parallel on the current rayon pool for texts of `PARALLEL_MIN_BYTES` or more.
    pub fn encode_parallel(&self, text: &str) -> Vec<u32> {
        if text.len() < PARALLEL_MIN_BYTES {
            return self.encode(text);
        }
        let chunk = PARALLEL_CHUNK.max(text.len() / (4 * rayon::current_num_threads().max(1)));
        self.encode_parallel_min(text, chunk)
    }
}

/// Seeded randomised exactness corpus (no external RNG): code, JSON, Markdown, whitespace runs, numbers, CJK and
/// kana, emoji and combining marks, control characters, random scalar values.
pub mod corpus {
    pub struct Rng(u64);
    impl Rng {
        pub fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        pub fn pick<'a>(&mut self, xs: &[&'a str]) -> &'a str {
            xs[self.below(xs.len())]
        }
    }

    const CODE: &[&str] = &[
        "fn main() {\n    let x: Vec<u32> = (0..10).map(|i| i * 2).collect();\n    println!(\"{x:?}\");\n}\n",
        "def parse(raw: str) -> dict[str, int]:\n\treturn {k: int(v) for k, v in (l.split('=') for l in raw.splitlines())}\n",
        "const f = async (url) => { const r = await fetch(url); return r.ok ? r.json() : null; };\n",
        "#include <stdio.h>\nint main(void) { for (int i = 0; i < 10; ++i) printf(\"%d\\n\", i); return 0; }\n",
        "func (s *Server) Handle(w http.ResponseWriter, r *http.Request) {\n\tif err := s.db.Ping(); err != nil {\n\t\thttp.Error(w, err.Error(), 500)\n\t}\n}\n",
        "SELECT u.id, COUNT(*) AS n FROM users u JOIN orders o ON o.user_id = u.id WHERE o.total > 100 GROUP BY u.id;\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nfor f in *.json; do jq '.items[] | select(.ok)' \"$f\"; done\n",
        "<div class=\"card\"><h2>{{ title }}</h2><p>&nbsp;Price: $12.50&mdash;</p></div>\r\n",
        "    @property\n    def __repr__(self):  # noqa\n        return f\"<{type(self).__name__} id={self.id!r}>\"\n",
        "x+=1;y-=2;z*=3;w/=4;a%=5;b<<=6;c>>=7;d&&=e||f??g;\n",
        "impl<'a, T: Clone + 'a> Iterator for Iter<'a, T> { type Item = &'a T; }\n",
        "\t\t} else if (x->next != NULL && *p == '\\0') {\n",
    ];
    const PROSE: &[&str] = &[
        "The quick brown fox jumps over the lazy dog.",
        "## Results\n\n| arm | ms | tok/s |\n|---|---:|---:|\n| A | 12.5 | 1,234 |\n",
        "- item one\n- item two\n  - nested: `code` and **bold** and _it_\n",
        "Don't, won't, it's, we'll, they're, I'd, y'all; \"quoted\" (paren) [bracket] {brace}.",
        "Note: see https://example.com/path?q=1&r=two#frag for details.",
        "> quote line\n>\n> second\n",
        "```rust\nlet a = 1;\n```\n",
    ];
    const UNICODE: &[&str] = &[
        "中文测试，这是一个句子。",
        "日本語のテキストとカタカナ、ひらがな。",
        "한국어 문장입니다.",
        "ภาษาไทย",
        "العربية النص",
        "עברית",
        "हिन्दी पाठ",
        "Ελληνικά",
        "Русский текст",
        "café naïve résumé",
        "e\u{301}a\u{308}o\u{302}\u{303}",
        "\u{301}\u{302}",
        " \u{301}x",
        "1\u{301}",
        ".\u{301}",
        "😀😃🎉 👨‍👩‍👧‍👦 👍🏽 🇯🇵 ❤️ ✔︎",
        "Ⅻ ⅷ ² ³ ¼ ١٢٣ ０１２３ ⑳",
        "\u{a0}\u{2000}\u{2003}\u{3000}\u{2028}\u{2029}\u{85}\u{feff}",
        "\u{200b}\u{200c}\u{200d}",
        "\u{fffd}\u{fffd}",
        "\u{e000}\u{f8ff}\u{10fffd}",
        "〇〆々〜・ー゛゜",
        "ｱｲｳｴｵ",
        "𠀀𪚥",
    ];
    const ATOMS: &[&str] = &[
        " ", "  ", "\t", "\n", "\r", "\r\n", "\u{b}", "\u{c}", "\u{a0}", "\u{3000}", "\u{85}", "\u{2028}", "a", "Z",
        "é", "\u{301}", "1", "42", "².", "Ⅻ", "١", ".", "'", "\"", "_", "-", "(", "$", "+", "|", "中", "あ", "ア",
        "ー", "한", "😀", "\u{fe0f}", "\u{200d}", "\u{1}", "\u{7f}", "\u{9b}", "\u{0}", "x", "ab", "'s", "#", "@", ",",
    ];

    fn ws(r: &mut Rng) -> String {
        let n = 1 + r.below(200);
        let set: &[&str] = match r.below(4) {
            0 => &[" "],
            1 => &["\t"],
            2 => &[" ", "\t"],
            _ => &[" ", "\t", "\u{a0}", "\u{3000}", "\u{b}", "\u{c}"],
        };
        let mut s: String = (0..n).map(|_| r.pick(set)).collect();
        match r.below(4) {
            0 => s.push('\n'),
            1 => s.push_str("\r\n"),
            2 => s.push_str("\n\n"),
            _ => {}
        }
        s
    }

    fn number(r: &mut Rng) -> String {
        let digits = 1 + r.below(12);
        let mut s: String = (0..digits).map(|_| char::from(b'0' + r.below(10) as u8)).collect();
        match r.below(5) {
            0 => s.insert_str(0, r.pick(&["x", "v", "id_", "abc", "$", "-", "0x"])),
            1 => s.push_str(r.pick(&["px", "ms", "k", "e10", ".5", "th", "_v2", "%"])),
            2 => s = format!("{s}.{s}"),
            _ => {}
        }
        s
    }

    fn json(r: &mut Rng, depth: usize) -> String {
        match if depth > 3 { r.below(3) } else { r.below(5) } {
            0 => format!("{:?}", r.pick(PROSE)),
            1 => number(r),
            2 => r
                .pick(&["true", "false", "null", "\"\\u00e9\\n\\t\"", "-0.5e-3"])
                .to_string(),
            3 => {
                let items: Vec<String> = (0..1 + r.below(4)).map(|_| json(r, depth + 1)).collect();
                format!("[{}]", items.join(if r.below(2) == 0 { ", " } else { "," }))
            }
            _ => {
                let pad = "  ".repeat(depth + 1);
                let items: Vec<String> = (0..1 + r.below(4))
                    .map(|i| format!("{pad}\"key_{i}\": {}", json(r, depth + 1)))
                    .collect();
                format!("{{\n{}\n{}}}", items.join(",\n"), "  ".repeat(depth))
            }
        }
    }

    fn random_scalar(r: &mut Rng) -> char {
        loop {
            let cp = match r.below(4) {
                0 => r.below(0x80) as u32,
                1 => r.below(0x800) as u32,
                2 => r.below(0x10000) as u32,
                _ => r.below(0x110000) as u32,
            };
            if let Some(c) = char::from_u32(cp) {
                return c;
            }
        }
    }

    /// One sample: 1–30 fragments of random kinds.
    pub fn sample(seed: u64) -> String {
        let mut r = Rng::new(seed);
        let mut s = String::new();
        for _ in 0..1 + r.below(30) {
            match r.below(10) {
                0 => s.push_str(r.pick(CODE)),
                1 => s.push_str(r.pick(PROSE)),
                2 => s.push_str(&json(&mut r, 0)),
                3 => s.push_str(&ws(&mut r)),
                4 => s.push_str(&number(&mut r)),
                5 => s.push_str(r.pick(UNICODE)),
                6 => (0..1 + r.below(60)).for_each(|_| s.push_str(r.pick(ATOMS))),
                7 => (0..1 + r.below(20)).for_each(|_| s.push(random_scalar(&mut r))),
                8 => {
                    let c = r.pick(&[" ", "\n", "-", "=", "a", "1", "😀", "\t "]);
                    s.push_str(&c.repeat(1 + r.below(300)));
                }
                _ => s.push_str(r.pick(&[" ", "\n", ", ", ": ", "\n\n", " \n", "\t"])),
            }
        }
        s
    }

    /// Every string of length 1..=`max_len` over a small alphabet of the characters the regex treats differently.
    pub fn exhaustive(max_len: usize) -> Vec<String> {
        const ALPHA: &[&str] = &[" ", "\t", "\n", "\r", "a", ".", "1", "\u{a0}", "\u{301}", "中"];
        let mut out = Vec::new();
        let mut cur: Vec<String> = vec![String::new()];
        for _ in 0..max_len {
            let mut next = Vec::with_capacity(cur.len() * ALPHA.len());
            for s in &cur {
                for a in ALPHA {
                    next.push(format!("{s}{a}"));
                }
            }
            out.extend(next.iter().cloned());
            cur = next;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_matches_std() {
        let s = "a\u{e9}\u{4e2d}\u{1f600}\u{7f}\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}\u{10ffff}";
        let mut i = 0;
        for c in s.chars() {
            let (cp, n) = decode(s.as_bytes(), i);
            assert_eq!((cp, n), (c as u32, c.len_utf8()));
            i += n;
        }
    }

    #[test]
    fn byte_chars_are_gpt2_bytes_to_unicode() {
        let t = byte_chars();
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[b' ' as usize], '\u{120}');
        assert_eq!(t[b'\n' as usize], '\u{10a}');
        let mut seen = std::collections::HashSet::new();
        assert!(t.iter().all(|c| seen.insert(*c)));
    }
}
