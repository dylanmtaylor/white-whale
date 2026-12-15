//! Tokenizer micro-benchmark (2026-12-13). CPU only. See README.md in this directory.
//!
//!   ww-tokenizer-bench classes                       onig vs regex-crate class tables, every scalar value
//!   ww-tokenizer-bench breakdown FIXTURE.json...     where HF's encode time goes
//!   ww-tokenizer-bench compare FIXTURE.json...       candidates against HF: time and exactness
//!   ww-tokenizer-bench corpus [SEED] [N]             randomised exactness corpus against HF
use anyhow::{anyhow, bail, Result};
use std::time::Instant;
use tokenizers::{
    AddedVocabulary, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer,
};

#[path = "../../../../src/tokenizer_fast.rs"]
#[allow(dead_code)]
mod tokenizer_fast;
#[cfg(feature = "alternatives")]
mod alternatives;

fn pack() -> std::path::PathBuf {
    std::env::var_os("WW_PACK")
        .unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into())
        .into()
}

fn hf() -> Result<Tokenizer> {
    let mut t = Tokenizer::from_file(pack().join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    t.with_added_vocabulary(AddedVocabulary::new());
    Ok(t)
}

fn load(path: &str) -> Result<(String, Vec<String>)> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let segs = v["segments"]
        .as_array()
        .ok_or_else(|| anyhow!("no segments"))?
        .iter()
        .map(|s| s.as_str().unwrap().to_owned())
        .collect();
    Ok((v["name"].as_str().unwrap_or(path).to_owned(), segs))
}

fn hf_ids(t: &Tokenizer, s: &str) -> Vec<u32> {
    t.encode(s, false).unwrap().get_ids().to_vec()
}

/// Best of `reps` wall times in ms.
fn best<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64() * 1e3);
    }
    b
}

fn classes() -> Result<()> {
    let names = ["N", "L", "M", "P", "S", "s"];
    let onig: Vec<onig::Regex> = [r"\p{N}", r"\p{L}", r"\p{M}", r"\p{P}", r"\p{S}", r"\s"]
        .iter()
        .map(|p| onig::Regex::new(&format!(r"\A{p}\z")).unwrap())
        .collect();
    let table = tokenizer_fast::Classes::build();
    let mut diffs = vec![0usize; names.len()];
    let mut shown = 0;
    let t = Instant::now();
    let mut buf = [0u8; 4];
    for cp in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(cp) else { continue };
        let s = c.encode_utf8(&mut buf);
        let ours = table.get(c);
        for (i, re) in onig.iter().enumerate() {
            let a = re.is_match(s);
            let b = ours & (1 << i) != 0;
            if a != b {
                diffs[i] += 1;
                if shown < 40 {
                    shown += 1;
                    println!("U+{cp:04X} class {} onig={a} table={b}", names[i]);
                }
            }
        }
    }
    println!("checked every scalar value in {:.2} s; differences per class:", t.elapsed().as_secs_f64());
    for (n, d) in names.iter().zip(&diffs) {
        println!("  \\p{{{n}}}: {d}");
    }
    Ok(())
}

fn hf_splits(t: &Tokenizer, s: &str) -> Vec<String> {
    let mut pts = PreTokenizedString::from(s);
    t.get_pre_tokenizer().unwrap().pre_tokenize(&mut pts).unwrap();
    pts.get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(s, _, _)| s.to_owned())
        .collect()
}

fn breakdown(paths: &[String]) -> Result<()> {
    let t = hf()?;
    let model = t.get_model();
    println!("| fixture | segments | MB | HF encode ms | pre-tokenizer ms | BPE (model.tokenize) ms | stage-3 onig find_iter ms | pieces |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for p in paths {
        let (name, segs) = load(p)?;
        let mb = segs.iter().map(|s| s.len()).sum::<usize>() as f64 / 1e6;
        // Warm HF's word cache the way a running server is warm.
        for s in &segs {
            hf_ids(&t, s);
        }
        let full = best(3, || {
            for s in &segs {
                std::hint::black_box(t.encode(s.as_str(), false).unwrap());
            }
        });
        let pre = best(3, || {
            for s in &segs {
                let mut pts = PreTokenizedString::from(s.as_str());
                t.get_pre_tokenizer().unwrap().pre_tokenize(&mut pts).unwrap();
                std::hint::black_box(pts);
            }
        });
        let pieces: Vec<String> = segs.iter().flat_map(|s| hf_splits(&t, s)).collect();
        let bpe = best(3, || {
            for w in &pieces {
                std::hint::black_box(tokenizers::Model::tokenize(model, w).unwrap());
            }
        });
        let third = onig::Regex::new(tokenizer_fast::STAGE3).unwrap();
        let regex3 = best(3, || {
            for s in &segs {
                std::hint::black_box(third.find_iter(s).count());
            }
        });
        println!(
            "| {name} | {} | {mb:.2} | {full:.1} | {pre:.1} | {bpe:.1} | {regex3:.1} | {} |",
            segs.len(),
            pieces.len()
        );
    }
    Ok(())
}

fn segment_stats(paths: &[String]) -> Result<()> {
    println!("| fixture | segments | < 512 B | 512 B–64 KiB | > 64 KiB | largest |");
    println!("|---|---:|---:|---:|---:|---:|");
    for p in paths {
        let (name, segs) = load(p)?;
        let small = segs.iter().filter(|s| s.len() < 512).count();
        let big = segs.iter().filter(|s| s.len() > 65536).count();
        let largest = segs.iter().map(|s| s.len()).max().unwrap_or(0);
        println!(
            "| {name} | {} | {small} | {} | {big} | {largest} |",
            segs.len(),
            segs.len() - small - big
        );
    }
    Ok(())
}

fn compare(paths: &[String]) -> Result<()> {
    let t = hf()?;
    let fast = tokenizer_fast::FastTokenizer::from_file(&pack().join("tokenizer.json"))?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    println!("| fixture | MB | HF ms | HF segments x8 ms | fast cold ms | fast ms | fast x8 ms | exact |");
    println!("|---|---:|---:|---:|---:|---:|---:|---|");
    for p in paths {
        let (name, segs) = load(p)?;
        let mb = segs.iter().map(|s| s.len()).sum::<usize>() as f64 / 1e6;
        let reference: Vec<Vec<u32>> = segs.iter().map(|s| hf_ids(&t, s)).collect();
        let ours: Vec<Vec<u32>> = segs.iter().map(|s| fast.encode(s)).collect();
        let par: Vec<Vec<u32>> = segs.iter().map(|s| pool.install(|| fast.encode_parallel(s))).collect();
        let exact = reference == ours && reference == par;
        if !exact {
            for (i, s) in segs.iter().enumerate() {
                if reference[i] != ours[i] || reference[i] != par[i] {
                    let k = reference[i].iter().zip(&ours[i]).take_while(|(a, b)| a == b).count();
                    println!("MISMATCH {name} segment {i} at token {k} (serial {}, parallel {})", reference[i] != ours[i], reference[i] != par[i]);
                    let _ = s;
                    break;
                }
            }
        }
        let hf_ms = best(3, || {
            for s in &segs {
                std::hint::black_box(t.encode(s.as_str(), false).unwrap());
            }
        });
        let hf_par = best(3, || {
            use rayon::prelude::*;
            pool.install(|| {
                let v: Vec<_> = segs.par_iter().map(|s| t.encode(s.as_str(), false).unwrap()).collect();
                std::hint::black_box(v);
            })
        });
        let cold = best(5, || {
            tokenizer_fast::FastTokenizer::clear_thread_cache();
            for s in &segs {
                std::hint::black_box(fast.encode(s));
            }
        });
        let fast_ms = best(5, || {
            for s in &segs {
                std::hint::black_box(fast.encode(s));
            }
        });
        let fast_par = best(5, || {
            pool.install(|| {
                for s in &segs {
                    std::hint::black_box(fast.encode_parallel(s));
                }
            })
        });
        println!("| {name} | {mb:.2} | {hf_ms:.1} | {hf_par:.1} | {cold:.1} | {fast_ms:.1} | {fast_par:.1} | {} |", if exact { "yes" } else { "NO" });
    }
    Ok(())
}

fn corpus(seed: u64, n: usize) -> Result<()> {
    let t = hf()?;
    // Built as the engine builds it (src/tokenizer_mode.rs `build`): from the served tokenizer's own serialization.
    let json: serde_json::Value = serde_json::from_str(&t.to_string(false).map_err(|e| anyhow!("{e}"))?)?;
    let fast = tokenizer_fast::FastTokenizer::from_json(&json)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    let started = Instant::now();
    let (mut bytes, mut bad) = (0usize, 0usize);
    for i in 0..n {
        let s = tokenizer_fast::corpus::sample(seed.wrapping_add(i as u64));
        bytes += s.len();
        let r = hf_ids(&t, &s);
        let a = fast.encode(&s);
        let b = pool.install(|| fast.encode_parallel_min(&s, 64));
        if r != a || r != b {
            bad += 1;
            if bad <= 5 {
                let k = r.iter().zip(&a).take_while(|(x, y)| x == y).count();
                println!("MISMATCH seed {} at token {k}: {:?}", seed.wrapping_add(i as u64), &s[..s.len().min(200)]);
            }
        }
    }
    println!(
        "corpus seed {seed}: {n} samples, {:.1} MB, mismatches {bad}, {:.1} s",
        bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    if bad > 0 {
        bail!("{bad} mismatches");
    }
    Ok(())
}

fn exhaustive(max_len: usize) -> Result<()> {
    let t = hf()?;
    let fast = tokenizer_fast::FastTokenizer::from_file(&pack().join("tokenizer.json"))?;
    let all = tokenizer_fast::corpus::exhaustive(max_len);
    let started = Instant::now();
    let mut bad = 0;
    for s in &all {
        let r = hf_ids(&t, s);
        // Pieces too: the HF pre-tokenizer's splits against ours.
        let mut ours = Vec::new();
        tokenizer_fast::pieces(tokenizer_fast::Classes::shared(), s, &mut |p| ours.push(tokenizer_fast::byte_level(p)));
        if r != fast.encode(s) || ours != hf_splits(&t, s) {
            bad += 1;
            if bad <= 5 {
                println!("MISMATCH {s:?}: hf {:?} ours {:?}", hf_splits(&t, s), ours);
            }
        }
    }
    println!("exhaustive up to {max_len} chars: {} strings, mismatches {bad}, {:.1} s", all.len(), started.elapsed().as_secs_f64());
    if bad > 0 {
        bail!("{bad} mismatches");
    }
    Ok(())
}

/// Ids written by another build (hf-fancy) against this build's HF ids.
fn check_ids(path: &str) -> Result<()> {
    let t = hf()?;
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    for (fixture, ids) in v.as_object().ok_or_else(|| anyhow!("map"))? {
        let (name, segs) = load(fixture)?;
        let theirs: Vec<Vec<u32>> = serde_json::from_value(ids.clone())?;
        let ok = segs.iter().zip(&theirs).filter(|(s, r)| hf_ids(&t, s) == **r).count();
        println!("| {name} | {ok}/{} |", segs.len());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("classes") => classes(),
        Some("breakdown") => breakdown(&args[1..]),
        Some("segments") => segment_stats(&args[1..]),
        Some("compare") => compare(&args[1..]),
        Some("check-ids") => check_ids(&args[1]),
        #[cfg(feature = "alternatives")]
        Some("alternatives") => alternatives::run(&args[1..]),
        Some("exhaustive") => exhaustive(args.get(1).map_or(Ok(6), |s| s.parse())?),
        Some("corpus") => corpus(
            args.get(1).map_or(Ok(20261213), |s| s.parse())?,
            args.get(2).map_or(Ok(2000), |s| s.parse())?,
        ),
        _ => bail!("usage: classes | breakdown F.. | segments F.. | compare F.. | corpus [SEED] [N]"),
    }
}
