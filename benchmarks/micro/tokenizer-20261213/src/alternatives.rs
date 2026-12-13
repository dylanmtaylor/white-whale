//! Candidate libraries against HF on the same fixtures and corpus (`--features alternatives`).
use crate::{best, hf, hf_ids, load, pack, tokenizer_fast};
use anyhow::{anyhow, Result};
use std::collections::HashMap;

/// Token bytes per id (the byte-level alphabet decoded); the three special entries get private byte strings.
fn token_bytes() -> Result<Vec<Vec<u8>>> {
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(pack().join("tokenizer.json"))?)?;
    let rev: HashMap<char, u8> =
        tokenizer_fast::byte_chars().iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
    let vocab = j["model"]["vocab"].as_object().ok_or_else(|| anyhow!("vocab"))?;
    let mut out = vec![Vec::new(); vocab.len()];
    for (tok, id) in vocab {
        let id = id.as_u64().unwrap() as usize;
        let bytes: Option<Vec<u8>> = tok.chars().map(|c| rev.get(&c).copied()).collect();
        out[id] = bytes.unwrap_or_else(|| vec![0xFF, 0xFE, 0xFD, id as u8]);
    }
    Ok(out)
}

fn combined_pattern() -> String {
    format!("{}|{}|{}", tokenizer_fast::STAGE1, tokenizer_fast::STAGE2, tokenizer_fast::STAGE3)
}

pub fn run(paths: &[String]) -> Result<()> {
    let t = hf()?;
    let bytes = token_bytes()?;
    let encoder: rustc_hash::FxHashMap<Vec<u8>, u32> =
        bytes.iter().enumerate().map(|(i, b)| (b.clone(), i as u32)).collect();
    let tik_full = tiktoken_rs::CoreBPE::new(encoder.clone(), Default::default(), &combined_pattern())?;
    let tik_piece = tiktoken_rs::CoreBPE::new(encoder, Default::default(), r"(?s).+")?;
    let started = std::time::Instant::now();
    // The three special entries (ids 0-2) are not byte-level tokens: the dictionary starts at id 3 (ranks keep the
    // id order) and the results are shifted back.
    let factor = bpe::byte_pair_encoding::find_hash_factor_for_dictionary(bytes[3..].to_vec());
    eprintln!("bpe hash factor {factor} in {:.1} s", started.elapsed().as_secs_f64());
    let gems = bpe::byte_pair_encoding::BytePairEncoding::from_dictionary(bytes[3..].to_vec(), Some(factor));
    let kit = kitoken::Kitoken::from_tokenizers_file(pack().join("tokenizer.json"));
    let kit = match kit {
        Ok(k) => Some(k),
        Err(e) => {
            println!("kitoken: load failed: {e}");
            None
        }
    };
    let classes = tokenizer_fast::Classes::shared();
    let our_pieces = |s: &str| {
        let mut v: Vec<&str> = Vec::new();
        // Collect owned ranges: pieces borrow `s`.
        tokenizer_fast::pieces(classes, s, &mut |p| v.push(p));
        v.into_iter().map(|p| p.to_owned()).collect::<Vec<String>>()
    };

    type Enc<'a> = Box<dyn Fn(&str) -> Vec<u32> + 'a>;
    let mut cands: Vec<(&str, Enc)> = vec![
        ("tiktoken-rs, combined regex", Box::new(|s: &str| tik_full.encode_ordinary(s))),
        (
            "tiktoken-rs BPE on our pieces",
            Box::new(|s: &str| our_pieces(s).iter().flat_map(|p| tik_piece.encode_ordinary(p)).collect()),
        ),
        (
            "bpe (rust-gems) backtracking on our pieces",
            Box::new(|s: &str| our_pieces(s).iter().flat_map(|p| gems.encode_via_backtracking(p.as_bytes())).map(|i| i + 3).collect()),
        ),
    ];
    if let Some(k) = kit.as_ref() {
        cands.push(("kitoken (tokenizer.json import)", Box::new(move |s: &str| k.encode(s, false).unwrap_or_default())));
    }

    println!("| candidate | fixture | MB | ms | HF ms | exact segments |");
    println!("|---|---|---:|---:|---:|---|");
    let mut fixtures = Vec::new();
    for p in paths {
        let (name, segs) = load(p)?;
        let reference: Vec<Vec<u32>> = segs.iter().map(|s| hf_ids(&t, s)).collect();
        let hf_ms = best(2, || {
            for s in &segs {
                std::hint::black_box(t.encode(s.as_str(), false).unwrap());
            }
        });
        fixtures.push((name, segs, reference, hf_ms));
    }
    let corpus: Vec<String> = (0..3000).map(|i| tokenizer_fast::corpus::sample(20261213 + i)).collect();
    let corpus_ref: Vec<Vec<u32>> = corpus.iter().map(|s| hf_ids(&t, s)).collect();
    for (cname, enc) in &cands {
        for (name, segs, reference, hf_ms) in &fixtures {
            let ok = segs.iter().zip(reference).filter(|(s, r)| enc(s) == **r).count();
            let ms = best(2, || {
                for s in segs {
                    std::hint::black_box(enc(s));
                }
            });
            let mb = segs.iter().map(|s| s.len()).sum::<usize>() as f64 / 1e6;
            println!("| {cname} | {name} | {mb:.2} | {ms:.1} | {hf_ms:.1} | {ok}/{} |", segs.len());
        }
        let ok = corpus.iter().zip(&corpus_ref).filter(|(s, r)| enc(s) == **r).count();
        println!("| {cname} | corpus seed 20261213 | — | — | — | {ok}/{} |", corpus.len());
    }
    Ok(())
}
