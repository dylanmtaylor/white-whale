//! HF encode on the fancy-regex backend. Prints ms per fixture and writes the ids so the main bench can compare them:
//!   ww-tokenizer-hf-fancy OUT.json FIXTURE.json...
use anyhow::{anyhow, Result};
use std::time::Instant;
use tokenizers::{AddedVocabulary, Tokenizer};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack = std::env::var("WW_PACK").unwrap_or_else(|_| "/mnt/models/dsv41-flash-1214-exl3".into());
    let mut t = Tokenizer::from_file(format!("{pack}/tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    t.with_added_vocabulary(AddedVocabulary::new());
    let mut all = serde_json::Map::new();
    println!("| fixture | MB | HF fancy-regex ms |");
    println!("|---|---:|---:|");
    for p in &args[1..] {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p)?)?;
        let segs: Vec<&str> = v["segments"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
        let ids: Vec<Vec<u32>> = segs.iter().map(|s| t.encode(*s, false).unwrap().get_ids().to_vec()).collect();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let s0 = Instant::now();
            for s in &segs {
                std::hint::black_box(t.encode(*s, false).unwrap());
            }
            best = best.min(s0.elapsed().as_secs_f64() * 1e3);
        }
        let mb = segs.iter().map(|s| s.len()).sum::<usize>() as f64 / 1e6;
        println!("| {} | {mb:.2} | {best:.1} |", v["name"].as_str().unwrap_or(p));
        all.insert(p.clone(), serde_json::to_value(ids)?);
    }
    std::fs::write(&args[0], serde_json::to_vec(&all)?)?;
    Ok(())
}
