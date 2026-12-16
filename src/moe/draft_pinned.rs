//! Pinned host copies of drafter experts (audit lever C,
//! docs/notes/pinned-draft-experts-2026-12-15.md).
//!
//! A drafter expert miss used to fill its slot with two synchronous pageable
//! `cudaMemcpy` from the mmapped checkpoint (`ds_moe_upload_parts`): ~30 GB/s,
//! and the engine thread blocks. Backbone cold-plan experts already have a
//! pinned, portable host copy in the full-slot layout, so their misses are one
//! asynchronous full-bandwidth copy (`upload_slot`, `cold_upload_pinned`).
//!
//! The cold plan may carry an optional `draft` object,
//! `{"<drafter stage>": [expert ids]}` (stages 0..3 = `Layer::Draft(n)`,
//! experts 0..128), built by `tools/make_plan.py` from recorded drafter misses.
//! Those experts get the same pinned copy at boot. Only the slot upload reads
//! it: unlike the backbone cold table it never routes a prompt group to the
//! ring, a decode pass to the CPU experts, or a promotion, so the drafter's
//! dispatch is unchanged. The bytes are the checkpoint bytes in the layout
//! `ds_moe_upload_parts` writes (`ds_moe_stage_full_fill`), so outputs are
//! bit-identical; only the copy path differs.
//!
//! Without a `draft` object nothing is pinned and every path is as before.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Drafter (DSpark) stages with routed experts (`draft_forward`).
pub(super) const STAGES: usize = 3;

static TABLE: std::sync::OnceLock<HashMap<Key, usize>> = std::sync::OnceLock::new();
/// Drafter full-slot uploads: from a pinned copy, from the checkpoint mapping.
static UPLOADS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The cold plan's `draft` object as (stage, sorted expert ids); empty when
/// absent. Strict: a bad stage, id or duplicate fails the boot.
pub(super) fn parse(plan: &serde_json::Value) -> Result<Vec<(usize, Vec<usize>)>> {
    let Some(draft) = plan.get("draft") else {
        return Ok(Vec::new());
    };
    let map = draft
        .as_object()
        .context("cold plan: \"draft\" must be an object {\"<drafter stage>\": [expert ids]}")?;
    let mut out = Vec::new();
    for (key, ids) in map {
        let stage: usize = key
            .parse()
            .with_context(|| format!("cold plan: draft stage {key:?} is not an integer"))?;
        ensure!(stage < STAGES, "cold plan: draft stage {stage} out of range 0..{STAGES}");
        let ids = ids
            .as_array()
            .with_context(|| format!("cold plan: draft stage {stage}: expert list is not an array"))?;
        let mut seen = [false; DRAFT_EXPERTS];
        let mut list = Vec::with_capacity(ids.len());
        for id in ids {
            let Some(e) = id.as_u64() else {
                bail!("cold plan: draft stage {stage}: expert {id} is not a non-negative integer");
            };
            let e = e as usize;
            ensure!(e < DRAFT_EXPERTS, "cold plan: draft stage {stage}: expert {e} out of range 0..{DRAFT_EXPERTS}");
            ensure!(!seen[e], "cold plan: draft stage {stage}: expert {e} listed twice");
            seen[e] = true;
            list.push(e);
        }
        list.sort_unstable();
        if !list.is_empty() {
            out.push((stage, list));
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// Copy the listed drafter experts into pinned, portable host memory (one
/// allocation per stage), exactly like the backbone cold experts. Called once,
/// from `load_cold_plan`.
pub(super) fn load(weights: &Weights, stages: &[(usize, Vec<usize>)], path: &str) -> Result<()> {
    if stages.is_empty() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let mut table = HashMap::new();
    for (stage, ids) in stages {
        let mut base = ptr::null_mut();
        cuda(unsafe { ds_cold_alloc(ids.len() * SLOT_BYTES, &mut base) })
            .with_context(|| format!("pinning {} drafter experts of stage {stage}", ids.len()))?;
        let keys: Vec<Key> = ids.iter().map(|&e| Layer::Draft(*stage).full(e)).collect();
        let parts: Vec<[usize; 9]> = keys
            .iter()
            .map(|&k| checkpoint_parts(weights, k).map(|p| p.map(|q| q as usize)))
            .collect::<Result<_>>()?;
        let base_addr = base as usize;
        parts.par_iter().enumerate().for_each(|(i, p)| {
            let parts = p.map(|q| q as *const c_void);
            unsafe { ds_moe_stage_full_fill((base_addr + i * SLOT_BYTES) as *mut u8, parts.as_ptr(), 0, 1) };
        });
        #[cfg(feature = "recipe-prefill")]
        for p in &parts {
            tp2::drop_host_pages(weights, &p.map(|q| q as *const c_void));
        }
        for (i, &k) in keys.iter().enumerate() {
            table.insert(k, base_addr + i * SLOT_BYTES);
        }
    }
    let total = table.len();
    let per_stage: Vec<String> = stages.iter().map(|(s, ids)| format!("{s}:{}", ids.len())).collect();
    eprintln!(
        "cold plan: draft list: {total} drafter experts ({:.2} GiB host RAM, stages {}) pinned in {:.1} s from {path}",
        (total * SLOT_BYTES) as f64 / (1u64 << 30) as f64,
        per_stage.join(" "),
        started.elapsed().as_secs_f64()
    );
    TABLE.set(table).map_err(|_| anyhow::anyhow!("drafter experts pinned twice"))?;
    Ok(())
}

/// The pinned copy `upload_slot` may read for `key`: a backbone cold-plan
/// expert from `cold`, a listed drafter expert from `draft`. Full slots only.
pub(super) fn pick(cold: &HashMap<Key, usize>, draft: Option<&HashMap<Key, usize>>, key: Key) -> Option<usize> {
    if key.2 != SlotFormat::Full {
        return None;
    }
    match key.0 {
        Layer::Backbone(_) => cold.get(&key).copied(),
        Layer::Draft(_) => draft.and_then(|t| t.get(&key)).copied(),
    }
}

pub(super) fn table() -> Option<&'static HashMap<Key, usize>> {
    TABLE.get()
}

/// Count one drafter full-slot upload by its source (`/metrics`), and the miss
/// per expert for `WW_EXPERT_STATS` (the input of the plan's draft list).
pub(super) fn note_upload(key: Key, pinned: bool) {
    if let (Layer::Draft(stage), SlotFormat::Full) = (key.0, key.2) {
        UPLOADS[usize::from(!pinned)].fetch_add(1, Relaxed);
        expert_stats::draft_miss(stage, key.1);
    }
}

/// `/metrics` `decode_moe` fields: the pinned drafter copies (host RAM) and
/// the drafter slot uploads by source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    pub draft_pinned_experts: u64,
    pub draft_pinned_bytes: u64,
    pub draft_uploads_pinned: u64,
    pub draft_uploads_pageable: u64,
}

pub(crate) fn stats() -> Stats {
    let experts = table().map_or(0, HashMap::len) as u64;
    Stats {
        draft_pinned_experts: experts,
        draft_pinned_bytes: experts * SLOT_BYTES as u64,
        draft_uploads_pinned: UPLOADS[0].load(Relaxed),
        draft_uploads_pageable: UPLOADS[1].load(Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Result<Vec<(usize, Vec<usize>)>> {
        parse(&serde_json::from_str(text).unwrap())
    }

    #[test]
    fn draft_list_is_optional_and_strict() {
        // Absent: today's plans, nothing pinned.
        assert!(parsed(r#"{"cold": {"0": [1, 2]}}"#).unwrap().is_empty());
        // Sorted by stage and id; empty stages dropped.
        assert_eq!(
            parsed(r#"{"cold": {}, "draft": {"2": [127, 0], "0": [5], "1": []}}"#).unwrap(),
            vec![(0, vec![5]), (2, vec![0, 127])]
        );
        for bad in [
            r#"{"draft": [1, 2]}"#,
            r#"{"draft": {"3": [0]}}"#,
            r#"{"draft": {"x": [0]}}"#,
            r#"{"draft": {"0": [128]}}"#,
            r#"{"draft": {"0": [-1]}}"#,
            r#"{"draft": {"0": [1.5]}}"#,
            r#"{"draft": {"0": [4, 4]}}"#,
            r#"{"draft": {"0": 4}}"#,
        ] {
            assert!(parsed(bad).is_err(), "{bad} must fail the boot");
        }
    }

    #[test]
    fn pick_reads_the_draft_table_only_for_drafter_full_slots() {
        let mut cold = HashMap::new();
        cold.insert(Layer::Backbone(3).full(7), 0x1000);
        let mut draft = HashMap::new();
        draft.insert(Layer::Draft(1).full(7), 0x2000);
        // A drafter key never reads the backbone table, nor a backbone key the draft table.
        draft.insert(Layer::Backbone(4).full(1), 0x3000);
        cold.insert(Layer::Draft(0).full(2), 0x4000);
        assert_eq!(pick(&cold, Some(&draft), Layer::Backbone(3).full(7)), Some(0x1000));
        assert_eq!(pick(&cold, Some(&draft), Layer::Draft(1).full(7)), Some(0x2000));
        assert_eq!(pick(&cold, Some(&draft), Layer::Backbone(4).full(1)), None);
        assert_eq!(pick(&cold, Some(&draft), Layer::Draft(0).full(2)), None);
        // No draft list: drafter keys take the checkpoint path, backbone keys are unchanged.
        assert_eq!(pick(&cold, None, Layer::Draft(1).full(7)), None);
        assert_eq!(pick(&cold, None, Layer::Backbone(3).full(7)), Some(0x1000));
        #[cfg(feature = "recipe-prefill")]
        assert_eq!(pick(&cold, Some(&draft), Key(Layer::Draft(1), 7, SlotFormat::Rank(0))), None);
    }

    /// The pinned copy holds the bytes the pageable path writes into the slot:
    /// `ds_moe_stage_full_fill` (pinned copy, one piece) against the slot
    /// layout of `ds_moe_upload_parts` (its `indices` / `sizes` tables:
    /// trellises w1, w2, w3, then the scale pairs w1, w2, w3), on CPU with
    /// independently allocated parts of distinct bytes.
    #[test]
    fn pinned_copy_layout_matches_the_pageable_upload() {
        const T: usize = HIDDEN * INTER * 3 / 8;
        let sizes = [T, T, T, 2 * HIDDEN, 2 * INTER, 2 * HIDDEN, 2 * INTER, 2 * INTER, 2 * HIDDEN];
        let parts: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(p, &n)| (0..n).map(|i| (i.wrapping_mul(31) ^ (p * 97 + i / 251)) as u8).collect())
            .collect();
        let ptrs: [*const c_void; 9] = std::array::from_fn(|p| parts[p].as_ptr() as *const c_void);
        // ds_moe_upload_parts: slot order of the public parts.
        let order = [0usize, 2, 1, 3, 4, 7, 8, 5, 6];
        let expected: Vec<u8> = order.iter().flat_map(|&p| parts[p].iter().copied()).collect();
        assert_eq!(expected.len(), SLOT_BYTES);
        for pieces in [1, 8] {
            let mut slab = vec![0u8; SLOT_BYTES];
            for piece in 0..pieces {
                unsafe { ds_moe_stage_full_fill(slab.as_mut_ptr(), ptrs.as_ptr(), piece, pieces) };
            }
            assert!(slab == expected, "stage fill with {pieces} pieces differs from the upload layout");
        }
    }

    /// Drafter MoE outputs with pageable slot uploads (no draft list) against
    /// the same passes with every expert of the tested stages pinned: bit for
    /// bit, and the upload counters show which path ran. The slot budget is two
    /// slots per device, so every pass misses and refills slots in place.
    ///
    /// Run: `WW_TEST_PACK=<pack> env -u SHELLOPTS bash tools/test_gpu.sh cuda_pinned_draft_experts_match_pageable
    /// -- --nocapture` with `WW_COLD_PLAN` unset or naming a plan without a `draft` list (the test pins its own
    /// list after the pageable passes; ~3.4 GB of pinned host memory for stages 0 and 2).
    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs; WW_COLD_PLAN without a draft list"]
    fn cuda_pinned_draft_experts_match_pageable() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(std::path::Path::new(&crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        ensure!(table().is_none(), "WW_COLD_PLAN already pinned a draft list: unset it or use a plan without one");
        let stages = [0usize, 2];
        let input: Vec<f32> = (0..6 * HIDDEN).map(|i| (i as f32 * 0.041).sin()).collect();
        let run = |rt: &mut Runtime| -> Result<Vec<Vec<u32>>> {
            let mut out = Vec::new();
            for &stage in &stages {
                rt.layer(39)?;
                rt.verification = false;
                for parallel in [false, true] {
                    rt.moe_cache = MoeCache::default();
                    let cache = rt.moe_cache.device(rt.device)?;
                    cache.parallel = parallel;
                    cache.parallel_draft = parallel;
                    cache.fused = true;
                    cache.limit_bytes = 2 * SLOT_BYTES;
                    let peer = rt.peer_device();
                    rt.moe_cache.device(peer)?.limit_bytes = 2 * SLOT_BYTES;
                    for batch in [1usize, 3, 6] {
                        let x = rt.to_device(&input[..batch * HIDDEN])?;
                        let y = draft_forward(rt, stage, &x, batch)?;
                        out.push(rt.to_host(&y)?.into_iter().map(f32::to_bits).collect());
                    }
                }
            }
            Ok(out)
        };
        let s0 = stats();
        let pageable = run(&mut rt)?;
        let s1 = stats();
        let list: Vec<(usize, Vec<usize>)> = stages.iter().map(|&s| (s, (0..DRAFT_EXPERTS).collect())).collect();
        load(&rt.weights, &list, "test")?;
        let s2 = stats();
        let pinned = run(&mut rt)?;
        let s3 = stats();
        eprintln!(
            "drafter uploads: pageable run {} pageable / {} pinned; pinned run {} pageable / {} pinned; {} experts pinned ({} bytes)",
            s1.draft_uploads_pageable - s0.draft_uploads_pageable,
            s1.draft_uploads_pinned - s0.draft_uploads_pinned,
            s3.draft_uploads_pageable - s2.draft_uploads_pageable,
            s3.draft_uploads_pinned - s2.draft_uploads_pinned,
            s2.draft_pinned_experts,
            s2.draft_pinned_bytes
        );
        ensure!(s1.draft_uploads_pageable > s0.draft_uploads_pageable, "the first run uploaded no drafter expert");
        ensure!(s1.draft_uploads_pinned == s0.draft_uploads_pinned, "the first run read a pinned copy");
        ensure!(s3.draft_uploads_pinned > s2.draft_uploads_pinned, "the second run read no pinned copy");
        ensure!(s3.draft_uploads_pageable == s2.draft_uploads_pageable, "the second run read the checkpoint");
        ensure!(s2.draft_pinned_experts == (stages.len() * DRAFT_EXPERTS) as u64);
        ensure!(pageable.len() == pinned.len());
        for (i, (a, b)) in pageable.iter().zip(&pinned).enumerate() {
            let differ = a.iter().zip(b).filter(|(p, q)| p != q).count();
            ensure!(differ == 0, "pass {i}: {differ} of {} output elements differ", a.len());
        }
        Ok(())
    }
}
