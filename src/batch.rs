//! Sequence-local histories meet at row-independent projections and the MoE.
//! Each attention call only sees rows and KV belonging to its own request.
use super::{residual, ForwardItem, Model, Target, DIM};
use crate::{
    attention,
    engram::{with_prefetched_engrams, EngramRows},
    moe,
    runtime::{Dev, Runtime},
};
use anyhow::{ensure, Context, Result};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static MULTI_PASSES: AtomicU64 = AtomicU64::new(0);
static SIX_PASSES: AtomicU64 = AtomicU64::new(0);
static PEAK_BATCH: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn six_target_passes() -> u64 {
    SIX_PASSES.load(Ordering::Relaxed)
}

pub(crate) fn target_batch_stats() -> (u64, usize) {
    (
        MULTI_PASSES.load(Ordering::Relaxed),
        PEAK_BATCH.load(Ordering::Relaxed),
    )
}

/// Forget the boot warm-up's passes so the metrics describe served traffic.
pub(crate) fn reset_target_batch_stats() {
    MULTI_PASSES.store(0, Ordering::Relaxed);
    SIX_PASSES.store(0, Ordering::Relaxed);
    PEAK_BATCH.store(0, Ordering::Relaxed);
}

/// `WW_DECODE_PIPELINE=1`: decode batches of two or more sessions run as two
/// interleaved micro-batches so one lane's router read-back overlaps the
/// other lane's kernels.
/// `WW_PIPELINE_PREFILL=1`: a prompt step carries two consecutive chunks
/// that run interleaved per layer (both attentions, then both MoEs), so the
/// peer GPU's expert work of one chunk overlaps the owner's attention of the
/// other and the host's router waits overlap queued kernels.
pub(crate) fn pipeline_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_PIPELINE_PREFILL").as_deref() == Ok("1"))
}

pub(super) fn decode_pipeline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DECODE_PIPELINE").as_deref() == Ok("1"))
}

pub(super) fn history<'a>(item: &ForwardItem<'a>) -> Result<&'a [u32]> {
    ensure!(
        item.rows > 0 && item.logit_rows <= item.rows,
        "invalid target span"
    );
    let end = item
        .pos
        .checked_add(item.rows)
        .context("target position overflow")?;
    // Engram consults the three IDs preceding this span as well.
    let context = item
        .ids
        .get(item.pos.saturating_sub(3)..end)
        .context("invalid target history")?;
    ensure!(
        context.iter().all(|&id| id < 129280),
        "invalid target token ID"
    );
    Ok(&item.ids[item.pos..end])
}

fn attend(
    rt: &mut Runtime,
    items: &mut [&mut ForwardItem<'_>],
    errors: &mut [Option<anyhow::Error>],
    layer: usize,
    x: &Dev,
) -> Result<Dev> {
    if let [s] = items {
        return attention::forward_dev(rt, s.cache, layer, s.pos, x, s.rows);
    }
    let mut spans = items
        .iter_mut()
        .zip(errors)
        .map(|(s, error)| attention::Span {
            state: s.cache,
            pos: s.pos,
            rows: s.rows,
            error,
        })
        .collect::<Vec<_>>();
    attention::forward_group(rt, layer, x, &mut spans)
}

impl Model {
    pub(super) fn forward_batch(
        &mut self,
        items: &mut [ForwardItem<'_>],
    ) -> Result<Vec<Result<Target>>> {
        ensure!(!items.is_empty(), "empty target batch");
        if let [s] = items {
            let ids = history(s)?;
            self.rt.set_home(s.home);
            return self.forward_valid(&mut [s], ids, false);
        }
        let mut ids = Vec::new();
        let mut active = Vec::with_capacity(items.len());
        let mut invalid = Vec::with_capacity(items.len());
        for s in items {
            match history(s) {
                Ok(rows) => {
                    ids.extend_from_slice(rows);
                    active.push(s);
                    invalid.push(None);
                }
                Err(e) => invalid.push(Some(e)),
            }
        }
        let homes: Vec<Option<i32>> = active.iter().map(|s| s.home).collect();
        let two_homes = homes.iter().any(|&h| h != homes[0]);
        if crate::runtime::Runtime::home_trace() {
            eprintln!(
                "home-trace: forward items {:?} two_homes {two_homes}",
                active.iter().map(|s| (s.home, s.pos, s.rows)).collect::<Vec<_>>()
            );
        }
        let outcomes = if active.is_empty() {
            Vec::new()
        } else if two_homes {
            // Sessions on two homes: one lane per home (their attention runs
            // on different devices), items reordered home-major and the
            // results mapped back.
            let n = active.len();
            let home_a = homes[0];
            let mut offsets = Vec::with_capacity(n);
            let mut o = 0;
            for s in active.iter() {
                offsets.push(o);
                o += s.rows;
            }
            let order: Vec<usize> = (0..n)
                .filter(|&i| homes[i] == home_a)
                .chain((0..n).filter(|&i| homes[i] != home_a))
                .collect();
            let split = homes.iter().filter(|&&h| h == home_a).count();
            let home_b = homes[order[split]];
            let mut ids2 = Vec::with_capacity(ids.len());
            for &i in &order {
                ids2.extend_from_slice(&ids[offsets[i]..offsets[i] + active[i].rows]);
            }
            let mut slots: Vec<Option<&mut ForwardItem<'_>>> =
                active.into_iter().map(Some).collect();
            let mut active2: Vec<&mut ForwardItem<'_>> =
                order.iter().map(|&i| slots[i].take().unwrap()).collect();
            let lane_out =
                self.forward_layers_lanes(&mut active2, &ids2, split, [home_a, home_b])?;
            let mut out: Vec<Option<Result<Target>>> = (0..n).map(|_| None).collect();
            for (k, result) in lane_out.into_iter().enumerate() {
                out[order[k]] = Some(result);
            }
            out.into_iter().map(Option::unwrap).collect()
        } else {
            self.rt.set_home(homes[0]);
            self.forward_valid(&mut active, &ids, false)?
        };
        let mut outcomes = outcomes.into_iter();
        Ok(invalid
            .into_iter()
            .map(|e| match e {
                Some(e) => Err(e),
                None => outcomes.next().unwrap(),
            })
            .collect())
    }

    pub(super) fn forward_prefill(
        &mut self,
        mut item: ForwardItem<'_>,
        skip_decoder: bool,
    ) -> Result<Target> {
        ensure!(
            !skip_decoder || (item.logit_rows == 0 && !item.capture_features),
            "requested output from deferred decoder"
        );
        let ids = history(&item)?;
        self.rt.set_home(item.home);
        self.forward_valid(&mut [&mut item], ids, skip_decoder)?
            .pop()
            .context("missing prefill result")?
    }

    fn forward_valid(
        &mut self,
        items: &mut [&mut ForwardItem<'_>],
        ids: &[u32],
        skip_decoder: bool,
    ) -> Result<Vec<Result<Target>>> {
        if self.rt.target_prefill && pipeline_prefill() && items.len() == 1 && !skip_decoder
            || self.rt.target_prefill && pipeline_prefill() && items.len() == 1 && skip_decoder
        {
            let item = &mut *items[0];
            let two = item.rows == 2 * self.chunk && !item.capture_features && self.chunk >= 1024;
            let bounded = self.bounded_replay && self.chunk > 128 && item.rows > 128;
            if two && bounded {
                let (history, pos, rows) = (item.ids, item.pos, item.rows);
                let weights = self.rt.weights.clone();
                let engram = self.engram.clone();
                let target = with_prefetched_engrams(
                    move |layer| engram.gather(&weights, layer, history, pos, rows),
                    |source| self.forward_layers_two_chunks(item, ids, skip_decoder, source),
                )?;
                return Ok(vec![Ok(target)]);
            }
        }
        if self.overlap_prefill_engram && self.rt.target_prefill && ids.len() >= 32 {
            if let [item] = items {
                let (history, pos, rows) = (item.ids, item.pos, item.rows);
                let weights = self.rt.weights.clone();
                let engram = self.engram.clone();
                return with_prefetched_engrams(
                    move |layer| engram.gather(&weights, layer, history, pos, rows),
                    |source| self.forward_layers(items, ids, skip_decoder, Some(source)),
                );
            }
        }
        if decode_pipeline() && !self.rt.target_prefill && !skip_decoder && items.len() >= 2 {
            let split = items.len().div_ceil(2);
            return self.forward_layers_lanes(items, ids, split, [None, None]);
        }
        self.forward_layers(items, ids, skip_decoder, None)
    }

    /// Bind the runtime to `layer` on a lane's home (None keeps the current
    /// session home / layer-staged policy).
    fn bind(&mut self, layer: usize, home: Option<i32>) -> Result<()> {
        if home.is_some() {
            self.rt.set_home(home);
        }
        self.rt.layer(layer)
    }

    /// Decode with two interleaved micro-batches (lanes). Per layer, both
    /// lanes' attention is queued before either lane's MoE, so one lane's
    /// router read-back and CPU routing overlap the other lane's kernels. Per
    /// token the arithmetic is the same as the single batch; only the row
    /// count of each dense GEMM changes.
    fn forward_layers_lanes(
        &mut self,
        items: &mut [&mut ForwardItem<'_>],
        ids: &[u32],
        split: usize,
        homes: [Option<i32>; 2],
    ) -> Result<Vec<Result<Target>>> {
        struct Lane<'i, 'b, 'a> {
            home: Option<i32>,
            items: &'i mut [&'b mut ForwardItem<'a>],
            rows: usize,
            errors: Vec<Option<anyhow::Error>>,
            h: Dev,
            mix: Dev,
            gathered: Option<EngramRows>,
            features: Option<Dev>,
            capture: bool,
            dead: bool,
        }
        // `WW_SPEC_SAMPLING_DEVICE`: `decode_group` resolves fed rounds before
        // a forward that takes the lanes (`Model::feed_on_device`).
        ensure!(items.iter().all(|s| s.feed.is_none()), "device-fed draft ids reached the decode lanes");
        let (first, second) = items.split_at_mut(split);
        let rows_first: usize = first.iter().map(|s| s.rows).sum();
        ensure!(rows_first <= ids.len(), "lane rows exceed ids");
        let mut lanes = Vec::with_capacity(2);
        for ((lane_items, ids_start), home) in [(first, 0), (second, rows_first)].into_iter().zip(homes) {
            self.bind(0, home)?;
            let rows: usize = lane_items.iter().map(|s| s.rows).sum();
            let lane_ids = &ids[ids_start..ids_start + rows];
            let h = residual::embed(&mut self.rt, lane_ids)?;
            let mix = residual::initial_mix(&mut self.rt, rows)?;
            lanes.push(Lane {
                home,
                errors: (0..lane_items.len()).map(|_| None).collect(),
                capture: lane_items.iter().any(|s| s.capture_features),
                items: lane_items,
                rows,
                h,
                mix,
                gathered: None,
                features: None,
                dead: false,
            });
        }
        let _ = ids;
        for layer in 0..40 {
            let stem = format!("layers.{layer}");
            if layer == 20 {
                for lane in lanes.iter_mut().filter(|l| !l.dead) {
                    self.bind(layer, lane.home)?;
                    let h = std::mem::replace(&mut lane.h, self.rt.buffer(1)?);
                    let mix = std::mem::replace(&mut lane.mix, self.rt.buffer(1)?);
                    lane.h = self.rt.move_activation(h)?;
                    lane.mix = self.rt.move_activation(mix)?;
                    self.rt.debug_sync("lane layer-20 activation move")?;
                }
            }
            // Attention for both lanes first.
            for lane in lanes.iter_mut().filter(|l| !l.dead) {
                self.bind(layer, lane.home)?;
                if crate::runtime::Runtime::home_trace() && layer == 0 {
                    eprintln!(
                        "home-trace: lane home {:?} device {} items {:?}",
                        lane.home,
                        self.rt.device,
                        lane.items.iter().map(|s| (s.pos, s.rows)).collect::<Vec<_>>()
                    );
                }
                if let Some(engram) = lane.gathered.take() {
                    engram.apply(&mut self.rt, &mut lane.h)?;
                }
                if lane.capture && layer >= 37 {
                    if layer == 37 {
                        lane.features = Some(self.rt.buffer(lane.rows * 3 * DIM)?);
                    }
                    residual::capture(
                        &self.rt,
                        &lane.h,
                        lane.features.as_mut().unwrap(),
                        layer - 37,
                        lane.rows,
                    )?;
                }
                let x = residual::prepare(
                    &mut self.rt,
                    &stem,
                    "attn",
                    &lane.h,
                    &mut lane.mix,
                    lane.rows,
                )?;
                let t = crate::runtime::phase::start();
                let y = attend(&mut self.rt, lane.items, &mut lane.errors, layer, &x)?;
                crate::runtime::phase::add(crate::runtime::phase::ATTENTION, t);
                self.rt.debug_sync_with(|| format!(
                    "lane attention layer {layer} rows {} items {}",
                    lane.rows,
                    lane.items.len()
                ))?;
                if lane.errors.iter().all(Option::is_some) {
                    lane.dead = true;
                    continue;
                }
                residual::expand(&self.rt, &mut lane.h, &y, &lane.mix, lane.rows)?;
                if matches!(layer, 0 | 13) {
                    for s in lane.items.iter() {
                        let next = self.engram.gather_tree(
                            &self.rt.weights,
                            layer + 1,
                            s.ids,
                            s.pos,
                            s.rows,
                            s.cache.tree(),
                        )?;
                        if let Some(all) = &mut lane.gathered {
                            all.append(next);
                        } else {
                            lane.gathered = Some(next);
                        }
                    }
                }
            }
            // Two homes: one merged expert pass over both lanes' rows.
            let merge = moe::homes_merge()
                && homes[0].is_some()
                && homes[1].is_some()
                && homes[0] != homes[1]
                && lanes.iter().all(|l| !l.dead);
            if merge {
                let mut xs = Vec::with_capacity(2);
                for lane in lanes.iter_mut() {
                    self.bind(layer, lane.home)?;
                    xs.push(residual::prepare(
                        &mut self.rt,
                        &stem,
                        "ffn",
                        &lane.h,
                        &mut lane.mix,
                        lane.rows,
                    )?);
                }
                let t = crate::runtime::phase::start();
                let merged = moe::forward_two_homes(&mut self.rt, layer, &xs[0], &xs[1])?;
                match merged {
                    Some((y_a, y_b)) => {
                        for (lane, y) in lanes.iter_mut().zip([y_a, y_b]) {
                            self.bind(layer, lane.home)?;
                            residual::expand(&self.rt, &mut lane.h, &y, &lane.mix, lane.rows)?;
                        }
                    }
                    None => {
                        for (lane, x) in lanes.iter_mut().zip(&xs) {
                            self.bind(layer, lane.home)?;
                            let y = moe::forward_dev(&mut self.rt, layer, x, lane.rows)?;
                            residual::expand(&self.rt, &mut lane.h, &y, &lane.mix, lane.rows)?;
                        }
                    }
                }
                crate::runtime::phase::add(crate::runtime::phase::MOE, t);
                continue;
            }
            // Then both lanes' MoE: lane B's kernels are queued while lane A
            // waits for its router scores, and vice versa for the experts.
            for lane in lanes.iter_mut().filter(|l| !l.dead) {
                self.bind(layer, lane.home)?;
                let x = residual::prepare(
                    &mut self.rt,
                    &stem,
                    "ffn",
                    &lane.h,
                    &mut lane.mix,
                    lane.rows,
                )?;
                let t = crate::runtime::phase::start();
                let y = moe::forward_dev(&mut self.rt, layer, &x, lane.rows)?;
                crate::runtime::phase::add(crate::runtime::phase::MOE, t);
                self.rt
                    .debug_sync_with(|| format!("lane moe layer {layer} rows {}", lane.rows))?;
                residual::expand(&self.rt, &mut lane.h, &y, &lane.mix, lane.rows)?;
                self.rt.debug_sync_with(|| format!("lane expand layer {layer}"))?;
            }
            if lanes.iter().all(|l| l.dead) {
                break;
            }
        }
        let total_items: usize = lanes.iter().map(|l| l.items.len()).sum();
        let mut out = Vec::with_capacity(total_items);
        for lane in lanes.iter_mut() {
            if lane.dead {
                for e in lane.errors.iter_mut() {
                    out.push(Err(e
                        .take()
                        .unwrap_or_else(|| anyhow::anyhow!("lane failed"))));
                }
                continue;
            }
            self.bind(39, lane.home)?;
            for (s, error) in lane.items.iter_mut().zip(&lane.errors) {
                if error.is_some() {
                    s.logit_rows = 0;
                    s.capture_features = false;
                }
            }
            let logits_to_return: usize = lane.items.iter().map(|s| s.logit_rows).sum();
            let mut logits = None;
            if logits_to_return > 0 {
                let inputs = if logits_to_return == lane.rows || lane.items.len() == 1 {
                    residual::readout(
                        &mut self.rt,
                        &lane.h,
                        &mut lane.mix,
                        "norm.weight",
                        lane.rows - logits_to_return,
                        logits_to_return,
                    )?
                } else {
                    let mut selected = self.rt.buffer(logits_to_return * DIM)?;
                    let (mut end, mut dst) = (0, 0);
                    for s in lane.items.iter() {
                        end += s.rows;
                        if s.logit_rows == 0 {
                            continue;
                        }
                        let input = residual::readout(
                            &mut self.rt,
                            &lane.h,
                            &mut lane.mix,
                            "norm.weight",
                            end - s.logit_rows,
                            s.logit_rows,
                        )?;
                        self.rt.copy_into(&mut selected, dst, &input)?;
                        dst += input.len();
                    }
                    selected
                };
                logits = Some(
                    self.rt.head_logits(&inputs, logits_to_return)?,
                );
            }
            let mut feature_offset = 0;
            let mut logit_offset = 0;
            for (s, error) in lane.items.iter().zip(lane.errors.iter_mut()) {
                let feature_len = s.rows * 3 * DIM;
                let logit_len = s.logit_rows * 129280;
                if let Some(e) = error.take() {
                    out.push(Err(e));
                    feature_offset += feature_len;
                    continue;
                }
                out.push(Ok(Target {
                    logits: if logit_len > 0 {
                        Some(self.rt.slice_logits(
                            logits.as_ref().unwrap(),
                            logit_offset / 129280,
                            s.logit_rows,
                        )?)
                    } else {
                        None
                    },
                    features: if s.capture_features {
                        Some(self.rt.slice(
                            lane.features.as_ref().unwrap(),
                            feature_offset,
                            feature_len,
                        )?)
                    } else {
                        None
                    },
                }));
                feature_offset += feature_len;
                logit_offset += logit_len;
            }
        }
        let completed = out.iter().filter(|r| r.is_ok()).count();
        PEAK_BATCH.fetch_max(completed, Ordering::Relaxed);
        if completed == 6 {
            SIX_PASSES.fetch_add(1, Ordering::Relaxed);
        }
        if completed > 1 {
            MULTI_PASSES.fetch_add(1, Ordering::Relaxed);
        }
        Ok(out)
    }

    /// Two consecutive chunks of one prompt (rows = 2 × chunk), bounded
    /// replay on. Per layer: attention of A, attention of B (B attends to A's
    /// rows through the KV that A's attention appended on the same stream),
    /// then MoE of A and MoE of B, so A's router read-back overlaps B's
    /// attention and the peer's experts of A overlap the owner's attention of
    /// B. At layer 20 both chunks write their last source; only B's last 128
    /// rows continue into the decoder layers (as a single chunk does).
    fn forward_layers_two_chunks(
        &mut self,
        item: &mut ForwardItem<'_>,
        ids: &[u32],
        skip_decoder: bool,
        engram_rows: std::sync::mpsc::Receiver<Result<EngramRows>>,
    ) -> Result<Target> {
        let (pos, rows) = (item.pos, item.rows);
        let na = rows / 2;
        let nb = rows - na;
        ensure!(
            na > 0 && nb > 0 && ids.len() == rows,
            "two-chunk prefill shape"
        );
        let (ids_a, ids_b) = ids.split_at(na);
        let mut pos_b = pos + na;
        let mut rows_b = nb;
        self.rt.layer(0)?;
        let mut h_a = Some(residual::embed(&mut self.rt, ids_a)?);
        let mut mix_a = Some(residual::initial_mix(&mut self.rt, na)?);
        let mut h_b = residual::embed(&mut self.rt, ids_b)?;
        let mut mix_b = residual::initial_mix(&mut self.rt, nb)?;
        let mut gathered: Option<EngramRows> = None;
        for layer in 0..40 {
            if layer == attention::FIRST_LOCAL_DECODER && skip_decoder {
                item.cache.advance_deferred_windows(pos, rows)?;
                break;
            }
            let stem = format!("layers.{layer}");
            if layer == 20 {
                self.rt.layer(layer)?;
                if let (Some(h), Some(m)) = (h_a.take(), mix_a.take()) {
                    h_a = Some(self.rt.move_activation(h)?);
                    mix_a = Some(self.rt.move_activation(m)?);
                }
                h_b = self.rt.move_activation(h_b)?;
                mix_b = self.rt.move_activation(mix_b)?;
                self.rt.debug_sync("layer-20 activation move")?;
            }
            if matches!(layer, 1 | 14) {
                gathered = Some(
                    engram_rows
                        .recv()
                        .context("prefill Engram worker ended early")??,
                );
            }
            if let Some(engram) = gathered.take() {
                let (ga, gb) = engram.split_at(na);
                if let Some(h) = h_a.as_mut() {
                    ga.apply(&mut self.rt, h)?;
                }
                gb.apply(&mut self.rt, &mut h_b)?;
                self.rt.debug_sync_with(|| format!("engram layer {layer}"))?;
            }
            // Attention of A (if still running), then A's router launched, then
            // B's attention: the host's wait for A's routes overlaps B's
            // kernels and the peer starts A's experts while the owner runs B.
            let mut x_a_ffn: Option<Dev> = None;
            let mut x_b = {
                let mut xa_ya = None;
                if let (Some(h), Some(m)) = (h_a.as_ref(), mix_a.as_mut()) {
                    let x_a = residual::prepare(&mut self.rt, &stem, "attn", h, m, na)?;
                    if layer + 1 == attention::FIRST_LOCAL_DECODER {
                        // A's rows are never the last of the step: write the
                        // last-source KV for layer 20 and retire the chunk.
                        attention::write_last_source(&mut self.rt, item.cache, pos, na, &x_a, 0)?;
                        h_a = None;
                        mix_a = None;
                    } else {
                        xa_ya = Some(x_a);
                    }
                }
                let x_b = residual::prepare(&mut self.rt, &stem, "attn", &h_b, &mut mix_b, rows_b)?;
                if let Some(x_a) = xa_ya {
                    let t = crate::runtime::phase::start();
                    let y_a = {
                        let _r = crate::runtime::phase::range(c"attention");
                        attention::forward_dev(&mut self.rt, item.cache, layer, pos, &x_a, na)?
                    };
                    crate::runtime::phase::add(crate::runtime::phase::ATTENTION, t);
                    self.rt
                        .trace_act_with(|| format!("A attention layer {layer}"), &y_a)?;
                    residual::expand(
                        &self.rt,
                        h_a.as_mut().unwrap(),
                        &y_a,
                        mix_a.as_ref().unwrap(),
                        na,
                    )?;
                    let xa = residual::prepare(
                        &mut self.rt,
                        &stem,
                        "ffn",
                        h_a.as_ref().unwrap(),
                        mix_a.as_mut().unwrap(),
                        na,
                    )?;
                    moe::prelaunch_router(&mut self.rt, layer, &xa, na)?;
                    x_a_ffn = Some(xa);
                }
                x_b
            };
            if layer + 1 == attention::FIRST_LOCAL_DECODER {
                let retain = if skip_decoder { 0 } else { 128 };
                attention::write_last_source(
                    &mut self.rt,
                    item.cache,
                    pos_b,
                    rows_b,
                    &x_b,
                    retain,
                )?;
                if retain == 0 {
                    break;
                }
                let skip = rows_b - retain;
                let mix_cols = mix_b.len() / rows_b;
                h_b = self.rt.slice(&h_b, skip * 4 * DIM, retain * 4 * DIM)?;
                mix_b = self.rt.slice(&mix_b, skip * mix_cols, retain * mix_cols)?;
                x_b = self.rt.slice(&x_b, skip * DIM, retain * DIM)?;
                pos_b += skip;
                rows_b = retain;
            }
            let t = crate::runtime::phase::start();
            let y_b = {
                let _r = crate::runtime::phase::range(c"attention");
                attention::forward_dev(&mut self.rt, item.cache, layer, pos_b, &x_b, rows_b)?
            };
            crate::runtime::phase::add(crate::runtime::phase::ATTENTION, t);
            self.rt
                .debug_sync_with(|| format!("attention layer {layer} rows {rows_b}"))?;
            self.rt
                .trace_act_with(|| format!("B attention layer {layer}"), &y_b)?;
            residual::expand(&self.rt, &mut h_b, &y_b, &mix_b, rows_b)?;
            drop((x_b, y_b));
            // MoE of A then B.
            let t = crate::runtime::phase::start();
            if let (Some(h), Some(m), Some(x_a)) = (h_a.as_mut(), mix_a.as_mut(), x_a_ffn.take()) {
                let y_a = {
                    let _r = crate::runtime::phase::range(c"moe");
                    moe::forward_dev(&mut self.rt, layer, &x_a, na)?
                };
                self.rt.trace_act_with(|| format!("A moe layer {layer}"), &y_a)?;
                residual::expand(&self.rt, h, &y_a, m, na)?;
            }
            let x_b = residual::prepare(&mut self.rt, &stem, "ffn", &h_b, &mut mix_b, rows_b)?;
            let y_b = {
                let _r = crate::runtime::phase::range(c"moe");
                moe::forward_dev(&mut self.rt, layer, &x_b, rows_b)?
            };
            crate::runtime::phase::add(crate::runtime::phase::MOE, t);
            self.rt
                .debug_sync_with(|| format!("moe layer {layer} rows {rows_b}"))?;
            self.rt.trace_act_with(|| format!("B moe layer {layer}"), &y_b)?;
            residual::expand(&self.rt, &mut h_b, &y_b, &mix_b, rows_b)?;
        }
        let mut logits = None;
        if item.logit_rows > 0 {
            ensure!(
                item.logit_rows <= rows_b,
                "logit rows exceed the last chunk"
            );
            let inputs = residual::readout(
                &mut self.rt,
                &h_b,
                &mut mix_b,
                "norm.weight",
                rows_b - item.logit_rows,
                item.logit_rows,
            )?;
            logits = Some(
                self.rt.head_logits(&inputs, item.logit_rows)?,
            );
        }
        PEAK_BATCH.fetch_max(1, Ordering::Relaxed);
        Ok(Target {
            logits,
            features: None,
        })
    }

    fn forward_layers(
        &mut self,
        items: &mut [&mut ForwardItem<'_>],
        ids: &[u32],
        skip_decoder: bool,
        engram_rows: Option<std::sync::mpsc::Receiver<Result<EngramRows>>>,
    ) -> Result<Vec<Result<Target>>> {
        let mut errors = (0..items.len()).map(|_| None).collect::<Vec<_>>();
        let mut rows = ids.len();
        // R4-9 direct producers: no record crosses a step (§10.13).
        crate::hop::clear_direct();
        let bounded =
            self.bounded_replay && self.rt.target_prefill && self.chunk > 128 && rows > 128;
        let capture = items.iter().any(|s| s.capture_features);
        let mut features = None;
        self.rt.layer(0)?;
        let t = crate::runtime::phase::start();
        // `WW_SPEC_SAMPLING_DEVICE`: rows whose drawn ids are still on the
        // device are scattered into the embedding's ids there (src/spec_feed.rs).
        let fed = items.iter().any(|s| s.feed.is_some());
        let mut h = if fed {
            let mut offset = 0;
            let mut rows_at = Vec::with_capacity(items.len());
            for s in items.iter() {
                if let Some(slot) = &s.feed {
                    ensure!(slot.rows + 1 == s.rows, "device feed rows do not match the verify span");
                }
                rows_at.push((offset, s.feed.as_ref()));
                offset += s.rows;
            }
            ensure!(offset == rows, "device feed spans do not cover the step's rows");
            residual::embed_fed(&mut self.rt, ids, &crate::model::spec_feed::pairs(rows_at))?
        } else {
            residual::embed(&mut self.rt, ids)?
        };
        let mut mix = residual::initial_mix(&mut self.rt, rows)?;
        // `WW_HC_SIDE_STREAM=1` (decode) / `WW_PROMPT_PEER_WORK=1` (prompt
        // chunks): a fused boundary's side-stream tail reads h and writes
        // mix; join it on every exit before they drop (declared after them,
        // so dropped first). Every other reader of mix / writer of h below
        // joins first (residual entry points, Engram apply, layer-20 move;
        // the bounded-replay slice of h and mix follows a `prepare`).
        let _hc_join = residual::HcJoinGuard;
        // `WW_DECODE_GRAPH=1|2`: resident decode steps keep h and mix in the
        // fixed decode-graph arena so the per-layer segments can replay (see
        // `decode_graph`). `=2` also needs every session on the grouped
        // tensor-core attention path. A runtime `WW_DECODE_GRAPH=0` switches
        // a graph boot's steps to the eager path (`active_mode`); a runtime
        // flag change drops every captured graph (`step_boundary`).
        crate::decode_graph::step_boundary(&mut self.rt);
        let graph_mode = crate::decode_graph::active_mode();
        let graph_bucket = if graph_mode != 0 {
            let eligible = !self.rt.target_prefill
                && !skip_decoder
                && !bounded
                && engram_rows.is_none()
                && !residual::h_bf16(&self.rt)
                && (self.rt.verification || rows == 1)
                && (graph_mode != 2
                    || attention::graph_eligible(items.iter().map(|s| (&*s.cache, s.pos))))
                && moe::decode_graph_eligible(&mut self.rt)?;
            crate::decode_graph::plan_step(rows, eligible)
        } else {
            None
        };
        if let Some(bucket) = graph_bucket {
            use crate::decode_graph::{adopt, Part};
            h = adopt(&mut self.rt, h, Part::H, rows, bucket)?;
            mix = adopt(&mut self.rt, mix, Part::Mix, rows, bucket)?;
        }
        // `=2`: the whole attention and FFN entry of each layer go through
        // `decode_graph::layer` (head graph, eager body, tail graph).
        let graph_layers = graph_bucket.filter(|_| graph_mode == 2);
        if graph_layers.is_some() {
            crate::decode_graph::begin_step(
                &mut self.rt,
                items.iter().map(|s| (s.pos, s.rows)).collect(),
            );
        }
        crate::runtime::phase::add(crate::runtime::phase::EMBED, t);
        let mut gathered: Option<EngramRows> = None;
        // Fused residual path: the previous layer's expand already prepared
        // this layer's attention input (never across an Engram apply, the
        // layer-20 device move or a decoder skip).
        let fuse = residual::fuse_residual();
        let mut prepared: Option<Dev> = None;
        for layer in 0..40 {
            if layer == attention::FIRST_LOCAL_DECODER && skip_decoder && !bounded {
                for s in items.iter_mut() {
                    s.cache.advance_deferred_windows(s.pos, s.rows)?;
                }
                break;
            }
            let stem = format!("layers.{layer}");
            if layer == 20 {
                let t = crate::runtime::phase::start();
                // The move reads mix and h (no-op unless a side tail is pending).
                residual::hc_join()?;
                self.rt.layer(layer)?;
                h = self.rt.move_activation_bf16(h)?;
                mix = self.rt.move_activation(mix)?;
                if let Some(bucket) = graph_bucket {
                    use crate::decode_graph::{adopt, Part};
                    h = adopt(&mut self.rt, h, Part::H, rows, bucket)?;
                    mix = adopt(&mut self.rt, mix, Part::Mix, rows, bucket)?;
                }
                self.rt.debug_sync("layer-20 activation move")?;
                crate::runtime::phase::add(crate::runtime::phase::MOVE20, t);
            }
            if matches!(layer, 1 | 14) {
                if let Some(source) = &engram_rows {
                    let t = crate::runtime::phase::start();
                    gathered = Some(
                        source
                            .recv()
                            .context("prefill Engram worker ended early")??,
                    );
                    crate::runtime::phase::add(crate::runtime::phase::ENGRAM_WAIT, t);
                }
            }
            if let Some(engram) = gathered.take() {
                let t = crate::runtime::phase::start();
                // Writes h (no-op unless a side tail is pending).
                residual::hc_join()?;
                engram.apply(&mut self.rt, &mut h)?;
                self.rt.debug_sync_with(|| format!("engram layer {layer}"))?;
                self.rt.trace_act_with(|| format!("engram layer {layer}"), &h)?;
                crate::runtime::phase::add(crate::runtime::phase::ENGRAM_APPLY, t);
            }
            if capture && layer >= 37 {
                if layer == 37 {
                    features = Some(self.rt.buffer(rows * 3 * DIM)?);
                }
                residual::capture(&self.rt, &h, features.as_mut().unwrap(), layer - 37, rows)?;
            }
            let t = crate::runtime::phase::start();
            let mut x = match prepared.take() {
                Some(x) => x,
                None => residual::prepare(&mut self.rt, &stem, "attn", &h, &mut mix, rows)?,
            };
            crate::runtime::phase::add(crate::runtime::phase::HC_ATTN, t);
            if bounded && layer + 1 == attention::FIRST_LOCAL_DECODER {
                let [s] = &mut *items else {
                    anyhow::bail!("source-only replay expects one prefill");
                };
                let retain = if skip_decoder { 0 } else { 128 };
                attention::write_last_source(&mut self.rt, s.cache, s.pos, s.rows, &x, retain)?;
                if retain == 0 {
                    break;
                }
                let skip = rows - retain;
                let mix_cols = mix.len() / rows;
                let h_row = residual::h_row(&h, rows);
                h = self.rt.slice(&h, skip * h_row, retain * h_row)?;
                mix = self.rt.slice(&mix, skip * mix_cols, retain * mix_cols)?;
                x = self.rt.slice(&x, skip * DIM, retain * DIM)?;
                s.pos += skip;
                s.rows = retain;
                rows = retain;
            }
            moe::lookahead_route(&mut self.rt, layer, &x, rows)?;
            moe::prefetch_start(&mut self.rt, layer, &x, rows)?;
            let t = crate::runtime::phase::start();
            // `=2`: attention and the FFN entry in one call; its result is the
            // FFN input (`staged`) and there is no separate attention output.
            let mut staged = None;
            let y = if let Some(bucket) = graph_layers {
                let mut spans = items
                    .iter_mut()
                    .zip(errors.iter_mut())
                    .map(|(s, error)| attention::Span {
                        state: s.cache,
                        pos: s.pos,
                        rows: s.rows,
                        error,
                    })
                    .collect::<Vec<_>>();
                staged = crate::decode_graph::layer(
                    &mut self.rt,
                    layer,
                    &mut spans,
                    &x,
                    &mut h,
                    &mut mix,
                    rows,
                    bucket,
                )?;
                drop(spans);
                // One session: `attend` (`attention::forward_dev`) fails the
                // whole call on a session error.
                if let [Some(_)] = &mut errors[..] {
                    return Err(errors[0].take().unwrap());
                }
                None
            } else {
                let _r = crate::runtime::phase::range(c"attention");
                Some(self.rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Attention, |rt| {
                    attend(rt, items, &mut errors, layer, &x)
                })?)
            };
            moe::prefetch_issue(&mut self.rt, layer)?;
            crate::runtime::phase::add(crate::runtime::phase::ATTENTION, t);
            self.rt
                .debug_sync_with(|| format!("attention layer {layer} rows {rows}"))?;
            if let Some(y) = &y {
                self.rt.trace_act_with(|| format!("attention layer {layer}"), y)?;
            }
            if errors.iter().all(Option::is_some) {
                return Ok(errors.into_iter().map(|e| Err(e.unwrap())).collect());
            }
            let t = crate::runtime::phase::start();
            let mut fused_ffn = None;
            // `WW_HOP_FUSION_STAGING=direct` (§10.13): the FFN-input kernel
            // (the last writer of `x`) also stores it into the peer's staging
            // landing; `moe::forward` of this layer takes the record.
            let mut ffn_remote = false;
            if graph_layers.is_some() {
                drop(x);
                fused_ffn = Some(staged.take().context("decode graph layer returned no FFN input")?);
            } else if let Some(bucket) = graph_bucket {
                let y = y.context("missing attention output")?;
                // Expand, FFN prepare, router and shared expert: replayed or
                // run eagerly over the bucket rows; MoE picks up the results.
                drop(x);
                fused_ffn = Some(crate::decode_graph::ffn_entry(
                    &mut self.rt,
                    layer,
                    &mut h,
                    y,
                    &mut mix,
                    rows,
                    bucket,
                )?);
            } else if fuse {
                let y = y.context("missing attention output")?;
                let remote = moe::staging_x_target(&mut self.rt, rows)?;
                fused_ffn = Some(residual::expand_prepare_to(
                    &mut self.rt,
                    &stem,
                    "ffn",
                    &mut h,
                    &y,
                    &mut mix,
                    rows,
                    remote,
                )?);
                ffn_remote = !remote.is_null();
                drop((x, y));
            } else {
                let y = y.context("missing attention output")?;
                residual::expand(&self.rt, &mut h, &y, &mix, rows)?;
                drop((x, y));
            }
            crate::runtime::phase::add(crate::runtime::phase::EXPAND, t);
            let t = crate::runtime::phase::start();
            if engram_rows.is_none() && matches!(layer, 0 | 13) {
                for s in items.iter() {
                    let next = match &s.feed {
                        // `WW_SPEC_SAMPLING_DEVICE`: the first point the host
                        // needs the drawn tokens (layer 0, after its attention
                        // was issued): wait for their read-back here and hash
                        // the history with them in place.
                        Some(slot) => {
                            ensure!(s.cache.tree().is_none(), "a device-fed round cannot be a tree round");
                            let tokens = slot.pending.feed_tokens(slot.index, slot.rows)?;
                            let (window, at) =
                                crate::model::spec_feed::engram_window(s.ids, s.pos, s.rows, &tokens)?;
                            self.engram.gather(&self.rt.weights, layer + 1, &window, at, s.rows)?
                        }
                        // `WW_TREE_LOWCONF`: a tree row's n-gram is its own path.
                        None => self.engram.gather_tree(
                            &self.rt.weights,
                            layer + 1,
                            s.ids,
                            s.pos,
                            s.rows,
                            s.cache.tree(),
                        )?,
                    };
                    if let Some(all) = &mut gathered {
                        all.append(next);
                    } else {
                        gathered = Some(next);
                    }
                }
            }
            crate::runtime::phase::add(crate::runtime::phase::ENGRAM, t);
            let t = crate::runtime::phase::start();
            let x = match fused_ffn.take() {
                Some(x) => x,
                None => {
                    let remote = moe::staging_x_target(&mut self.rt, rows)?;
                    ffn_remote = !remote.is_null();
                    residual::prepare_to(&mut self.rt, &stem, "ffn", &h, &mut mix, rows, remote)?
                }
            };
            moe::note_staging_x(&self.rt, layer, &x, rows, ffn_remote);
            crate::runtime::phase::add(crate::runtime::phase::RESIDUAL, t);
            let next = layer + 1;
            let next_breaks = next == attention::FIRST_LOCAL_DECODER && skip_decoder && !bounded;
            let fuse_next = fuse
                && next < 40
                && !next_breaks
                && next != 20
                && !(matches!(next, 1 | 14) && (engram_rows.is_some() || gathered.is_some()));
            let defer = fuse_next && moe::defer_finish() && residual::h_bf16(&self.rt);
            let t = crate::runtime::phase::start();
            // Declare the output first: on every exit, cancel unsubmitted
            // slices before y can drop and its address can be recycled.
            let y;
            let finish = defer.then(|| moe::DeferredFinishGuard::arm(self.rt.device));
            self.rt.moe_y_b16 = fuse_next
                && residual::h_bf16(&self.rt)
                && crate::runtime::y_bf16();
            let result = {
                let _r = crate::runtime::phase::range(c"moe");
                self.rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Moe, |rt| {
                    moe::forward_dev(rt, layer, &x, rows)
                })
            };
            if let Some(guard) = &finish {
                guard.disarm();
            }
            self.rt.moe_y_b16 = false;
            y = result?;
            crate::runtime::phase::add(crate::runtime::phase::MOE, t);
            if crate::runtime::act_trace_on() || crate::runtime::debug_sync_on() {
                moe::flush_deferred_finish(&self.rt)?;
            }
            self.rt
                .debug_sync_with(|| format!("moe layer {layer} rows {rows}"))?;
            self.rt.trace_act_with(|| format!("moe layer {layer}"), &y)?;
            let t = crate::runtime::phase::start();
            if fuse_next {
                prepared = Some(residual::expand_prepare(
                    &mut self.rt,
                    &format!("layers.{next}"),
                    "attn",
                    &mut h,
                    &y,
                    &mut mix,
                    rows,
                )?);
                if defer {
                    moe::flush_deferred_finish(&self.rt)?;
                }
            } else {
                residual::expand(&self.rt, &mut h, &y, &mix, rows)?;
            }
            crate::runtime::phase::add(crate::runtime::phase::EXPAND, t);
            self.rt.trace_act_with(|| format!("residual layer {layer}"), &h)?;
        }
        let tail_timer = crate::runtime::phase::start();

        for (s, error) in items.iter_mut().zip(&errors) {
            if error.is_some() {
                s.logit_rows = 0;
                s.capture_features = false;
            }
        }
        let logits_to_return: usize = items.iter().map(|s| s.logit_rows).sum();
        // Decode uses one joint vocabulary projection. Single-stream prefill
        // needs only the last row. Discontinuous row ranges can occur on a
        // final chunk from more than one prompt.
        let mut logits = None;
        if logits_to_return > 0 {
            let inputs = if logits_to_return == rows || items.len() == 1 {
                residual::readout(
                    &mut self.rt,
                    &h,
                    &mut mix,
                    "norm.weight",
                    rows - logits_to_return,
                    logits_to_return,
                )?
            } else {
                let mut selected = self.rt.buffer(logits_to_return * DIM)?;
                let (mut end, mut dst) = (0, 0);
                for s in items.iter() {
                    end += s.rows;
                    if s.logit_rows == 0 {
                        continue;
                    }
                    let input = residual::readout(
                        &mut self.rt,
                        &h,
                        &mut mix,
                        "norm.weight",
                        end - s.logit_rows,
                        s.logit_rows,
                    )?;
                    self.rt.copy_into(&mut selected, dst, &input)?;
                    dst += input.len();
                }
                selected
            };
            logits = Some(
                self.rt.head_logits(&inputs, logits_to_return)?,
            );
        }
        crate::runtime::phase::add(crate::runtime::phase::TAIL, tail_timer);
        if items.len() == 1 {
            PEAK_BATCH.fetch_max(1, Ordering::Relaxed);
            return Ok(vec![Ok(Target { logits, features })]);
        }
        let mut targets = Vec::with_capacity(items.len());
        let mut feature_offset = 0;
        let mut logit_offset = 0;
        for (s, error) in items.iter().zip(errors) {
            let feature_len = s.rows * 3 * DIM;
            let logit_len = s.logit_rows * 129280;
            if let Some(e) = error {
                targets.push(Err(e));
                feature_offset += feature_len;
                continue;
            }
            targets.push(Ok(Target {
                logits: if logit_len > 0 {
                    Some(self.rt.slice_logits(
                        logits.as_ref().unwrap(),
                        logit_offset / 129280,
                        s.logit_rows,
                    )?)
                } else {
                    None
                },
                features: if s.capture_features {
                    Some(
                        self.rt
                            .slice(features.as_ref().unwrap(), feature_offset, feature_len)?,
                    )
                } else {
                    None
                },
            }));
            feature_offset += feature_len;
            logit_offset += logit_len;
        }
        let completed = targets.iter().filter(|r| r.is_ok()).count();
        PEAK_BATCH.fetch_max(completed, Ordering::Relaxed);
        if completed == 6 {
            SIX_PASSES.fetch_add(1, Ordering::Relaxed);
        }
        if completed > 1 {
            MULTI_PASSES.fetch_add(1, Ordering::Relaxed);
        }
        Ok(targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::AttentionState;

    #[test]
    fn target_input_checks_engram_history_and_token_bounds() {
        let mut cache = AttentionState::default();
        let mut item = ForwardItem {
            home: None,
            cache: &mut cache,
            ids: &[129280, 10, 20, 30, 40],
            pos: 4,
            rows: 1,
            logit_rows: 1,
            capture_features: false,
            feed: None,
        };
        assert_eq!(history(&item).unwrap(), [40]);
        item.pos = 3;
        assert!(history(&item).is_err());
        item.pos = usize::MAX;
        assert!(history(&item).is_err());
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_mixed_requests_finish_around_an_invalid_kv_session() -> Result<()> {
        use std::path::PathBuf;
        use tokenizers::Tokenizer;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut model = Model::open(&pack, &tok, [0, 1], 128, 16)?;
        let inputs = [vec![123, 221, 222], vec![17, 1234], vec![44, 55, 66, 77]];
        // The reference is the same three-session batch with every session valid, after one discarded request
        // (session pack-1214-inv, benchmarks/reports/session-pack-1214-inv-20261215.md): on this test's env the
        // decode rows depend on the batch size (not on the production decode path), and with WW_FUSE_RESIDUAL=1 the
        // first forward after Model::open differs from later ones (the server's boot warm-up absorbs it). Solo
        // references made the result depend on both on the 1214 weights.
        model.generate(&[9, 10, 11], 2, 0., |_| true)?;
        let mut valid = inputs
            .iter()
            .map(|ids| model.start_request(ids.clone(), 2, 0.))
            .collect::<Result<Vec<_>>>()?;
        let mut reference = vec![Vec::new(); valid.len()];
        for _ in 0..2 {
            for (ids, step) in reference
                .iter_mut()
                .zip(model.step_batch(&mut valid.iter_mut().collect::<Vec<_>>()))
            {
                ids.extend(step?.tokens);
            }
        }
        let expected = [reference[0].clone(), reference[2].clone()];

        let mut sessions = inputs
            .into_iter()
            .map(|ids| model.start_request(ids, 2, 0.))
            .collect::<Result<Vec<_>>>()?;
        let mut delivered = vec![Vec::new(); sessions.len()];
        for (ids, step) in delivered
            .iter_mut()
            .zip(model.step_batch(&mut sessions.iter_mut().collect::<Vec<_>>()))
        {
            let step = step?;
            ensure!(!step.finished, "test prompt emitted EOS before decode");
            ids.extend(step.tokens);
        }

        sessions[1].cache = AttentionState::default();
        let second = model.step_batch(&mut sessions.iter_mut().collect::<Vec<_>>());
        for (i, step) in second.into_iter().enumerate() {
            if i == 1 {
                assert!(attention::request_local(
                    &step.err().context("lost invalid KV fault")?
                ));
            } else {
                let step = step?;
                assert!(step.finished);
                delivered[i].extend(step.tokens);
            }
        }
        assert_eq!(delivered[0], expected[0]);
        assert_eq!(delivered[2], expected[1]);
        Ok(())
    }

    /// `WW_PREFILL_COPY_HIDE` model identity (A/B/A on one model): the same
    /// 3 x 12288 + 77-token prompt with the flag forced off, on, off must give
    /// the same greedy tokens and the same KV snapshot at every prefix
    /// checkpoint (target and DSpark state), and the on arm must actually have
    /// taken the three moved copies (counters). Each arm uses a fresh RAM
    /// prefix cache and must start at position 0 (no restore). Run with the
    /// production flag set (head-parallel prompt attention, early staging,
    /// stream tracking), no disk prefix directory (GPU agent):
    /// set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_prefill_copy_hide_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_prefill_copy_hide_matches() -> Result<()> {
        use crate::prefix::PrefixCache;
        use std::path::PathBuf;
        use tokenizers::Tokenizer;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        ensure!(
            crate::env::var_os("WW_PREFIX_DIR").is_none(),
            "unset WW_PREFIX_DIR: a disk prefix would let the later arms restore"
        );
        let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let chunk = 12288;
        let mut model = Model::open(&pack, &tok, [0, 1], 65536, chunk)?;
        let text: String = (0..9000)
            .map(|i| format!("fn mix_{i}(x: u64) -> u64 {{ (x ^ {}) .rotate_left({}) }}\n", i * 2654435761u64 % 65521, i % 61))
            .collect();
        let prompt = tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let len = 3 * chunk + 77;
        ensure!(prompt.get_ids().len() >= len, "test prompt too short");
        let ids = prompt.get_ids()[..len].to_vec();
        let counters = crate::copy_hide::raw_stats;
        let mut arm = |on: bool| -> Result<(Vec<u32>, Vec<(usize, Vec<u8>, Vec<u8>)>)> {
            crate::copy_hide::force(Some(on));
            let fresh = PrefixCache::new(&pack, chunk, 65536)?;
            drop(std::mem::replace(&mut model.prefix, fresh));
            let mut session = model.start_request(ids.clone(), 16, 0.)?;
            ensure!(session.pos == 0, "arm restored from a prefix cache");
            let (mut tokens, mut snapshots) = (Vec::new(), Vec::new());
            while !session.finished {
                let step = model.step_batch(&mut [&mut session]).pop().unwrap()?;
                tokens.extend(step.tokens);
                let pos = session.pos;
                if session.points.contains(&pos) && !snapshots.iter().any(|(p, _, _)| *p == pos) {
                    let draft = match session.draft.as_ref() {
                        Some(d) if d.ready(pos) => d.snapshot(&mut model.rt, pos)?,
                        _ => Vec::new(),
                    };
                    snapshots.push((pos, session.cache.encode_snapshot(pos)?, draft));
                }
            }
            Ok((tokens, snapshots))
        };
        let c0 = counters();
        let a = arm(false);
        let c1 = counters();
        let b = arm(true);
        let c2 = counters();
        let c = arm(false);
        let c3 = counters();
        crate::copy_hide::force(None);
        let (a, b, c) = (a?, b?, c?);
        ensure!(a.0 == c.0 && a.1 == c.1, "the two off arms differ: the harness is not deterministic");
        ensure!(!a.1.is_empty(), "no prefix checkpoint was compared");
        ensure!(a.0 == b.0, "tokens differ with WW_PREFILL_COPY_HIDE=1: {:?} vs {:?}", a.0, b.0);
        for ((pa, ta, da), (pb, tb, db)) in a.1.iter().zip(&b.1) {
            ensure!(pa == pb && ta == tb, "KV snapshot differs at {pa}");
            ensure!(da == db, "DSpark snapshot differs at {pa}");
        }
        ensure!(a.1.len() == b.1.len(), "checkpoint count differs");
        // Off arms leave the counters alone; the on arm took every moved copy.
        let delta = |x: &crate::copy_hide::Stats, y: &crate::copy_hide::Stats| {
            [
                y.prefill_copy_hide_x_stages - x.prefill_copy_hide_x_stages,
                y.prefill_copy_hide_mirrors - x.prefill_copy_hide_mirrors,
                y.prefill_copy_hide_picks_skipped - x.prefill_copy_hide_picks_skipped,
                y.prefill_copy_hide_handoffs - x.prefill_copy_hide_handoffs,
            ]
        };
        ensure!(delta(&c0, &c1) == [0; 4] && delta(&c2, &c3) == [0; 4], "an off arm counted hidden copies");
        let on = delta(&c1, &c2);
        eprintln!("copy hide on arm: x stages {}, mirrors {}, picks skipped {}, hand-offs {}; checkpoints {}",
            on[0], on[1], on[2], on[3], b.1.len());
        ensure!(on.iter().all(|&n| n > 0), "the on arm did not take every moved copy: {on:?} (production flags set?)");
        Ok(())
    }

    /// docs/notes/prompt-owner-rebalance-2026-12-08.md: A/B identity of the three
    /// prompt flags on one model (weights), production flags (fused residual,
    /// BF16 streams, TP dense with the BF16 wire, overlapped Engram, stream
    /// tracking), no disk prefix directory. A 3 x 12288 + 77-token prompt runs
    /// with every flag off, each flag alone, all three, and off again: the
    /// greedy tokens, the KV + DSpark snapshots at every prefix checkpoint and
    /// the RAM prefix tier (keys, LRU order and bytes: the asynchronous store
    /// must publish exactly what the synchronous store wrote) must be
    /// identical, the two off arms must agree, and each on arm must have taken
    /// its path (counters). Run (GPU agent):
    /// set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_prompt_rebalance_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_prompt_rebalance_matches() -> Result<()> {
        use crate::prefix::PrefixCache;
        use crate::prompt_rebalance::{force, raw_stats, Flag, Stats};
        use std::path::PathBuf;
        use tokenizers::Tokenizer;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        ensure!(
            crate::env::var_os("WW_PREFIX_DIR").is_none(),
            "unset WW_PREFIX_DIR: a disk prefix would let the later arms restore"
        );
        let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let chunk = 12288;
        let mut model = Model::open(&pack, &tok, [0, 1], 65536, chunk)?;
        let text: String = (0..9000)
            .map(|i| format!("fn mix_{i}(x: u64) -> u64 {{ (x ^ {}) .rotate_left({}) }}\n", i * 2654435761u64 % 65521, i % 61))
            .collect();
        let prompt = tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let len = 3 * chunk + 77;
        ensure!(prompt.get_ids().len() >= len, "test prompt too short");
        let ids = prompt.get_ids()[..len].to_vec();
        type Arm = (Vec<u32>, Vec<(usize, Vec<u8>, Vec<u8>)>, Vec<([u8; 32], Vec<u8>)>);
        let mut arm = |on: [bool; 3]| -> Result<Arm> {
            for (flag, on) in Flag::ALL.into_iter().zip(on) {
                force(flag, Some(on));
            }
            let fresh = PrefixCache::new(&pack, chunk, 65536)?;
            drop(std::mem::replace(&mut model.prefix, fresh));
            let mut session = model.start_request(ids.clone(), 16, 0.)?;
            ensure!(session.pos == 0, "arm restored from a prefix cache");
            let (mut tokens, mut snapshots) = (Vec::new(), Vec::new());
            while !session.finished {
                let step = model.step_batch(&mut [&mut session]).pop().unwrap()?;
                tokens.extend(step.tokens);
                let pos = session.pos;
                if session.points.contains(&pos) && !snapshots.iter().any(|(p, _, _)| *p == pos) {
                    let draft = match session.draft.as_ref() {
                        Some(d) if d.ready(pos) => d.snapshot(&mut model.rt, pos)?,
                        _ => Vec::new(),
                    };
                    snapshots.push((pos, session.cache.encode_snapshot(pos)?, draft));
                }
            }
            model.finish_store_copies();
            Ok((tokens, snapshots, model.prefix.ram_entries()))
        };
        let delta = |x: &Stats, y: &Stats| {
            [
                y.prompt_hc_side_tails - x.prompt_hc_side_tails,
                y.prefix_store_async - x.prefix_store_async,
                y.engram_return_sliced - x.engram_return_sliced,
                y.prefix_store_landed - x.prefix_store_landed,
                y.prefix_store_failed - x.prefix_store_failed,
                y.prefix_store_sync_fallback - x.prefix_store_sync_fallback,
            ]
        };
        let plan: [(&str, [bool; 3]); 6] = [
            ("C", [false; 3]),
            ("X1 peer work", [true, false, false]),
            ("X2 async store", [false, true, false]),
            ("X3 engram sliced", [false, false, true]),
            ("X all", [true; 3]),
            ("C again", [false; 3]),
        ];
        let mut results = Vec::new();
        for (name, on) in plan {
            let before = raw_stats();
            let result = arm(on);
            let counted = delta(&before, &raw_stats());
            results.push((name, on, result, counted));
        }
        for flag in Flag::ALL {
            force(flag, None);
        }
        let mut arms = Vec::new();
        for (name, on, result, counted) in results {
            arms.push((name, on, result.with_context(|| format!("arm {name}"))?, counted));
        }
        let reference = &arms[0].2;
        ensure!(!reference.1.is_empty(), "no prefix checkpoint was compared");
        ensure!(!reference.2.is_empty(), "the RAM prefix tier stayed empty");
        ensure!(arms[5].2 == *reference, "the two off arms differ: the harness is not deterministic");
        for (name, on, got, counted) in &arms {
            ensure!(got.0 == reference.0, "{name}: tokens differ: {:?} vs {:?}", got.0, reference.0);
            ensure!(got.1.len() == reference.1.len(), "{name}: checkpoint count differs");
            for ((pa, ta, da), (pb, tb, db)) in reference.1.iter().zip(&got.1) {
                ensure!(pa == pb && ta == tb, "{name}: KV snapshot differs at {pa}");
                ensure!(da == db, "{name}: DSpark snapshot differs at {pa}");
            }
            ensure!(got.2 == reference.2, "{name}: RAM prefix tier differs (keys, order or bytes)");
            eprintln!(
                "{name}: hc side tails {}, async stores {} (landed {}, failed {}, sync fallback {}), engram sliced {}; checkpoints {}, tier entries {}",
                counted[0], counted[1], counted[3], counted[4], counted[5], counted[2], got.1.len(), got.2.len()
            );
            ensure!((counted[0] > 0) == on[0], "{name}: prompt HC side tails {}", counted[0]);
            ensure!((counted[1] > 0) == on[1], "{name}: async stores {}", counted[1]);
            ensure!((counted[2] > 0) == on[2], "{name}: sliced Engram returns {}", counted[2]);
            ensure!(counted[3] == counted[1] && counted[4] == 0, "{name}: async stores not all published");
        }
        Ok(())
    }
}

