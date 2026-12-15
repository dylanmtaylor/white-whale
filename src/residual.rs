use super::DIM;
use crate::runtime::{Dev, Runtime};
use anyhow::{bail, ensure, Result};
use std::ffi::{c_char, c_int, c_void, CStr};

const CONTROLS: usize = 24;

pub(crate) fn fast_rms() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::var_os("WW_FAST_RMS").is_some_and(|v| v == "1"))
}

extern "C" {
    fn ds_hc_prepare_to(
        device: c_int,
        h: *const f32,
        mix: *mut f32,
        projection: *const f32,
        scale: *const f32,
        base: *const f32,
        norm: *const f32,
        out: *mut f32,
        batch: c_int,
        fast: c_int,
        remote: *mut f32,
    ) -> c_int;
    fn ds_hc_expand(
        device: c_int,
        h: *mut f32,
        x: *const f32,
        mix: *const f32,
        batch: c_int,
    ) -> c_int;
    fn ds_hc_expand_prepare_to(
        device: c_int,
        h: *mut f32,
        x: *const f32,
        mix: *const f32,
        norm: *const f32,
        out: *mut f32,
        h_inv: *mut f32,
        batch: c_int,
        fast: c_int,
        remote: *mut f32,
    ) -> c_int;
    fn ds_hc_mix_update(
        device: c_int,
        mix: *mut f32,
        projection: *const f32,
        h_inv: *const f32,
        scale: *const f32,
        base: *const f32,
        batch: c_int,
    ) -> c_int;
    // `WW_DECODE_FUSE=entry`: the mix update as the tail of the coming HC
    // projection's split sum; 1 = registered.
    fn ds_hc_mix_tail(
        device: c_int,
        mix: *mut f32,
        h_inv: *const f32,
        scale: *const f32,
        base: *const f32,
        batch: c_int,
    ) -> c_int;
    fn ds_hc_side_begin(device: c_int) -> c_int;
    fn ds_hc_side_end(device: c_int) -> c_int;
    fn ds_hc_side_join(device: c_int) -> c_int;
    fn ds_hc_side_drain(device: c_int) -> c_int;
    fn ds_hc_final(
        device: c_int,
        h: *const f32,
        mix: *mut f32,
        norm: *const f32,
        out: *mut f32,
        start: c_int,
        rows: c_int,
        fast: c_int,
    ) -> c_int;
    fn ds_hc_capture(
        device: c_int,
        h: *const f32,
        features: *mut f32,
        slot: c_int,
        batch: c_int,
    ) -> c_int;
    fn ds_hc_broadcast(device: c_int, embeddings: *const f32, h: *mut f32, batch: c_int) -> c_int;
    fn ds_hc_proj_parts_floats(batch: c_int) -> usize;
    fn ds_hc_proj_b(device: c_int, h: *const c_void, w: *const f32, parts: *mut f32, out: *mut f32, batch: c_int) -> c_int;
    fn ds_hc_prepare_b_to(
        device: c_int,
        h: *const c_void,
        mix: *mut f32,
        projection: *const f32,
        scale: *const f32,
        base: *const f32,
        norm: *const f32,
        out: *mut f32,
        batch: c_int,
        fast: c_int,
        remote: *mut f32,
    ) -> c_int;
    fn ds_hc_expand_b(device: c_int, h: *mut c_void, x: *const f32, mix: *const f32, batch: c_int) -> c_int;
    fn ds_hc_expand_prepare_b_to(
        device: c_int,
        h: *mut c_void,
        x: *const f32,
        mix: *const f32,
        norm: *const f32,
        out: *mut f32,
        h_inv: *mut f32,
        batch: c_int,
        fast: c_int,
        y_bf16: c_int,
        remote: *mut f32,
    ) -> c_int;
    fn ds_hc_final_b(
        device: c_int,
        h: *const c_void,
        mix: *mut f32,
        norm: *const f32,
        out: *mut f32,
        start: c_int,
        rows: c_int,
        fast: c_int,
    ) -> c_int;
    fn ds_hc_capture_b(device: c_int, h: *const c_void, features: *mut f32, slot: c_int, batch: c_int) -> c_int;
    fn ds_hc_gather_embed_b(device: c_int, table: *const c_void, ids: *const u32, h: *mut c_void, batch: c_int) -> c_int;
    fn ds_hc_broadcast_b(device: c_int, embeddings: *const f32, h: *mut c_void, batch: c_int) -> c_int;
    fn ds_embed_table(src: *const u8, bytes: usize, out: *mut *const std::ffi::c_void) -> c_int;
    fn ds_hc_gather_embed(
        device: c_int,
        table: *const std::ffi::c_void,
        ids: *const u32,
        h: *mut f32,
        batch: c_int,
    ) -> c_int;
    fn cudaGetErrorString(code: c_int) -> *const c_char;
    fn ds_spec_feed_scatter(
        dst_device: c_int,
        ids_bits: *mut u32,
        landing: *mut f32,
        src_device: c_int,
        src: *const f32,
        src_n: c_int,
        dst: *const c_int,
        from: *const c_int,
        count: c_int,
        vocab: c_int,
        fence: *mut c_int,
    ) -> c_int;
}

fn checked(code: c_int, op: &str) -> Result<()> {
    if code != 0 {
        let error = unsafe { CStr::from_ptr(cudaGetErrorString(code)) }.to_string_lossy();
        bail!("{op}: {error}");
    }
    Ok(())
}

/// `WW_GPU_EMBED=1`: gather token embeddings on the device from a pinned copy
/// of the BF16 table instead of converting and uploading rows on the host.
pub(crate) fn gpu_embed() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::var("WW_GPU_EMBED").as_deref() == Ok("1"))
}

// One process-wide pinned table (1.3 GiB); both GPUs read it over PCIe.
static EMBED_TABLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn embed_table(rt: &Runtime) -> Result<*const std::ffi::c_void> {
    if let Some(&p) = EMBED_TABLE.get() {
        return Ok(p as *const std::ffi::c_void);
    }
    let e = rt.weights.tensor("embed.weight")?;
    let started = std::time::Instant::now();
    let mut out: *const std::ffi::c_void = std::ptr::null();
    checked(
        unsafe { ds_embed_table(e.data.as_ptr(), e.data.len(), &mut out) },
        "pin token embedding table",
    )?;
    eprintln!(
        "embedding table pinned: {:.2} GiB in {:.1} s",
        e.data.len() as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    let _ = EMBED_TABLE.set(out as usize);
    Ok(out)
}

/// Pin the embedding table at startup when the device gather is enabled.
pub(crate) fn warm_embed_table(rt: &Runtime) -> Result<()> {
    if gpu_embed() {
        embed_table(rt)?;
    }
    Ok(())
}

/// `WW_H_BF16=1`: prompt chunks keep the four residual streams in BF16
/// (they are BF16-exact; half the bytes for every pass over them). The
/// hyper-connection projection then runs a custom FP32-accumulating kernel
/// instead of the fp32 cuBLAS GEMM (a separate output class).
pub(crate) fn h_bf16(rt: &Runtime) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_H_BF16").as_deref() == Ok("1")) && rt.target_prefill
}

/// Streams stored as BF16 occupy half the f32 slots of `batch * 4 * DIM`.
fn is_b16(h: &Dev, batch: usize) -> bool {
    h.len() * 2 == batch * 4 * DIM
}

/// Elements of `Dev` storage per token of the streams.
pub(crate) fn h_row(h: &Dev, batch: usize) -> usize {
    h.len() / batch
}

fn projection(rt: &mut Runtime, stem: &str, branch: &str, h: &Dev, batch: usize) -> Result<Dev> {
    Ok(projection_parts(rt, stem, branch, h, batch)?.0)
}

/// `projection` that also returns the BF16 path's split-sum scratch (`parts`),
/// which a side-stream tail must keep alive until its join (the projection
/// kernels read and write it on the side stream). FP32 streams: `None`.
fn projection_parts(rt: &mut Runtime, stem: &str, branch: &str, h: &Dev, batch: usize) -> Result<(Dev, Option<Dev>)> {
    if !is_b16(h, batch) {
        return Ok((rt.linear_dev(&format!("{stem}.hc_{branch}_fn"), h, batch, 1)?, None));
    }
    let w = rt.vector_ptr(&format!("{stem}.hc_{branch}_fn"), CONTROLS * 4 * DIM)?;
    let mut parts = rt.buffer(unsafe { ds_hc_proj_parts_floats(batch.try_into()?) })?;
    let mut out = rt.buffer(batch * CONTROLS)?;
    checked(
        unsafe {
            ds_hc_proj_b(
                rt.device,
                h.as_ptr().cast(),
                w,
                parts.as_mut_ptr(),
                out.as_mut_ptr(),
                batch.try_into()?,
            )
        },
        "BF16 hyper-connection projection",
    )?;
    Ok((out, Some(parts)))
}

/// `WW_SPEC_SAMPLING_DEVICE` (src/spec_feed.rs): `embed` on the device
/// gather path (`WW_GPU_EMBED=1`, FP32 streams) with some rows' ids taken
/// from sampled draws still on the device. `ids` holds placeholders at those
/// rows; per draw buffer, `feed` lists (buffer, destination rows, source
/// floats) (`spec_feed::pairs`). The host ids go up as in `embed`, then one
/// scatter per buffer overwrites the fed rows on this device's stream (after
/// waiting for the drafter's stream), then the same gather runs: the rows are
/// embedded from exactly the ids the read-back would have delivered.
pub(crate) fn embed_fed(
    rt: &mut Runtime,
    ids: &[u32],
    feed: &[(std::sync::Arc<crate::model::spec_feed::Pending>, Vec<i32>, Vec<i32>)],
) -> Result<Dev> {
    let e = rt.weights.tensor("embed.weight")?;
    ensure!(
        e.dtype == "BF16" && e.shape == [129280, DIM],
        "invalid token embedding"
    );
    ensure!(gpu_embed() && !h_bf16(rt), "the device feed needs the FP32 device embedding gather");
    for &id in ids {
        ensure!((id as usize) < e.shape[0], "invalid embedding token {id}");
    }
    let table = embed_table(rt)?;
    let bits: Vec<f32> = ids.iter().map(|&id| f32::from_bits(id)).collect();
    let mut ids_dev = rt.to_device(&bits)?;
    for (pending, dst, from) in feed {
        ensure!(
            dst.len() == from.len()
                && !dst.is_empty()
                && dst.len() <= crate::model::spec_feed::MAX_PAIRS
                && dst.iter().all(|&d| (d as usize) < ids.len()),
            "invalid device feed rows"
        );
        let src = pending.ids();
        let mut landing = if src.device() != rt.device { Some(rt.pooled_buffer(src.len())?) } else { None };
        let landing_ptr = landing.as_mut().map_or(std::ptr::null_mut(), |l| l.as_mut_ptr());
        let mut fence = -1;
        checked(
            unsafe {
                ds_spec_feed_scatter(
                    rt.device,
                    ids_dev.as_mut_ptr().cast(),
                    landing_ptr,
                    src.device(),
                    src.as_ptr(),
                    src.len().try_into()?,
                    dst.as_ptr(),
                    from.as_ptr(),
                    dst.len().try_into()?,
                    129280,
                    &mut fence,
                )
            },
            "scatter device-fed draft ids",
        )?;
        pending.note_fence(rt.device, fence);
        // `landing` drops here: a stream-ordered free on this device, after
        // the copy and the scatter that use it.
    }
    let mut h = rt.buffer(ids.len() * 4 * DIM)?;
    checked(
        unsafe {
            ds_hc_gather_embed(
                rt.device,
                table,
                ids_dev.as_ptr().cast(),
                h.as_mut_ptr(),
                ids.len().try_into()?,
            )
        },
        "gather token embeddings",
    )?;
    Ok(h)
}

pub(crate) fn embed(rt: &mut Runtime, ids: &[u32]) -> Result<Dev> {
    let e = rt.weights.tensor("embed.weight")?;
    ensure!(
        e.dtype == "BF16" && e.shape == [129280, DIM],
        "invalid token embedding"
    );
    if gpu_embed() {
        for &id in ids {
            ensure!((id as usize) < e.shape[0], "invalid embedding token {id}");
        }
        let table = embed_table(rt)?;
        // Token ids travel as raw 32-bit patterns through the f32 upload path.
        let bits: Vec<f32> = ids.iter().map(|&id| f32::from_bits(id)).collect();
        let ids_dev = rt.to_device(&bits)?;
        if h_bf16(rt) {
            let mut h = rt.buffer(ids.len() * 2 * DIM)?;
            checked(
                unsafe {
                    ds_hc_gather_embed_b(
                        rt.device,
                        table,
                        ids_dev.as_ptr().cast(),
                        h.as_mut_ptr().cast(),
                        ids.len().try_into()?,
                    )
                },
                "gather token embeddings",
            )?;
            return Ok(h);
        }
        let mut h = rt.buffer(ids.len() * 4 * DIM)?;
        checked(
            unsafe {
                ds_hc_gather_embed(
                    rt.device,
                    table,
                    ids_dev.as_ptr().cast(),
                    h.as_mut_ptr(),
                    ids.len().try_into()?,
                )
            },
            "gather token embeddings",
        )?;
        return Ok(h);
    }
    let mut values = Vec::with_capacity(ids.len() * DIM);
    for &id in ids {
        ensure!((id as usize) < e.shape[0], "invalid embedding token {id}");
        let start = id as usize * 2 * DIM;
        values.extend(
            e.data[start..start + 2 * DIM]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| half::bf16::from_le_bytes(*v).to_f32()),
        );
    }
    let embedding = rt.to_device(&values)?;
    if h_bf16(rt) {
        let mut h = rt.buffer(ids.len() * 2 * DIM)?;
        checked(
            unsafe {
                ds_hc_broadcast_b(
                    rt.device,
                    embedding.as_ptr(),
                    h.as_mut_ptr().cast(),
                    ids.len().try_into()?,
                )
            },
            "broadcast token embeddings",
        )?;
        return Ok(h);
    }
    let mut h = rt.buffer(ids.len() * 4 * DIM)?;
    checked(
        unsafe {
            ds_hc_broadcast(
                rt.device,
                embedding.as_ptr(),
                h.as_mut_ptr(),
                ids.len().try_into()?,
            )
        },
        "broadcast token embeddings",
    )?;
    Ok(h)
}

pub(super) fn capture(
    rt: &Runtime,
    h: &Dev,
    features: &mut Dev,
    slot: usize,
    batch: usize,
) -> Result<()> {
    ensure!(
        slot < 3
            && (h.len() == batch * 4 * DIM || is_b16(h, batch))
            && features.len() == batch * 3 * DIM,
        "invalid DSpark capture"
    );
    if is_b16(h, batch) {
        return checked(
            unsafe {
                ds_hc_capture_b(
                    rt.device,
                    h.as_ptr().cast(),
                    features.as_mut_ptr(),
                    slot.try_into()?,
                    batch.try_into()?,
                )
            },
            "capture DSpark target activations",
        );
    }
    checked(
        unsafe {
            ds_hc_capture(
                rt.device,
                h.as_ptr(),
                features.as_mut_ptr(),
                slot.try_into()?,
                batch.try_into()?,
            )
        },
        "capture DSpark target activations",
    )
}

pub(crate) fn initial_mix(rt: &mut Runtime, batch: usize) -> Result<Dev> {
    let mut weights = vec![0.; batch * CONTROLS];
    for row in weights.as_chunks_mut::<CONTROLS>().0 {
        row[0] = 1.;
    }
    rt.to_device(&weights)
}

pub(crate) fn prepare(
    rt: &mut Runtime,
    stem: &str,
    branch: &str,
    h: &Dev,
    mix: &mut Dev,
    batch: usize,
) -> Result<Dev> {
    prepare_to(rt, stem, branch, h, mix, batch, std::ptr::null_mut())
}

/// `prepare` whose kernel also stores the branch input into `remote` (a
/// peer's hop landing, `WW_HOP_FUSION_STAGING=direct`; null: none). Same
/// kernel, same values; `remote` gets each element once with a plain store.
pub(crate) fn prepare_to(
    rt: &mut Runtime,
    stem: &str,
    branch: &str,
    h: &Dev,
    mix: &mut Dev,
    batch: usize,
    remote: *mut f32,
) -> Result<Dev> {
    hc_join()?;
    let projection = projection(rt, stem, branch, h, batch)?;
    let b16 = is_b16(h, batch);
    ensure!(
        projection.len() == batch * CONTROLS
            && mix.len() == projection.len()
            && (h.len() == batch * 4 * DIM || b16),
        "invalid hyper-connection dimensions at {stem}.{branch}"
    );
    let scale = rt.vector_ptr(&format!("{stem}.hc_{branch}_scale"), 3)?;
    let base = rt.vector_ptr(&format!("{stem}.hc_{branch}_base"), CONTROLS)?;
    let norm = rt.vector_ptr(&format!("{stem}.{branch}_norm.weight"), DIM)?;
    let mut input = rt.buffer(batch * DIM)?;
    checked(
        unsafe {
            if b16 {
                ds_hc_prepare_b_to(
                    rt.device,
                    h.as_ptr().cast(),
                    mix.as_mut_ptr(),
                    projection.as_ptr(),
                    scale,
                    base,
                    norm,
                    input.as_mut_ptr(),
                    batch.try_into()?,
                    fast_rms().into(),
                    remote,
                )
            } else {
                ds_hc_prepare_to(
                    rt.device,
                    h.as_ptr(),
                    mix.as_mut_ptr(),
                    projection.as_ptr(),
                    scale,
                    base,
                    norm,
                    input.as_mut_ptr(),
                    batch.try_into()?,
                    fast_rms().into(),
                    remote,
                )
            }
        },
        "prepare residual branch",
    )?;
    Ok(input)
}

/// `WW_HC_SIDE_STREAM`: `Some(on)` for unset, empty, `0` or `1`; `None`
/// (a startup error at the first fused decode boundary) for anything else.
fn parse_hc_side(value: Option<&str>) -> Option<bool> {
    match value {
        None | Some("" | "0") => Some(false),
        Some("1") => Some(true),
        Some(_) => None,
    }
}

/// `WW_HC_SIDE_STREAM=1` (decode boundaries, default off; prompt chunks
/// take the same mechanism under `WW_PROMPT_PEER_WORK=1`, see
/// `prompt_rebalance::hc_tail`): at a fused residual
/// boundary the hyper-connection projection of the new streams and the
/// deferred mix update run on a per-device side stream, overlapped with the
/// next branch, instead of between `expand_prepare` and the next branch on
/// the legacy stream. Only the next residual op reads `mix` or writes `h`,
/// and it joins first. Same kernels and inputs: bit-identical.
/// docs/notes/c1-levers-2026-12-06.md (lever 2).
pub(crate) fn hc_side_stream() -> Result<bool> {
    static VALUE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *VALUE.get_or_init(|| {
        let value = parse_hc_side(crate::env::var("WW_HC_SIDE_STREAM").ok().as_deref());
        if value == Some(true) {
            eprintln!(
                "fused residual boundaries: hyper-connection projection and mix update on a side stream (WW_HC_SIDE_STREAM=1)"
            );
        }
        value
    }) {
        Some(on) => Ok(on),
        None => bail!("WW_HC_SIDE_STREAM must be 0 or 1"),
    }
}

/// Where the side stream may be used: decode steps (no prompt chunk) with
/// FP32 streams, no decode graph mode (its segments record `expand_prepare`
/// into a graph and adopt `h`/`mix`), not while recording or warming a graph.
#[cfg_attr(not(test), allow(dead_code))]
fn hc_side_eligible(target_prefill: bool, b16: bool, graph_mode: u8, capturing: bool, graph_cursor: bool) -> bool {
    crate::prompt_rebalance::hc_tail(true, false, target_prefill, b16, graph_mode, capturing, graph_cursor)
        == crate::prompt_rebalance::HcTail::DecodeSide
}

/// A side-stream tail not yet joined: the projection output and `h_inv` it
/// reads stay alive until the legacy stream has waited for it (arena v2
/// slices are free at drop; see `WW_HC_SIDE_STREAM` in decode_arena_v2.rs).
struct HcPending {
    device: i32,
    keep: Vec<Dev>,
}

thread_local! {
    static HC_PENDING: std::cell::RefCell<Option<HcPending>> = const { std::cell::RefCell::new(None) };
}

/// Join a pending side-stream tail (no CUDA call when none is pending, so
/// with `WW_HC_SIDE_STREAM` off this is a no-op). Every op that reads `mix`
/// or writes `h` after a fused boundary calls it first: the residual entry
/// points below, the Engram apply and the layer-20 move in `forward_layers`,
/// and `HcJoinGuard` on every exit.
pub(crate) fn hc_join() -> Result<()> {
    let Some(pending) = HC_PENDING.with(|p| p.borrow_mut().take()) else {
        return Ok(());
    };
    let code = unsafe { ds_hc_side_join(pending.device) };
    if code != 0 {
        // Neither waited for nor drained: the side stream may still use
        // the buffers, so they must never be handed out again.
        std::mem::forget(pending.keep);
        return checked(code, "join the hyper-connection side stream");
    }
    drop(pending.keep);
    Ok(())
}

/// Joins a pending side-stream tail when dropped (declare after `h` and
/// `mix` so it drops first, on success and on every error path).
pub(crate) struct HcJoinGuard;

impl Drop for HcJoinGuard {
    fn drop(&mut self) {
        if let Err(error) = hc_join() {
            eprintln!("hyper-connection side stream: {error:#}");
        }
    }
}

/// Before the side stream's dense context goes away: wait for the stream on
/// the host, then release any buffers still held for it.
pub(crate) fn hc_side_drain(device: i32) {
    let code = unsafe { ds_hc_side_drain(device) };
    let pending = HC_PENDING.with(|p| p.borrow_mut().take());
    match (code, pending) {
        (0, pending) => drop(pending),
        (_, Some(pending)) => std::mem::forget(pending.keep),
        (_, None) => {}
    }
}

/// The side-stream half of `expand_prepare`: projection (on the runtime's
/// side dense context: its split-sum scratch is private to that stream) and
/// mix update, between `ds_hc_side_begin` and `ds_hc_side_end`.
#[allow(clippy::too_many_arguments)]
fn hc_tail_on_side(
    rt: &mut Runtime,
    stem: &str,
    branch: &str,
    h: &Dev,
    mix: &mut Dev,
    h_inv: Dev,
    batch: usize,
) -> Result<()> {
    let device = rt.device;
    // Persistent vectors first (a first use uploads synchronously).
    let scale = rt.vector_ptr(&format!("{stem}.hc_{branch}_scale"), 3)?;
    let base = rt.vector_ptr(&format!("{stem}.hc_{branch}_base"), CONTROLS)?;
    // BF16 streams (prompt chunks, `WW_PROMPT_PEER_WORK`) use the custom
    // projection kernels, not a dense context: its split-sum scratch is a
    // fresh buffer kept with the tail instead.
    let b16 = is_b16(h, batch);
    if !b16 {
        rt.ensure_hc_context()?;
    }
    checked(unsafe { ds_hc_side_begin(device) }, "begin the hyper-connection side stream")?;
    let mut parts = None;
    let work = (|| -> Result<Dev> {
        // `WW_DECODE_FUSE=entry` (src/decode_fuse.rs): the mix update runs in
        // the last CTA of the projection's split sum; `mixed` skips its launch.
        let mut mixed = false;
        let projection = if b16 {
            let (projection, scratch) = projection_parts(rt, stem, branch, h, batch)?;
            parts = scratch;
            projection
        } else {
            let tail = mix_tail(rt, mix, &h_inv, scale, base, batch)?;
            let projection = rt.with_hc_context(|rt| projection(rt, stem, branch, h, batch))?;
            mixed = tail.is_some_and(crate::decode_fuse::Tail::finish);
            projection
        };
        ensure!(
            projection.len() == batch * CONTROLS,
            "invalid hyper-connection projection at {stem}.{branch}"
        );
        if !mixed {
            checked(
                unsafe {
                    ds_hc_mix_update(
                        device,
                        mix.as_mut_ptr(),
                        projection.as_ptr(),
                        h_inv.as_ptr(),
                        scale,
                        base,
                        batch.try_into()?,
                    )
                },
                "update residual mix",
            )?;
        }
        Ok(projection)
    })();
    let end = unsafe { ds_hc_side_end(device) };
    match (work, end) {
        (Ok(projection), 0) => {
            let mut keep = vec![projection, h_inv];
            keep.extend(parts);
            HC_PENDING.with(|p| *p.borrow_mut() = Some(HcPending { device, keep }));
            Ok(())
        }
        (Err(error), 0) => {
            // Recorded: order it before anything later, then let go. (A
            // projection buffer dropped inside the closure is only reused by
            // legacy-stream work issued after this join.)
            let mut keep = vec![h_inv];
            keep.extend(parts);
            HC_PENDING.with(|p| *p.borrow_mut() = Some(HcPending { device, keep }));
            hc_join()?;
            Err(error)
        }
        (work, code) => {
            // `done` was not recorded and the side stream was drained.
            drop(work);
            drop(parts);
            drop(h_inv);
            checked(code, "end the hyper-connection side stream")
        }
    }
}

/// `WW_FUSE_RESIDUAL=1`: one kernel expands a branch output into the streams
/// and prepares the next branch's input (same arithmetic, one pass over h).
pub(crate) fn fuse_residual() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::var("WW_FUSE_RESIDUAL").as_deref() == Ok("1"))
}

/// `expand(h, y, mix)` followed by `prepare(stem, branch, h, mix)` in one pass
/// over the streams. The hyper-connection projection of the new streams runs
/// between the fused kernel and the deferred mix update, exactly as before.
pub(crate) fn expand_prepare(
    rt: &mut Runtime,
    stem: &str,
    branch: &str,
    h: &mut Dev,
    y: &Dev,
    mix: &mut Dev,
    batch: usize,
) -> Result<Dev> {
    expand_prepare_to(rt, stem, branch, h, y, mix, batch, std::ptr::null_mut())
}

/// `expand_prepare` whose fused kernel (the last writer of the branch input)
/// also stores it into `remote` (`WW_HOP_FUSION_STAGING=direct`; null:
/// none). Same kernel, same values, one plain store per element.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_prepare_to(
    rt: &mut Runtime,
    stem: &str,
    branch: &str,
    h: &mut Dev,
    y: &Dev,
    mix: &mut Dev,
    batch: usize,
    remote: *mut f32,
) -> Result<Dev> {
    hc_join()?;
    let b16 = is_b16(h, batch);
    // A half-length `y` is a BF16 branch output (`WW_Y_BF16`, BF16 streams only).
    let y16 = b16 && y.len() == (batch * DIM).div_ceil(2);
    ensure!(
        (h.len() == batch * 4 * DIM || b16)
            && (y.len() == batch * DIM || y16)
            && mix.len() == batch * CONTROLS,
        "invalid fused residual dimensions at {stem}.{branch}"
    );
    let norm = rt.vector_ptr(&format!("{stem}.{branch}_norm.weight"), DIM)?;
    let mut input = rt.buffer(batch * DIM)?;
    let mut h_inv = rt.buffer(batch)?;
    checked(
        unsafe {
            if b16 {
                ds_hc_expand_prepare_b_to(
                    rt.device,
                    h.as_mut_ptr().cast(),
                    y.as_ptr(),
                    mix.as_ptr(),
                    norm,
                    input.as_mut_ptr(),
                    h_inv.as_mut_ptr(),
                    batch.try_into()?,
                    fast_rms().into(),
                    y16.into(),
                    remote,
                )
            } else {
                ds_hc_expand_prepare_to(
                    rt.device,
                    h.as_mut_ptr(),
                    y.as_ptr(),
                    mix.as_ptr(),
                    norm,
                    input.as_mut_ptr(),
                    h_inv.as_mut_ptr(),
                    batch.try_into()?,
                    fast_rms().into(),
                    remote,
                )
            }
        },
        "expand residual branch and prepare the next",
    )?;
    // `WW_HC_SIDE_STREAM=1` (decode) / `WW_PROMPT_PEER_WORK=1` (prompt
    // chunks): the projection and mix update go to the side stream; only
    // the next residual op (which joins first) reads `mix` or writes `h`.
    let tail = crate::prompt_rebalance::hc_tail(
        hc_side_stream()?,
        crate::prompt_rebalance::peer_work(),
        rt.target_prefill,
        b16,
        // The dispatch mode: a graph boot switched off at runtime takes the
        // side stream like a boot without graphs (no step adopts h / mix).
        crate::decode_graph::active_mode(),
        // A prompt lane (`WW_PROMPT_LANES=2`) redirects `ds_stream()` to the
        // lane's stream; the side stream orders against the legacy stream
        // only, so lanes keep the legacy order (as a capture does).
        crate::decode_graph::capturing() || crate::runtime::lanes::current() >= 0,
        rt.graph_cursor.is_some(),
    );
    // First uses upload synchronously on the legacy stream. Inside the side-stream region a kernel on that
    // non-blocking stream could read the weight before its upload landed (the first forward after boot varied
    // run to run; session pack-1214-inv), so the weights the tail reads are made resident before it: the BF16
    // projection vector here; an FP32 projection matrix not yet uploaded takes the legacy tail this once (same
    // kernels, same values).
    let side = tail != crate::prompt_rebalance::HcTail::Legacy
        && if b16 {
            rt.vector_ptr(&format!("{stem}.hc_{branch}_fn"), CONTROLS * 4 * DIM)?;
            true
        } else {
            rt.has_matrix(&format!("{stem}.hc_{branch}_fn"))
        };
    if side {
        hc_tail_on_side(rt, stem, branch, h, mix, h_inv, batch)?;
        if tail == crate::prompt_rebalance::HcTail::PromptSide {
            crate::prompt_rebalance::PROMPT_HC_SIDE_TAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return Ok(input);
    }
    let scale = rt.vector_ptr(&format!("{stem}.hc_{branch}_scale"), 3)?;
    let base = rt.vector_ptr(&format!("{stem}.hc_{branch}_base"), CONTROLS)?;
    // `WW_DECODE_FUSE=entry`: the mix update in the last CTA of the
    // projection's split sum (FP32 streams: the dense projection).
    let fuse = if b16 { None } else { mix_tail(rt, mix, &h_inv, scale, base, batch)? };
    let projection = projection(rt, stem, branch, h, batch)?;
    let mixed = fuse.is_some_and(crate::decode_fuse::Tail::finish);
    ensure!(
        projection.len() == batch * CONTROLS,
        "invalid hyper-connection projection at {stem}.{branch}"
    );
    if !mixed {
        checked(
            unsafe {
                ds_hc_mix_update(
                    rt.device,
                    mix.as_mut_ptr(),
                    projection.as_ptr(),
                    h_inv.as_ptr(),
                    scale,
                    base,
                    batch.try_into()?,
                )
            },
            "update residual mix",
        )?;
    }
    Ok(input)
}

/// `WW_DECODE_FUSE=entry` (src/decode_fuse.rs): register the mix update as
/// the tail of the coming HC projection's split sum (decode only; the native
/// side registers nothing unless the group is armed for this step).
fn mix_tail(
    rt: &Runtime,
    mix: &mut Dev,
    h_inv: &Dev,
    scale: *const f32,
    base: *const f32,
    batch: usize,
) -> Result<Option<crate::decode_fuse::Tail>> {
    if rt.target_prefill {
        return Ok(None);
    }
    let registered =
        unsafe { ds_hc_mix_tail(rt.device, mix.as_mut_ptr(), h_inv.as_ptr(), scale, base, batch.try_into()?) };
    Ok(Some(crate::decode_fuse::Tail::new(registered)))
}

pub(crate) fn expand(rt: &Runtime, h: &mut Dev, x: &Dev, mix: &Dev, batch: usize) -> Result<()> {
    hc_join()?;
    let b16 = is_b16(h, batch);
    ensure!(
        (h.len() == batch * 4 * DIM || b16) && x.len() == batch * DIM && mix.len() == batch * CONTROLS,
        "invalid residual branch output dimensions"
    );
    checked(
        unsafe {
            if b16 {
                ds_hc_expand_b(
                    rt.device,
                    h.as_mut_ptr().cast(),
                    x.as_ptr(),
                    mix.as_ptr(),
                    batch.try_into()?,
                )
            } else {
                ds_hc_expand(
                    rt.device,
                    h.as_mut_ptr(),
                    x.as_ptr(),
                    mix.as_ptr(),
                    batch.try_into()?,
                )
            }
        },
        "expand residual branch",
    )
}

// Normalize any contiguous range of final hidden rows for the vocabulary head.
pub(crate) fn readout(
    rt: &mut Runtime,
    h: &Dev,
    mix: &mut Dev,
    norm_name: &str,
    start: usize,
    rows: usize,
) -> Result<Dev> {
    hc_join()?;
    let total = mix.len() / CONTROLS;
    let b16 = is_b16(h, total);
    ensure!(
        rows > 0
            && (h.len() == total * 4 * DIM || b16)
            && start.saturating_add(rows) <= total,
        "final residual row out of bounds"
    );
    let norm = rt.vector_ptr(norm_name, DIM)?;
    let mut input = rt.buffer(rows * DIM)?;
    if b16 {
        checked(
            unsafe {
                ds_hc_final_b(
                    rt.device,
                    h.as_ptr().cast(),
                    mix.as_mut_ptr(),
                    norm,
                    input.as_mut_ptr(),
                    start.try_into()?,
                    rows.try_into()?,
                    fast_rms().into(),
                )
            },
            "collapse final residual",
        )?;
        return Ok(input);
    }
    checked(
        unsafe {
            ds_hc_final(
                rt.device,
                h.as_ptr(),
                mix.as_mut_ptr(),
                norm,
                input.as_mut_ptr(),
                start.try_into()?,
                rows.try_into()?,
                fast_rms().into(),
            )
        },
        "collapse final residual",
    )?;
    Ok(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::bf;
    use rayon::prelude::*;
    use std::path::PathBuf;

    // Scalar implementation retained as an independent reference for both rounding
    // points, four-stream orientation and the Sinkhorn iteration count.
    struct Mix {
        pre: [f32; 4],
        post: [f32; 4],
        comb: [[f32; 4]; 4],
    }
    fn mix(logits: &[f32], inv: f32, base: &[f32], scale: &[f32]) -> Mix {
        let val = |i: usize, s: usize| logits[i] * inv * scale[s] + base[i];
        let pre = std::array::from_fn(|j| 1. / (1. + (-val(j, 0)).exp()) + 1e-6);
        let post = std::array::from_fn(|j| 2. / (1. + (-val(4 + j, 1)).exp()));
        let mut comb: [[f32; 4]; 4] =
            std::array::from_fn(|j| std::array::from_fn(|k| val(8 + 4 * j + k, 2)));
        for row in &mut comb {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            *row = row.map(|v| (v - max).exp());
            let sum = row.iter().sum::<f32>();
            *row = row.map(|v| v / sum + 1e-6);
        }
        for iter in 0..20 {
            if iter > 0 {
                for row in &mut comb {
                    let sum = row.iter().sum::<f32>() + 1e-6;
                    *row = row.map(|v| v / sum);
                }
            }
            for j in 0..4 {
                let sum = comb.iter().map(|r| r[j]).sum::<f32>() + 1e-6;
                for row in &mut comb {
                    row[j] /= sum;
                }
            }
        }
        Mix { pre, post, comb }
    }
    fn collapse(h: &[f32], pre: &[[f32; 4]], norm: &[f32]) -> Vec<f32> {
        let mut y = vec![0.; pre.len() * DIM];
        y.par_chunks_exact_mut(DIM)
            .zip(h.par_chunks_exact(4 * DIM))
            .zip(pre.par_iter())
            .for_each(|((row, old), p)| {
                for i in 0..DIM {
                    row[i] = bf((0..4).map(|c| p[c] * old[c * DIM + i]).sum());
                }
                let inv = 1. / (row.iter().map(|v| v * v).sum::<f32>() / DIM as f32 + 1e-20).sqrt();
                for (v, w) in row.iter_mut().zip(norm) {
                    *v = bf(*v * inv * w);
                }
            });
        y
    }
    fn scalar_expand(h: &mut [f32], x: &[f32], mixes: &[Mix]) {
        h.par_chunks_exact_mut(4 * DIM)
            .zip(x.par_chunks_exact(DIM))
            .zip(mixes.par_iter())
            .for_each(|((old, row), m)| {
                for i in 0..DIM {
                    let r = [old[i], old[DIM + i], old[2 * DIM + i], old[3 * DIM + i]];
                    for c in 0..4 {
                        old[c * DIM + i] =
                            bf(row[i] * m.post[c]
                                + (0..4).map(|j| r[j] * m.comb[j][c]).sum::<f32>());
                    }
                }
            });
    }

    fn close_bf16(actual: &[f32], expected: &[f32]) {
        // A reduction-order difference may move a value across a BF16 rounding boundary.
        for (&a, &b) in actual.iter().zip(expected) {
            assert!((a - b).abs() <= a.abs().max(b.abs()) / 128., "{a} vs {b}");
        }
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn resident_branches_match_scalar_mixing_and_final_readout() -> Result<()> {
        let visible = crate::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(
            visible.split(',').count() == 2,
            "select both inference GPUs"
        );
        let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let mut rt = Runtime::open(&pack, [0, 1])?;
        rt.layer(0)?;
        for batch in [1usize, 3] {
            let norm: Vec<_> = (0..DIM).map(|d| bf(0.7 + (d % 9) as f32 / 23.)).collect();
            let scale = [0.57, -0.83, 1.2];
            let base: Vec<_> = (0..24).map(|i| ((i * 11 % 19) as f32 - 8.) / 13.).collect();
            let mut h: Vec<_> = (0..batch * 4 * DIM)
                .map(|i| bf(((i * 17 + i / DIM * 7) % 97) as f32 / 16. - 2.))
                .collect();
            let mut pre: Vec<[f32; 4]> = (0..batch)
                .map(|t| [0.125, -0.53, 0.8 + t as f32 / 8., 0.2])
                .collect();
            let mut controls = vec![0.; batch * CONTROLS];
            for (row, p) in controls.as_chunks_mut::<CONTROLS>().0.iter_mut().zip(&pre) {
                row[..4].copy_from_slice(p);
            }
            let mut stream = rt.to_device(&h)?;
            let mut weights = rt.to_device(&controls)?;
            let dev_scale = rt.to_device(&scale)?;
            let dev_base = rt.to_device(&base)?;
            let dev_norm = rt.to_device(&norm)?;
            let mut collapsed = rt.buffer(batch * DIM)?;
            for branch in 0..2 {
                let projection: Vec<_> = (0..batch * CONTROLS)
                    .map(|i| ((i * 7 + branch) % 31) as f32 / 7. - 1.)
                    .collect();
                let projected = rt.to_device(&projection)?;
                let inputs = collapse(&h, &pre, &norm);
                let mixes: Vec<_> = h
                    .as_chunks::<{ 4 * DIM }>()
                    .0
                    .iter()
                    .zip(projection.as_chunks::<CONTROLS>().0.iter())
                    .map(|(row, p)| {
                        let inv = 1.
                            / (row.iter().map(|v| v * v).sum::<f32>() / (4 * DIM) as f32 + 1e-20)
                                .sqrt();
                        mix(p, inv, &base, &scale)
                    })
                    .collect();
                let prior_weights = rt.to_host(&weights)?;
                let mut fast_weights = rt.to_device(&prior_weights)?;
                for (candidate, fast) in [(&mut fast_weights, 1), (&mut weights, 0)] {
                    checked(
                        unsafe {
                            ds_hc_prepare_to(
                                rt.device,
                                stream.as_ptr(),
                                candidate.as_mut_ptr(),
                                projected.as_ptr(),
                                dev_scale.as_ptr(),
                                dev_base.as_ptr(),
                                dev_norm.as_ptr(),
                                collapsed.as_mut_ptr(),
                                batch.try_into()?,
                                fast,
                                std::ptr::null_mut(),
                            )
                        },
                        "prepare test branch",
                    )?;
                    let actual_input = rt.to_host(&collapsed)?;
                    if fast == 0 {
                        assert_eq!(actual_input, inputs);
                    } else {
                        close_bf16(&actual_input, &inputs);
                    }
                    let actual = rt.to_host(candidate)?;
                    for (row, m) in actual.as_chunks::<CONTROLS>().0.iter().zip(&mixes) {
                        for (&a, &b) in row
                            .iter()
                            .zip(m.pre.iter().chain(&m.post).chain(m.comb.iter().flatten()))
                        {
                            let tolerance = if fast == 0 { 1e-6 } else { 1e-4 };
                            assert!((a - b).abs() <= tolerance, "mix coefficient {a} vs {b}");
                        }
                    }
                }
                // Use the normalized input as a deterministic stand-in for branch output.
                scalar_expand(&mut h, &inputs, &mixes);
                super::expand(&rt, &mut stream, &collapsed, &weights, batch)?;
                assert_eq!(rt.to_host(&stream)?, h);
                pre = mixes.into_iter().map(|m| m.pre).collect();
            }
            let rows = batch.min(2);
            let t = batch - rows;
            let expected = collapse(&h[t * 4 * DIM..], &pre[t..], &norm);
            let mut projected = rt.buffer(rows * DIM)?;
            for fast in [0, 1] {
                checked(
                    unsafe {
                        ds_hc_final(
                            rt.device,
                            stream.as_ptr(),
                            weights.as_mut_ptr(),
                            dev_norm.as_ptr(),
                            projected.as_mut_ptr(),
                            t.try_into()?,
                            rows.try_into()?,
                            fast,
                        )
                    },
                    "final test readout",
                )?;
                let actual = rt.to_host(&projected)?;
                if fast == 0 {
                    assert_eq!(actual, expected);
                } else {
                    close_bf16(&actual, &expected);
                }
            }
            let mut features = rt.buffer(batch * 3 * DIM)?;
            let mut expected = vec![0.; features.len()];
            for slot in 0..3 {
                let streams: Vec<_> = (0..batch * 4 * DIM)
                    .map(|i| {
                        bf((i / (4 * DIM)) as f32 * 11.
                            + slot as f32 * 4.
                            + ((i / DIM) % 4) as f32 / 8.
                            + (i % DIM % 7) as f32 / 8.)
                    })
                    .collect();
                for t in 0..batch {
                    for d in 0..DIM {
                        let sum: f32 = (0..4).map(|c| streams[(t * 4 + c) * DIM + d]).sum();
                        expected[(t * 3 + slot) * DIM + d] = bf(sum * 0.25);
                    }
                }
                let h = rt.to_device(&streams)?;
                capture(&rt, &h, &mut features, slot, batch)?;
            }
            assert_eq!(rt.to_host(&features)?, expected);
        }
        Ok(())
    }

    #[test]
    fn hc_side_parses_only_zero_and_one() {
        assert_eq!(parse_hc_side(None), Some(false));
        assert_eq!(parse_hc_side(Some("")), Some(false));
        assert_eq!(parse_hc_side(Some("0")), Some(false));
        assert_eq!(parse_hc_side(Some("1")), Some(true));
        for bad in ["2", "yes", "true", " 1", "on"] {
            assert_eq!(parse_hc_side(Some(bad)), None, "{bad}");
        }
    }

    #[test]
    fn hc_side_only_on_plain_fp32_decode_boundaries() {
        // (target_prefill, b16, graph mode, capturing, graph cursor)
        assert!(hc_side_eligible(false, false, 0, false, false));
        assert!(!hc_side_eligible(true, false, 0, false, false), "prompt chunks keep the legacy order");
        assert!(!hc_side_eligible(false, true, 0, false, false), "BF16 streams use the custom projection");
        for mode in [1, 2] {
            assert!(!hc_side_eligible(false, false, mode, false, false), "decode graph mode {mode}");
        }
        assert!(!hc_side_eligible(false, false, 0, true, false), "graph recording");
        assert!(!hc_side_eligible(false, false, 0, false, true), "graph segment warm-up");
    }

    #[test]
    fn hc_join_without_a_pending_tail_issues_nothing() {
        // No pending tail: returns before any CUDA call (the default path
        // with WW_HC_SIDE_STREAM unset never has one), so this runs without a
        // device and repeatedly.
        assert!(HC_PENDING.with(|p| p.borrow().is_none()));
        hc_join().unwrap();
        hc_join().unwrap();
        drop(HcJoinGuard);
        assert!(HC_PENDING.with(|p| p.borrow().is_none()));
    }

    /// `WW_HC_SIDE_STREAM=1` identity on the hardware (model-free, one GPU):
    /// several fused boundaries back to back, each `expand_prepare` on the
    /// legacy stream, then the hyper-connection projection (stable_dot +
    /// split sum, mode 5 like the decode `hc_*_fn`) and the mix update either
    /// on the legacy stream with the legacy dense context, or on the side
    /// stream with a second context, joined before the next boundary. The
    /// next-branch inputs, the streams and the mix must match bit for bit.
    ///
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_hc_side_stream_matches_legacy -- --ignored --nocapture
    #[test]
    #[ignore = "requires an RTX PRO 6000"]
    fn cuda_hc_side_stream_matches_legacy() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaSetDevice(device: i32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn ds_dense_create(device: i32, out: *mut *mut c_void) -> i32;
            fn ds_dense_destroy(ctx: *mut c_void);
            fn ds_upload(dev: i32, out: *mut *mut c_void, src: *const c_void, scales: *const c_void,
                         rows: i32, cols: i32, mode: i32) -> i32;
            fn ds_project(ctx: *mut c_void, w: *const c_void, x: *const f32, y: *mut f32, rows: i32,
                          cols: i32, batch: i32, groups: i32, mode: i32, round_output: i32, prefill: i32,
                          mx_tiles: i32, full_rows: i32) -> i32;
            fn ds_hc_side_pending(device: i32) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        let device = 0;
        let (batch, boundaries) = (10usize, 6usize);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 // [0, 1)
        };
        let h0: Vec<f32> = (0..batch * 4 * DIM).map(|_| bf(next() * 2. - 1.)).collect();
        let ys: Vec<Vec<f32>> = (0..boundaries)
            .map(|_| (0..batch * DIM).map(|_| bf(next() * 0.5 - 0.25)).collect())
            .collect();
        let mix0: Vec<f32> = (0..batch * CONTROLS).map(|_| 0.05 + next() * 0.4).collect();
        let norm: Vec<f32> = (0..DIM).map(|_| 0.5 + next()).collect();
        let w: Vec<f32> = (0..CONTROLS * 4 * DIM).map(|_| (next() - 0.5) * 0.02).collect();
        let scale: Vec<f32> = (0..3).map(|_| 0.5 + next()).collect();
        let base: Vec<f32> = (0..CONTROLS).map(|_| next() - 0.5).collect();
        let mut owned: Vec<*mut c_void> = Vec::new();
        let mut contexts: Vec<*mut c_void> = Vec::new();
        let mut weights = std::ptr::null_mut();
        let result = (|| -> Result<()> {
            checked(unsafe { cudaSetDevice(device) }, "set device")?;
            let mut alloc = |floats: usize| -> Result<*mut f32> {
                let mut p = std::ptr::null_mut();
                checked(unsafe { cudaMalloc(&mut p, floats * 4) }, "cudaMalloc")?;
                owned.push(p);
                Ok(p.cast())
            };
            let up = |dst: *mut f32, src: &[f32]| {
                checked(unsafe { cudaMemcpy(dst.cast(), src.as_ptr().cast(), src.len() * 4, H2D) }, "upload")
            };
            let down = |src: *const f32, n: usize| -> Result<Vec<u32>> {
                let mut v = vec![0u32; n];
                checked(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), src.cast(), n * 4, D2H) }, "download")?;
                Ok(v)
            };
            let (h, mix, y, normd, scaled, based) = (
                alloc(h0.len())?,
                alloc(mix0.len())?,
                alloc(batch * DIM)?,
                alloc(DIM)?,
                alloc(3)?,
                alloc(CONTROLS)?,
            );
            up(normd, &norm)?;
            up(scaled, &scale)?;
            up(based, &base)?;
            checked(
                unsafe { ds_upload(device, &mut weights, w.as_ptr().cast(), std::ptr::null(), CONTROLS as i32, (4 * DIM) as i32, 5) },
                "upload projection",
            )?;
            for _ in 0..2 {
                let mut ctx = std::ptr::null_mut();
                checked(unsafe { ds_dense_create(device, &mut ctx) }, "dense context")?;
                contexts.push(ctx);
            }
            let mut runs: Vec<(Vec<Vec<u32>>, Vec<u32>, Vec<u32>)> = Vec::new();
            for side in [false, true, false, true] {
                up(h, &h0)?;
                up(mix, &mix0)?;
                let mut inputs = Vec::new();
                for (k, yk) in ys.iter().enumerate() {
                    hc_join()?;
                    up(y, yk)?;
                    let out = alloc(batch * DIM)?;
                    let h_inv = alloc(batch)?;
                    let projection = alloc(batch * CONTROLS)?;
                    checked(
                        unsafe { ds_hc_expand_prepare_to(device, h, y, mix, normd, out, h_inv, batch as i32, 1, std::ptr::null_mut()) },
                        "expand_prepare",
                    )?;
                    if side {
                        checked(unsafe { ds_hc_side_begin(device) }, "begin")?;
                        assert_eq!(unsafe { ds_hc_side_begin(device) }, 1, "nested begin refused");
                    }
                    let ctx = contexts[usize::from(side)];
                    checked(
                        unsafe {
                            ds_project(ctx, weights, h, projection, CONTROLS as i32, (4 * DIM) as i32,
                                       batch as i32, 1, 5, 0, 0, 0, CONTROLS as i32)
                        },
                        "projection",
                    )?;
                    checked(
                        unsafe { ds_hc_mix_update(device, mix, projection, h_inv, scaled, based, batch as i32) },
                        "mix update",
                    )?;
                    if side {
                        checked(unsafe { ds_hc_side_end(device) }, "end")?;
                        assert_eq!(unsafe { ds_hc_side_pending(device) }, 1);
                        assert_eq!(unsafe { ds_hc_side_begin(device) }, 1, "begin before the join refused");
                        // The tail's buffers are owned by the test, so the
                        // pending record only has to join.
                        HC_PENDING.with(|p| *p.borrow_mut() = Some(HcPending { device, keep: Vec::new() }));
                    }
                    let _ = k;
                    inputs.push(out);
                }
                hc_join()?;
                assert_eq!(unsafe { ds_hc_side_pending(device) }, 0);
                checked(unsafe { cudaDeviceSynchronize() }, "synchronize")?;
                let inputs = inputs.into_iter().map(|p| down(p, batch * DIM)).collect::<Result<Vec<_>>>()?;
                runs.push((inputs, down(h, h0.len())?, down(mix, mix0.len())?));
            }
            for (i, run) in runs.iter().enumerate().skip(1) {
                assert!(run.0 == runs[0].0, "run {i}: next-branch inputs differ");
                assert!(run.1 == runs[0].1, "run {i}: streams differ");
                assert!(run.2 == runs[0].2, "run {i}: mix differs");
            }
            Ok(())
        })();
        for ctx in contexts {
            hc_side_drain(device);
            unsafe { ds_dense_destroy(ctx) };
        }
        for p in owned {
            unsafe { cudaFree(p) };
        }
        if !weights.is_null() {
            unsafe { cudaFree(weights) };
        }
        result
    }

    unsafe extern "C" {
        fn ds_hc_v2_parse(value: *const c_char) -> c_int;
        fn ds_hc_expand_prepare_kernel(v2: c_int, parallel_rms: c_int, h16: c_int, y16: c_int) -> *const c_void;
        fn ds_hc_prepare_kernel(v2: c_int, parallel_rms: c_int, h16: c_int) -> *const c_void;
    }

    /// `WW_EXPAND_PREPARE_V2`: only an exact "1" selects v2, and every
    /// (variant, ParallelRms, stream type, branch-output type) launch maps to
    /// its own kernel. The launches pick their kernel through these same
    /// selection functions, so this covers the host-side dispatch.
    #[test]
    fn expand_prepare_v2_flag_and_kernel_table() {
        let parse = |v: Option<&CStr>| unsafe { ds_hc_v2_parse(v.map_or(std::ptr::null(), CStr::as_ptr)) };
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some(c"1")), 1);
        for off in [c"", c"0", c"2", c"11", c"1 ", c" 1", c"true", c"on", c"yes"] {
            assert_eq!(parse(Some(off)), 0, "{off:?}");
        }
        let mut seen = std::collections::HashSet::new();
        for parallel in [0, 1] {
            for (h16, y16) in [(0, 0), (1, 0), (1, 1)] {
                let v1 = unsafe { ds_hc_expand_prepare_kernel(0, parallel, h16, y16) };
                let v2 = unsafe { ds_hc_expand_prepare_kernel(1, parallel, h16, y16) };
                assert!(!v1.is_null() && !v2.is_null());
                assert!(seen.insert(v1 as usize) && seen.insert(v2 as usize), "expand_prepare {parallel} {h16} {y16}");
                assert_eq!(v1, unsafe { ds_hc_expand_prepare_kernel(0, parallel, h16, y16) }, "stable");
            }
            // BF16 branch output exists only with BF16 streams.
            assert!(unsafe { ds_hc_expand_prepare_kernel(0, parallel, 0, 1) }.is_null());
            assert!(unsafe { ds_hc_expand_prepare_kernel(1, parallel, 0, 1) }.is_null());
            for h16 in [0, 1] {
                let v1 = unsafe { ds_hc_prepare_kernel(0, parallel, h16) };
                let v2 = unsafe { ds_hc_prepare_kernel(1, parallel, h16) };
                assert!(!v1.is_null() && !v2.is_null());
                assert!(seen.insert(v1 as usize) && seen.insert(v2 as usize), "prepare {parallel} {h16}");
            }
        }
        assert_eq!(seen.len(), 2 * (6 + 4));
    }

    /// `WW_EXPAND_PREPARE_V2=1` identity on the hardware (model-free, one
    /// GPU): the load-hoisted kernels against v1 on random inputs, bit for
    /// bit: the fused expand_prepare (new streams, next-branch input, h_inv)
    /// and the mix-updating prepare (input, updated mix), for every stream /
    /// branch-output type and ParallelRms 0/1, with and without the direct
    /// staging `remote` copy (which must equal the input; rows past the batch
    /// keep their canary).
    ///
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_expand_prepare_v2_matches_v1 -- --ignored --nocapture
    #[test]
    #[ignore = "requires an RTX PRO 6000"]
    fn cuda_expand_prepare_v2_matches_v1() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaSetDevice(device: i32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn ds_hc_expand_prepare_variant(device: c_int, h: *mut c_void, x: *const c_void, mix: *const f32,
                                            norm: *const f32, out: *mut f32, h_inv: *mut f32, batch: c_int,
                                            parallel_rms: c_int, h16: c_int, y16: c_int, remote: *mut f32,
                                            v2: c_int) -> c_int;
            fn ds_hc_prepare_variant(device: c_int, h: *const c_void, mix: *mut f32, projection: *const f32,
                                     scale: *const f32, base: *const f32, norm: *const f32, out: *mut f32,
                                     batch: c_int, parallel_rms: c_int, h16: c_int, remote: *mut f32,
                                     v2: c_int) -> c_int;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const CANARY: u32 = 0x7fc0_dead;
        const SPARE: usize = 3;
        let device = 0;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 // [0, 1)
        };
        let bits16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
        let mut owned: Vec<*mut c_void> = Vec::new();
        let result = (|| -> Result<()> {
            checked(unsafe { cudaSetDevice(device) }, "set device")?;
            let mut alloc = |bytes: usize| -> Result<*mut c_void> {
                let mut p = std::ptr::null_mut();
                checked(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
                owned.push(p);
                Ok(p)
            };
            let up = |dst: *mut c_void, src: *const c_void, bytes: usize| {
                checked(unsafe { cudaMemcpy(dst, src, bytes, H2D) }, "upload")
            };
            let down = |src: *const c_void, words: usize| -> Result<Vec<u32>> {
                let mut v = vec![0u32; words];
                checked(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), src, words * 4, D2H) }, "download")?;
                Ok(v)
            };
            let down16 = |src: *const c_void, n: usize| -> Result<Vec<u16>> {
                let mut v = vec![0u16; n];
                checked(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), src, n * 2, D2H) }, "download")?;
                Ok(v)
            };
            let max_rows = 128usize;
            let h = alloc(max_rows * 4 * DIM * 4)?;
            let x = alloc(max_rows * DIM * 4)?;
            let mix = alloc(max_rows * CONTROLS * 4)?;
            let projection = alloc(max_rows * CONTROLS * 4)?;
            let norm = alloc(DIM * 4)?;
            let scale = alloc(3 * 4)?;
            let base = alloc(CONTROLS * 4)?;
            let out = alloc(max_rows * DIM * 4)?;
            let h_inv = alloc(max_rows * 4)?;
            let remote = alloc((max_rows + SPARE) * DIM * 4)?;
            let norm_host: Vec<f32> = (0..DIM).map(|_| bf(0.5 + next())).collect();
            let scale_host: Vec<f32> = (0..3).map(|_| 0.5 + next()).collect();
            let base_host: Vec<f32> = (0..CONTROLS).map(|_| next() - 0.5).collect();
            up(norm.cast(), norm_host.as_ptr().cast(), DIM * 4)?;
            up(scale.cast(), scale_host.as_ptr().cast(), 12)?;
            up(base.cast(), base_host.as_ptr().cast(), CONTROLS * 4)?;
            let mut cases = 0;
            for rows in [1usize, 6, 36, 48, 128] {
                let h0: Vec<f32> = (0..rows * 4 * DIM).map(|_| bf(next() * 4. - 2.)).collect();
                let y0: Vec<f32> = (0..rows * DIM).map(|_| bf(next() * 0.5 - 0.25)).collect();
                // pre (> 0), post, then a 4x4 comb per row, as mix_update leaves them.
                let mix0: Vec<f32> = (0..rows * CONTROLS).map(|_| 0.05 + next() * 0.9).collect();
                let proj0: Vec<f32> = (0..rows * CONTROLS).map(|_| next() * 2. - 1.).collect();
                for parallel in [0, 1] {
                    for (h16, y16) in [(0, 0), (1, 0), (1, 1)] {
                        for direct in [false, true] {
                            // (out, h_inv, h, remote) per variant.
                            let mut runs = Vec::new();
                            for v2 in [0, 1] {
                                if h16 == 1 {
                                    up(h, bits16(&h0).as_ptr().cast(), h0.len() * 2)?;
                                } else {
                                    up(h, h0.as_ptr().cast(), h0.len() * 4)?;
                                }
                                if y16 == 1 {
                                    up(x, bits16(&y0).as_ptr().cast(), y0.len() * 2)?;
                                } else {
                                    up(x, y0.as_ptr().cast(), y0.len() * 4)?;
                                }
                                up(mix.cast(), mix0.as_ptr().cast(), mix0.len() * 4)?;
                                let canary = vec![CANARY; (max_rows + SPARE) * DIM];
                                up(remote, canary.as_ptr().cast(), canary.len() * 4)?;
                                // Fresh canaries in every output, so a variant
                                // that skips a store cannot inherit the other's.
                                up(out, canary.as_ptr().cast(), max_rows * DIM * 4)?;
                                up(h_inv, canary.as_ptr().cast(), max_rows * 4)?;
                                checked(
                                    unsafe {
                                        ds_hc_expand_prepare_variant(
                                            device, h, x, mix.cast(), norm.cast(), out.cast(), h_inv.cast(),
                                            rows as c_int, parallel, h16, y16,
                                            if direct { remote.cast() } else { std::ptr::null_mut() }, v2,
                                        )
                                    },
                                    "expand_prepare variant",
                                )?;
                                checked(unsafe { cudaDeviceSynchronize() }, "synchronize")?;
                                let streams = if h16 == 1 {
                                    down16(h, h0.len())?.into_iter().map(u32::from).collect()
                                } else {
                                    down(h, h0.len())?
                                };
                                runs.push((
                                    down(out, max_rows * DIM)?,
                                    down(h_inv, max_rows)?,
                                    streams,
                                    down(remote, (max_rows + SPARE) * DIM)?,
                                ));
                            }
                            let tag = format!("expand_prepare rows {rows} parallel {parallel} h16 {h16} y16 {y16} direct {direct}");
                            let (a, b) = (&runs[0], &runs[1]);
                            assert!(a.0 == b.0, "{tag}: next-branch input differs");
                            assert!(a.1 == b.1, "{tag}: h_inv differs");
                            assert!(a.2 == b.2, "{tag}: streams differ");
                            assert!(a.3 == b.3, "{tag}: remote differs");
                            let (written, spare) = b.0.split_at(rows * DIM);
                            assert!(spare.iter().all(|&w| w == CANARY), "{tag}: input written past the batch");
                            assert!(written.iter().all(|&w| w != CANARY), "{tag}: input row not written");
                            let (inv, inv_spare) = b.1.split_at(rows);
                            assert!(inv_spare.iter().all(|&w| w == CANARY), "{tag}: h_inv written past the batch");
                            assert!(inv.iter().all(|&w| w != CANARY), "{tag}: h_inv row not written");
                            let (landed, rest) = b.3.split_at(rows * DIM);
                            if direct {
                                assert!(landed == written, "{tag}: remote is not the input");
                            } else {
                                assert!(landed.iter().all(|&w| w == CANARY), "{tag}: remote written without a target");
                            }
                            assert!(rest.iter().all(|&w| w == CANARY), "{tag}: remote canary overwritten");
                            assert!(written.iter().any(|&w| w != 0), "{tag}: empty output");
                            cases += 1;
                        }
                    }
                    for h16 in [0, 1] {
                        for direct in [false, true] {
                            let mut runs = Vec::new();
                            for v2 in [0, 1] {
                                if h16 == 1 {
                                    up(h, bits16(&h0).as_ptr().cast(), h0.len() * 2)?;
                                } else {
                                    up(h, h0.as_ptr().cast(), h0.len() * 4)?;
                                }
                                up(mix.cast(), mix0.as_ptr().cast(), mix0.len() * 4)?;
                                up(projection.cast(), proj0.as_ptr().cast(), proj0.len() * 4)?;
                                let canary = vec![CANARY; (max_rows + SPARE) * DIM];
                                up(remote, canary.as_ptr().cast(), canary.len() * 4)?;
                                // Fresh canaries in every output, so a variant
                                // that skips a store cannot inherit the other's.
                                up(out, canary.as_ptr().cast(), max_rows * DIM * 4)?;
                                up(h_inv, canary.as_ptr().cast(), max_rows * 4)?;
                                checked(
                                    unsafe {
                                        ds_hc_prepare_variant(
                                            device, h, mix.cast(), projection.cast(), scale.cast(), base.cast(),
                                            norm.cast(), out.cast(), rows as c_int, parallel, h16,
                                            if direct { remote.cast() } else { std::ptr::null_mut() }, v2,
                                        )
                                    },
                                    "prepare variant",
                                )?;
                                checked(unsafe { cudaDeviceSynchronize() }, "synchronize")?;
                                runs.push((
                                    down(out, max_rows * DIM)?,
                                    down(mix, rows * CONTROLS)?,
                                    down(remote, (max_rows + SPARE) * DIM)?,
                                ));
                            }
                            let tag = format!("prepare rows {rows} parallel {parallel} h16 {h16} direct {direct}");
                            let (a, b) = (&runs[0], &runs[1]);
                            assert!(a.0 == b.0, "{tag}: branch input differs");
                            assert!(a.1 == b.1, "{tag}: updated mix differs");
                            assert!(a.2 == b.2, "{tag}: remote differs");
                            let (written, spare) = b.0.split_at(rows * DIM);
                            assert!(spare.iter().all(|&w| w == CANARY), "{tag}: input written past the batch");
                            assert!(written.iter().all(|&w| w != CANARY), "{tag}: input row not written");
                            let (landed, rest) = b.2.split_at(rows * DIM);
                            if direct {
                                assert!(landed == written, "{tag}: remote is not the input");
                            } else {
                                assert!(landed.iter().all(|&w| w == CANARY), "{tag}: remote written without a target");
                            }
                            assert!(rest.iter().all(|&w| w == CANARY), "{tag}: remote canary overwritten");
                            cases += 1;
                        }
                    }
                }
            }
            eprintln!("expand_prepare v2 identity: {cases} cases bit-identical");
            Ok(())
        })();
        for p in owned {
            unsafe { cudaFree(p) };
        }
        result
    }
}
