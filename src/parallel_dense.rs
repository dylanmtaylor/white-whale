//! Output-row tensor parallelism. Each direction owns independent, growing
//! staging buffers; DEFAULT streams own the input and joined output lifetimes.
use super::{
    checked, ds_alloc_f32, ds_free, ds_set_device, ds_upload, finish_transient_allocation, prepare_dense_scratch, DenseShape,
    Matrix,
};
use crate::moe::MoeCache;
use anyhow::{bail, ensure, Context, Result};
use std::{
    ffi::{c_char, c_void, CStr},
    ptr,
};

unsafe extern "C" {
    /// Tokens per `ds_project` call of a `ds_tp_project_halves` call (the
    /// `WW_WOB_SLICES` slice length when it slices).
    fn ds_tp_halves_rows(batch: i32, packed: i32) -> i32;
    fn ds_tp_new(owner: i32, peer: i32, out: *mut *mut c_void) -> i32;
    fn ds_tp_destroy(link: *mut c_void);
    fn ds_tp_project(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        input: *const f32,
        out: *mut f32,
        home_parts: *mut f32,
        peer_input: *mut f32,
        peer_parts: *mut f32,
        home_wire: *mut f32,
        peer_wire: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds_tp_project_fused(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        input: *const f32,
        out: *mut f32,
        home_parts: *mut f32,
        peer_parts: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
        x_direct: i32,
    ) -> i32;
    fn ds_tp_project_split(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        input: *const f32,
        out_home: *mut f32,
        peer_input: *mut f32,
        out_peer: *mut f32,
        home_wire: *mut f32,
        peer_wire: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
    ) -> i32;
    fn ds_tp_project_halves(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        x_home: *const f32,
        x_peer_half: *const f32,
        x_full: *mut f32,
        out: *mut f32,
        home_parts: *mut f32,
        peer_input: *mut f32,
        peer_parts: *mut f32,
        home_send: *mut f32,
        home_receive: *mut f32,
        peer_send: *mut f32,
        peer_receive: *mut f32,
        peer_result: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds_tp_project_sliced(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        input: *const f32,
        home_parts: *mut f32,
        peer_input: *mut f32,
        peer_parts: *mut f32,
        home_wire: *mut f32,
        peer_wire: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
        bounds: *const i32,
        slices: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds_tp_land_slice(
        link: *mut c_void,
        k: i32,
        home_parts: *const f32,
        out: *mut f32,
        rows: i32,
        batch: i32,
        t0: i32,
        t1: i32,
        packed: i32,
    ) -> i32;
    fn ds_tp_drain_pair(link: *mut c_void);
    fn cudaGetErrorString(code: i32) -> *const c_char;
}

/// The staging shared by `ParallelDense::project` and `project_sliced`.
struct Staged {
    rows: i32,
    cols: i32,
    batch: i32,
    packed: bool,
    home_wire: *mut f32,
    peer_wire: *mut f32,
}

fn cuda(code: i32) -> Result<()> {
    if code < 0 {
        return checked(code);
    }
    if code != 0 {
        bail!(
            "parallel dense CUDA: {}",
            unsafe { CStr::from_ptr(cudaGetErrorString(code)) }.to_string_lossy()
        );
    }
    Ok(())
}

pub(super) fn eligible(rows: usize, cols: usize, groups: usize, mode: i32) -> bool {
    groups == 1
        && matches!(mode, 2 | 3 | 4 | 7)
        && rows.is_multiple_of(128)
        && cols.is_multiple_of(32)
        && rows.saturating_mul(cols) >= (32 << 20)
}

pub(super) struct PeerWeight {
    device: i32,
    ptr: *mut c_void,
}

impl PeerWeight {
    pub(super) fn ptr(&self) -> *const c_void {
        self.ptr
    }
    pub(super) fn device(&self) -> i32 {
        self.device
    }
}

/// R4-9 stage 3: the TP-dense decode projections whose wires are fused
/// (`wq_b` 32768 x 1280, `wo_b` 5120 x 8192): inputs up to `TP_MAX_COLS`
/// columns, peer halves up to `TP_MAX_HALF_ROWS` rows, modes 2/3/4/7. Shared
/// by `ParallelDense::project` and `Runtime::tp_input_target` (the direct
/// input producer must predict exactly the calls that fuse).
pub(super) fn fused_class(rows: usize, cols: usize, mode: i32) -> bool {
    cols <= crate::hop::TP_MAX_COLS && rows / 2 <= crate::hop::TP_MAX_HALF_ROWS && matches!(mode, 2 | 3 | 4 | 7)
}
impl Drop for PeerWeight {
    fn drop(&mut self) {
        unsafe { ds_free(self.device, self.ptr) };
    }
}
impl PeerWeight {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload(
        cache: &mut MoeCache,
        owner: i32,
        peer: i32,
        weights: &[u8],
        scales: *const u8,
        half: usize,
        cols: usize,
        mode: i32,
        transient: usize,
    ) -> Result<Self> {
        checked(unsafe { ds_set_device(peer) })?;
        let result = (|| {
            cache.reserve(peer, transient)?;
            let mut ptr = ptr::null_mut();
            let elements = half
                .checked_mul(cols)
                .context("tensor parallel size overflow")?;
            let offset = elements
                .checked_mul(if matches!(mode, 3 | 7) { 2 } else { 1 })
                .context("parallel weight offset overflow")?;
            ensure!(
                weights.len()
                    == offset
                        .checked_mul(2)
                        .context("parallel weight size overflow")?,
                "invalid TP shard weight size"
            );
            let scales = if scales.is_null() {
                ptr::null()
            } else {
                unsafe { scales.add((half / 32) * (cols / 32)) }
            };
            checked(unsafe {
                ds_upload(
                    peer,
                    &mut ptr,
                    weights[offset..].as_ptr().cast(),
                    scales.cast(),
                    half.try_into()?,
                    cols.try_into()?,
                    mode,
                )
            })?;
            Ok(Self { device: peer, ptr })
        })();
        checked(unsafe { ds_set_device(owner) })?;
        result
    }
}

struct Staging {
    device: i32,
    ptr: *mut f32,
    capacity: usize,
}
impl Staging {
    fn new(device: i32) -> Self {
        Self {
            device,
            ptr: ptr::null_mut(),
            capacity: 0,
        }
    }
    fn grow(&mut self, len: usize, cache: &mut MoeCache) -> Result<()> {
        self.grow_with(len, |device, len| {
            let bytes = len.checked_mul(size_of::<f32>()).context("TP staging size overflow")?;
            checked(unsafe { ds_set_device(device) })?;
            cache.reserve_transient(device, bytes)?;
            let mut ptr = ptr::null_mut();
            let status = unsafe { ds_alloc_f32(device, &mut ptr, len) };
            finish_transient_allocation(cache, device, len, &mut ptr, status, "tp-staging")
                .with_context(|| format!("growing TP staging on device {device} ({bytes} bytes)"))?;
            cache.top_up_floor(device, "tp-staging")?;
            Ok(ptr)
        })
    }

    fn grow_with(&mut self, len: usize, allocate: impl FnOnce(i32, usize) -> Result<*mut f32>) -> Result<()> {
        if self.capacity >= len {
            return Ok(());
        }
        let ptr = allocate(self.device, len)?;
        // A decode graph may have captured the old address.
        STAGING_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let old = std::mem::replace(
            self,
            Self {
                device: self.device,
                ptr,
                capacity: len,
            },
        );
        drop(old);
        Ok(())
    }

    /// `WW_PROMPT_BUFFER_RELEASE=1`: free a buffer above `floor` bytes; the
    /// next projection regrows it. Same free as growth's (`Drop`: `ds_free`,
    /// fenced against every stream of both GPUs under `WW_FREE_ALL_DEVICES=1`).
    fn release_above(&mut self, floor: usize) -> usize {
        self.release_with(floor, |device, ptr| unsafe { ds_free(device, ptr.cast()) })
    }

    fn release_with(&mut self, floor: usize, free: impl FnOnce(i32, *mut f32)) -> usize {
        let bytes = self.capacity * size_of::<f32>();
        if self.ptr.is_null() || !crate::runtime::prompt_release::above(bytes, floor) {
            return 0;
        }
        // A decode graph may have captured the address (as in `grow_with`).
        STAGING_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let ptr = std::mem::replace(&mut self.ptr, ptr::null_mut());
        self.capacity = 0;
        free(self.device, ptr);
        bytes
    }
}
impl Drop for Staging {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ds_free(self.device, self.ptr.cast()) };
        }
    }
}

static STAGING_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bumped whenever a tensor-parallel staging buffer moves (decode graphs that
/// captured a projection through it must be recaptured).
pub(crate) fn staging_epoch() -> u64 {
    STAGING_EPOCH.load(std::sync::atomic::Ordering::Relaxed)
}

struct Link {
    raw: *mut c_void,
    home_input: Staging,
    home_receive: Staging,
    peer_receive: Staging,
    peer_result: Staging,
    home_parts: Staging,
    peer_input: Staging,
    peer_parts: Staging,
    home_wire: Staging,
    peer_wire: Staging,
    packed_wire: bool,
}
impl Link {
    fn new(home: i32, peer: i32) -> Result<Self> {
        let mut raw = ptr::null_mut();
        cuda(unsafe { ds_tp_new(home, peer, &mut raw) })?;
        Ok(Self {
            raw,
            home_input: Staging::new(home),
            home_receive: Staging::new(home),
            peer_receive: Staging::new(peer),
            peer_result: Staging::new(peer),
            home_parts: Staging::new(home),
            peer_input: Staging::new(peer),
            peer_parts: Staging::new(peer),
            home_wire: Staging::new(home),
            peer_wire: Staging::new(peer),
            packed_wire: crate::env::var_os("WW_TP_DENSE_BF16_WIRE").is_some_and(|v| v == "1"),
        })
    }
}
impl Link {
    fn release_above(&mut self, floor: usize) -> usize {
        [
            &mut self.home_input,
            &mut self.home_receive,
            &mut self.peer_receive,
            &mut self.peer_result,
            &mut self.home_parts,
            &mut self.peer_input,
            &mut self.peer_parts,
            &mut self.home_wire,
            &mut self.peer_wire,
        ]
        .into_iter()
        .map(|s| s.release_above(floor))
        .sum()
    }
}
impl Drop for Link {
    fn drop(&mut self) {
        unsafe { ds_tp_destroy(self.raw) };
    }
}

pub(super) struct ParallelDense([Link; 2]);
impl ParallelDense {
    /// Grow the link's staging for one call and prepare the dense contexts'
    /// scratch (evict-and-retry, `prepare_dense_scratch`; the same buffers
    /// and decisions for every projection kind).
    #[allow(clippy::too_many_arguments)]
    fn stage(
        link: &mut Link,
        cache: &mut MoeCache,
        w: &Matrix,
        peer_device: i32,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        batch: usize,
        prefill: bool,
    ) -> Result<Staged> {
        let rows: i32 = w.rows.try_into()?;
        let cols: i32 = w.cols.try_into()?;
        let n_input = batch.checked_mul(w.cols).context("TP input overflow")?;
        let n_output = batch.checked_mul(w.rows).context("TP output overflow")?;
        ensure!(n_output <= i32::MAX as usize, "TP result too large");
        let batch: i32 = batch.try_into()?;
        link.home_parts.grow(n_output, cache)?;
        link.peer_input.grow(n_input, cache)?;
        link.peer_parts.grow(n_output / 2, cache)?;
        let packed = link.packed_wire && w.mode == 4 && batch > 128 && prefill;
        let (home_wire, peer_wire) = if packed {
            link.home_wire.grow(n_input.div_ceil(2), cache)?;
            let returned = if w.round_output { n_output / 2 } else { 0 };
            link.peer_wire
                .grow(n_input.max(returned).div_ceil(2), cache)?;
            (link.home_wire.ptr, link.peer_wire.ptr)
        } else {
            (ptr::null_mut(), ptr::null_mut())
        };
        for (ctx, dev) in [(home_ctx, w.device), (peer_ctx, peer_device)] {
            let shape = DenseShape {
                rows: rows / 2, cols, batch, groups: 1, mode: w.mode, full_rows: rows, prefill, lt_only: false,
            };
            prepare_dense_scratch(cache, ctx, dev, shape, "tp")?;
        }
        Ok(Staged { rows, cols, batch, packed, home_wire, peer_wire })
    }

    /// `WW_ENGRAM_RETURN_SLICED=1`: `project` with the peer's half returned
    /// in token slices (`bounds`, see `prompt_rebalance::engram_bounds`); the
    /// owner lands slice `k` (interleave of its tokens into `y`) and then
    /// `consume(k, t0, t1)` runs, slice by slice, so the consumer of the
    /// first tokens overlaps the copy of the later ones. Prompt calls only
    /// (no fused hop, no decode graph). Same GEMMs, same bytes: `y` equals
    /// the `project` output. On any error after the enqueue both devices
    /// are drained before returning (as `ds_tp_project` does).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_sliced(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x: *const f32,
        y: *mut f32,
        batch: usize,
        mx_tiles: i32,
        bounds: &[i32],
        mut consume: impl FnMut(usize, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        let slices = bounds.len().checked_sub(1).filter(|&n| (1..=8).contains(&n)).context("invalid TP return slices")?;
        // As `project`: consume any direct TP-input record made for this
        // input (prompt calls never take the fused path, so it is unused).
        if crate::hop::tp_input_direct() {
            crate::hop::take_direct(
                crate::hop::DIRECT_TP_INPUT,
                crate::hop::DirectRecord { device: w.device, key: w.cols, ptr: x as usize, rows: batch },
            );
        }
        let link = self
            .0
            .iter_mut()
            .find(|l| l.home_parts.device == w.device)
            .context("invalid tensor parallel owner")?;
        let raw = link.raw;
        let result = (|| {
            let Staged { rows, cols, batch, packed, home_wire, peer_wire } =
                Self::stage(link, cache, w, peer.device, home_ctx, peer_ctx, batch, true)?;
            let home_parts = link.home_parts.ptr;
            cuda(unsafe {
                ds_tp_project_sliced(
                    raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x,
                    home_parts,
                    link.peer_input.ptr,
                    link.peer_parts.ptr,
                    home_wire,
                    peer_wire,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    1,
                    mx_tiles,
                    bounds.as_ptr(),
                    slices as i32,
                )
            })?;
            let packed_output = i32::from(packed && w.round_output);
            let landed = (|| {
                for k in 0..slices {
                    let (t0, t1) = (bounds[k], bounds[k + 1]);
                    cuda(unsafe {
                        ds_tp_land_slice(raw, k as i32, home_parts, y, rows, batch, t0, t1, packed_output)
                    })?;
                    consume(k, t0 as usize, t1 as usize)?;
                }
                Ok(())
            })();
            if landed.is_err() {
                // Slices not landed may still be copying into `home_parts`.
                unsafe { ds_tp_drain_pair(raw) };
            }
            landed
        })();
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }

    pub(super) fn new(devices: [i32; 2]) -> Result<Self> {
        let [a, b] = devices;
        let links = [Link::new(a, b)?, Link::new(b, a)?];
        checked(unsafe { ds_set_device(a) })?;
        Ok(Self(links))
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x: *const f32,
        y: *mut f32,
        batch: usize,
        prefill: bool,
        mx_tiles: i32,
        decode: bool,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        // `WW_HOP_FUSION_TP_INPUT=direct`: take the input producer's record
        // (every call, so none outlives the call it was made for); a fused
        // call signals instead of pushing only on an exact match.
        let direct_input = crate::hop::tp_input_direct()
            && crate::hop::take_direct(
                crate::hop::DIRECT_TP_INPUT,
                crate::hop::DirectRecord { device: w.device, key: w.cols, ptr: x as usize, rows: batch },
            );
        let link = self
            .0
            .iter_mut()
            .find(|l| l.home_parts.device == w.device)
            .context("invalid tensor parallel owner")?;
        let result = (|| {
            let Staged { rows, cols, batch, packed, home_wire, peer_wire } =
                Self::stage(link, cache, w, peer.device, home_ctx, peer_ctx, batch, prefill)?;
            // `WW_HOP_FUSION=tp` (R4-9 stage 3): decode calls of the fused
            // shape class (`wq_b`, `wo_b`) with rows within the landing bound
            // run both wires as fused hops. Decode wires are fp32 both ways
            // (`packed` needs > 128 rows and a prompt call), so the same
            // bytes move; the staging buffers above are grown exactly as on
            // the copy path (mode 2 pushes from `peer_parts`).
            let fuse = decode && !packed && {
                let class = fused_class(w.rows, w.cols, w.mode);
                if !class {
                    crate::hop::tp_other_shape();
                }
                class
                    && crate::hop::plan(crate::hop::Channel::Tp, batch as usize)
                        == Some(crate::hop::Decision::Fuse)
            };
            if fuse {
                let status = unsafe {
                    ds_tp_project_fused(
                        link.raw,
                        home_ctx,
                        peer_ctx,
                        w.ptr,
                        peer.ptr,
                        x,
                        y,
                        link.home_parts.ptr,
                        link.peer_parts.ptr,
                        rows,
                        cols,
                        batch,
                        w.mode,
                        w.round_output.into(),
                        prefill.into(),
                        mx_tiles,
                        i32::from(direct_input),
                    )
                };
                if status != 0 {
                    crate::hop::disable("fused TP projection failed");
                }
                cuda(status)?;
                crate::hop::fused(crate::hop::Channel::Tp);
                if direct_input {
                    crate::hop::tp_input_direct_done();
                }
                return Ok(());
            }
            cuda(unsafe {
                ds_tp_project(
                    link.raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x,
                    y,
                    link.home_parts.ptr,
                    link.peer_input.ptr,
                    link.peer_parts.ptr,
                    home_wire,
                    peer_wire,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    prefill.into(),
                    mx_tiles,
                )
            })
        })();
        // Cache reservations and partial allocation failures may leave the peer current.
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }
}

impl ParallelDense {
    /// Device bytes of both links' staging buffers on `device` (the
    /// `WW_PROMPT_LANES` accounting: each lane owns one link set).
    pub(super) fn device_bytes(&self, device: i32) -> usize {
        self.0
            .iter()
            .flat_map(|l| {
                [
                    &l.home_input,
                    &l.home_receive,
                    &l.peer_receive,
                    &l.peer_result,
                    &l.home_parts,
                    &l.peer_input,
                    &l.peer_parts,
                    &l.home_wire,
                    &l.peer_wire,
                ]
            })
            .filter(|s| s.device == device)
            .map(|s| s.capacity * size_of::<f32>())
            .sum()
    }
    /// `WW_PROMPT_BUFFER_RELEASE=1`: free both links' staging buffers above
    /// `floor` bytes (prompt-sized; decode needs a few MiB). Returns bytes.
    pub(super) fn release_above(&mut self, floor: usize) -> usize {
        self.0.iter_mut().map(|l| l.release_above(floor)).sum()
    }

    fn link(&mut self, w: &Matrix) -> Result<&mut Link> {
        self.0
            .iter_mut()
            .find(|l| l.home_parts.device == w.device)
            .context("invalid tensor parallel owner")
    }

    /// Head-parallel prefill: the output-row halves stay on the device that
    /// computed them (`out_home`: rows [0, rows/2), `out_peer`: the rest).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_split(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x: *const f32,
        out_home: *mut f32,
        out_peer: *mut f32,
        batch: usize,
        prefill: bool,
        mx_tiles: i32,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        let link = self.link(w)?;
        let result = (|| {
            let (rows, cols): (i32, i32) = (w.rows.try_into()?, w.cols.try_into()?);
            let n_input = batch.checked_mul(w.cols).context("TP input overflow")?;
            link.peer_input.grow(n_input, cache)?;
            let packed = link.packed_wire && w.mode == 4 && batch > 128;
            let (home_wire, peer_wire) = if packed {
                link.home_wire.grow(n_input.div_ceil(2), cache)?;
                link.peer_wire.grow(n_input.div_ceil(2), cache)?;
                (link.home_wire.ptr, link.peer_wire.ptr)
            } else {
                (ptr::null_mut(), ptr::null_mut())
            };
            let batch: i32 = batch.try_into()?;
            for (ctx, dev) in [(home_ctx, w.device), (peer_ctx, peer.device)] {
                let shape = DenseShape {
                    rows: rows / 2, cols, batch, groups: 1, mode: w.mode, full_rows: rows, prefill, lt_only: false,
                };
                prepare_dense_scratch(cache, ctx, dev, shape, "tp")?;
            }
            cuda(unsafe {
                ds_tp_project_split(
                    link.raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x,
                    out_home,
                    link.peer_input.ptr,
                    out_peer,
                    home_wire,
                    peer_wire,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    prefill.into(),
                    mx_tiles,
                )
            })
        })();
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }

    /// Head-parallel prefill: the input arrives as column halves on the two
    /// devices; the output is gathered on the owner exactly like `project`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_halves(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x_home: *const f32,
        x_peer_half: *const f32,
        y: *mut f32,
        batch: usize,
        prefill: bool,
        mx_tiles: i32,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        let link = self.link(w)?;
        let result = (|| {
            let (rows, cols): (i32, i32) = (w.rows.try_into()?, w.cols.try_into()?);
            let n_input = batch.checked_mul(w.cols).context("TP input overflow")?;
            let n_output = batch.checked_mul(w.rows).context("TP output overflow")?;
            link.home_input.grow(n_input, cache)?;
            link.home_parts.grow(n_output, cache)?;
            link.peer_input.grow(n_input, cache)?;
            link.peer_parts.grow(n_output / 2, cache)?;
            // bf16 wires (two values per f32 slot): input halves each way and
            // the peer's output half.
            let wire = n_input.div_ceil(4);
            link.home_wire.grow(wire, cache)?;
            link.peer_wire.grow(wire, cache)?;
            link.home_receive.grow(wire, cache)?;
            link.peer_receive.grow(wire, cache)?;
            link.peer_result.grow(n_output.div_ceil(4), cache)?;
            let batch: i32 = batch.try_into()?;
            // `WW_WOB_SLICES`: each projection of a sliced call sees one slice.
            let rows_per_call = unsafe { ds_tp_halves_rows(batch, w.round_output.into()) };
            for (ctx, dev) in [(home_ctx, w.device), (peer_ctx, peer.device)] {
                let shape = DenseShape {
                    rows: rows / 2, cols, batch: rows_per_call, groups: 1, mode: w.mode, full_rows: rows, prefill,
                    lt_only: false,
                };
                prepare_dense_scratch(cache, ctx, dev, shape, "tp-halves")?;
            }
            cuda(unsafe {
                ds_tp_project_halves(
                    link.raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x_home,
                    x_peer_half,
                    link.home_input.ptr,
                    y,
                    link.home_parts.ptr,
                    link.peer_input.ptr,
                    link.peer_parts.ptr,
                    link.home_wire.ptr,
                    link.home_receive.ptr,
                    link.peer_wire.ptr,
                    link.peer_receive.ptr,
                    link.peer_result.ptr,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    prefill.into(),
                    mx_tiles,
                )
            })
        })();
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{ds_project, Runtime};
    use std::path::Path;

    #[test]
    fn tp_staging_growth_recovers_only_malloc_failure_before_replacing_storage() {
        use super::super::finish_f32_allocation;
        use std::mem::ManuallyDrop;
        const LEN: usize = 12_669_440 / size_of::<f32>();
        for (pooled, first, retry, progress, expected_retries, success) in [
            (true, 0, 0, false, 0, true),
            (true, -1, 0, true, 0, false), // setup/publication error
            (true, 2, 0, false, 1, true),
            (true, 2, -1, true, 1, false),
            (true, 2, 2, false, 1, false), // exhausted eligible victims
            (true, 2, 2, true, 2, true),
            (false, 2, 2, true, 1, false),
        ] {
            let mut retries = 0;
            let mut pressure = Vec::new();
            // Sentinels are not CUDA allocations. Never hand one to a destructor.
            let mut old = 0.;
            let mut new = 0.;
            let old_ptr = if success { ptr::null_mut() } else { &mut old };
            let mut staging = ManuallyDrop::new(Staging { device: 1, ptr: old_ptr, capacity: LEN / 2 });
            let result = staging.grow_with(LEN, |device, len| {
                assert_eq!((device, len * size_of::<f32>()), (1, 12_669_440));
                finish_f32_allocation(first, pooled, || {
                    retries += 1;
                    if retries == 1 { retry } else { 0 }
                }, |again| {
                    pressure.push(again);
                    Ok(!again || progress)
                })?;
                Ok(&mut new)
            });
            assert_eq!((retries, result.is_ok()), (expected_retries, success));
            assert_eq!(pressure.len(), usize::from(first == 2) + usize::from(pooled && first == 2 && retry == 2));
            if success {
                assert_eq!((staging.ptr, staging.capacity), (&mut new as *mut _, LEN));
                staging.grow_with(LEN, |_, _| panic!("capacity hit retried")).unwrap();
            } else {
                assert_eq!((staging.ptr, staging.capacity), (old_ptr, LEN / 2));
            }
        }
    }

    #[test]
    fn prompt_release_frees_only_buffers_above_the_floor_and_moves_the_epoch() {
        use std::mem::ManuallyDrop;
        let mut sentinel = 0f32;
        let floor = 128 << 20;
        // A 12288-row wq_b gather (12288 x 32768 f32), as after a mixed prompt step.
        let big = 12288 * 32768;
        let mut staging = ManuallyDrop::new(Staging { device: 1, ptr: &mut sentinel, capacity: big });
        let before = staging_epoch();
        let mut freed = Vec::new();
        assert_eq!(staging.release_with(floor, |d, p| freed.push((d, p))), big * 4);
        assert_eq!(freed, vec![(1, &mut sentinel as *mut f32)]);
        assert!(staging.ptr.is_null() && staging.capacity == 0);
        assert!(staging_epoch() > before, "captured graphs must see the move");
        // Released again: nothing left to free.
        assert_eq!(staging.release_with(floor, |_, _| panic!("double free")), 0);
        // Decode-sized (a 60-row head gather: 60 x 129280 f32 = 31 MB) stays.
        let mut small = ManuallyDrop::new(Staging { device: 0, ptr: &mut sentinel, capacity: 60 * 129_280 });
        assert_eq!(small.release_with(floor, |_, _| panic!("decode buffer freed")), 0);
        assert_eq!((small.ptr, small.capacity), (&mut sentinel as *mut f32, 60 * 129_280));
        // The freed buffer regrows on the next projection like a fresh one.
        let mut regrown = 0f32;
        staging.grow_with(512 * 32768, |d, len| {
            assert_eq!((d, len), (1, 512 * 32768));
            Ok(&mut regrown)
        }).unwrap();
        assert_eq!((staging.ptr, staging.capacity), (&mut regrown as *mut f32, 512 * 32768));
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_matrix(
        cache: &mut MoeCache,
        owner: i32,
        peer: i32,
        mode: i32,
        weights: &[u8],
        scales: &[u8],
        rows: usize,
        cols: usize,
        split: bool,
    ) -> Result<Matrix> {
        let local = if split { rows / 2 } else { rows };
        let data = weights.as_ptr().cast();
        let scale_ptr = if scales.is_empty() {
            ptr::null()
        } else {
            scales.as_ptr()
        };
        let other = if split {
            Some(PeerWeight::upload(
                cache, owner, peer, weights, scale_ptr, local, cols, mode, 0,
            )?)
        } else {
            None
        };
        let mut raw = ptr::null_mut();
        checked(unsafe {
            ds_upload(
                owner,
                &mut raw,
                data,
                scale_ptr.cast(),
                local as i32,
                cols as i32,
                mode,
            )
        })?;
        Ok(Matrix {
            full: std::ptr::null_mut(),
            peer: other,
            device: owner,
            ptr: raw,
            rows,
            cols,
            mode,
            round_output: mode != 3 && mode != 7,
        })
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and two peer-accessible inference GPUs"]
    fn wide_bf16_wire_matches_f32_transport_with_both_return_formats() -> Result<()> {
        let pack = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        let (rows, cols, batch) = (1024, 256, 131);
        let weights: Vec<_> = (0..rows * cols).map(|i| (i * 37 % 77 + 11) as u8).collect();
        let scales = vec![127; rows * cols / 1024];
        let input: Vec<_> = (0..batch * cols)
            .map(|i| ((i * 79 % 193) as f32 - 96.3) / 17.1)
            .collect();
        assert!(input.iter().any(|&x| half::bf16::from_f32(x).to_f32() != x));
        for owner in [0, 1] {
            rt.layer(if owner == 0 { 0 } else { 20 })?;
            let mut matrix = upload_matrix(
                &mut rt.moe_cache,
                owner,
                1 - owner,
                4,
                &weights,
                &scales,
                rows,
                cols,
                true,
            )?;
            let x = rt.to_device(&input)?;
            for round in [false, true] {
                matrix.round_output = round;
                let mut results = Vec::new();
                for packed in [false, true] {
                    for link in &mut parallel.0 {
                        link.packed_wire = packed;
                    }
                    let mut out = rt.buffer(batch * rows)?;
                    parallel.project(
                        &mut rt.moe_cache,
                        &matrix,
                        rt.contexts[&owner],
                        rt.contexts[&(1 - owner)],
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        batch,
                        true,
                        1,
                        false,
                    )?;
                    results.push(rt.to_host(&out)?);
                }
                assert_eq!(results[0], results[1], "owner {owner}, rounded {round}");
                assert_eq!(
                    results[1]
                        .chunks_exact(rows)
                        .flat_map(|row| &row[rows / 2..])
                        .all(|&v| half::bf16::from_f32(v).to_f32() == v),
                    round
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two peer-accessible inference GPUs"]
    fn peer_dense_preserves_shard_order_and_split_k_in_both_directions() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let pack = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        let (rows, cols) = (2048usize, 1024usize);
        let mut state = 17u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 23) as i32 - 256) as f32 / 32.
        };
        for mode in [2, 4, 3, 7] {
            let (data, scales) = if mode == 2 || mode == 4 {
                // E4M3 normal numbers with both signs and independently varying block scales.
                let weights = (0..rows * cols)
                    .map(|_| {
                        let v = next();
                        (((v.abs() * 9.) as u8) + 16) | if v < 0. { 0x80 } else { 0 }
                    })
                    .collect::<Vec<_>>();
                let scales = (0..(rows / 32) * (cols / 32))
                    .map(|i| (125 + (i * 17) % 5) as u8)
                    .collect();
                (weights, scales)
            } else {
                let words = (0..rows * cols)
                    .flat_map(|_| half::bf16::from_f32(next()).to_le_bytes())
                    .collect();
                (words, vec![])
            };
            let mut matrices = Vec::new();
            for (owner, peer) in [(0, 1), (1, 0)] {
                matrices.push((
                    upload_matrix(
                        &mut rt.moe_cache,
                        owner,
                        peer,
                        mode,
                        &data,
                        &scales,
                        rows,
                        cols,
                        false,
                    )?,
                    upload_matrix(
                        &mut rt.moe_cache,
                        owner,
                        peer,
                        mode,
                        &data,
                        &scales,
                        rows,
                        cols,
                        true,
                    )?,
                ));
            }
            let mut pending = Vec::new();
            let mut shapes = vec![
                (1usize, false, 1),
                (8, false, 1),
                (129, true, 1),
                (129, false, 1),
                (3, false, 1),
            ];
            if mode == 4 {
                shapes.extend([(33, true, 2), (64, true, 4), (129, true, 4)]);
            } else if mode == 7 {
                shapes.extend([
                    (9, false, 2),
                    (16, false, 2),
                    (17, false, 4),
                    (32, false, 4),
                    (49, false, 4),
                    (97, false, 4),
                    (129, false, 4),
                    (511, false, 4),
                    (512, false, 4),
                ]);
            }
            for (batch, prefill, tiles) in shapes {
                for (owner, (full, shards)) in matrices.iter().enumerate() {
                    rt.layer(if owner == 0 { 0 } else { 20 })?;
                    let input: Vec<_> = (0..batch * cols).map(|_| next()).collect();
                    let x = rt.to_device(&input)?;
                    let mut expected = rt.buffer(batch * rows)?;
                    let mut out = rt.buffer(batch * rows)?;
                    let ctx = rt.contexts[&(owner as i32)];
                    let other = rt.contexts[&(1 - owner as i32)];
                    checked(unsafe {
                        ds_project(
                            ctx,
                            full.ptr,
                            x.as_ptr(),
                            expected.as_mut_ptr(),
                            rows as i32,
                            cols as i32,
                            batch as i32,
                            1,
                            mode,
                            full.round_output.into(),
                            prefill.into(),
                            1,
                            rows as i32,
                        )
                    })?;
                    parallel.project(
                        &mut rt.moe_cache,
                        shards,
                        ctx,
                        other,
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        batch,
                        prefill,
                        tiles,
                        false,
                    )?;
                    pending.push((expected, out));
                }
            }
            for (expected, out) in pending {
                let a = rt.to_host(&expected)?;
                let b = rt.to_host(&out)?;
                // GEMM may choose a different reduction tree when output width changes.
                // Packed kernels retain the original split count and identical outputs.
                if mode == 2 {
                    for (a, b) in a.into_iter().zip(b) {
                        assert!(
                            (a - b).abs() <= a.abs().max(b.abs()) / 128. + 1e-4,
                            "sharded GEMM {a} vs {b}"
                        );
                    }
                } else {
                    assert_eq!(a, b, "packed mode {mode}");
                }
            }
        }
        Ok(())
    }

    /// Decode tensor-parallel `wo_b` (`WW_DECODE_TP=1`): the column-halves
    /// projection (`project_halves`, input halves on the two GPUs) against the
    /// gathered projection (`project`, the single-path `wo_b`) at the real
    /// 5,120 x 8,192 shape, decode row counts 1..=16 plus 32, 64 and 129,
    /// `prefill` 0 and 1, `round_output` 0 and 1, inputs BF16-exact (production:
    /// `wo_a` rounds) and not. Bit-identical: `project_halves` may cross the
    /// input as BF16, which `prepare` rounds to anyway.
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two peer-accessible inference GPUs"]
    fn cuda_tp_wo_b_halves_match_gathered_projection() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let pack = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        let (rows, cols) = (5120usize, 8192usize);
        let mut state = 29u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let weights: Vec<u8> = (0..rows * cols)
            .map(|_| {
                let b = (next() >> 24) as u8;
                if b & 0x7f == 0x7f { b ^ 1 } else { b }
            })
            .collect();
        let scales: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| 112 + (next() % 24) as u8).collect();
        let mut compared = 0usize;
        for owner in [0i32, 1] {
            let peer = 1 - owner;
            rt.layer(if owner == 0 { 0 } else { 20 })?;
            let mut matrix = upload_matrix(&mut rt.moe_cache, owner, peer, 4, &weights, &scales, rows, cols, true)?;
            for batch in (1..=16).chain([32, 64, 129]) {
                for bf16_inputs in [false, true] {
                    let input: Vec<f32> = (0..batch * cols)
                        .map(|_| {
                            let r = next();
                            let v = ((r % 20001) as f32 / 10000. - 1.) * 2f32.powi((r >> 28) as i32 - 8);
                            if bf16_inputs { half::bf16::from_f32(v).to_f32() } else { v }
                        })
                        .collect();
                    let hc = cols / 2;
                    let lo: Vec<f32> = input.chunks_exact(cols).flat_map(|r| &r[..hc]).copied().collect();
                    let hi: Vec<f32> = input.chunks_exact(cols).flat_map(|r| &r[hc..]).copied().collect();
                    let x = rt.to_device(&input)?;
                    let x_home = rt.to_device(&lo)?;
                    let x_peer = rt.on_device(peer, |rt| rt.to_device(&hi))?;
                    for round in [false, true] {
                        matrix.round_output = round;
                        for prefill in [false, true] {
                            let mut want = rt.buffer(batch * rows)?;
                            let mut got = rt.buffer(batch * rows)?;
                            let (home_ctx, peer_ctx) = (rt.contexts[&owner], rt.contexts[&peer]);
                            parallel.project(&mut rt.moe_cache, &matrix, home_ctx, peer_ctx, x.as_ptr(), want.as_mut_ptr(), batch, prefill, 1, false)?;
                            parallel.project_halves(
                                &mut rt.moe_cache,
                                &matrix,
                                home_ctx,
                                peer_ctx,
                                x_home.as_ptr(),
                                x_peer.as_ptr(),
                                got.as_mut_ptr(),
                                batch,
                                prefill,
                                1,
                            )?;
                            let (a, b) = (rt.to_host(&want)?, rt.to_host(&got)?);
                            assert!(a.iter().all(|v| v.is_finite()), "non-finite reference");
                            let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                            assert_eq!(
                                diff, 0,
                                "owner {owner} batch {batch} bf16 {bf16_inputs} round {round} prefill {prefill}: {diff} outputs differ"
                            );
                            compared += a.len();
                        }
                    }
                }
            }
        }
        eprintln!("tp wo_b halves: {compared} outputs bit-identical");
        Ok(())
    }

    /// `WW_HOP_FUSION=tp` identity on the hardware (R4-9 stage 3): the fused
    /// decode projection (`ds_tp_project_fused`: input push + peer poller,
    /// the peer half projected locally and pushed into the owner's return
    /// landing, or with `WW_HOP_FUSION_TP_RETURN=direct` stored straight
    /// into it for modes 3/4/7; owner poller, `interleave_split`)
    /// produces exactly the bytes of the copy path (`ds_tp_project`), for
    /// modes 2/3/4/7, both owners, 1/8/48 rows, flag and event mode, with the
    /// landings poisoned and the peer held by a 20 ms spin so only the
    /// waits order the reads. Negative control: skipping the owner's return
    /// wait must leave the poison in the peer half of every row. Each case
    /// runs with `WW_DECODE_FUSE` off, `hop` and `prep,hop` armed (the waits
    /// spin inside their consumers, the direct return publishes from its
    /// split sum, the projections round their input themselves).
    /// Run (GPU agent, `WW_TEST_PACK` as for the other TP tests):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=... \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_hop_fusion_tp_wire_matches_copy -- --ignored --nocapture
    /// (once more with `WW_HOP_FUSION_TP_RETURN=direct` for the direct
    /// return; the choice is read once per process).
    #[test]
    #[ignore = "requires WW_TEST_PACK and two peer-accessible inference GPUs"]
    fn cuda_hop_fusion_tp_wire_matches_copy() -> Result<()> {
        use crate::hop::test_ffi::*;
        unsafe extern "C" {
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
            fn cudaDeviceSynchronize() -> i32;
        }
        const SPIN_NS: u64 = 20_000_000;
        let _lock = crate::hop::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pack = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        // The fused class at its widest: 2 x 16384 rows would need 4 GiB of
        // test weights per mode; 4096 x 8192 covers the widest input and a
        // 2048-row half (the class bound is a capacity check, not a shape).
        let (rows, cols) = (4096usize, 8192usize);
        let bound = 48usize;
        let caps = crate::hop::capacities(
            crate::hop::Channels { tp: true, ..Default::default() },
            bound,
        );
        let mut state = 29u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 23) as i32 - 256) as f32 / 32.
        };
        let mut booted = false;
        let result = (|| -> Result<()> {
            for flag_mode in [1, 0] {
                checked(unsafe { ds_set_device(0) })?;
                cuda(unsafe { ds_hop_init(0, 1, caps.as_ptr(), 10_000_000_000, flag_mode, 0, 1) })?;
                booted = true;
                for mode in [2, 3, 4, 7] {
                    let (data, scales) = if mode == 2 || mode == 4 {
                        let weights = (0..rows * cols)
                            .map(|_| {
                                let v = next();
                                (((v.abs() * 9.) as u8) + 16) | if v < 0. { 0x80 } else { 0 }
                            })
                            .collect::<Vec<_>>();
                        let scales = (0..(rows / 32) * (cols / 32)).map(|i| (125 + (i * 17) % 5) as u8).collect();
                        (weights, scales)
                    } else {
                        let words = (0..rows * cols).flat_map(|_| half::bf16::from_f32(next()).to_le_bytes()).collect();
                        (words, vec![])
                    };
                    for (owner, peer) in [(0i32, 1i32), (1, 0)] {
                        rt.layer(if owner == 0 { 0 } else { 20 })?;
                        let shards =
                            upload_matrix(&mut rt.moe_cache, owner, peer, mode, &data, &scales, rows, cols, true)?;
                        let ctx = rt.contexts[&owner];
                        let other = rt.contexts[&peer];
                        for batch in [1usize, 8, bound] {
                            let input: Vec<_> = (0..batch * cols).map(|_| next()).collect();
                            let x = rt.to_device(&input)?;
                            let mut expected = rt.buffer(batch * rows)?;
                            // The copy path (decode-shaped: not a prompt call).
                            parallel.project(
                                &mut rt.moe_cache, &shards, ctx, other, x.as_ptr(), expected.as_mut_ptr(),
                                batch, false, 1, false,
                            )?;
                            let want = rt.to_host(&expected)?;
                            let link = parallel.link(&shards)?;
                            let half = rows / 2;
                            // `WW_DECODE_FUSE` (src/decode_fuse.rs): off, hop (the waits folded into the peer's first
                            // projection launch and the owner's interleave, the direct return's signal into the peer's
                            // split sum), prep + hop. The negative control keeps the folded wait skipped too.
                            use crate::decode_fuse::{HOP, PREP};
                            for fuse in [0, HOP, PREP | HOP] {
                            let _armed = crate::decode_fuse::arm_mask(fuse);
                            for skip in [false, true] {
                                let mut out = rt.buffer(batch * rows)?;
                                for (device, kind) in [(peer, crate::hop::KIND_TP_IN), (owner, crate::hop::KIND_TP_RET)] {
                                    checked(unsafe { ds_set_device(device) })?;
                                    cuda(unsafe { cudaMemset(ds_hop_landing(device, kind), 0xff, caps[kind as usize] as usize) })?;
                                    cuda(unsafe { cudaDeviceSynchronize() })?;
                                }
                                // Hold the peer: its half lands late.
                                cuda(unsafe { ds_hop_debug_spin(peer, SPIN_NS) })?;
                                if skip {
                                    ds_hop_test_skip_next_wait(crate::hop::KIND_TP_RET);
                                }
                                checked(unsafe { ds_set_device(owner) })?;
                                cuda(unsafe {
                                    ds_tp_project_fused(
                                        link.raw, ctx, other, shards.ptr, shards.peer.as_ref().unwrap().ptr(),
                                        x.as_ptr(), out.as_mut_ptr(), link.home_parts.ptr, link.peer_parts.ptr,
                                        rows as i32, cols as i32, batch as i32, mode, shards.round_output.into(), 0, 1, 0,
                                    )
                                })?;
                                let got = rt.to_host(&out)?;
                                for device in [0, 1] {
                                    checked(unsafe { ds_set_device(device) })?;
                                    cuda(unsafe { cudaDeviceSynchronize() })?;
                                }
                                checked(unsafe { ds_set_device(owner) })?;
                                let what = format!("flag {flag_mode} mode {mode} owner {owner} batch {batch} fuse {fuse}");
                                if skip {
                                    ensure!(
                                        got.chunks_exact(rows)
                                            .all(|row| row[half..].iter().all(|v| v.to_bits() == u32::MAX)),
                                        "{what}: the negative control saw the peer half (the harness cannot see races)"
                                    );
                                    ensure!(
                                        got.chunks_exact(rows).zip(want.chunks_exact(rows)).all(|(g, w)| {
                                            g[..half].iter().zip(&w[..half]).all(|(a, b)| a.to_bits() == b.to_bits())
                                        }),
                                        "{what}: the home half differs"
                                    );
                                } else {
                                    ensure!(
                                        got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                                        "{what}: fused output differs from the copy path"
                                    );
                                }
                            }
                            }
                        }
                    }
                }
                let mut counters = [0u64; 5];
                cuda(unsafe { ds_hop_counters(counters.as_mut_ptr()) })?;
                ensure!(counters[0] == 0 && counters[1] == 0, "timeouts/violations {counters:?}");
                ensure!(unsafe { ds_hop_test_skipped_waits() } == 72, "negative controls run (24 per fuse arm)");
                unsafe { ds_hop_shutdown() };
                booted = false;
            }
            Ok(())
        })();
        if booted {
            unsafe { ds_hop_shutdown() };
        }
        result
    }

    /// `WW_HOP_FUSION_TP_INPUT=direct` identity on the hardware (R4-9
    /// §10.13): the real `wq_b` input producer, the q norm
    /// (`ds4_attn_normalize_to`, width 1280), runs late on the owner's legacy
    /// stream (behind a 20 ms spin) and stores into the peer's TP-input
    /// landing; `ds_tp_project_fused(.., x_direct = 1)` signals instead of
    /// pushing. Against the copy path on the same normalized input: the
    /// output, the landing and the owner's own normalized input are
    /// bit-identical, modes 2/3/4/7, both owners, 1/8/48 rows, flag and event
    /// mode. Negative control: skipping the peer's input wait makes the peer
    /// half of every row differ (it projected the poison). Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=... \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_hop_fusion_tp_input_direct_matches_copy -- --ignored --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK and two peer-accessible inference GPUs"]
    fn cuda_hop_fusion_tp_input_direct_matches_copy() -> Result<()> {
        use crate::hop::test_ffi::*;
        unsafe extern "C" {
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn ds4_attn_normalize_to(dev: i32, x: *mut f32, gamma: *const f32, width: i32, batch: i32, remote: *mut f32) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        }
        const SPIN_NS: u64 = 20_000_000;
        let _lock = crate::hop::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pack = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        // `wq_b`'s input width; 4096 rows keep the test weights small.
        let (rows, cols) = (4096usize, 1280usize);
        let bound = 48usize;
        let caps = crate::hop::capacities(crate::hop::Channels { tp: true, ..Default::default() }, bound);
        let mut state = 31u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 23) as i32 - 256) as f32 / 32.
        };
        let mut booted = false;
        let result = (|| -> Result<()> {
            for flag_mode in [1, 0] {
                checked(unsafe { ds_set_device(0) })?;
                cuda(unsafe { ds_hop_init(0, 1, caps.as_ptr(), 10_000_000_000, flag_mode, 0, 1) })?;
                booted = true;
                for mode in [2, 3, 4, 7] {
                    let (data, scales) = if mode == 2 || mode == 4 {
                        let weights = (0..rows * cols)
                            .map(|_| {
                                let v = next();
                                (((v.abs() * 9.) as u8) + 16) | if v < 0. { 0x80 } else { 0 }
                            })
                            .collect::<Vec<_>>();
                        let scales = (0..(rows / 32) * (cols / 32)).map(|i| (125 + (i * 17) % 5) as u8).collect();
                        (weights, scales)
                    } else {
                        let words = (0..rows * cols).flat_map(|_| half::bf16::from_f32(next()).to_le_bytes()).collect();
                        (words, vec![])
                    };
                    for (owner, peer) in [(0i32, 1i32), (1, 0)] {
                        rt.layer(if owner == 0 { 0 } else { 20 })?;
                        let shards =
                            upload_matrix(&mut rt.moe_cache, owner, peer, mode, &data, &scales, rows, cols, true)?;
                        let ctx = rt.contexts[&owner];
                        let other = rt.contexts[&peer];
                        let gamma_host: Vec<f32> = (0..cols).map(|_| 1. + next() / 64.).collect();
                        let gamma = rt.to_device(&gamma_host)?;
                        for batch in [1usize, 8, bound] {
                            let input: Vec<_> = (0..batch * cols).map(|_| next()).collect();
                            // Reference: normalize locally, then the copy path.
                            let mut x_ref = rt.to_device(&input)?;
                            cuda(unsafe {
                                ds4_attn_normalize_to(owner, x_ref.as_mut_ptr(), gamma.as_ptr(), cols as i32, batch as i32, ptr::null_mut())
                            })?;
                            let mut expected = rt.buffer(batch * rows)?;
                            parallel.project(
                                &mut rt.moe_cache, &shards, ctx, other, x_ref.as_ptr(), expected.as_mut_ptr(),
                                batch, false, 1, false,
                            )?;
                            let want = rt.to_host(&expected)?;
                            let want_x = rt.to_host(&x_ref)?;
                            let link = parallel.link(&shards)?;
                            let half = rows / 2;
                            for skip in [false, true] {
                                let mut out = rt.buffer(batch * rows)?;
                                let mut x = rt.to_device(&input)?;
                                for (device, kind) in [(peer, crate::hop::KIND_TP_IN), (owner, crate::hop::KIND_TP_RET)] {
                                    checked(unsafe { ds_set_device(device) })?;
                                    cuda(unsafe { cudaMemset(ds_hop_landing(device, kind), 0xff, caps[kind as usize] as usize) })?;
                                    cuda(unsafe { cudaDeviceSynchronize() })?;
                                }
                                checked(unsafe { ds_set_device(owner) })?;
                                cuda(unsafe { cudaDeviceSynchronize() })?;
                                // The producer, late: the q norm with the landing as remote.
                                cuda(unsafe { ds_hop_debug_spin(owner, SPIN_NS) })?;
                                let landing = ds_hop_landing(peer, crate::hop::KIND_TP_IN).cast::<f32>();
                                cuda(unsafe {
                                    ds4_attn_normalize_to(owner, x.as_mut_ptr(), gamma.as_ptr(), cols as i32, batch as i32, landing)
                                })?;
                                if skip {
                                    ds_hop_test_skip_next_wait(crate::hop::KIND_TP_IN);
                                }
                                cuda(unsafe {
                                    ds_tp_project_fused(
                                        link.raw, ctx, other, shards.ptr, shards.peer.as_ref().unwrap().ptr(),
                                        x.as_ptr(), out.as_mut_ptr(), link.home_parts.ptr, link.peer_parts.ptr,
                                        rows as i32, cols as i32, batch as i32, mode, shards.round_output.into(), 0, 1, 1,
                                    )
                                })?;
                                for device in [0, 1] {
                                    checked(unsafe { ds_set_device(device) })?;
                                    cuda(unsafe { cudaDeviceSynchronize() })?;
                                }
                                checked(unsafe { ds_set_device(owner) })?;
                                let got = rt.to_host(&out)?;
                                let got_x = rt.to_host(&x)?;
                                let mut landed = vec![0f32; batch * cols];
                                checked(unsafe { ds_set_device(peer) })?;
                                cuda(unsafe {
                                    cudaMemcpy(landed.as_mut_ptr().cast(), landing.cast(), batch * cols * 4, 2)
                                })?;
                                checked(unsafe { ds_set_device(owner) })?;
                                let what = format!("flag {flag_mode} mode {mode} owner {owner} batch {batch} skip {skip}");
                                let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
                                ensure!(same(&got_x, &want_x), "{what}: the owner's normalized input differs");
                                ensure!(same(&landed, &want_x), "{what}: the landing differs from the owner's input");
                                if skip {
                                    ensure!(
                                        got.chunks_exact(rows)
                                            .zip(want.chunks_exact(rows))
                                            .all(|(g, w)| !same(&g[half..], &w[half..])),
                                        "{what}: the negative control's peer half matched (the harness cannot see races)"
                                    );
                                    ensure!(
                                        got.chunks_exact(rows).zip(want.chunks_exact(rows)).all(|(g, w)| same(&g[..half], &w[..half])),
                                        "{what}: the home half differs"
                                    );
                                } else {
                                    ensure!(same(&got, &want), "{what}: fused output differs from the copy path");
                                }
                            }
                        }
                    }
                }
                let mut counters = [0u64; 5];
                cuda(unsafe { ds_hop_counters(counters.as_mut_ptr()) })?;
                ensure!(counters[0] == 0 && counters[1] == 0, "timeouts/violations {counters:?}");
                ensure!(unsafe { ds_hop_test_skipped_waits() } == 24, "negative controls run");
                unsafe { ds_hop_shutdown() };
                booted = false;
            }
            Ok(())
        })();
        if booted {
            unsafe { ds_hop_shutdown() };
        }
        result
    }
}
