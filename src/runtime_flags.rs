//! Runtime-switchable dispatch flags (docs/notes/runtime-flags-2026-12-07.md).
//!
//! A small set of `WW_*` flags only choose between kernel variants or host
//! policies that are re-decided at every launch and own no persistent state
//! whose layout depends on the flag (class A in the design note). For those,
//! `POST /admin/flags` publishes a new value at the next step boundary, so an
//! A/B bracket can run on one warm server. Every other flag stays boot-only.
//!
//! Mechanism. Each class-A reader keeps its boot path (the `OnceLock` /
//! `static const` that parses the environment exactly as before) and in front
//! of it consults one [`Override`] cell (or, for the native readers, the
//! existing `-1 = environment` force cell in the `.cu` file). A cell holds
//! `NONE` until a runtime change: the default path is the old reader plus one
//! relaxed atomic load, and its values are the environment's by construction.
//!
//! The cells are written only by [`Store::service`], which the scheduler calls
//! on the inference thread at the top of its loop, i.e. between engine calls
//! (`step`, `start`, `resume`, the idle prompt chunk): never while a step or a
//! prompt chunk is being issued. Every launch of one step therefore sees one
//! consistent set of values (the published snapshot is the set of cells as
//! of the step start); a change can not straddle a step. HTTP handlers only
//! validate and enqueue; they never touch a cell.
//!
//! `WW_ADMIN_FLAGS=0` (boot-only; default 1) removes the endpoints (404)
//! and disarms the store: nothing is ever queued or adopted, every reader
//! stays on its boot path and the generation stays 0.
use serde_json::{json, Map, Value};
use std::{
    collections::VecDeque,
    ffi::OsStr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        Mutex, OnceLock,
    },
};
use tokio::sync::{oneshot, Notify};

/// A runtime override of one flag's parsed value: `NONE` = follow the boot
/// reader (the environment).
pub(crate) struct Override(AtomicU64);
const NONE: u64 = u64::MAX;
impl Override {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(NONE))
    }
    /// The published value, if a runtime change set one.
    #[inline]
    pub(crate) fn get(&self) -> Option<u64> {
        let v = self.0.load(Relaxed);
        (v != NONE).then_some(v)
    }
    #[inline]
    pub(crate) fn flag(&self) -> Option<bool> {
        self.get().map(|v| v != 0)
    }
    /// Only [`Store::service`] (through a [`Flag::apply`] / [`Flag::clear`])
    /// and the tests call this.
    pub(crate) fn set(&self, value: Option<u64>) {
        debug_assert!(value != Some(NONE));
        self.0.store(value.unwrap_or(NONE), Relaxed);
    }
}

/// One switchable flag.
pub(crate) struct Flag {
    pub(crate) name: &'static str,
    /// Accepted values, for the 400 message ("" = unset is always accepted).
    pub(crate) accepts: &'static str,
    /// Strict check of a non-empty value.
    pub(crate) valid: fn(&str) -> bool,
    /// The reader's own parse of a value (`None` = unset) into the cell code.
    pub(crate) encode: fn(Option<&str>) -> u64,
    /// Where the value is published.
    pub(crate) target: Target,
    /// A change needs an engine without resident or waiting sessions (409).
    pub(crate) idle_only: bool,
}

/// Where a flag's value is published.
pub(crate) enum Target {
    /// A Rust reader's [`Override`] cell.
    Cell(&'static Override),
    /// A native reader's force cell: `encode`'s value, or -1 (environment).
    Native(unsafe extern "C" fn(i32)),
    /// A Rust cell, then `after` (e.g. push the WS tile pair to native).
    CellThen(&'static Override, fn()),
}

impl Flag {
    /// Publish `value` (`None` = unset).
    fn apply(&self, value: Option<&str>) {
        let code = (self.encode)(value);
        match self.target {
            Target::Cell(cell) => cell.set(Some(code)),
            Target::Native(set) => unsafe { set(code as i32) },
            Target::CellThen(cell, after) => {
                cell.set(Some(code));
                after()
            }
        }
    }
    /// Drop the override: the reader follows the boot environment again.
    fn clear(&self) {
        match self.target {
            Target::Cell(cell) => cell.set(None),
            Target::Native(set) => unsafe { set(-1) },
            Target::CellThen(cell, after) => {
                cell.set(None);
                after()
            }
        }
    }
}

/// A validated request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Change {
    /// (flag index, new value; `None` = unset).
    Set(Vec<(usize, Option<String>)>),
    Reset,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Outcome {
    /// Adopted at a step boundary: the values now in effect for the changed
    /// flags (every flag for a reset) and the new generation.
    Applied { applied: Vec<(usize, Option<String>)>, generation: u64 },
    /// An idle-only flag while sessions are resident or waiting (409).
    Busy(String),
    /// The inference worker stopped before adopting the change.
    Stopped,
}

struct Pending {
    change: Change,
    reply: oneshot::Sender<Outcome>,
}

/// The flag registry plus the published state; one per process
/// ([`global`]), separate instances in the tests.
pub(crate) struct Store {
    flags: &'static [Flag],
    env: fn(&str) -> Option<String>,
    /// Every change refused while this returns a reason (captured graphs).
    guard: fn() -> Option<String>,
    /// A refusal reason for the merged view (the decode arena v2 audit).
    audit: fn(&dyn Fn(&str) -> Option<String>) -> Option<String>,
    boot: OnceLock<Vec<Option<String>>>,
    /// Effective string per flag (`None` = unset), as of the last adoption.
    current: Mutex<Option<Vec<Option<String>>>>,
    generation: AtomicU64,
    pending: Mutex<VecDeque<Pending>>,
    closed: AtomicBool,
    wake: Notify,
    /// `WW_ADMIN_FLAGS` (true unless 0): false = never armed.
    enabled: bool,
}

impl Store {
    pub(crate) fn new(
        flags: &'static [Flag],
        env: fn(&str) -> Option<String>,
        guard: fn() -> Option<String>,
        audit: fn(&dyn Fn(&str) -> Option<String>) -> Option<String>,
    ) -> Self {
        Self {
            flags,
            env,
            guard,
            audit,
            boot: OnceLock::new(),
            current: Mutex::new(None),
            generation: AtomicU64::new(0),
            pending: Mutex::new(VecDeque::new()),
            closed: AtomicBool::new(false),
            wake: Notify::new(),
            enabled: true,
        }
    }

    /// The store with the endpoints switched on or off (`WW_ADMIN_FLAGS`).
    pub(crate) fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Whether runtime changes are possible at all (`WW_ADMIN_FLAGS` != 0).
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    /// The environment at the first call (the boot values).
    pub(crate) fn boot(&self) -> &[Option<String>] {
        self.boot.get_or_init(|| self.flags.iter().map(|f| (self.env)(f.name)).collect())
    }

    fn effective(&self) -> Vec<Option<String>> {
        let current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        current.clone().unwrap_or_else(|| self.boot().to_vec())
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Relaxed)
    }

    pub(crate) fn index(&self, name: &str) -> Option<usize> {
        self.flags.iter().position(|f| f.name == name)
    }

    /// `GET /admin/flags` (and the `/metrics` `runtime_flags` block).
    pub(crate) fn snapshot(&self) -> Value {
        let current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        let values = current.clone().unwrap_or_else(|| self.boot().to_vec());
        // Read under the lock: the generation matches the values.
        let generation = self.generation();
        drop(current);
        let flags: Map<String, Value> = self
            .flags
            .iter()
            .zip(&values)
            .map(|(f, v)| (f.name.to_string(), Value::from(v.clone().unwrap_or_default())))
            .collect();
        // The boot environment per flag (what a reset returns to), same encoding as `flags`.
        let boot: Map<String, Value> = self
            .flags
            .iter()
            .zip(self.boot())
            .map(|(f, v)| (f.name.to_string(), Value::from(v.clone().unwrap_or_default())))
            .collect();
        json!({
            "flags": flags,
            "boot": boot,
            "switchable": self.flags.iter().map(|f| f.name).collect::<Vec<_>>(),
            "generation": generation,
        })
    }

    /// Validate a `POST /admin/flags` body. `Err` is the 400 message; nothing
    /// is queued or applied then.
    pub(crate) fn parse(&self, body: &Value) -> Result<Change, String> {
        let set = body
            .as_object()
            .and_then(|o| o.get("set"))
            .and_then(Value::as_object)
            .ok_or("body must be {\"set\": {\"WW_X\": \"value\", ...}}")?;
        if let Some(extra) = body.as_object().unwrap().keys().find(|k| *k != "set") {
            return Err(format!("unknown field {extra:?} (only \"set\")"));
        }
        if set.is_empty() {
            return Err("\"set\" is empty".into());
        }
        // Names are taken as given: the retired `DS4_` prefix is an unknown flag (docs/names.md).
        let keys: Vec<(String, &Value)> = set.iter().map(|(k, v)| (k.clone(), v)).collect();
        let mut out = Vec::with_capacity(keys.len());
        for (name, value) in &keys {
            let (name, value) = (name.as_str(), *value);
            let Some(i) = self.index(name) else {
                return Err(if name.starts_with(crate::env::PREFIX) {
                    format!("{name} is not switchable at runtime (boot-only); switchable: {}", self.names())
                } else {
                    format!("unknown flag {name:?}; switchable: {}", self.names())
                });
            };
            let flag = &self.flags[i];
            let Some(text) = value.as_str() else {
                return Err(format!("{name}: value must be a string (\"\" = unset)"));
            };
            if !text.is_empty() && !(flag.valid)(text) {
                return Err(format!("{name}={text:?} is invalid: accepted {} or \"\" (unset)", flag.accepts));
            }
            out.push((i, (!text.is_empty()).then(|| text.to_string())));
        }
        if let Some(reason) = (self.guard)() {
            return Err(format!("runtime flag changes are disabled on this boot: {reason}"));
        }
        let mut merged = self.effective();
        for (i, v) in &out {
            merged[*i] = v.clone();
        }
        let view = |name: &str| match self.index(name) {
            Some(i) => merged[i].clone(),
            None => (self.env)(name),
        };
        if let Some(reason) = (self.audit)(&view) {
            return Err(format!("refused, the change would leave an audited path: {reason}"));
        }
        Ok(Change::Set(out))
    }

    fn names(&self) -> String {
        self.flags.iter().map(|f| f.name).collect::<Vec<_>>().join(", ")
    }

    /// Queue a validated change for the next step boundary.
    pub(crate) fn submit(&self, change: Change) -> oneshot::Receiver<Outcome> {
        let (reply, rx) = oneshot::channel();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A disabled store is never armed (the routes are absent anyway).
        if self.closed.load(Relaxed) || !self.enabled {
            let _ = reply.send(Outcome::Stopped);
        } else {
            pending.push_back(Pending { change, reply });
            self.wake.notify_one();
        }
        rx
    }

    /// Resolves when a change was queued (the idle scheduler waits on it).
    pub(crate) async fn woken(&self) {
        self.wake.notified().await
    }

    /// Whether a change is queued.
    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Adopt every queued change, in order. Called only by the scheduler on
    /// the inference thread between engine calls (a step boundary). `busy`:
    /// a session is resident or waiting. Returns the number of requests
    /// answered.
    pub(crate) fn service(&self, busy: bool) -> usize {
        if !self.enabled {
            return 0;
        }
        let queued: Vec<Pending> = {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if pending.is_empty() {
                return 0;
            }
            pending.drain(..).collect()
        };
        let n = queued.len();
        for Pending { change, reply } in queued {
            let _ = reply.send(self.adopt(change, busy));
        }
        n
    }

    fn adopt(&self, change: Change, busy: bool) -> Outcome {
        let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        let mut values = current.clone().unwrap_or_else(|| self.boot().to_vec());
        let changes: Vec<(usize, Option<String>)> = match &change {
            Change::Set(set) => set.clone(),
            Change::Reset => self.boot().iter().cloned().enumerate().collect(),
        };
        // All-or-nothing: refuse before touching any cell.
        if busy {
            if let Some((i, _)) = changes.iter().find(|(i, v)| self.flags[*i].idle_only && values[*i] != *v) {
                return Outcome::Busy(format!(
                    "{} changes only on an idle engine (no resident or waiting session)",
                    self.flags[*i].name
                ));
            }
        }
        for (i, v) in &changes {
            let flag = &self.flags[*i];
            match &change {
                Change::Reset => flag.clear(),
                Change::Set(_) => flag.apply(v.as_deref()),
            }
            values[*i] = v.clone();
        }
        *current = Some(values);
        let generation = self.generation.fetch_add(1, Relaxed) + 1;
        drop(current);
        let what: Vec<String> = changes
            .iter()
            .map(|(i, v)| format!("{}={}", self.flags[*i].name, v.as_deref().unwrap_or("<unset>")))
            .collect();
        let kind = if change == Change::Reset { "reset to boot values" } else { "applied" };
        eprintln!("runtime flags: generation={generation} {kind}: {}", what.join(" "));
        Outcome::Applied { applied: changes, generation }
    }

    /// The worker is exiting: answer queued and later requests with `Stopped`.
    pub(crate) fn close(&self) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.closed.store(true, Relaxed);
        for p in pending.drain(..) {
            let _ = p.reply.send(Outcome::Stopped);
        }
    }

    /// `{"applied": {...}, "generation": n, "quiesced": true}`.
    pub(crate) fn applied_json(&self, applied: &[(usize, Option<String>)], generation: u64) -> Value {
        let map: Map<String, Value> = applied
            .iter()
            .map(|(i, v)| (self.flags[*i].name.to_string(), Value::from(v.clone().unwrap_or_default())))
            .collect();
        json!({"applied": map, "generation": generation, "quiesced": true})
    }
}

/// The process registry ([`FLAGS`] over the real environment).
pub(crate) fn global() -> &'static Store {
    static STORE: OnceLock<Store> = OnceLock::new();
    STORE.get_or_init(|| {
        Store::new(&FLAGS, crate::env::flag, graph_guard, arena_audit).with_enabled(admin_enabled())
    })
}

/// `WW_ADMIN_FLAGS`: unset or `1` = the `/admin/flags` endpoints are served
/// (default), `0` = absent (404) and the store is never armed. Boot-only.
pub(crate) fn parse_admin_flags(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("WW_ADMIN_FLAGS must be 0 or 1, got {other:?}")),
    }
}

/// Set by `main` before anything reads the store: the server runs without an
/// API key (API.md, "Auth").
static OPEN_SERVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Record whether `serve` runs open (no API key). Call before [`global`].
pub(crate) fn set_open_server(open: bool) {
    OPEN_SERVER.store(open, std::sync::atomic::Ordering::SeqCst);
}

/// Whether the admin endpoints are served: `WW_ADMIN_FLAGS` as parsed by
/// [`parse_admin_flags`], except that an open server (no API key) needs an
/// explicit `WW_ADMIN_FLAGS=1` (unset = disabled).
pub(crate) fn admin_decision(raw: Option<&str>, open: bool) -> Result<bool, String> {
    match (raw, open) {
        (None, true) => Ok(false),
        (raw, _) => parse_admin_flags(raw),
    }
}

/// The process value of `WW_ADMIN_FLAGS` (`serve` validates it first; an
/// invalid value reads as disabled).
pub(crate) fn admin_enabled() -> bool {
    admin_decision(
        crate::env::var("WW_ADMIN_FLAGS").ok().as_deref(),
        OPEN_SERVER.load(std::sync::atomic::Ordering::SeqCst),
    )
    .unwrap_or(false)
}

/// The current generation (0 until the first runtime change).
pub(crate) fn generation() -> u64 {
    global().generation()
}

/// Captured graphs bake the launch sequence (kernel variants, grids, tile
/// switches) in at capture; a switch would not reach replays. Decode graphs
/// (`WW_DECODE_GRAPH`) are not guarded: a change bumps the generation and
/// the next step drops every captured graph (`decode_graph::observe_flags`).
fn graph_guard() -> Option<String> {
    if crate::env::var("WW_MOE_CUDA_GRAPH").as_deref() == Ok("1") {
        return Some("WW_MOE_CUDA_GRAPH=1 (MoE graphs keep the variants they were captured with)".into());
    }
    None
}

/// The decode arena v2 runs only while its allow-list holds; a change that
/// would break it is refused (the arena is not turned off mid-run).
fn arena_audit(view: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    crate::runtime::decode_arena_v2::refusal_if_enabled(view).or_else(|| {
        condition_refusal(view, |name| crate::env::var(name).ok(), crate::model::prefix_share::inert_on_boot())
    })
}

/// Conditions a merged view must meet beyond each value's own check
/// (docs/notes/runtime-flags-2026-12-11.md §3); `None` = accepted.
/// - A confidence policy can not meet a budget allocator (the boot check of
///   `confidence_policy::load`; both allocators are boot-only).
/// - Prompt lookup can not be turned on, nor widened past `WW_LOOKUP_K`,
///   beyond the boot's lookup: the warm-up verified only the boot's widths,
///   and the repetition-consensus tables exist only on a lookup boot.
/// - `WW_PREFIX_SHARE=1` needs a boot where sharing can be in effect (an
///   active grid and RAM tier, `prefix_share::inert_reason`): `share_inert`
///   is that boot's reason, `None` when sharing can run.
///
/// `boot` reads the boot environment.
pub(crate) fn condition_refusal(
    view: &dyn Fn(&str) -> Option<String>,
    boot: impl Fn(&str) -> Option<String>,
    share_inert: Option<&'static str>,
) -> Option<String> {
    let set = |name: &str| view(name).is_some_and(|v| !v.trim().is_empty());
    if set("WW_CONFIDENCE_POLICY") || set("WW_CONFIDENCE_POLICY_SOLO") {
        let adaptive = boot("WW_ADAPTIVE_DRAFT_BUDGET").as_deref() == Some("1");
        let budget = boot("WW_BATCH_DRAFT_BUDGET_PER_REQUEST").is_some_and(|v| !v.is_empty());
        if adaptive || budget {
            return Some(
                "WW_CONFIDENCE_POLICY / WW_CONFIDENCE_POLICY_SOLO cannot be combined with \
                 WW_ADAPTIVE_DRAFT_BUDGET or WW_BATCH_DRAFT_BUDGET_PER_REQUEST (boot-only)"
                    .into(),
            );
        }
    }
    let boot_lookup = boot("WW_PROMPT_LOOKUP").as_deref() == Some("1");
    if !boot_lookup && view("WW_PROMPT_LOOKUP").as_deref() == Some("1") {
        return Some("WW_PROMPT_LOOKUP=1 needs a boot with WW_PROMPT_LOOKUP=1 (warm-up widths, lookup tables)".into());
    }
    if boot_lookup {
        let boot_k = boot("WW_LOOKUP_K").and_then(|v| v.parse::<usize>().ok()).unwrap_or(32);
        // Unset (`""`) is the reader's default width, 32 (`knobs`), which is
        // wider than a boot below 32.
        if let Some(k) = view("WW_LOOKUP_K").map_or(Some(32), |v| v.parse::<usize>().ok()) {
            if k > boot_k {
                return Some(format!(
                    "WW_LOOKUP_K={k} is wider than the boot's {boot_k} (the warm-up verified lookup widths up to it)"
                ));
            }
        }
    }
    // `WW_PDL` on with captured decode or MoE graphs (the boot check,
    // `pdl::configured`, refuses the same pair).
    // A graph boot keeps refusing it after `WW_DECODE_GRAPH=0` at runtime: the
    // pair was never tested and the graphs can come back at any step.
    if let Ok(mode) = crate::pdl::parse(view("WW_PDL").as_deref()) {
        let graph = |v: Option<String>| match v.as_deref() {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        };
        let decode_graph = graph(view("WW_DECODE_GRAPH")).max(graph(boot("WW_DECODE_GRAPH")));
        let moe_graph = boot("WW_MOE_CUDA_GRAPH").as_deref() == Some("1");
        if let Some(why) = crate::pdl::refusal(mode, decode_graph, moe_graph) {
            return Some(why);
        }
    }
    // Only a change to 1: a boot that set 1 and is inert stays inert either
    // way (`prefix_share::effective`), and refusing its own value would refuse
    // every later change of any flag on that boot.
    if view("WW_PREFIX_SHARE").as_deref() == Some("1") && boot("WW_PREFIX_SHARE").as_deref() != Some("1") {
        if let Some(why) = share_inert {
            return Some(format!("WW_PREFIX_SHARE=1 would be inert on this boot: {why}"));
        }
    }
    // A prompt order other than the boot's (`prompt_order_refusal`).
    if let Some(why) = prompt_order_refusal(view, &boot) {
        return Some(why);
    }
    // The fast tokenizer exists only when the boot could build it for its tokenizer.json.
    if let Some(why) = crate::tokenizer_mode::refusal(view("WW_TOKENIZER").as_deref()) {
        return Some(why);
    }
    // Decode graphs switch only between off and the boot's own mode.
    if let Some(why) = crate::decode_graph::runtime_refusal(
        view("WW_DECODE_GRAPH").as_deref(),
        boot("WW_DECODE_GRAPH").as_deref(),
    ) {
        return Some(why);
    }
    None
}

/// `WW_PROMPT_ORDER` at runtime (docs/notes/burst-ttft-and-share-extents-2026-12-13.md §2.5): an order
/// other than the boot's is refused while the default of `WW_HEAD_PARALLEL_MIXED` (effective value
/// unset) or of `WW_PREFIX_PENDING_PIN` (boot-only, unset at boot) would follow the boot order, so a
/// flip never changes what those flags mean; and a short bypass with two prompt lanes (the boot's
/// `prompt_order::check_lanes`).
fn prompt_order_refusal(view: &dyn Fn(&str) -> Option<String>, boot: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    use crate::model::prompt_order::{order_of, Order};
    let set = |v: Option<String>| v.is_some_and(|v| !v.trim().is_empty());
    let boot_order = order_of(boot("WW_PROMPT_ORDER").as_deref())?;
    let order = order_of(view("WW_PROMPT_ORDER").as_deref())?;
    if order != boot_order {
        if !set(view("WW_HEAD_PARALLEL_MIXED")) {
            return Some(format!(
                "WW_PROMPT_ORDER={} differs from the boot order {} while WW_HEAD_PARALLEL_MIXED is unset \
                 (its default follows the boot order); set it explicitly first",
                order.label(),
                boot_order.label()
            ));
        }
        if !set(boot("WW_PREFIX_PENDING_PIN")) {
            return Some(format!(
                "WW_PROMPT_ORDER={} differs from the boot order {} on a boot without WW_PREFIX_PENDING_PIN \
                 (boot-only; its default follows the boot order): boot with it set explicitly",
                order.label(),
                boot_order.label()
            ));
        }
    }
    let lanes = boot("WW_PROMPT_LANES").and_then(|v| crate::model::prompt_lanes::parse(Some(v.as_str())).ok()).unwrap_or(1);
    if let (Order::Arrival { short: Some(_), .. }, true) = (order, lanes >= 2) {
        return Some(format!(
            "WW_PROMPT_ORDER={} is not supported with WW_PROMPT_LANES={lanes} (the two-lane selection has no burst bound)",
            order.label()
        ));
    }
    None
}

// ---- Override cells of the Rust readers -------------------------------

pub(crate) static INDEX_SCORE_EPILOGUE: Override = Override::new();
pub(crate) static DECODE_INDEX_MMA: Override = Override::new();
pub(crate) static INDEX_SELECT_BATCH: Override = Override::new();
pub(crate) static INDEX_SELECT_RADIX: Override = Override::new();
pub(crate) static INDEX_SELECT_BATCH_MIB: Override = Override::new();
pub(crate) static EXPERT_GRID_FIT: Override = Override::new();
/// `WW_FETCH_EARLY` / `WW_FETCH_LATE_ONE` (src/moe.rs `fetch_early`,
/// `fetch_late_one`): read per resident decode layer.
pub(crate) static FETCH_EARLY: Override = Override::new();
pub(crate) static FETCH_LATE_ONE: Override = Override::new();
pub(crate) static QKV_PREP_FUSE: Override = Override::new();
pub(crate) static DENSE_GROUPED: Override = Override::new();
/// `WW_HEAD_TOKEN_TILES`: 0 = unset (today's head tiling), else the limit.
pub(crate) static HEAD_TOKEN_TILES: Override = Override::new();
pub(crate) static HEAD_ROW_TILES: Override = Override::new();
pub(crate) static VERIFY_MX_TILES: Override = Override::new();
pub(crate) static VERIFY_MX_TILES_UPTO: Override = Override::new();
/// `WW_SPLIT_ARGMAX`: 0 off, 1 all, 2 greedy.
pub(crate) static SPLIT_ARGMAX: Override = Override::new();
/// `f32::to_bits` of the parsed value.
pub(crate) static CONFIDENCE_THRESHOLD: Override = Override::new();
pub(crate) static CONFIDENCE_BATCH_DELTA: Override = Override::new();
pub(crate) static STEP_TIMING: Override = Override::new();
/// `WW_TREE_LOWCONF*` (src/spec_tree.rs): on/off, width, depth, and the
/// score bound (`f32::to_bits`, or `spec_tree::MAX_CONF_UNSET`).
pub(crate) static TREE_LOWCONF: Override = Override::new();
pub(crate) static TREE_LOWCONF_WIDTH: Override = Override::new();
pub(crate) static TREE_LOWCONF_DEPTH: Override = Override::new();
pub(crate) static TREE_LOWCONF_MAX_CONF: Override = Override::new();
/// `WW_GATE_MIN_CHAIN` (src/gate_levers.rs): 0, 1 or 2.
pub(crate) static GATE_MIN_CHAIN: Override = Override::new();
/// `WW_DRAFT_SKIP*` (src/gate_levers.rs): the switch, k and m.
pub(crate) static DRAFT_SKIP: Override = Override::new();
pub(crate) static DRAFT_SKIP_AFTER: Override = Override::new();
pub(crate) static DRAFT_SKIP_PROBE_EVERY: Override = Override::new();
/// `WW_DRAFT_BATCH_SELECT` (src/draft.rs `batch_select`): the drafter select's
/// ids and confidence logits in one read-back; read once per draft call.
pub(crate) static DRAFT_BATCH_SELECT: Override = Override::new();
/// `WW_SPEC_SAMPLING` / `WW_SPEC_SAMPLING_DRAFT_TEMP` (src/spec_sampling.rs).
pub(crate) static SPEC_SAMPLING: Override = Override::new();
pub(crate) static SPEC_SAMPLING_DRAFT_TEMP: Override = Override::new();
/// `WW_SPEC_SAMPLING_ADAPTIVE_TAU` (src/spec_sampling.rs).
pub(crate) static SPEC_SAMPLING_ADAPTIVE_TAU: Override = Override::new();
/// `WW_SPEC_SAMPLING_DEVICE` (src/spec_feed.rs).
pub(crate) static SPEC_SAMPLING_DEVICE: Override = Override::new();
/// `WW_SPEC_VERIFY_SPLIT` (src/spec_verify_split.rs): residual blocks per row, 0 = off.
pub(crate) static SPEC_VERIFY_SPLIT: Override = Override::new();
/// `WW_SPEC_VERIFY_HOIST_Q` (0 / 1) and `WW_SPEC_VERIFY_PREFETCH` (0, 8, 16)
/// (src/spec_verify_split.rs).
pub(crate) static SPEC_VERIFY_HOIST_Q: Override = Override::new();
pub(crate) static SPEC_VERIFY_PREFETCH: Override = Override::new();
/// `WW_SPEC_ACCEPT` (0 exact, 1 typical) / `_EPS` / `_DELTA` (`f32::to_bits`)
/// (src/spec_accept.rs).
pub(crate) static SPEC_ACCEPT: Override = Override::new();
pub(crate) static SPEC_ACCEPT_EPS: Override = Override::new();
pub(crate) static SPEC_ACCEPT_DELTA: Override = Override::new();
/// `WW_THINKING_TEMPERATURE` (src/thinking_temperature.rs).
pub(crate) static THINKING_TEMPERATURE: Override = Override::new();
/// `WW_THINK_STYLE` (src/think_style.rs): 0 none, 1 terse.
pub(crate) static THINK_STYLE: Override = Override::new();
/// `WW_TOKENIZER` (src/tokenizer_mode.rs): 0 hf, 1 fast, 2 parallel.
pub(crate) static TOKENIZER: Override = Override::new();
/// `WW_PREFIX_TURN_STEPS` / `WW_PREFIX_TURN_MIN_GAP` (src/prefix_turn.rs).
pub(crate) static PREFIX_TURN_STEPS: Override = Override::new();
pub(crate) static PREFIX_TURN_MIN_GAP: Override = Override::new();
/// `WW_IDLE_OWN_OUTPUT` (0 off, 1 any, 2 solo), `WW_IDLE_OWN_OUTPUT_MAX_ROWS`
/// and `WW_PREFIX_OWN_OUTPUT_KV` (src/own_output.rs).
pub(crate) static IDLE_OWN_OUTPUT: Override = Override::new();
pub(crate) static IDLE_OWN_OUTPUT_MAX_ROWS: Override = Override::new();
/// `WW_IDLE_OWN_OUTPUT_FIRST`, `_STEP_ROWS`, `_RAM_WATERMARK` (round 3).
pub(crate) static IDLE_OWN_OUTPUT_FIRST: Override = Override::new();
pub(crate) static IDLE_OWN_OUTPUT_STEP_ROWS: Override = Override::new();
pub(crate) static IDLE_OWN_OUTPUT_RAM_WATERMARK: Override = Override::new();
pub(crate) static PREFIX_OWN_OUTPUT_KV: Override = Override::new();
/// `WW_CONFIDENCE_POLICY` / `_SOLO` (src/confidence_policy.rs): an
/// interned text code ([`intern`]); the parsed policy is republished by
/// `confidence_policy::republish` when either cell changes.
pub(crate) static CONFIDENCE_POLICY: Override = Override::new();
pub(crate) static CONFIDENCE_POLICY_SOLO: Override = Override::new();
/// `WW_CONFIDENCE_TRACE` (src/confidence.rs, src/round_trace.rs). Idle-only:
/// trace ids are assigned at admission.
pub(crate) static CONFIDENCE_TRACE: Override = Override::new();
/// `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` (src/model.rs `finished_tool`).
pub(crate) static IDLE_TOOL_PREFILL_MAX_TOKENS: Override = Override::new();
/// The lookup knobs (src/prompt_lookup.rs `current`), read at admission.
pub(crate) static PROMPT_LOOKUP: Override = Override::new();
pub(crate) static LOOKUP_K: Override = Override::new();
pub(crate) static ADAPTIVE_LOOKUP: Override = Override::new();
/// `WW_OUTPUT_LOOKUP`: 0 off, 1 single, 2 always (`1`), 3 repeated.
pub(crate) static OUTPUT_LOOKUP: Override = Override::new();
pub(crate) static C1_OUTPUT_CONSENSUS: Override = Override::new();
pub(crate) static EXTEND_REPETITION: Override = Override::new();
/// `WW_HEAD_PARALLEL_PREFILL` (src/runtime.rs) and `WW_HEAD_PARALLEL_MIXED`
/// (src/prompt_order.rs; 0 off, 1 on, 2 unset = the order's default).
pub(crate) static HEAD_PARALLEL_PREFILL: Override = Override::new();
pub(crate) static HEAD_PARALLEL_MIXED: Override = Override::new();
/// `WW_PREFIX_SHARE` (idle-only), `_WINDOW_MS`, `_MIN_TOKENS` (0 = one
/// chunk) (src/prefix_share.rs `effective`).
pub(crate) static PREFIX_SHARE: Override = Override::new();
pub(crate) static PREFIX_SHARE_WINDOW_MS: Override = Override::new();
pub(crate) static PREFIX_SHARE_MIN_TOKENS: Override = Override::new();
pub(crate) static PREFIX_SHARE_EXTENT: Override = Override::new();
pub(crate) static PROMPT_ORDER: Override = Override::new();
pub(crate) static PREFIX_EVICT: Override = Override::new();
pub(crate) static PREFIX_EVICT_BURST_S: Override = Override::new();
/// `WW_PREFIX_PROTECT_LAST`: 0 off, 1 on (src/prefix_evict.rs `protect_now`).
pub(crate) static PREFIX_PROTECT_LAST: Override = Override::new();
/// `WW_PREFIX_RESTORE_ASYNC`: 0 off, 1 on; `WW_PREFIX_RESTORE_READERS`: the
/// slot count (src/prefix_restore.rs; read when a job is queued).
pub(crate) static PREFIX_RESTORE_ASYNC: Override = Override::new();
pub(crate) static PREFIX_RESTORE_READERS: Override = Override::new();
/// `WW_PREFIX_RESTORE_DIRECT`: 0 off, 1 on; `_CHUNK_MIB`, `_HASH_THREADS`:
/// the values (src/prefix_direct.rs; read at each snapshot read).
pub(crate) static PREFIX_RESTORE_DIRECT: Override = Override::new();
pub(crate) static PREFIX_RESTORE_CHUNK_MIB: Override = Override::new();
pub(crate) static PREFIX_RESTORE_HASH_THREADS: Override = Override::new();
/// `WW_PREFIX_QUEUE_PIN`: 0 off, 1 on (src/prefix_restore.rs; read when a job is queued).
pub(crate) static PREFIX_QUEUE_PIN: Override = Override::new();
/// `WW_PREFIX_PERSIST_THREADS`, `_QUEUE`, `_MIB`: the persist pool bounds;
/// `WW_PREFIX_DISK_TOUCH_S`: the RAM-hit mtime touch interval, 0 = off
/// (src/prefix_persist.rs; read at each disk store / RAM hit).
pub(crate) static PREFIX_PERSIST_THREADS: Override = Override::new();
pub(crate) static PREFIX_PERSIST_QUEUE: Override = Override::new();
pub(crate) static PREFIX_PERSIST_MIB: Override = Override::new();
pub(crate) static PREFIX_DISK_TOUCH_S: Override = Override::new();
/// `WW_PREFIX_CHECKSUM`: 0 sha256, 1 blake3, 2 xxh3 (src/prefix.rs; read at each disk store).
pub(crate) static PREFIX_CHECKSUM: Override = Override::new();
/// `WW_AGENT_TEXT_CACHE_MIB`: the text cache budget in MiB (src/chat.rs; read at each insert).
pub(crate) static AGENT_TEXT_CACHE_MIB: Override = Override::new();
/// `WW_COLD_RESIDENT_FIRST`: 0 off, 1 on, 2 probe (src/moe.rs).
pub(crate) static COLD_RESIDENT_FIRST: Override = Override::new();
/// `WW_PDL`: 0 off, 1 on, 2 check (`pdl-check` builds only; src/pdl.rs; read once per decode step).
pub(crate) static PDL: Override = Override::new();
/// `WW_DECODE_FUSE`: the group mask (1 prep, 2 hop, 4 entry; src/decode_fuse.rs; read once per decode step).
pub(crate) static DECODE_FUSE: Override = Override::new();
/// `WW_RESIDENT_DISPATCH`: 0 off, 1 on (src/moe/dispatch.rs; read per decode layer).
pub(crate) static RESIDENT_DISPATCH: Override = Override::new();
/// `WW_EXPERT_BALANCE`, `WW_EXPERT_BALANCE_BIAS` (bias + 8) and
/// `WW_EXPERT_BALANCE_TIMING` (src/moe/balance.rs).
pub(crate) static EXPERT_BALANCE: Override = Override::new();
pub(crate) static EXPERT_BALANCE_BIAS: Override = Override::new();
pub(crate) static EXPERT_BALANCE_TIMING: Override = Override::new();
/// `WW_MOE_CACHE_ADAPTIVE` (0 off, 1 on), `WW_MOE_CACHE_MAX_GIB` (GiB, 0 =
/// no bound) and `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB` (src/moe/adaptive_cap.rs;
/// read at each full-slot capacity check).
pub(crate) static MOE_CACHE_ADAPTIVE: Override = Override::new();
pub(crate) static MOE_CACHE_MAX_GIB: Override = Override::new();
pub(crate) static MOE_CACHE_ADAPTIVE_RESERVE_MIB: Override = Override::new();
/// `WW_TRANSIENT_FLOOR_MIB` (MiB, 0 = off; src/moe/transient_floor.rs; read
/// at each transient allocation and prompt chunk).
pub(crate) static TRANSIENT_FLOOR_MIB: Override = Override::new();
/// `WW_DECODE_GRAPH` (src/decode_graph.rs `active_mode`): 0 = steps run
/// eagerly, else the boot's mode (the only other accepted value).
pub(crate) static DECODE_GRAPH: Override = Override::new();
static STABLE_DOT_WS_R: Override = Override::new();
static STABLE_DOT_WS_TB: Override = Override::new();

// Native readers: the `.cu` files keep a `-1 = environment` cell each.
unsafe extern "C" {
    fn ds_set_flag_fast_attn_v2(v: i32);
    fn ds_set_flag_fast_attn_v3(v: i32);
    fn ds_set_flag_fast_attn_v3_min_rows(v: i32);
    fn ds_set_flag_expand_prepare_v2(v: i32);
    fn ds_stable_dot_ws_force(v: i32);
    fn ds_route_topk_v2_force(v: i32);
    fn ds_expert_epilogue_force(v: i32);
    fn ds_draft_expert_group_force(v: i32);
    fn ds_expert_flat_force(v: i32);
    fn ds_stable_dot_ws_set_tiles(r: i32, tb: i32) -> i32;
}

// ---- Validators (strict: the values the reader documents) -------------

fn bool01(v: &str) -> bool {
    matches!(v, "0" | "1")
}
fn index_mma(v: &str) -> bool {
    matches!(v, "0" | "1" | "3")
}
fn score_epilogue(v: &str) -> bool {
    matches!(v, "0" | "1" | "2" | "3")
}
fn split_argmax(v: &str) -> bool {
    matches!(v, "0" | "1" | "greedy")
}
/// At most 512 MiB: the workspace is a transient allocation of one index
/// layer, and the serving profile runs with ~2 GiB of VRAM headroom.
fn mib(v: &str) -> bool {
    v.parse::<usize>().is_ok_and(|n| (1..=512).contains(&n)) && !v.starts_with('+')
}
fn head_token_tiles(v: &str) -> bool {
    matches!(v, "1" | "2" | "4" | "8")
}
fn mx_tiles(v: &str) -> bool {
    matches!(v, "1" | "2" | "4")
}
fn upto(v: &str) -> bool {
    v.parse::<usize>().is_ok_and(|n| n <= 4096) && !v.starts_with('+')
}
fn ws_tile(v: &str) -> bool {
    matches!(v, "4" | "8" | "16")
}
/// `WW_FAST_ATTN_V3_MIN_ROWS`: decimal 0..=4096 (0 = no threshold).
fn min_rows(v: &str) -> bool {
    !v.is_empty() && v.len() <= 4 && v.bytes().all(|b| b.is_ascii_digit()) && v.parse::<u32>().is_ok_and(|n| n <= 4096)
}
fn unit(v: &str) -> bool {
    !v.starts_with('+') && v.parse::<f32>().is_ok_and(|x| (0. ..=1.).contains(&x))
}
fn tree_width(v: &str) -> bool {
    matches!(v, "2" | "3" | "4")
}
fn tree_depth(v: &str) -> bool {
    matches!(v, "1" | "2")
}

/// Decimal digits only (no sign, no spaces, no leading zero), at most `max`.
fn digits_upto(v: &str, max: u64) -> bool {
    !v.is_empty()
        && v.len() <= 7
        && v.bytes().all(|b| b.is_ascii_digit())
        && (v == "0" || !v.starts_with('0'))
        && v.parse::<u64>().is_ok_and(|n| n <= max)
}
fn lookup_k(v: &str) -> bool {
    digits_upto(v, 128) && v != "0"
}
fn output_lookup(v: &str) -> bool {
    matches!(v, "0" | "1" | "single" | "repeated")
}
fn share_window(v: &str) -> bool {
    digits_upto(v, crate::model::prefix_share::WINDOW_MS_MAX) && v != "0"
}
fn share_min_tokens(v: &str) -> bool {
    digits_upto(v, 524_288) && v != "0"
}
fn idle_tool_tokens(v: &str) -> bool {
    digits_upto(v, 524_288)
}

// ---- Interned text values (flags whose value is a string) ---------------

/// Code of an unset text value.
pub(crate) const TEXT_UNSET: u64 = NONE - 1;
static TEXTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The cell code of a text value: its index in the process table (the same
/// text always gets the same code), or [`TEXT_UNSET`]. Entries are never
/// removed; the table grows by one per distinct value ever applied.
pub(crate) fn intern(v: Option<&str>) -> u64 {
    let Some(v) = v else { return TEXT_UNSET };
    let mut texts = TEXTS.lock().unwrap_or_else(|e| e.into_inner());
    match texts.iter().position(|t| t == v) {
        Some(i) => i as u64,
        None => {
            texts.push(v.to_string());
            (texts.len() - 1) as u64
        }
    }
}

/// The text behind a code (`None` = unset).
pub(crate) fn text(code: u64) -> Option<String> {
    if code == TEXT_UNSET {
        return None;
    }
    TEXTS.lock().unwrap_or_else(|e| e.into_inner()).get(code as usize).cloned()
}

/// A text flag's value in effect: the override when set, else `env(name)`
/// (the environment).
pub(crate) fn text_value(cell: &Override, name: &str, env: impl Fn(&str) -> Option<String>) -> Option<String> {
    match cell.get() {
        Some(code) => text(code),
        None => env(name),
    }
}

// ---- Parsers shared with the boot readers ------------------------------

/// `"1"` exactly (every boolean class-A reader).
pub(crate) fn one(v: Option<&str>) -> bool {
    v == Some("1")
}
fn enc_one(v: Option<&str>) -> u64 {
    one(v).into()
}
/// The native boot reader's parse of `WW_FAST_ATTN_V3_MIN_ROWS`
/// (`ds4_attn_fast_v3_min_rows_parse`): invalid or unset = 0.
pub(crate) fn v3_min_rows(v: Option<&str>) -> u64 {
    v.filter(|s| min_rows(s)).and_then(|s| s.parse().ok()).unwrap_or(0)
}
fn os(v: Option<&str>) -> Option<&OsStr> {
    v.map(OsStr::new)
}
fn var(v: Option<&str>) -> Result<String, std::env::VarError> {
    v.map(str::to_owned).ok_or(std::env::VarError::NotPresent)
}

fn sync_ws_tiles() {
    let (r, tb) = crate::runtime::boot_ws_tiles();
    let r = STABLE_DOT_WS_R.get().map_or(r, |v| v as i32);
    let tb = STABLE_DOT_WS_TB.get().map_or(tb, |v| v as i32);
    let rc = unsafe { ds_stable_dot_ws_set_tiles(r, tb) };
    debug_assert_eq!(rc, 0, "validated WS tiles rejected");
}
fn ws_value(v: Option<&str>, unset: i32) -> u64 {
    v.and_then(|s| s.parse::<i32>().ok()).unwrap_or(unset) as u64
}

/// Every class-A flag; the classification and the per-flag safety argument
/// are in docs/notes/runtime-flags-2026-12-07.md.
pub(crate) static FLAGS: [Flag; 103] = [
    // Native kernel selection (force cells in the .cu files).
    Flag { name: "WW_FAST_ATTN_V2", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_set_flag_fast_attn_v2), idle_only: false },
    Flag { name: "WW_FAST_ATTN_V3", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_set_flag_fast_attn_v3), idle_only: false },
    Flag { name: "WW_FAST_ATTN_V3_MIN_ROWS", accepts: "0..=4096", valid: min_rows, encode: v3_min_rows,
           target: Target::Native(ds_set_flag_fast_attn_v3_min_rows), idle_only: false },
    Flag { name: "WW_EXPAND_PREPARE_V2", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_set_flag_expand_prepare_v2), idle_only: false },
    Flag { name: "WW_STABLE_DOT_WS", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_stable_dot_ws_force), idle_only: false },
    Flag { name: "WW_STABLE_DOT_WS_R", accepts: "4, 8 or 16", valid: ws_tile, encode: |v| ws_value(v, 0),
           target: Target::CellThen(&STABLE_DOT_WS_R, sync_ws_tiles), idle_only: false },
    Flag { name: "WW_STABLE_DOT_WS_TB", accepts: "4, 8 or 16", valid: ws_tile, encode: |v| ws_value(v, 8),
           target: Target::CellThen(&STABLE_DOT_WS_TB, sync_ws_tiles), idle_only: false },
    Flag { name: "WW_ROUTE_TOPK_V2", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_route_topk_v2_force), idle_only: false },
    Flag { name: "WW_EXPERT_EPILOGUE_FUSE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_expert_epilogue_force), idle_only: false },
    Flag { name: "WW_DRAFT_EXPERT_GROUP", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_draft_expert_group_force), idle_only: false },
    // Flat decode expert grid (native/moe.cu `project_flat`): read per pass;
    // same partials, only the CTA that computes each changes.
    Flag { name: "WW_EXPERT_FLAT", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Native(ds_expert_flat_force), idle_only: false },
    // Rust kernel selection.
    Flag { name: "WW_DECODE_INDEX_MMA", accepts: "0, 1 or 3", valid: index_mma,
           encode: |v| crate::attention::parse_decode_index_mma(os(v)).into(),
           target: Target::Cell(&DECODE_INDEX_MMA), idle_only: false },
    Flag { name: "WW_INDEX_SCORE_EPILOGUE", accepts: "0, 1, 2 or 3", valid: score_epilogue,
           encode: |v| crate::attention::parse_index_score_epilogue(os(v)).into(),
           target: Target::Cell(&INDEX_SCORE_EPILOGUE), idle_only: false },
    Flag { name: "WW_INDEX_SELECT_BATCH", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&INDEX_SELECT_BATCH), idle_only: false },
    Flag { name: "WW_INDEX_SELECT_RADIX", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&INDEX_SELECT_RADIX), idle_only: false },
    Flag { name: "WW_INDEX_SELECT_BATCH_MIB", accepts: "1..=512", valid: mib,
           encode: |v| crate::attention::index_batch::parse_budget(v) as u64,
           target: Target::Cell(&INDEX_SELECT_BATCH_MIB), idle_only: false },
    Flag { name: "WW_QKV_PREP_FUSE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&QKV_PREP_FUSE), idle_only: false },
    Flag { name: "WW_EXPERT_GRID_FIT", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&EXPERT_GRID_FIT), idle_only: false },
    // Fetch-miss path (src/moe.rs): read per waiting decode layer; the copies
    // land in the same slots with the same cache decisions either way.
    Flag { name: "WW_FETCH_EARLY", accepts: "0 or 1", valid: bool01,
           encode: |v| crate::moe::parse_fetch_flag(v).into(),
           target: Target::Cell(&FETCH_EARLY), idle_only: false },
    Flag { name: "WW_FETCH_LATE_ONE", accepts: "0 or 1", valid: bool01,
           encode: |v| crate::moe::parse_fetch_flag(v).into(),
           target: Target::Cell(&FETCH_LATE_ONE), idle_only: false },
    Flag { name: "WW_DENSE_GROUPED", accepts: "0 or 1", valid: bool01,
           encode: |v| crate::runtime::dense_grouped(var(v)).unwrap_or(false).into(),
           target: Target::Cell(&DENSE_GROUPED), idle_only: false },
    Flag { name: "WW_HEAD_TOKEN_TILES", accepts: "1, 2, 4 or 8", valid: head_token_tiles,
           encode: |v| crate::runtime::head_token_tiles(var(v)).ok().flatten().unwrap_or(0) as u64,
           target: Target::Cell(&HEAD_TOKEN_TILES), idle_only: false },
    Flag { name: "WW_HEAD_ROW_TILES", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&HEAD_ROW_TILES), idle_only: false },
    Flag { name: "WW_VERIFY_MX_TILES", accepts: "1, 2 or 4", valid: mx_tiles,
           encode: |v| crate::runtime::configured_tiles_value(v).unwrap_or(1) as u64,
           target: Target::Cell(&VERIFY_MX_TILES), idle_only: false },
    Flag { name: "WW_VERIFY_MX_TILES_UPTO", accepts: "0..=4096", valid: upto,
           encode: |v| crate::runtime::verification_single_upto(var(v)).unwrap_or(0) as u64,
           target: Target::Cell(&VERIFY_MX_TILES_UPTO), idle_only: false },
    Flag { name: "WW_SPLIT_ARGMAX", accepts: "0, 1 or greedy", valid: split_argmax,
           encode: |v| crate::runtime::split_argmax::parse(v).map_or(0, crate::runtime::split_argmax::Mode::code),
           target: Target::Cell(&SPLIT_ARGMAX), idle_only: false },
    // Host policy.
    Flag { name: "WW_CONFIDENCE_THRESHOLD", accepts: "a number in [0, 1]", valid: unit,
           encode: |v| u64::from(crate::draft::confidence::parse_unit("WW_CONFIDENCE_THRESHOLD", v, 0.).unwrap_or(0.).to_bits()),
           target: Target::Cell(&CONFIDENCE_THRESHOLD), idle_only: false },
    Flag { name: "WW_CONFIDENCE_BATCH_DELTA", accepts: "a number in [0, 1]", valid: unit,
           encode: |v| u64::from(crate::draft::confidence::parse_unit("WW_CONFIDENCE_BATCH_DELTA", v, 0.1).unwrap_or(0.1).to_bits()),
           target: Target::Cell(&CONFIDENCE_BATCH_DELTA), idle_only: false },
    // Low-confidence tree speculation (src/spec_tree.rs): read per step, no
    // state whose layout depends on them (a change applies from the next
    // round; a verification in flight finishes with the layout it started).
    Flag { name: "WW_TREE_LOWCONF", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&TREE_LOWCONF), idle_only: false },
    Flag { name: "WW_TREE_LOWCONF_WIDTH", accepts: "2, 3 or 4", valid: tree_width,
           encode: |v| crate::model::spec_tree::parse_width(v).unwrap_or(2) as u64,
           target: Target::Cell(&TREE_LOWCONF_WIDTH), idle_only: false },
    Flag { name: "WW_TREE_LOWCONF_DEPTH", accepts: "1 or 2", valid: tree_depth,
           encode: |v| crate::model::spec_tree::parse_depth(v).unwrap_or(1) as u64,
           target: Target::Cell(&TREE_LOWCONF_DEPTH), idle_only: false },
    Flag { name: "WW_TREE_LOWCONF_MAX_CONF", accepts: "a number in [0, 1]", valid: unit,
           encode: crate::model::spec_tree::encode_max_conf,
           target: Target::Cell(&TREE_LOWCONF_MAX_CONF), idle_only: false },
    // Speculation levers (src/gate_levers.rs): per-step host decisions; a
    // session's skip state is plain counters, valid under any value.
    Flag { name: "WW_GATE_MIN_CHAIN", accepts: "0, 1 or 2", valid: crate::model::gate_levers::valid_min_chain,
           encode: |v| crate::model::gate_levers::parse_min_chain(v).unwrap_or(0) as u64,
           target: Target::Cell(&GATE_MIN_CHAIN), idle_only: false },
    Flag { name: "WW_DRAFT_SKIP", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&DRAFT_SKIP), idle_only: false },
    // The drafter select's single read-back (src/draft.rs `batch_select`):
    // read once per draft call where the select starts; the same kernels on
    // the same inputs in the same stream order either way (bit-identical),
    // and no state crosses a draft call.
    Flag { name: "WW_DRAFT_BATCH_SELECT", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&DRAFT_BATCH_SELECT), idle_only: false },
    Flag { name: "WW_DRAFT_SKIP_AFTER", accepts: "1..=64", valid: crate::model::gate_levers::valid_count,
           encode: |v| u64::from(crate::model::gate_levers::parse_count("WW_DRAFT_SKIP_AFTER", v,
               crate::model::gate_levers::DEFAULT_SKIP_AFTER).unwrap_or(crate::model::gate_levers::DEFAULT_SKIP_AFTER)),
           target: Target::Cell(&DRAFT_SKIP_AFTER), idle_only: false },
    Flag { name: "WW_DRAFT_SKIP_PROBE_EVERY", accepts: "1..=64", valid: crate::model::gate_levers::valid_count,
           encode: |v| u64::from(crate::model::gate_levers::parse_count("WW_DRAFT_SKIP_PROBE_EVERY", v,
               crate::model::gate_levers::DEFAULT_PROBE_EVERY).unwrap_or(crate::model::gate_levers::DEFAULT_PROBE_EVERY)),
           target: Target::Cell(&DRAFT_SKIP_PROBE_EVERY), idle_only: false },
    // Speculative sampling (src/spec_sampling.rs): decided per proposal; a
    // round verifies with the rule its stored chain was drawn for.
    Flag { name: "WW_SPEC_SAMPLING", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&SPEC_SAMPLING), idle_only: false },
    Flag { name: "WW_SPEC_SAMPLING_DRAFT_TEMP", accepts: "a number in (0, 4]",
           valid: |v| crate::model::spec_sampling::parse_draft_temp(Some(v)).is_ok(),
           encode: |v| u64::from(crate::model::spec_sampling::parse_draft_temp(v).unwrap_or(1.).to_bits()),
           target: Target::Cell(&SPEC_SAMPLING_DRAFT_TEMP), idle_only: false },
    Flag { name: "WW_SPEC_SAMPLING_ADAPTIVE_TAU", accepts: "empty or a number in (0, 1]",
           valid: |v| crate::model::spec_sampling::parse_adaptive_tau(Some(v)).is_ok(),
           encode: crate::model::spec_sampling::encode_adaptive_tau,
           target: Target::Cell(&SPEC_SAMPLING_ADAPTIVE_TAU), idle_only: false },
    // Read once per draw (`draft::sample_chains`); a stored round resolves and
    // verifies by what it stored, so a flip between steps never mixes paths.
    Flag { name: "WW_SPEC_SAMPLING_DEVICE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&SPEC_SAMPLING_DEVICE), idle_only: false },
    // Read once per verification; every value gives the same bits.
    Flag { name: "WW_SPEC_VERIFY_SPLIT", accepts: "empty, 0 or 1..=256",
           valid: |v| crate::model::spec_verify_split::parse(Some(v)).is_ok(),
           encode: crate::model::spec_verify_split::encode,
           target: Target::Cell(&SPEC_VERIFY_SPLIT), idle_only: false },
    // Read once per draw (the hoist) and once per verification (the depth);
    // a round keeps the q half its draw launched; every value gives the same
    // bits.
    Flag { name: "WW_SPEC_VERIFY_HOIST_Q", accepts: "empty, 0 or 1",
           valid: |v| crate::model::spec_verify_split::parse_hoist(Some(v)).is_ok(),
           encode: crate::model::spec_verify_split::encode_hoist,
           target: Target::Cell(&SPEC_VERIFY_HOIST_Q), idle_only: false },
    Flag { name: "WW_SPEC_VERIFY_PREFETCH", accepts: "empty, 0, 8 or 16",
           valid: |v| crate::model::spec_verify_split::parse_prefetch(Some(v)).is_ok(),
           encode: crate::model::spec_verify_split::encode_prefetch,
           target: Target::Cell(&SPEC_VERIFY_PREFETCH), idle_only: false },
    // Lenient acceptance (src/spec_accept.rs): read per step; every round is
    // verifiable by either rule, a stored sampled chain keeps its own rule.
    Flag { name: "WW_SPEC_ACCEPT", accepts: "exact or typical",
           valid: |v| crate::model::spec_accept::parse_mode(Some(v)).is_ok(),
           encode: |v| u64::from(crate::model::spec_accept::parse_mode(v).unwrap_or(false)),
           target: Target::Cell(&SPEC_ACCEPT), idle_only: false },
    Flag { name: "WW_SPEC_ACCEPT_EPS", accepts: "a number in (0, 1]",
           valid: |v| crate::model::spec_accept::parse_eps(Some(v)).is_ok(),
           encode: |v| u64::from(crate::model::spec_accept::parse_eps(v)
               .unwrap_or(crate::model::spec_accept::DEFAULT_EPS).to_bits()),
           target: Target::Cell(&SPEC_ACCEPT_EPS), idle_only: false },
    Flag { name: "WW_SPEC_ACCEPT_DELTA", accepts: "a number in (0, 1]",
           valid: |v| crate::model::spec_accept::parse_delta(Some(v)).is_ok(),
           encode: |v| u64::from(crate::model::spec_accept::parse_delta(v)
               .unwrap_or(crate::model::spec_accept::DEFAULT_DELTA).to_bits()),
           target: Target::Cell(&SPEC_ACCEPT_DELTA), idle_only: false },
    // Thinking-segment temperature (src/thinking_temperature.rs): read by the
    // scheduler once per step, between steps; a session's temperature is
    // plain per-step state (a change applies from the next step).
    Flag { name: "WW_THINKING_TEMPERATURE", accepts: "empty or a number in [0, 2]",
           valid: |v| crate::thinking_temperature::parse(Some(v)).is_ok(),
           encode: crate::thinking_temperature::encode,
           target: Target::Cell(&THINKING_TEMPERATURE), idle_only: false },
    // Reasoning style (src/think_style.rs): read once per request when its
    // prompt is rendered; a change applies to requests rendered after it.
    Flag { name: "WW_THINK_STYLE", accepts: "none or terse (empty = none)",
           valid: |v| crate::think_style::parse(Some(v)).is_ok(),
           encode: crate::think_style::encode,
           target: Target::Cell(&THINK_STYLE), idle_only: false },
    // Prompt tokenisation (src/tokenizer_mode.rs): read once per request when its prompt is encoded; every value
    // gives the same ids, so a change can meet live sessions.
    Flag { name: "WW_TOKENIZER", accepts: "hf, fast or parallel (empty = hf)",
           valid: |v| crate::tokenizer_mode::parse(Some(v)).is_ok(),
           encode: crate::tokenizer_mode::encode,
           target: Target::Cell(&TOKENIZER), idle_only: false },
    // Turn-boundary tail steps (src/prefix_turn.rs): the cold step schedule
    // and the snapshot namespace of newly admitted prompts. Idle engine only,
    // so no session runs, stores or restores under a mix of two schedules;
    // the model adopts the value at its next admission.
    Flag { name: "WW_PREFIX_TURN_STEPS", accepts: "0 or 1", valid: crate::model::prefix_turn::valid_on,
           encode: enc_one, target: Target::Cell(&PREFIX_TURN_STEPS), idle_only: true },
    Flag { name: "WW_PREFIX_TURN_MIN_GAP", accepts: "128..=16384",
           valid: crate::model::prefix_turn::valid_gap, encode: crate::model::prefix_turn::encode_gap,
           target: Target::Cell(&PREFIX_TURN_MIN_GAP), idle_only: true },
    // Own-output reuse (src/own_output.rs). The exact idle replay adds end
    // clips to the cold schedule and its key namespace: idle engine only, the
    // model adopts it with the turn-step value at its next admission. The row
    // cap is read when a replay is admitted. The decode-KV snapshot is read at
    // a request's admission (lookup, and whether its finish stores one) and
    // keys apart from every prefill snapshot, so it needs no idle engine.
    Flag { name: "WW_IDLE_OWN_OUTPUT", accepts: "0, 1 or solo", valid: crate::model::own_output::valid_replay,
           encode: crate::model::own_output::encode_replay, target: Target::Cell(&IDLE_OWN_OUTPUT), idle_only: true },
    Flag { name: "WW_IDLE_OWN_OUTPUT_MAX_ROWS", accepts: "0..=524288 (0 = no cap)",
           valid: crate::model::own_output::valid_max_rows, encode: crate::model::own_output::encode_max_rows,
           target: Target::Cell(&IDLE_OWN_OUTPUT_MAX_ROWS), idle_only: false },
    // Round 3 replay policy: read when a response finishes (first-turn
    // policy) or a replay is admitted (step bound, RAM watermark); no key or
    // schedule depends on them.
    Flag { name: "WW_IDLE_OWN_OUTPUT_FIRST", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&IDLE_OWN_OUTPUT_FIRST), idle_only: false },
    Flag { name: "WW_IDLE_OWN_OUTPUT_STEP_ROWS", accepts: "0..=524288 (0 = no bound)",
           valid: crate::model::own_output::valid_step_rows, encode: crate::model::own_output::encode_step_rows,
           target: Target::Cell(&IDLE_OWN_OUTPUT_STEP_ROWS), idle_only: false },
    Flag { name: "WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", accepts: "0..=100 (percent; 0 = no check)",
           valid: crate::model::own_output::valid_watermark, encode: crate::model::own_output::encode_watermark,
           target: Target::Cell(&IDLE_OWN_OUTPUT_RAM_WATERMARK), idle_only: false },
    Flag { name: "WW_PREFIX_OWN_OUTPUT_KV", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&PREFIX_OWN_OUTPUT_KV), idle_only: false },
    // Observability: host timers only (the hop-fusion device timing stays boot-only).
    Flag { name: "WW_STEP_TIMING", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&STEP_TIMING), idle_only: false },
    // ---- docs/notes/runtime-flags-2026-12-11.md --------------------------
    // Confidence gate policy: the gate is rebuilt per draft call
    // (`Gate::configured`); the parsed policy is republished at adoption.
    Flag { name: "WW_CONFIDENCE_POLICY", accepts: "a policy SOLO[/MULTI] (grammar: src/confidence_policy.rs)",
           valid: crate::draft::confidence::policy::valid_policy, encode: intern,
           target: Target::CellThen(&CONFIDENCE_POLICY, crate::draft::confidence::policy::republish), idle_only: false },
    Flag { name: "WW_CONFIDENCE_POLICY_SOLO", accepts: "one policy side (no '/')",
           valid: crate::draft::confidence::policy::valid_side, encode: intern,
           target: Target::CellThen(&CONFIDENCE_POLICY_SOLO, crate::draft::confidence::policy::republish), idle_only: false },
    // Round trace: trace ids are given at admission, so only on an idle engine.
    Flag { name: "WW_CONFIDENCE_TRACE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&CONFIDENCE_TRACE), idle_only: true },
    // Idle tool prefill: read when a turn finishes (`Model::finished_tool`).
    Flag { name: "WW_IDLE_TOOL_PREFILL_MAX_TOKENS", accepts: "0..=524288", valid: idle_tool_tokens,
           encode: |v| v.and_then(|s| s.parse().ok()).unwrap_or(0),
           target: Target::Cell(&IDLE_TOOL_PREFILL_MAX_TOKENS), idle_only: false },
    // Lookup drafting: a request's lookup configuration is fixed at its
    // admission (`prompt_lookup::current`).
    Flag { name: "WW_PROMPT_LOOKUP", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&PROMPT_LOOKUP), idle_only: false },
    Flag { name: "WW_LOOKUP_K", accepts: "1..=128", valid: lookup_k,
           encode: |v| v.and_then(|s| s.parse().ok()).unwrap_or(32),
           target: Target::Cell(&LOOKUP_K), idle_only: false },
    Flag { name: "WW_ADAPTIVE_LOOKUP", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&ADAPTIVE_LOOKUP), idle_only: false },
    Flag { name: "WW_OUTPUT_LOOKUP", accepts: "0, single, 1 or repeated", valid: output_lookup,
           encode: crate::model::prompt_lookup::encode_output,
           target: Target::Cell(&OUTPUT_LOOKUP), idle_only: false },
    Flag { name: "WW_C1_OUTPUT_CONSENSUS", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&C1_OUTPUT_CONSENSUS), idle_only: false },
    Flag { name: "WW_EXTEND_REPETITION", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&EXTEND_REPETITION), idle_only: false },
    // Head-parallel prompt attention: decided per prompt layer; both paths
    // write the same KV layout (production already alternates between them).
    Flag { name: "WW_HEAD_PARALLEL_PREFILL", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&HEAD_PARALLEL_PREFILL), idle_only: false },
    Flag { name: "WW_HEAD_PARALLEL_MIXED", accepts: "0 or 1 (empty = the prompt order's default)", valid: bool01,
           encode: |v| v.map_or(2, |s| one(Some(s)).into()),
           target: Target::Cell(&HEAD_PARALLEL_MIXED), idle_only: false },
    // Shared-prefix dedup: on/off only on an idle engine (no session holds
    // share keys, follows or pins); the window and the floor per step.
    Flag { name: "WW_PREFIX_SHARE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::CellThen(&PREFIX_SHARE, crate::model::prefix_share::republish), idle_only: true },
    Flag { name: "WW_PREFIX_SHARE_WINDOW_MS", accepts: "1..=60000", valid: share_window,
           encode: |v| v.and_then(|s| s.parse().ok()).unwrap_or(crate::model::prefix_share::WINDOW_MS_DEFAULT),
           target: Target::Cell(&PREFIX_SHARE_WINDOW_MS), idle_only: false },
    Flag { name: "WW_PREFIX_SHARE_MIN_TOKENS", accepts: "1..=524288", valid: share_min_tokens,
           encode: |v| v.and_then(|s| s.parse().ok()).unwrap_or(0),
           target: Target::Cell(&PREFIX_SHARE_MIN_TOKENS), idle_only: false },
    // Share extents at common cold step ends (docs/notes/burst-ttft-and-share-extents-2026-12-13.md §4):
    // the step-end keys are taken at admission (only while `step` is in effect)
    // and the planner reads the value once per step; a session admitted under
    // `chunk` has no step-end keys and shares at chunk multiples as before.
    Flag { name: "WW_PREFIX_SHARE_EXTENT", accepts: "chunk or step",
           valid: crate::model::prefix_share::valid_extent, encode: crate::model::prefix_share::encode_extent,
           target: Target::Cell(&PREFIX_SHARE_EXTENT), idle_only: false },
    // Prompt order (src/prompt_order.rs): read once per step by the scheduler
    // (`prompt_order::current`); a flip resets the scheduler's streaks. Refused
    // where the defaults of WW_HEAD_PARALLEL_MIXED / WW_PREFIX_PENDING_PIN would
    // follow another order than the boot's, and with two prompt lanes plus a
    // short bypass (`condition_refusal`).
    Flag { name: "WW_PROMPT_ORDER", accepts: "rr, arrival, arrival:N or arrival[:N]:short[=T][:burst=K]",
           valid: crate::model::prompt_order::valid_order, encode: intern,
           target: Target::Cell(&PROMPT_ORDER), idle_only: false },
    // RAM prefix tier eviction order (src/prefix.rs `evict`): read at every
    // eviction; restored bytes are the same from RAM and disk.
    Flag { name: "WW_PREFIX_EVICT", accepts: "oldest, burst or chain", valid: crate::prefix::evict::valid_mode,
           encode: crate::prefix::evict::encode_mode, target: Target::Cell(&PREFIX_EVICT), idle_only: false },
    Flag { name: "WW_PREFIX_EVICT_BURST_S", accepts: "10..=3600", valid: crate::prefix::evict::valid_burst_s,
           encode: crate::prefix::evict::encode_burst_s, target: Target::Cell(&PREFIX_EVICT_BURST_S), idle_only: false },
    // `chain` protections: read at every durable store and every eviction.
    Flag { name: "WW_PREFIX_PROTECT_LAST", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&PREFIX_PROTECT_LAST), idle_only: false },
    // Asynchronous disk restores (src/prefix_restore.rs): read when a job is
    // queued (the readers limit also at each retry); reads already started
    // finish and are used. The same bytes are restored either way.
    Flag { name: "WW_PREFIX_RESTORE_ASYNC", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&PREFIX_RESTORE_ASYNC), idle_only: false },
    Flag { name: "WW_PREFIX_RESTORE_READERS", accepts: "1..=16", valid: crate::prefix::restore_pool::valid_readers,
           encode: crate::prefix::restore_pool::encode_readers,
           target: Target::Cell(&PREFIX_RESTORE_READERS), idle_only: false },
    // O_DIRECT snapshot reads (src/prefix_direct.rs): read at each snapshot
    // read; the same checks and bytes as the buffered read.
    Flag { name: "WW_PREFIX_RESTORE_DIRECT", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&PREFIX_RESTORE_DIRECT), idle_only: false },
    Flag { name: "WW_PREFIX_RESTORE_CHUNK_MIB", accepts: "1..=1024", valid: crate::prefix::direct::valid_chunk_mib,
           encode: crate::prefix::direct::encode_chunk_mib,
           target: Target::Cell(&PREFIX_RESTORE_CHUNK_MIB), idle_only: false },
    Flag { name: "WW_PREFIX_RESTORE_HASH_THREADS", accepts: "1..=16", valid: crate::prefix::direct::valid_threads,
           encode: crate::prefix::direct::encode_threads,
           target: Target::Cell(&PREFIX_RESTORE_HASH_THREADS), idle_only: false },
    // Queue-time pins of RAM restores (src/prefix_restore.rs): read when a job
    // is queued; pins already taken stay until their job's admission.
    Flag { name: "WW_PREFIX_QUEUE_PIN", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&PREFIX_QUEUE_PIN), idle_only: false },
    // Persist pool bounds and the RAM-hit disk touch (src/prefix_persist.rs):
    // read at each disk store / RAM hit; persists already accepted finish.
    // Which bytes are restored never depends on them (a refused persist
    // keeps its snapshot in RAM only).
    Flag { name: "WW_PREFIX_PERSIST_THREADS", accepts: "1..=8", valid: crate::prefix::persist::valid_threads,
           encode: crate::prefix::persist::encode_threads,
           target: Target::Cell(&PREFIX_PERSIST_THREADS), idle_only: false },
    Flag { name: "WW_PREFIX_PERSIST_QUEUE", accepts: "1..=64", valid: crate::prefix::persist::valid_queue,
           encode: crate::prefix::persist::encode_queue,
           target: Target::Cell(&PREFIX_PERSIST_QUEUE), idle_only: false },
    Flag { name: "WW_PREFIX_PERSIST_MIB", accepts: "1..=1048576", valid: crate::prefix::persist::valid_mib,
           encode: crate::prefix::persist::encode_mib,
           target: Target::Cell(&PREFIX_PERSIST_MIB), idle_only: false },
    Flag { name: "WW_PREFIX_DISK_TOUCH_S", accepts: "0..=86400", valid: crate::prefix::persist::valid_touch_s,
           encode: crate::prefix::persist::encode_touch_s,
           target: Target::Cell(&PREFIX_DISK_TOUCH_S), idle_only: false },
    // Snapshot file checksum (src/prefix.rs `Checksum`): read at each disk
    // store; every file names its algorithm, and reads accept both.
    Flag { name: "WW_PREFIX_CHECKSUM", accepts: "sha256, blake3 or xxh3", valid: crate::prefix::valid_checksum,
           encode: crate::prefix::encode_checksum, target: Target::Cell(&PREFIX_CHECKSUM), idle_only: false },
    // Text cache budget (src/chat.rs `TextCache`): read at each insert; a
    // smaller budget evicts at the next insert. Cached ids equal a fresh encode.
    Flag { name: "WW_AGENT_TEXT_CACHE_MIB", accepts: "1..=1024", valid: crate::chat::valid_text_cache_mib,
           encode: crate::chat::encode_text_cache_mib, target: Target::Cell(&AGENT_TEXT_CACHE_MIB), idle_only: false },
    // Resident-first cold experts (src/moe.rs `cold_resident_first`): read
    // once per wide prompt group, so a prompt step sees one value. Pure
    // dispatch (no state whose layout depends on it), but idle only until the
    // GPU bracket has shown the slot path is bit-exact with the ring path, so
    // no session mixes two arithmetic classes.
    Flag { name: "WW_COLD_RESIDENT_FIRST", accepts: "0, 1 or probe", valid: crate::moe::valid_cold_resident_first,
           encode: crate::moe::encode_cold_resident_first,
           target: Target::Cell(&COLD_RESIDENT_FIRST), idle_only: true },
    // Programmatic dependent launch (src/pdl.rs, docs/notes/pdl-decode-2026-12-12.md):
    // dispatch only (the launch picks each kernel's PDL instantiation), read once per
    // decode step by `pdl::arm`; refused with captured graphs (condition).
    Flag { name: "WW_PDL", accepts: "0 or 1 (check: pdl-check builds only)", valid: crate::pdl::valid,
           encode: crate::pdl::encode,
           target: Target::Cell(&PDL), idle_only: false },
    // Exact launch-fusion groups (src/decode_fuse.rs, docs/notes/planning-gap-round2-2026-12-13.md §8):
    // dispatch only (which kernels a launch site picks; every value is the same bits),
    // read once per decode step by `decode_fuse::arm`; the entry counters are boot
    // allocations and zero between launches, so nothing crosses a step.
    Flag { name: "WW_DECODE_FUSE", accepts: "empty or a comma list of prep, hop, entry",
           valid: crate::decode_fuse::valid, encode: crate::decode_fuse::encode,
           target: Target::Cell(&DECODE_FUSE), idle_only: false },
    // Resident dispatch (src/moe/dispatch.rs, docs/notes/resident-dispatch-2026-12-13.md):
    // read per decode layer; its tables, rings and kernels are boot
    // preparations made whatever the value, and a report left by a
    // dispatched layer is read by the next layer of either path. Idle-only
    // until the GPU identity tests have shown that every output bit equals
    // the waiting path's, so no session mixes the two paths before that.
    Flag { name: "WW_RESIDENT_DISPATCH", accepts: "0 or 1", valid: bool01,
           encode: |v| crate::moe::resident_dispatch_parse(v).into(),
           target: Target::Cell(&RESIDENT_DISPATCH), idle_only: true },
    // Decode expert balance (src/moe/balance.rs): read per waiting decode
    // layer; the replicas are loaded at boot (`WW_BALANCE_PLAN`, boot-only),
    // so the switch owns no state. Idle only until the GPU identity test and
    // bracket have shown that placement leaves every output bit unchanged,
    // so no session mixes two placements. The bias also changes the
    // placement of a balanced pass, so it is idle-only for the same reason.
    Flag { name: "WW_EXPERT_BALANCE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&EXPERT_BALANCE), idle_only: true },
    Flag { name: "WW_EXPERT_BALANCE_BIAS", accepts: "an integer in -8..=8", valid: crate::moe::valid_balance_bias,
           encode: crate::moe::encode_balance_bias,
           target: Target::Cell(&EXPERT_BALANCE_BIAS), idle_only: true },
    Flag { name: "WW_EXPERT_BALANCE_TIMING", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&EXPERT_BALANCE_TIMING), idle_only: false },
    // Adaptive expert-cache cap (src/moe/adaptive_cap.rs): read at each
    // full-slot capacity check; residency only (which experts sit in VRAM, not
    // how any is computed), and the next check after a change grows or evicts
    // through the same capacity path, so sessions may be resident.
    Flag { name: "WW_MOE_CACHE_ADAPTIVE", accepts: "0 or 1", valid: bool01,
           encode: |v| crate::moe::adaptive_cap_parse_enabled(v).into(),
           target: Target::Cell(&MOE_CACHE_ADAPTIVE), idle_only: false },
    Flag { name: "WW_MOE_CACHE_MAX_GIB", accepts: "whole GiB in 1..=1024", valid: crate::moe::adaptive_cap_valid_max_gib,
           encode: crate::moe::adaptive_cap_encode_max_gib,
           target: Target::Cell(&MOE_CACHE_MAX_GIB), idle_only: false },
    Flag { name: "WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB", accepts: "whole MiB in 0..=65536",
           valid: crate::moe::adaptive_cap_valid_reserve_mib, encode: crate::moe::adaptive_cap_encode_reserve_mib,
           target: Target::Cell(&MOE_CACHE_ADAPTIVE_RESERVE_MIB), idle_only: false },
    // Transient floor (docs/notes/transient-headroom-2026-12-15.md): read at
    // each transient allocation and prompt chunk; residency only (which
    // experts sit in VRAM, not how any is computed), so sessions may be
    // resident. No memory is sized from it.
    Flag { name: "WW_TRANSIENT_FLOOR_MIB", accepts: "whole MiB in 0..=65536",
           valid: crate::moe::transient_floor::valid_mib, encode: crate::moe::transient_floor::encode_mib,
           target: Target::Cell(&TRANSIENT_FLOOR_MIB), idle_only: false },
    // Decode graphs (docs/notes/decode-graph-50k-2026-12-12.md §6): read per
    // step (`decode_graph::active_mode`); only off or the boot's mode (the
    // arena and the other features' refusals are boot decisions,
    // `condition_refusal`). No state crosses a step, so sessions may be
    // resident; every flag change drops the captured graphs at the next step.
    Flag { name: "WW_DECODE_GRAPH", accepts: "0, 1 or 2 (only 0 or this boot's value)",
           valid: crate::decode_graph::valid_mode, encode: crate::decode_graph::encode_mode,
           target: Target::Cell(&DECODE_GRAPH), idle_only: false },
];

/// Serializes the tests that set the process-wide cells (the registry test
/// asserts every cell is unset under the same lock).
#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    tests::global_lock()
}

#[cfg(test)]
mod tests;
