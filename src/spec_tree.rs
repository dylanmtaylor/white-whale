//! `WW_TREE_LOWCONF` (runtime-switchable, default off): low-confidence tree
//! speculation (docs/notes/tree-speculation-lowconf-2026-12-09.md §8).
//!
//! On a decode step with exactly one verifying session whose learned round the
//! confidence gate cut to zero drafts (today such a step commits only the
//! target's token), the drafter's top-`WIDTH` first-position candidates are
//! verified as siblings, each optionally followed by its greedy Markov child
//! (`DEPTH` 2). The target forward runs once over
//!
//! ```text
//! row 0                     the anchor x0 (position pos), as today
//! rows 1 + k*D .. + D - 1   branch k: candidate k at pos + 1, its child at pos + 2
//! ```
//!
//! Every branch is a chain laid out contiguously, so a row is described by
//! its logical level (`level_of`, the offset from `pos`) and its *shift*
//! (`shift_of`, physical row minus level): its tentative ancestors at levels
//! `1..=level` are the rows `level' + shift`. The ancestor mask is implied
//! (`ancestor_mask`); for branch 0 (and any one-branch layout) shift is 0 and
//! the mask is the chain's causal mask (`chain_mask`), so branch 0 runs the
//! existing arithmetic unchanged.
//!
//! The committed tokens are the target's root argmax (always committed), then,
//! if it equals a candidate, that branch is followed exactly as
//! `verify_proposals` follows a chain (`walk`). The root argmax does not depend
//! on the tree rows, so the committed sequence equals greedy decoding as long
//! as every row's logits are independent of the other rows in the batch (the
//! assumption chain speculation already rests on; §8 lists where it could
//! break).
use std::sync::{Mutex, OnceLock};

use anyhow::{ensure, Result};

/// Widest tree (`WW_TREE_LOWCONF_WIDTH`).
pub(crate) const MAX_WIDTH: usize = 4;
/// Deepest tree (`WW_TREE_LOWCONF_DEPTH`).
pub(crate) const MAX_DEPTH: usize = 2;

/// The tree policy in effect for one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Config {
    /// Candidates verified at the first position (2..=4).
    pub width: usize,
    /// Rows per branch: 1 = the candidate only, 2 = plus its greedy child.
    pub depth: usize,
    /// Fire only when the gate's first-position score is below this
    /// (`None` = whenever the gate kept no draft).
    pub max_conf: Option<f32>,
}

/// Strict parsers shared by the boot readers and `/admin/flags`.
pub(crate) fn parse_on(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("WW_TREE_LOWCONF must be 0 or 1, got {other:?}")),
    }
}
pub(crate) fn parse_width(v: Option<&str>) -> Result<usize, String> {
    match v {
        None => Ok(2),
        Some(s @ ("2" | "3" | "4")) => Ok(s.parse().unwrap()),
        Some(other) => Err(format!("WW_TREE_LOWCONF_WIDTH must be 2, 3 or 4, got {other:?}")),
    }
}
pub(crate) fn parse_depth(v: Option<&str>) -> Result<usize, String> {
    match v {
        None | Some("1") => Ok(1),
        Some("2") => Ok(2),
        Some(other) => Err(format!("WW_TREE_LOWCONF_DEPTH must be 1 or 2, got {other:?}")),
    }
}
pub(crate) fn parse_max_conf(v: Option<&str>) -> Result<Option<f32>, String> {
    match v {
        None => Ok(None),
        Some(s) => match s.parse::<f32>() {
            Ok(x) if !s.starts_with('+') && (0. ..=1.).contains(&x) => Ok(Some(x)),
            _ => Err(format!("WW_TREE_LOWCONF_MAX_CONF must be a number in [0, 1], got {s:?}")),
        },
    }
}

/// Override-cell codes (`runtime_flags::Override` holds a `u64`).
pub(crate) fn encode_max_conf(v: Option<&str>) -> u64 {
    match parse_max_conf(v) {
        Ok(Some(x)) => u64::from(x.to_bits()),
        _ => MAX_CONF_UNSET,
    }
}
/// The cell code of an unset `WW_TREE_LOWCONF_MAX_CONF` (no `f32` has these bits).
pub(crate) const MAX_CONF_UNSET: u64 = 1 << 40;

/// The boot environment, parsed once; an invalid value is reported once and
/// keeps the tree off.
struct Boot {
    on: bool,
    width: usize,
    depth: usize,
    max_conf: Option<f32>,
}
fn boot() -> &'static Boot {
    static BOOT: OnceLock<Boot> = OnceLock::new();
    BOOT.get_or_init(|| {
        let var = |name: &str| crate::env::var(name).ok();
        let parsed = (|| -> Result<Boot, String> {
            Ok(Boot {
                on: parse_on(var("WW_TREE_LOWCONF").as_deref())?,
                width: parse_width(var("WW_TREE_LOWCONF_WIDTH").as_deref())?,
                depth: parse_depth(var("WW_TREE_LOWCONF_DEPTH").as_deref())?,
                max_conf: parse_max_conf(var("WW_TREE_LOWCONF_MAX_CONF").as_deref())?,
            })
        })();
        parsed.unwrap_or_else(|e| {
            eprintln!("tree-lowconf: {e}; the low-confidence tree stays off");
            Boot { on: false, width: 2, depth: 1, max_conf: None }
        })
    })
}

/// The values in effect: a runtime override (`POST /admin/flags`) wins over
/// the boot environment, flag by flag. `None` = off.
pub(crate) fn config() -> Option<Config> {
    use crate::runtime_flags as rf;
    config_with(boot_values(), [rf::TREE_LOWCONF.get(), rf::TREE_LOWCONF_WIDTH.get(), rf::TREE_LOWCONF_DEPTH.get(), rf::TREE_LOWCONF_MAX_CONF.get()])
}
fn boot_values() -> (bool, usize, usize, Option<f32>) {
    let b = boot();
    (b.on, b.width, b.depth, b.max_conf)
}
/// `config` over explicit boot values and cell codes (tests).
pub(crate) fn config_with(boot: (bool, usize, usize, Option<f32>), cells: [Option<u64>; 4]) -> Option<Config> {
    let on = cells[0].map_or(boot.0, |v| v != 0);
    if !on {
        return None;
    }
    let width = cells[1].map_or(boot.1, |v| v as usize).clamp(2, MAX_WIDTH);
    let depth = cells[2].map_or(boot.2, |v| v as usize).clamp(1, MAX_DEPTH);
    let max_conf = match cells[3] {
        None => boot.3,
        Some(MAX_CONF_UNSET) => None,
        Some(bits) => Some(f32::from_bits(bits as u32)),
    };
    Some(Config { width, depth, max_conf })
}

/// Whether a gated round with first-position score `score` may fire.
pub(crate) fn score_allows(config: &Config, score: f32) -> bool {
    match config.max_conf {
        None => true,
        Some(bound) => score.is_finite() && score < bound,
    }
}

/// A round the tree may take, decided before the confidence gate runs: every
/// condition but the gate's own outcome holds (tree on, one decoding session
/// and draft request, the session's attention state ready, the tree fits the
/// draft width, the anchor position and decode path eligible). The tree then
/// fires on a round the gate empties whose first score passes the bound
/// (`fires`); the gate's min chain (`WW_GATE_MIN_CHAIN`) yields to it exactly
/// then (`confidence::Gate::tree_fires`), and takes every other emptied round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Eligible {
    pub config: Config,
}
impl Eligible {
    pub(crate) fn fires(&self, score: f32) -> bool {
        score_allows(&self.config, score)
    }
}

/// The pre-gate decision for one round: `None` = the tree is off or the step
/// is not solo (nothing counted); `Some(Err(why))` = a solo round the tree
/// cannot take (counted if the gate empties it); `Some(Ok(_))` = eligible.
/// `path` = `attention::tree_decode_eligible` at the anchor position.
pub(crate) fn plan(
    config: Option<Config>,
    solo: bool,
    ready: bool,
    width: usize,
    path: impl FnOnce(&Config) -> Result<(), Skip>,
) -> Option<Result<Eligible, Skip>> {
    let config = config.filter(|_| solo)?;
    if !ready || config.width * config.depth > width {
        return Some(Err(Skip::Other));
    }
    Some(path(&config).map(|()| Eligible { config }))
}

/// The causal mask of chain row `row` over the block's rows (bit j = row j
/// visible, itself included). The kernels never build masks (a row's
/// visibility is its `(level, shift)` pair); the masks state and test it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn chain_mask(row: usize) -> u32 {
    debug_assert!(row < 32);
    ((1u64 << (row + 1)) - 1) as u32
}

/// One tree verification block (see the module comment for the row layout).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Layout {
    depth: usize,
    /// Branch k's tokens at levels 1..=depth; the first tokens are distinct.
    branches: Vec<Vec<u32>>,
}

impl Layout {
    pub(crate) fn new(depth: usize, branches: Vec<Vec<u32>>) -> Result<Self> {
        ensure!((1..=MAX_DEPTH).contains(&depth), "tree depth {depth} out of range");
        ensure!((1..=MAX_WIDTH).contains(&branches.len()), "tree width {} out of range", branches.len());
        ensure!(branches.iter().all(|b| b.len() == depth), "tree branch length differs from the depth");
        for (i, b) in branches.iter().enumerate() {
            ensure!(branches[..i].iter().all(|a| a[0] != b[0]), "duplicate tree candidate {}", b[0]);
        }
        Ok(Self { depth, branches })
    }
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }
    pub(crate) fn width(&self) -> usize {
        self.branches.len()
    }
    pub(crate) fn branch(&self, k: usize) -> &[u32] {
        &self.branches[k]
    }
    /// Verification rows: the anchor plus every branch's nodes.
    pub(crate) fn rows(&self) -> usize {
        1 + self.width() * self.depth
    }
    /// The physical row of branch `k`'s node at `level` (1..=depth).
    pub(crate) fn row(&self, k: usize, level: usize) -> usize {
        debug_assert!(k < self.width() && (1..=self.depth).contains(&level));
        1 + k * self.depth + (level - 1)
    }
    /// The branch of a node row (`None` for the anchor).
    pub(crate) fn branch_of(&self, row: usize) -> Option<usize> {
        (row > 0).then(|| (row - 1) / self.depth)
    }
    /// Offset of the row's position from the block start (0 for the anchor).
    pub(crate) fn level_of(&self, row: usize) -> usize {
        if row == 0 {
            0
        } else {
            (row - 1) % self.depth + 1
        }
    }
    /// Physical row minus level: where the row's tentative ancestors live.
    pub(crate) fn shift_of(&self, row: usize) -> usize {
        self.branch_of(row).map_or(0, |k| k * self.depth)
    }
    /// The physical row holding `row`'s ancestor at `level` (0 = the anchor).
    pub(crate) fn ancestor(&self, row: usize, level: usize) -> usize {
        debug_assert!(level <= self.level_of(row));
        if level == 0 {
            0
        } else {
            level + self.shift_of(row)
        }
    }
    /// Rows `row` attends to among the block's rows (bit j = row j), itself
    /// included: the anchor and its own branch up to its level.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn ancestor_mask(&self, row: usize) -> u32 {
        (0..=self.level_of(row)).fold(0, |m, level| m | 1 << self.ancestor(row, level))
    }
    /// Tokens of rows 1.. in physical order (what the target embeds).
    pub(crate) fn tokens(&self) -> Vec<u32> {
        self.branches.concat()
    }
    /// The physical rows `[start, start + rows)` of branch `k`'s nodes.
    pub(crate) fn group(&self, k: usize) -> (usize, usize) {
        (self.row(k, 1), self.depth)
    }
    /// Branch `k`'s compressed rows of a ratio-`ratio` source: (logical
    /// index, physical index) for every compressed row a node of branch `k`
    /// completes (`append_source` numbers rows by physical position). Every
    /// such row must be pooled from the branch's own nodes; `None` if one
    /// would straddle the anchor or another branch (the layout cannot verify
    /// at this position, see `fits`).
    pub(crate) fn compressed_rows(&self, k: usize, pos: usize, ratio: usize) -> Option<Vec<(usize, usize)>> {
        let mut out = Vec::new();
        for level in 1..=self.depth {
            let logical = pos + level;
            if (logical + 1) % ratio != 0 {
                continue;
            }
            // The completing node and the ratio - 1 nodes before it.
            if level < ratio {
                return None;
            }
            let physical = pos + self.row(k, level);
            out.push(((logical + 1) / ratio - 1, (physical + 1) / ratio - 1));
        }
        Some(out)
    }
    /// Whether every branch's compressed rows can be formed from its own
    /// nodes at block start `pos` (`ratios` = the compressed sources' ratios):
    /// for ratio 2 the first node must start a pair (`pos` odd).
    pub(crate) fn fits(&self, pos: usize, ratios: &[usize]) -> bool {
        ratios.iter().all(|&r| (0..self.width()).all(|k| self.compressed_rows(k, pos, r).is_some()))
    }
}

/// The acceptance walk of one tree round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Walk {
    /// The target's token at the anchor (always committed).
    pub root: u32,
    /// The branch whose candidate equals `root`.
    pub branch: Option<usize>,
    /// Committed draft tokens (0..=depth), as `verify_proposals`'s count.
    pub accepted: usize,
    /// The target's token after the last accepted node (the bonus).
    pub next: u32,
}

impl Walk {
    /// Physical rows committed, in position order (the anchor first).
    pub(crate) fn committed_rows(&self, layout: &Layout) -> Vec<usize> {
        let mut rows = vec![0];
        if let Some(k) = self.branch {
            rows.extend((1..=self.accepted).map(|level| layout.row(k, level)));
        }
        rows
    }
}

/// Follow the target's argmax through the tree. `draw(row)` is the target's
/// token at a physical row; rows are drawn at most once, in walk order: the
/// anchor, then the chosen branch's nodes exactly as `verify_proposals`
/// draws a chain (an EOS target token is never accepted).
pub(crate) fn walk(layout: &Layout, mut draw: impl FnMut(usize) -> Result<u32>) -> Result<Walk> {
    let root = draw(0)?;
    let found = (root != 1).then(|| (0..layout.width()).find(|&k| layout.branch(k)[0] == root)).flatten();
    let Some(k) = found else {
        return Ok(Walk { root, branch: None, accepted: 0, next: root });
    };
    let (accepted, next) = super::verify_proposals(layout.branch(k), |i| {
        if i == 0 {
            Ok(root)
        } else {
            draw(layout.row(k, i))
        }
    })?;
    Ok(Walk { root, branch: Some(k), accepted, next })
}

/// The drafter's tree for one gated solo round (`DraftState::tree`), or why
/// the round stays a single row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Draft {
    Fire { layout: Layout, cost_ns: u64 },
    Skip(Skip),
}

/// A tree round's outcome for the speculation levers (`WW_DRAFT_SKIP`'s skip
/// state): a learned round whose accepted count is the walk's (an accepted
/// node ends a skip like any accepted draft; an empty walk extends the run).
pub(crate) fn lever_outcome(walk: &Walk, solo: bool) -> super::gate_levers::Outcome {
    super::gate_levers::Outcome::Learned { accepted: walk.accepted, solo }
}

/// Why a gated solo round did not become a tree (counted, not logged).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// The first node would complete a ratio-2 compressed pair (`pos` even).
    Parity,
    /// Anything else: score above `WW_TREE_LOWCONF_MAX_CONF`, a short
    /// context, a draft width below the tree, a non-production attention path.
    Other,
}

/// Process and per-request counters (`/metrics` `spec_tree`, the
/// `speculative source=learned` suffix).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Counts {
    /// Tree rounds verified.
    pub fired: u64,
    /// The root token was candidate 1 (the chain's own first draft).
    pub root_hit_c1: u64,
    /// The root token was candidate 2 (the runner-up).
    pub root_hit_c2: u64,
    /// The root token was candidate 3 or 4.
    pub root_hit_later: u64,
    /// Depth 2: the chosen branch's child was also the target's token.
    pub child_hit: u64,
    /// Tokens committed beyond the one a gated step commits.
    pub tokens_committed_extra: u64,
    /// Extra verification rows (beyond the anchor) issued by tree rounds.
    pub rows_extra: u64,
    /// Gated solo rounds that stayed single-row, by reason.
    pub skipped_parity: u64,
    pub skipped_other: u64,
    /// Host time spent building the candidates (drafter side).
    pub draft_ms: f64,
}

impl Counts {
    pub(crate) fn add(&mut self, walk: &Walk, layout: &Layout) {
        self.fired += 1;
        self.rows_extra += (layout.rows() - 1) as u64;
        self.tokens_committed_extra += walk.accepted as u64;
        match walk.branch {
            Some(0) => self.root_hit_c1 += 1,
            Some(1) => self.root_hit_c2 += 1,
            Some(_) => self.root_hit_later += 1,
            None => {}
        }
        if walk.accepted >= 2 {
            self.child_hit += 1;
        }
    }
    pub(crate) fn skip(&mut self, why: Skip) {
        match why {
            Skip::Parity => self.skipped_parity += 1,
            Skip::Other => self.skipped_other += 1,
        }
    }
    pub(crate) fn merge(&mut self, other: &Self) {
        self.fired += other.fired;
        self.root_hit_c1 += other.root_hit_c1;
        self.root_hit_c2 += other.root_hit_c2;
        self.root_hit_later += other.root_hit_later;
        self.child_hit += other.child_hit;
        self.tokens_committed_extra += other.tokens_committed_extra;
        self.rows_extra += other.rows_extra;
        self.skipped_parity += other.skipped_parity;
        self.skipped_other += other.skipped_other;
        self.draft_ms += other.draft_ms;
    }
    pub(crate) fn is_empty(&self) -> bool {
        *self == Self::default()
    }
    /// Suffix of the per-request `speculative source=learned` line.
    pub(crate) fn suffix(&self) -> String {
        format!(
            " tree fired={} c1={} c2={} child={} later={} extra={} rows={} skipped={}",
            self.fired,
            self.root_hit_c1,
            self.root_hit_c2,
            self.child_hit,
            self.root_hit_later,
            self.tokens_committed_extra,
            self.rows_extra,
            self.skipped_parity + self.skipped_other,
        )
    }
}

static TOTAL: Mutex<Option<Counts>> = Mutex::new(None);

/// Add a request-independent delta to the process totals.
pub(crate) fn record(delta: &Counts) {
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.get_or_insert_with(Counts::default).merge(delta);
}

/// Drop the boot warm-up's rounds.
pub(crate) fn reset() {
    *TOTAL.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// `/metrics` `spec_tree`: present once the tree was on (boot or runtime)
/// or anything was counted.
pub(crate) fn stats() -> Option<Counts> {
    let total = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match total {
        Some(c) => Some(c),
        None => config().map(|_| Counts::default()),
    }
}

#[cfg(test)]
#[path = "spec_tree/tests.rs"]
mod tests;
