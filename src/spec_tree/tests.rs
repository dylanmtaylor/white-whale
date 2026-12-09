use super::*;

fn layout(width: usize, depth: usize) -> Layout {
    let branches = (0..width).map(|k| (0..depth).map(|l| (10 * (k + 1) + l) as u32).collect()).collect();
    Layout::new(depth, branches).unwrap()
}

#[test]
fn layout_rows_levels_and_shifts_for_every_shape() {
    for width in 1..=MAX_WIDTH {
        for depth in 1..=MAX_DEPTH {
            let t = layout(width, depth);
            assert_eq!(t.rows(), 1 + width * depth);
            assert_eq!(t.tokens().len(), width * depth);
            assert_eq!((t.level_of(0), t.shift_of(0), t.branch_of(0)), (0, 0, None));
            let mut seen = vec![false; t.rows()];
            seen[0] = true;
            for k in 0..width {
                let (start, rows) = t.group(k);
                assert_eq!((start, rows), (1 + k * depth, depth));
                for level in 1..=depth {
                    let r = t.row(k, level);
                    assert!(!seen[r], "row {r} assigned twice");
                    seen[r] = true;
                    assert_eq!(t.branch_of(r), Some(k));
                    assert_eq!(t.level_of(r), level);
                    assert_eq!(t.shift_of(r), k * depth);
                    assert_eq!(r, level + t.shift_of(r), "physical = level + shift");
                    assert_eq!(t.tokens()[r - 1], t.branch(k)[level - 1]);
                    assert_eq!(t.ancestor(r, 0), 0);
                    assert_eq!(t.ancestor(r, level), r);
                }
            }
            assert!(seen.iter().all(|&s| s), "{width}x{depth}: every row is a node");
        }
    }
}

#[test]
fn layout_rejects_bad_shapes_and_duplicate_candidates() {
    assert!(Layout::new(0, vec![vec![]]).is_err());
    assert!(Layout::new(3, vec![vec![1, 2, 3], vec![4, 5, 6]]).is_err());
    assert!(Layout::new(1, vec![]).is_err());
    assert!(Layout::new(1, (0..5).map(|k| vec![k]).collect()).is_err());
    assert!(Layout::new(2, vec![vec![1, 2], vec![3]]).is_err());
    assert!(Layout::new(1, vec![vec![7], vec![7]]).is_err());
    // A repeated child is fine (different paths).
    assert!(Layout::new(2, vec![vec![7, 9], vec![8, 9]]).is_ok());
}

/// The chain's causal mask is what a one-branch tree builds, row for row:
/// a chain block is a tree with shift 0 everywhere (the kernels' unchanged path).
#[test]
fn chain_mask_equals_the_one_branch_tree_and_the_old_implicit_mask() {
    for depth in 1..=MAX_DEPTH {
        let t = layout(1, depth);
        for r in 0..t.rows() {
            assert_eq!(t.ancestor_mask(r), chain_mask(r), "depth {depth} row {r}");
            assert_eq!(t.shift_of(r), 0);
            // The old implicit rule: row r sees rows j <= r.
            let implicit = (0..32).filter(|&j| j <= r).fold(0u32, |m, j| m | 1 << j);
            assert_eq!(chain_mask(r), implicit);
        }
    }
    assert_eq!(chain_mask(0), 0b1);
    assert_eq!(chain_mask(3), 0b1111);
    assert_eq!(chain_mask(31), u32::MAX);
}

#[test]
fn ancestor_masks_see_the_anchor_and_their_own_branch_only() {
    for width in 2..=MAX_WIDTH {
        for depth in 1..=MAX_DEPTH {
            let t = layout(width, depth);
            assert_eq!(t.ancestor_mask(0), 1);
            for k in 0..width {
                for level in 1..=depth {
                    let r = t.row(k, level);
                    let m = t.ancestor_mask(r);
                    assert_eq!(m.count_ones() as usize, level + 1);
                    assert!(m & 1 == 1, "the anchor is visible");
                    for j in 1..t.rows() {
                        let visible = m >> j & 1 == 1;
                        let own = t.branch_of(j) == Some(k) && t.level_of(j) <= level;
                        assert_eq!(visible, own, "{width}x{depth} row {r} sees row {j}");
                    }
                }
            }
            // Branch 0 is the chain's prefix: its masks are the chain's.
            for level in 1..=depth {
                let r = t.row(0, level);
                assert_eq!(t.ancestor_mask(r), chain_mask(r));
            }
        }
    }
    // Explicit width 2, depth 2: rows x0, a1, a2, b1, b2.
    let t = layout(2, 2);
    assert_eq!((0..5).map(|r| t.ancestor_mask(r)).collect::<Vec<_>>(), [0b00001, 0b00011, 0b00111, 0b01001, 0b11001]);
}

#[test]
fn compressed_rows_follow_the_branch_and_the_pair_parity() {
    // Ratio 1: every node completes its own row.
    let t = layout(3, 2);
    let pos = 1001;
    assert_eq!(t.compressed_rows(0, pos, 1), Some(vec![(1002, 1002), (1003, 1003)]));
    assert_eq!(t.compressed_rows(1, pos, 1), Some(vec![(1002, 1004), (1003, 1005)]));
    assert_eq!(t.compressed_rows(2, pos, 1), Some(vec![(1002, 1006), (1003, 1007)]));
    // Ratio 2, pos odd: the pair (pos + 1, pos + 2) is the branch's two nodes.
    assert_eq!(t.compressed_rows(0, pos, 2), Some(vec![(501, 501)]));
    assert_eq!(t.compressed_rows(1, pos, 2), Some(vec![(501, 502)]));
    assert_eq!(t.compressed_rows(2, pos, 2), Some(vec![(501, 503)]));
    // Ratio 2, pos even: the first node would pair with the anchor.
    assert_eq!(t.compressed_rows(1, 1000, 2), None);
    assert!(t.fits(1001, &[2, 1]) && !t.fits(1000, &[2, 1]));
    // Depth 1: no pair completes at pos + 1 when pos is odd.
    let t = layout(4, 1);
    for k in 0..4 {
        assert_eq!(t.compressed_rows(k, 1001, 2), Some(vec![]));
        assert_eq!(t.compressed_rows(k, 1001, 1), Some(vec![(1002, 1002 + k)]));
        assert_eq!(t.compressed_rows(k, 1000, 2), None);
    }
    assert!(t.fits(5001, &[2, 1]) && !t.fits(5000, &[2, 1]));
    // Every physical index of a later branch lies past the logical ones it
    // stands for (the key swap and the commit move never overlap).
    for width in 2..=MAX_WIDTH {
        for depth in 1..=MAX_DEPTH {
            let t = layout(width, depth);
            for k in 1..width {
                for ratio in [1, 2] {
                    for (l, p) in t.compressed_rows(k, 2049, ratio).unwrap() {
                        assert!(p > l && p > 2049 / ratio);
                    }
                }
            }
        }
    }
}

/// Every branch outcome of the walk, with the rows it draws.
#[test]
fn walk_outcomes() -> Result<()> {
    let t = Layout::new(2, vec![vec![5, 6], vec![7, 8], vec![9, 4]])?; // rows: x0, 5, 6, 7, 8, 9, 4
    let run = |draws: &[(usize, u32)]| -> Result<(Walk, Vec<usize>)> {
        let mut seen = Vec::new();
        let w = walk(&t, |row| {
            seen.push(row);
            Ok(draws.iter().find(|&&(r, _)| r == row).map_or(99, |&(_, v)| v))
        })?;
        Ok((w, seen))
    };
    // Root miss: only the anchor is drawn; commits the root token.
    let (w, seen) = run(&[(0, 3)])?;
    assert_eq!(w, Walk { root: 3, branch: None, accepted: 0, next: 3 });
    assert_eq!(seen, [0]);
    assert_eq!(w.committed_rows(&t), [0]);
    // Root hit candidate 1, child miss: candidate accepted, bonus at its row.
    let (w, seen) = run(&[(0, 5), (1, 2)])?;
    assert_eq!(w, Walk { root: 5, branch: Some(0), accepted: 1, next: 2 });
    assert_eq!(seen, [0, 1]);
    // Root hit candidate 1, child hit: both accepted, bonus at the child's row.
    let (w, seen) = run(&[(0, 5), (1, 6), (2, 11)])?;
    assert_eq!(w, Walk { root: 5, branch: Some(0), accepted: 2, next: 11 });
    assert_eq!(seen, [0, 1, 2]);
    assert_eq!(w.committed_rows(&t), [0, 1, 2]);
    // Root hit candidate 2 (child miss / hit): rows 3 and 4.
    let (w, seen) = run(&[(0, 7), (3, 12)])?;
    assert_eq!(w, Walk { root: 7, branch: Some(1), accepted: 1, next: 12 });
    assert_eq!(seen, [0, 3]);
    let (w, seen) = run(&[(0, 7), (3, 8), (4, 13)])?;
    assert_eq!(w, Walk { root: 7, branch: Some(1), accepted: 2, next: 13 });
    assert_eq!(seen, [0, 3, 4]);
    assert_eq!(w.committed_rows(&t), [0, 3, 4]);
    // Root hit candidate 3.
    let (w, _) = run(&[(0, 9), (5, 4), (6, 14)])?;
    assert_eq!(w, Walk { root: 9, branch: Some(2), accepted: 2, next: 14 });
    // EOS: never accepted, at the root or at a child.
    let eos = Layout::new(2, vec![vec![1, 6], vec![7, 1]])?;
    let w = walk(&eos, |_| Ok(1))?;
    assert_eq!(w, Walk { root: 1, branch: None, accepted: 0, next: 1 });
    let w = walk(&eos, |row| Ok([7, 0, 0, 1, 0][row]))?;
    assert_eq!(w, Walk { root: 7, branch: Some(1), accepted: 1, next: 1 });
    // Depth 1: the bonus is the candidate's own row.
    let d1 = Layout::new(1, vec![vec![5], vec![7]])?;
    let w = walk(&d1, |row| Ok([7, 40, 41][row]))?;
    assert_eq!(w, Walk { root: 7, branch: Some(1), accepted: 1, next: 41 });
    // A draw error propagates.
    assert!(walk(&d1, |_| anyhow::bail!("no sample")).is_err());
    Ok(())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, m: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % m
    }
}

/// The identity property on a fake engine: a greedy target (its token after
/// a matching path is the reference sequence's; after a wrong path, junk) and
/// a scripted drafter (candidate 1 / 2 / later / none right, children right or
/// wrong, gated or drafted or ineligible steps). With the tree on and off the
/// committed tokens are the same over 1,000 steps, and equal the reference.
#[test]
fn tree_on_and_off_commit_the_same_tokens_over_1000_random_steps() -> Result<()> {
    let mut rng = Rng(0x5eed_7ee5);
    // Tokens 2..41 (1 is EOS).
    let reference: Vec<u32> = (0..6000).map(|_| 2 + rng.next(40) as u32).collect();
    #[derive(Clone)]
    struct Script {
        kind: u64,  // 0..=5 gated (tree candidates), 6 chain draft, 7 ineligible gated
        width: usize,
        depth: usize,
        right: u64, // which candidate is right: 0..width, else none
        child_right: bool,
        chain_len: usize,
        chain_good: usize,
    }
    let script: Vec<Script> = (0..1000)
        .map(|_| {
            let width = 2 + rng.next(3) as usize;
            let chain_len = 1 + rng.next(6) as usize;
            Script {
                kind: rng.next(8),
                width,
                depth: 1 + rng.next(2) as usize,
                right: rng.next(width as u64 + 2),
                child_right: rng.next(2) == 0,
                chain_len,
                chain_good: rng.next(chain_len as u64 + 1) as usize,
            }
        })
        .collect();
    let run = |tree_on: bool| -> Result<(Vec<u32>, Counts, [u64; 4])> {
        let mut pos = 0; // reference[pos] is the anchor
        let mut out = Vec::new();
        let mut counts = Counts::default();
        let mut expect = [0u64; 4]; // fired, c1, c2, child
        let mut junk = Rng(0xbad);
        for s in &script {
            let truth = |level: usize| reference[pos + level];
            match s.kind {
                0..=5 if tree_on => {
                    // Distinct wrong candidates, one of them possibly right.
                    let mut branches = Vec::new();
                    for k in 0..s.width {
                        let first = if k as u64 == s.right {
                            truth(1)
                        } else {
                            // 42.. never appears in the reference.
                            42 + k as u32
                        };
                        let mut b = vec![first];
                        if s.depth == 2 {
                            b.push(if s.child_right { truth(2) } else { 50 + k as u32 });
                        }
                        branches.push(b);
                    }
                    let t = Layout::new(s.depth, branches)?;
                    let w = walk(&t, |row| {
                        let level = t.level_of(row);
                        let on_path = (1..=level).all(|l| t.tokens()[t.ancestor(row, l) - 1] == truth(l));
                        Ok(if on_path { truth(level + 1) } else { 2 + junk.next(40) as u32 })
                    })?;
                    counts.add(&w, &t);
                    expect[0] += 1;
                    expect[1] += u64::from(s.right == 0);
                    expect[2] += u64::from(s.right == 1);
                    expect[3] += u64::from((s.right as usize) < s.width && s.depth == 2 && s.child_right);
                    if let Some(k) = w.branch {
                        out.extend_from_slice(&t.branch(k)[..w.accepted]);
                    }
                    out.push(w.next);
                    pos += w.accepted + 1;
                }
                6 => {
                    // A chain round (the gate kept drafts): unchanged by the tree.
                    let mut p: Vec<u32> = (1..=s.chain_len).map(truth).collect();
                    if s.chain_good < s.chain_len {
                        p[s.chain_good] = 60;
                    }
                    let (accepted, next) = super::super::verify_proposals(&p, |i| Ok(truth(i + 1)))?;
                    out.extend_from_slice(&p[..accepted]);
                    out.push(next);
                    pos += accepted + 1;
                }
                _ => {
                    // Gated with the tree off (or ineligible): the anchor alone.
                    let (accepted, next) = super::super::verify_proposals(&[], |i| Ok(truth(i + 1)))?;
                    assert_eq!(accepted, 0);
                    out.push(next);
                    pos += 1;
                }
            }
        }
        Ok((out, counts, expect))
    };
    let (off, off_counts, _) = run(false)?;
    let (on, counts, expect) = run(true)?;
    let n = off.len().min(on.len());
    assert_eq!(off[..n], on[..n], "the tree changed the committed tokens");
    assert_eq!(on, reference[1..=on.len()].to_vec(), "greedy verification commits the target");
    assert_eq!(off, reference[1..=off.len()].to_vec());
    assert!(on.len() > off.len(), "the tree commits more tokens over the same steps");
    assert!(off_counts.is_empty());
    assert_eq!([counts.fired, counts.root_hit_c1, counts.root_hit_c2, counts.child_hit], expect);
    assert_eq!(counts.tokens_committed_extra as usize, on.len() - off.len());
    assert!(counts.fired > 600 && counts.root_hit_c1 > 50 && counts.root_hit_c2 > 50 && counts.root_hit_later > 20);
    assert!(counts.child_hit > 50);
    Ok(())
}

#[test]
fn counters_suffix_merge_and_skips() -> Result<()> {
    let t2 = Layout::new(2, vec![vec![5, 6], vec![7, 8]])?;
    let t1 = Layout::new(1, vec![vec![5], vec![7], vec![9]])?;
    let mut c = Counts::default();
    assert!(c.is_empty());
    c.add(&Walk { root: 3, branch: None, accepted: 0, next: 3 }, &t2);
    c.add(&Walk { root: 5, branch: Some(0), accepted: 2, next: 4 }, &t2);
    c.add(&Walk { root: 7, branch: Some(1), accepted: 1, next: 4 }, &t2);
    c.add(&Walk { root: 9, branch: Some(2), accepted: 1, next: 4 }, &t1);
    c.skip(Skip::Parity);
    c.skip(Skip::Other);
    c.skip(Skip::Parity);
    assert_eq!(
        (c.fired, c.root_hit_c1, c.root_hit_c2, c.root_hit_later, c.child_hit),
        (4, 1, 1, 1, 1)
    );
    assert_eq!((c.tokens_committed_extra, c.rows_extra), (4, 4 + 4 + 4 + 3));
    assert_eq!((c.skipped_parity, c.skipped_other), (2, 1));
    assert_eq!(c.suffix(), " tree fired=4 c1=1 c2=1 child=1 later=1 extra=4 rows=15 skipped=3");
    let mut total = Counts::default();
    total.merge(&c);
    total.merge(&c);
    assert_eq!((total.fired, total.child_hit, total.skipped_parity, total.rows_extra), (8, 2, 4, 30));
    // The process totals (no other test records into them).
    reset();
    record(&c);
    record(&c);
    let s = TOTAL.lock().unwrap().clone().unwrap();
    assert_eq!(s.fired, 8);
    reset();
    assert!(TOTAL.lock().unwrap().is_none());
    Ok(())
}

#[test]
fn parsers_and_config_overrides() {
    assert_eq!(parse_on(None), Ok(false));
    assert_eq!(parse_on(Some("1")), Ok(true));
    assert!(parse_on(Some("true")).is_err());
    assert_eq!(parse_width(None), Ok(2));
    assert_eq!(parse_width(Some("4")), Ok(4));
    for bad in ["1", "5", "02", " 2", ""] {
        assert!(parse_width(Some(bad)).is_err(), "{bad:?}");
    }
    assert_eq!(parse_depth(None), Ok(1));
    assert_eq!(parse_depth(Some("2")), Ok(2));
    assert!(parse_depth(Some("3")).is_err());
    assert_eq!(parse_max_conf(None), Ok(None));
    assert_eq!(parse_max_conf(Some("0.4")), Ok(Some(0.4)));
    for bad in ["1.5", "-0.1", "+0.3", "NaN", "x"] {
        assert!(parse_max_conf(Some(bad)).is_err(), "{bad:?}");
    }
    assert_eq!(encode_max_conf(None), MAX_CONF_UNSET);
    assert_eq!(encode_max_conf(Some("0.25")), u64::from(0.25f32.to_bits()));
    // Boot values alone.
    assert_eq!(config_with((false, 2, 1, None), [None; 4]), None);
    assert_eq!(
        config_with((true, 3, 2, Some(0.3)), [None; 4]),
        Some(Config { width: 3, depth: 2, max_conf: Some(0.3) })
    );
    // Runtime cells win, flag by flag; MAX_CONF_UNSET clears a boot bound.
    assert_eq!(
        config_with((false, 2, 1, Some(0.3)), [Some(1), Some(4), None, Some(MAX_CONF_UNSET)]),
        Some(Config { width: 4, depth: 1, max_conf: None })
    );
    assert_eq!(config_with((true, 2, 1, None), [Some(0), None, None, None]), None);
    assert_eq!(
        config_with((true, 2, 1, None), [None, None, Some(2), Some(u64::from(0.2f32.to_bits()))]),
        Some(Config { width: 2, depth: 2, max_conf: Some(0.2) })
    );
    let c = Config { width: 2, depth: 1, max_conf: Some(0.3) };
    assert!(score_allows(&c, 0.29) && !score_allows(&c, 0.3) && !score_allows(&c, f32::NAN));
    assert!(score_allows(&Config { max_conf: None, ..c }, f32::NAN));
}

#[test]
fn plan_decides_before_the_gate() {
    let c = Config { width: 2, depth: 2, max_conf: Some(0.3) };
    let ok = |_: &Config| Ok(());
    assert_eq!(plan(None, true, true, 9, ok), None, "tree off");
    assert_eq!(plan(Some(c), false, true, 9, ok), None, "not solo: nothing counted");
    assert_eq!(plan(Some(c), true, false, 9, ok), Some(Err(Skip::Other)), "state not ready");
    assert_eq!(plan(Some(c), true, true, 3, ok), Some(Err(Skip::Other)), "2 x 2 rows exceed width 3");
    assert_eq!(plan(Some(c), true, true, 9, |_| Err(Skip::Parity)), Some(Err(Skip::Parity)));
    let e = plan(Some(c), true, true, 4, ok).unwrap().unwrap();
    assert!(e.fires(0.29) && !e.fires(0.3) && !e.fires(f32::NAN));
}

/// Tree rounds drive `WW_DRAFT_SKIP`'s state like learned rounds: empty walks
/// extend the empty run into a skip, an accepted node ends it; a tree round is
/// never counted as a forced min chain.
#[test]
fn tree_rounds_update_the_skip_state() {
    use super::super::gate_levers::{SessionLevers, SkipConfig};
    let config = Some(SkipConfig { after: 2, probe_every: 3 });
    let miss = Walk { root: 3, branch: None, accepted: 0, next: 3 };
    let hit = Walk { root: 7, branch: Some(1), accepted: 1, next: 9 };
    let mut levers = SessionLevers::default();
    levers.verified_with(config, lever_outcome(&miss, true), 0, 0);
    assert!(!levers.skip.skipping());
    levers.verified_with(config, lever_outcome(&miss, true), 0, 0);
    assert!(levers.skip.skipping(), "two empty tree rounds start the skip");
    levers.verified_with(config, lever_outcome(&hit, true), 0, 0);
    assert!(!levers.skip.skipping(), "an accepted tree node ends it");
    assert_eq!(levers.counts.skip.recoveries, 1);
    assert_eq!(levers.counts.min_chain, Default::default(), "never a forced round");
}
