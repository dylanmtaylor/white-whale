//! The swimming whale in place of the page-1 title (docs/dashboard.md, "Overview"): a long-bodied blue whale in a
//! fixed-width field whose tail flukes flap, whose spout rises and falls and which bobs one or two cells
//! sideways. Frames are text only (the same characters with and without colour); the live view advances them on
//! its own ~4 fps tick, independent of the `/metrics` interval. `--screen`, `--no-color` / `NO_COLOR`, pause
//! and `--no-animation` (or `WW_TOP_NO_ANIMATION=1`) keep frame 0.

/// Milliseconds per animation frame (~4 fps).
pub const TICK_MS: u64 = 250;
/// Rows of the full whale (from 35 terminal rows); shorter terminals get the 1-row form.
pub const FULL_ROWS: usize = 3;

/// Spout over the head, rising and falling slowly (one step every 2 frames).
const SPOUT: [char; 3] = ['.', ':', ' '];
/// Sideways bob in cells, one step every 4 frames.
const BOB: [usize; 4] = [0, 1, 2, 1];

/// Cells of the whale field for a `rows`-tall whale (art plus room for the bob); the header adds one gap cell.
pub fn field_w(rows: usize) -> usize {
    if rows >= FULL_ROWS { 19 } else { 11 }
}

/// The whale at animation frame `tick`: `rows` strings (3, or 1 for short terminals), each `field_w(rows)` cells.
pub fn frame(tick: u64, rows: usize) -> Vec<String> {
    // Tail flukes alternate every frame: `/` over `\/`, then `\` over `/\`.
    let up = tick % 2 == 0;
    let (top, low) = if up { ('/', "\\/") } else { ('\\', "/\\") };
    let spout = SPOUT[(tick / 2 % 3) as usize];
    let bob = BOB[(tick / 4 % 4) as usize];
    let art: Vec<String> = if rows >= FULL_ROWS {
        vec![
            format!("      {spout}   _"),
            format!(" ,-'''''-'-.__ {top}"),
            format!("(  °  _________{low}"),
        ]
    } else {
        vec![format!("(° ____{low}")]
    };
    let w = field_w(rows);
    art.into_iter()
        .map(|a| {
            let s = format!("{}{a}", " ".repeat(bob));
            let n = s.chars().count();
            format!("{s}{}", " ".repeat(w.saturating_sub(n)))
        })
        .collect()
}

/// Whether the live view animates: not with `--no-animation`, `WW_TOP_NO_ANIMATION` set to a non-empty value
/// other than `0`, or without colour.
pub fn enabled(flag_off: bool, env_off: Option<&str>, color: bool) -> bool {
    let env_off = env_off.is_some_and(|v| !v.is_empty() && v != "0");
    !flag_off && !env_off && color
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_have_a_constant_width() {
        for rows in [1, FULL_ROWS] {
            for tick in 0..64 {
                let f = frame(tick, rows);
                assert_eq!(f.len(), rows);
                for r in &f {
                    assert_eq!(r.chars().count(), field_w(rows), "{tick} {r:?}");
                }
            }
        }
        assert_eq!(field_w(FULL_ROWS), 19);
        assert_eq!(field_w(1), 11);
        // It really moves: tail, spout and bob all change over a cycle.
        assert_ne!(frame(0, 3), frame(1, 3));
        assert_ne!(frame(0, 3)[0], frame(2, 3)[0]);
        assert_ne!(frame(0, 3), frame(4, 3));
        assert_eq!(frame(0, 3)[2], "(  °  _________\\/  ");
        assert_eq!(frame(0, 1)[0], "(° ____\\/  ");
    }

    #[test]
    fn animation_switches() {
        assert!(enabled(false, None, true));
        assert!(!enabled(true, None, true));
        assert!(!enabled(false, Some("1"), true));
        assert!(enabled(false, Some("0"), true));
        assert!(enabled(false, Some(""), true));
        assert!(!enabled(false, None, false));
    }
}
