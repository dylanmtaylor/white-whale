//! The swimming whale in front of the page-1 title (docs/dashboard.md, "Overview"): a small text whale in a
//! fixed-width field whose tail flaps, whose spout rises and falls and which bobs one or two cells sideways.
//! Frames are text only (the same characters with and without colour); the live view advances them on its own
//! ~4 fps tick, independent of the `/metrics` interval. `--screen`, `--no-color` / `NO_COLOR`, pause and
//! `--no-animation` (or `WW_TOP_NO_ANIMATION=1`) keep frame 0.

/// Cells reserved for the whale on every header row (the title starts after it).
pub const FIELD_W: usize = 14;
/// Milliseconds per animation frame (~4 fps).
pub const TICK_MS: u64 = 250;

/// Tail fluke (upper, lower) per tail frame: open, level, reversed, level.
const TAIL: [(char, char); 4] = [('\\', '/'), ('_', '='), ('/', '\\'), ('_', '=')];
/// Spout over the head: rising and falling.
const SPOUT: [char; 4] = [' ', '.', ':', '.'];
/// Sideways bob in cells, one step every 4 frames.
const BOB: [usize; 4] = [0, 1, 2, 1];

/// The whale at animation frame `tick`: `rows` (1 or 2) strings, each exactly `FIELD_W` cells.
pub fn frame(tick: u64, rows: usize) -> Vec<String> {
    let t = (tick % 4) as usize;
    let (up, low) = TAIL[t];
    let spout = SPOUT[(tick / 2 % 4) as usize];
    let bob = BOB[(tick / 4 % 4) as usize];
    let art: Vec<String> = if rows >= 2 {
        vec![format!("{up} .-'''-. {spout}"), format!("{low}(_    °  )")]
    } else {
        vec![format!("{up}(____°){spout}")]
    };
    art.into_iter()
        .map(|a| {
            let s = format!("{}{a}", " ".repeat(1 + bob));
            let n = s.chars().count();
            format!("{s}{}", " ".repeat(FIELD_W.saturating_sub(n)))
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
        for rows in [1, 2] {
            for tick in 0..64 {
                let f = frame(tick, rows);
                assert_eq!(f.len(), rows);
                for r in &f {
                    assert_eq!(r.chars().count(), FIELD_W, "{tick} {r:?}");
                }
            }
        }
        // It really moves: tail, spout and bob all change over a cycle.
        assert_ne!(frame(0, 2), frame(1, 2));
        assert_ne!(frame(0, 2), frame(4, 2));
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
