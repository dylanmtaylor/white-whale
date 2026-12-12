//! The swimming whale in place of the page-1 title (docs/dashboard.md, "Overview"). Two styles:
//!
//! - `braille` (default): a side-view blue whale drawn from small bitmap masks and rendered to Braille cells
//!   (U+2800 block, 2x4 dots per cell): 20 cells x 3 rows, or a 20 x 1 strip on short terminals. Each frame ORs
//!   the body with one of two tail poses (flukes up / down) and one of three spouts (small, tall, none), shifted by
//!   the bob. Blank cells are U+2800, never spaces, so every frame has the same width in every font.
//! - `ascii` (`--whale ascii`, for fonts without Braille): the earlier text whale, 19 x 3 or 11 x 1 cells.
//!
//! Frames are text only (the same characters with and without colour); the live view advances them on its own
//! ~4 fps tick, independent of the `/metrics` interval. `--screen`, `--no-color` / `NO_COLOR`, pause and
//! `--no-animation` (or `WW_TOP_NO_ANIMATION=1`) keep frame 0.

/// Milliseconds per animation frame (~4 fps).
pub const TICK_MS: u64 = 250;
/// Rows of the full whale; short terminals get the 1-row form.
pub const FULL_ROWS: usize = 3;

/// Which whale to draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Style {
    #[default]
    Braille,
    Ascii,
}

/// What a cell shows, for its colour: body, the eye, or the spout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Body,
    Eye,
    Spout,
    Blank,
}

/// Sideways bob in cells, one step every 4 frames.
const BOB: [usize; 4] = [0, 1, 2, 1];

/// Cells of the whale field for a `rows`-tall whale; the header adds one gap cell.
pub fn field_w(style: Style, rows: usize) -> usize {
    match (style, rows >= FULL_ROWS) {
        (Style::Braille, _) => 20,
        (Style::Ascii, true) => 19,
        (Style::Ascii, false) => 11,
    }
}

// ---------------------------------------------------------------- Braille masks (36 px wide, `#` = dot)

/// Canvas width in pixels (20 cells); the art is 36 px, leaving 4 px (2 cells) for the bob.
const CANVAS_W: usize = 40;

const BODY: [&str; 12] = [
    "....................................",
    "....................................",
    "....................................",
    "....................................",
    "..###########.......................",
    ".##..################...............",
    "###..########################.......",
    "#############################.......",
    "###########################.........",
    "#####################...............",
    ".#######...#####....................",
    "...###..............................",
];
const TAIL_UP: [&str; 12] = [
    "....................................",
    "..................................##",
    ".................................###",
    "................................###.",
    "...............................###..",
    "..............................###...",
    "..............................####..",
    "...............................#####",
    "..................................##",
    "....................................",
    "....................................",
    "....................................",
];
const TAIL_DOWN: [&str; 12] = [
    "....................................",
    "....................................",
    "....................................",
    "....................................",
    "....................................",
    "..................................##",
    "...............................#####",
    "..............................####..",
    "..............................###...",
    "...............................###..",
    "................................###.",
    ".................................###",
];
/// Spouts above the head (the first 4 pixel rows; none is the third state).
const SPOUT_SMALL: [&str; 4] = [
    "....................................",
    "....#...#...........................",
    ".....###............................",
    "....................................",
];
const SPOUT_TALL: [&str; 4] = [
    "...#..#..#..........................",
    "....#.#.#...........................",
    ".....###............................",
    "....................................",
];
/// The eye: a 2x2 hole in the body, 3 px behind the head's front (pixel column, row).
const EYE: (usize, usize) = (3, 5);
/// The 1-row strip (36 x 4 px).
const BODY1: [&str; 4] = [
    "..###########.......................",
    "##..###########################.....",
    "###############################.....",
    ".######..##############.............",
];
const TAIL1_UP: [&str; 4] = [
    "...............................##.##",
    "..............................####..",
    "....................................",
    "....................................",
];
const TAIL1_DOWN: [&str; 4] = [
    "....................................",
    "....................................",
    "..............................####..",
    "...............................##.##",
];
const EYE1: (usize, usize) = (2, 1);

/// Braille dot bits by (pixel row in the cell, pixel column in the cell).
const DOT: [[u32; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

/// A pixel mask (`true` = dot) as Braille cells: `mask.len() / 4` rows of `width / 2` characters. Rows and
/// columns beyond the mask are blank; blank cells are U+2800.
pub fn braille(mask: &[Vec<bool>]) -> Vec<String> {
    let w = mask.iter().map(Vec::len).max().unwrap_or(0);
    let px = |x: usize, y: usize| mask.get(y).and_then(|r| r.get(x)).copied().unwrap_or(false);
    (0..mask.len().div_ceil(4))
        .map(|cy| {
            (0..w.div_ceil(2))
                .map(|cx| {
                    let mut v = 0u32;
                    for (dy, bits) in DOT.iter().enumerate() {
                        for (dx, bit) in bits.iter().enumerate() {
                            if px(cx * 2 + dx, cy * 4 + dy) {
                                v |= bit;
                            }
                        }
                    }
                    char::from_u32(0x2800 + v).unwrap()
                })
                .collect()
        })
        .collect()
}

/// OR the `#` pixels of `layers` into a `CANVAS_W`-wide mask, shifted right by `shift` pixels.
fn compose(rows: usize, layers: &[&[&str]], shift: usize) -> Vec<Vec<bool>> {
    let mut m = vec![vec![false; CANVAS_W]; rows];
    for layer in layers {
        for (y, row) in layer.iter().enumerate().take(rows) {
            for (x, c) in row.chars().enumerate() {
                if c == '#' && x + shift < CANVAS_W {
                    m[y][x + shift] = true;
                }
            }
        }
    }
    m
}

/// The tail pose (`true` = flukes up), the spout (0 small, 1 tall, 2 none) and the bob of frame `tick`.
fn pose(tick: u64) -> (bool, usize, usize) {
    (
        tick.is_multiple_of(2),
        (tick / 2 % 3) as usize,
        BOB[(tick / 4 % 4) as usize],
    )
}

fn braille_frame(tick: u64, rows: usize) -> Vec<Vec<(char, Part)>> {
    let (up, spout, bob) = pose(tick);
    let shift = bob * 2;
    let (mask, spout_mask, eye) = if rows >= FULL_ROWS {
        let tail: &[&str] = if up { &TAIL_UP } else { &TAIL_DOWN };
        let sp: &[&str] = match spout {
            0 => &SPOUT_SMALL,
            1 => &SPOUT_TALL,
            _ => &[],
        };
        (
            compose(12, &[&BODY, tail, sp], shift),
            compose(12, &[sp], shift),
            EYE,
        )
    } else {
        let tail: &[&str] = if up { &TAIL1_UP } else { &TAIL1_DOWN };
        (
            compose(4, &[&BODY1, tail], shift),
            compose(4, &[], shift),
            EYE1,
        )
    };
    let eye_cell = ((eye.0 + shift) / 2, eye.1 / 4);
    let has = |m: &Vec<Vec<bool>>, cx: usize, cy: usize| {
        (0..4).any(|dy| (0..2).any(|dx| m.get(cy * 4 + dy).is_some_and(|r| r[cx * 2 + dx])))
    };
    braille(&mask)
        .into_iter()
        .enumerate()
        .map(|(cy, row)| {
            row.chars()
                .enumerate()
                .map(|(cx, c)| {
                    let part = if c == '\u{2800}' {
                        Part::Blank
                    } else if has(&spout_mask, cx, cy) {
                        Part::Spout
                    } else if (cx, cy) == eye_cell {
                        Part::Eye
                    } else {
                        Part::Body
                    };
                    (c, part)
                })
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------- ASCII whale (`--whale ascii`)

const SPOUT_ASCII: [char; 3] = ['.', ':', ' '];

fn ascii_frame(tick: u64, rows: usize) -> Vec<Vec<(char, Part)>> {
    let (up, spout, bob) = pose(tick);
    let (top, low) = if up { ('/', "\\/") } else { ('\\', "/\\") };
    let sp = SPOUT_ASCII[spout];
    let art: Vec<String> = if rows >= FULL_ROWS {
        vec![
            format!("      {sp}   _"),
            format!(" ,-'''''-'-.__ {top}"),
            format!("(  °  _________{low}"),
        ]
    } else {
        vec![format!("(° ____{low}")]
    };
    let w = field_w(Style::Ascii, rows);
    art.into_iter()
        .enumerate()
        .map(|(y, a)| {
            let s = format!("{}{a}", " ".repeat(bob));
            let n = s.chars().count();
            format!("{s}{}", " ".repeat(w.saturating_sub(n)))
                .chars()
                .map(|c| {
                    let part = match c {
                        ' ' => Part::Blank,
                        '°' => Part::Eye,
                        '.' | ':' if y == 0 && rows >= FULL_ROWS => Part::Spout,
                        _ => Part::Body,
                    };
                    (c, part)
                })
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------- public

/// Frames 0-3 side by side (3 spaces apart), the full form then the 1-row form: the listing in
/// docs/dashboard.md (a test keeps the two equal).
pub fn listing(style: Style) -> String {
    let mut out = String::new();
    for rows in [FULL_ROWS, 1] {
        let frames: Vec<Vec<String>> = (0..4).map(|t| frame(style, t, rows)).collect();
        for r in 0..rows {
            let line: Vec<&str> = frames.iter().map(|f| f[r].as_str()).collect();
            out.push_str(line.join("   ").trim_end());
            out.push('\n');
        }
        if rows == FULL_ROWS {
            out.push('\n');
        }
    }
    out
}

/// Frame `tick` as cells with their parts: `rows` rows (3, or 1 for short terminals), each `field_w` cells.
pub fn frame_parts(style: Style, tick: u64, rows: usize) -> Vec<Vec<(char, Part)>> {
    match style {
        Style::Braille => braille_frame(tick, rows),
        Style::Ascii => ascii_frame(tick, rows),
    }
}

/// Frame `tick` as text rows.
pub fn frame(style: Style, tick: u64, rows: usize) -> Vec<String> {
    frame_parts(style, tick, rows)
        .into_iter()
        .map(|r| r.into_iter().map(|(c, _)| c).collect())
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

    fn mask(rows: &[&str]) -> Vec<Vec<bool>> {
        rows.iter()
            .map(|r| r.chars().map(|c| c == '#').collect())
            .collect()
    }

    #[test]
    fn braille_conversion_dot_layout() {
        // One cell per dot: left column 0x01 0x02 0x04 0x40, right column 0x08 0x10 0x20 0x80.
        let one = |x: usize, y: usize| {
            let mut m = vec![vec![false; 2]; 4];
            m[y][x] = true;
            braille(&m)[0].chars().next().unwrap() as u32 - 0x2800
        };
        assert_eq!(
            [one(0, 0), one(0, 1), one(0, 2), one(0, 3)],
            [0x01, 0x02, 0x04, 0x40]
        );
        assert_eq!(
            [one(1, 0), one(1, 1), one(1, 2), one(1, 3)],
            [0x08, 0x10, 0x20, 0x80]
        );
        // A known mask: full cell, empty cell, top row, a diagonal; and a second cell row.
        let m = mask(&[
            "##..###.", "##.....#", "##...#..", "##..#...", //
            "#.......", "........", "........", ".......#",
        ]);
        assert_eq!(braille(&m), ["⣿⠀⡩⠑", "⠁⠀⠀⢀"]);
        assert_eq!(braille(&mask(&["..", "..", "..", ".."])), ["\u{2800}"]);
    }

    #[test]
    fn frames_have_a_constant_width() {
        for style in [Style::Braille, Style::Ascii] {
            for rows in [1, FULL_ROWS] {
                for tick in 0..48 {
                    let f = frame(style, tick, rows);
                    assert_eq!(f.len(), rows);
                    for r in &f {
                        assert_eq!(
                            r.chars().count(),
                            field_w(style, rows),
                            "{style:?} {tick} {r:?}"
                        );
                    }
                }
            }
        }
        // Braille frames are Braille only: blanks are U+2800, never spaces.
        for tick in 0..48 {
            for rows in [1, FULL_ROWS] {
                for r in frame(Style::Braille, tick, rows) {
                    assert!(
                        r.chars().all(|c| ('\u{2800}'..='\u{28ff}').contains(&c)),
                        "{r:?}"
                    );
                }
            }
        }
        // It really moves: tail every frame, spout every 2, bob every 4.
        let f = |t| frame(Style::Braille, t, 3);
        assert_ne!(f(0)[2], f(1)[2], "tail");
        assert_ne!(f(0)[0], f(2)[0], "spout");
        assert_ne!(f(0)[1], f(4)[1], "bob");
        assert_eq!(field_w(Style::Ascii, 3), 19);
        assert_eq!(frame(Style::Ascii, 0, 3)[2], "(  °  _________\\/  ");
    }

    #[test]
    fn shape_has_a_forked_tail_a_gap_and_an_eye() {
        let at = |m: &[&str], x: usize, y: usize| m[y].as_bytes()[x] == b'#';
        for (name, tail) in [("up", &TAIL_UP), ("down", &TAIL_DOWN)] {
            // A 1-px gap between the stalk (body) and the lobes: column 29 is empty in body and tail.
            assert!(
                (0..12).all(|y| !at(&BODY, 29, y) && !at(tail, 29, y)),
                "{name}"
            );
            // Two lobes reaching the right edge with a notch between them.
            let edge: Vec<bool> = (0..12).map(|y| at(tail, 35, y)).collect();
            let runs = edge.windows(2).filter(|w| w[0] && !w[1]).count() + usize::from(edge[11]);
            assert_eq!(runs, 2, "{name}: {edge:?}");
        }
        // Down mirrors up about the stalk (rows 6-7).
        for y in 0..12 {
            if (1..=12).contains(&(13 - y)) && 13 - y < 12 {
                assert_eq!(TAIL_DOWN[y], TAIL_UP[13 - y], "row {y}");
            }
        }
        // The eye: a 2x2 hole 3 px behind the front of the head.
        let (ex, ey) = EYE;
        assert_eq!(ex, 3);
        for (x, y) in [(ex, ey), (ex + 1, ey), (ex, ey + 1), (ex + 1, ey + 1)] {
            assert!(!at(&BODY, x, y));
        }
        assert!(at(&BODY, 0, ey + 1) && at(&BODY, ex + 2, ey) && at(&BODY, ex, ey + 2));
    }

    #[test]
    fn parts_mark_the_eye_and_the_spout() {
        let p = frame_parts(Style::Braille, 0, 3);
        assert_eq!(p[1][1].1, Part::Eye);
        assert!(p[0].iter().any(|c| c.1 == Part::Spout));
        // Frame 4 (spout none) has no spout cells.
        let p = frame_parts(Style::Braille, 4, 3);
        assert!(p.iter().flatten().all(|c| c.1 != Part::Spout));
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
