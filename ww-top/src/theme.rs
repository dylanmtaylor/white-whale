//! The colour theme (docs/dashboard.md, "Colours"). Base 16-colour palette only, so every terminal shows it;
//! `--no-color` / `NO_COLOR` turn colours off and keep only bold and reverse (the text never changes).
use ratatui::style::{Color, Modifier, Style};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Theme {
    pub color: bool,
}

impl Theme {
    fn fg(self, c: Color) -> Style {
        if self.color {
            Style::new().fg(c)
        } else {
            Style::new()
        }
    }
    /// Panel titles, section headings, accents.
    pub fn accent(self) -> Style {
        self.fg(Color::Cyan)
    }
    pub fn title(self) -> Style {
        self.accent().add_modifier(Modifier::BOLD)
    }
    /// Table header rows.
    pub fn header(self) -> Style {
        self.accent().add_modifier(Modifier::BOLD)
    }
    /// The selected table row (reverse video in both modes).
    pub fn selected(self) -> Style {
        Style::new().add_modifier(Modifier::REVERSED)
    }
    /// The active page tab: inverted accent, bold black text (the one filled background besides the selected
    /// row and gauge fills; never rely on a background colour for legibility elsewhere, 16-colour palettes vary).
    pub fn tab_active(self) -> Style {
        if self.color {
            Style::new()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::new().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        }
    }
    /// Footer key hints: plain light text on the default background.
    pub fn key_bar(self) -> Style {
        self.fg(Color::Gray)
    }
    /// Healthy, within budget, decode phase.
    pub fn ok(self) -> Style {
        self.fg(Color::Green)
    }
    /// Warning: above a threshold, something waiting, a value changed from its first-seen value.
    pub fn warn(self) -> Style {
        self.fg(Color::Yellow)
    }
    /// Error, failed request, health down.
    pub fn err(self) -> Style {
        self.fg(Color::Red).add_modifier(Modifier::BOLD)
    }
    /// Idle, done, zero, unset.
    pub fn dim(self) -> Style {
        self.fg(Color::DarkGray)
    }
    /// A counter that moved in the last interval.
    pub fn moving(self) -> Style {
        self.fg(Color::LightCyan)
    }
    /// Histogram bars.
    pub fn bar(self) -> Style {
        self.fg(Color::Magenta)
    }
    /// Highlighted marker (the p50 / p95 buckets).
    pub fn marker(self) -> Style {
        self.fg(Color::Yellow).add_modifier(Modifier::BOLD)
    }
    pub fn bold(self) -> Style {
        Style::new().add_modifier(Modifier::BOLD)
    }
    /// Sparkline colour by metric.
    pub fn series(self, name: &str) -> Style {
        self.fg(match name {
            "decode" => Color::Green,
            "prompt" => Color::LightBlue,
            "context" => Color::Magenta,
            "prefix" => Color::LightYellow,
            "util" => Color::Cyan,
            "vram" => Color::LightMagenta,
            "power" => Color::LightRed,
            _ => Color::Cyan,
        })
    }
    /// A fill ratio: ok up to `warn_at`, warn above it, err above `err_at` (pass > 1 for "never red").
    pub fn ratio(self, r: f64, warn_at: f64, err_at: f64) -> Style {
        if r > err_at {
            self.err()
        } else if r > warn_at {
            self.warn()
        } else {
            self.ok()
        }
    }
    /// A colour that disappears with `--no-color`.
    pub fn color(self, c: Color) -> Style {
        self.fg(c)
    }
    /// Panel borders: a dim accent.
    pub fn border(self) -> Style {
        self.fg(Color::Cyan).add_modifier(Modifier::DIM)
    }
    /// `style` as a solid fill (background = foreground) for gauge cells; plain without colour.
    pub fn solid(self, style: Style) -> Style {
        match (self.color, style.fg) {
            (true, Some(c)) => style.bg(c),
            _ => style,
        }
    }
    /// A ratio where higher is better (acceptance, cache share): green from 50 %, yellow from 20 %, else red.
    pub fn good(self, r: Option<f64>) -> Style {
        match r {
            Some(r) if r >= 0.5 => self.ok(),
            Some(r) if r >= 0.2 => self.warn(),
            Some(_) => self.err(),
            None => self.dim(),
        }
    }
    /// A request phase badge: the phase colour, bold, on the default background (`done` dim).
    pub fn badge(self, phase: &str) -> Style {
        if !self.color {
            return Style::new();
        }
        let fg = match phase {
            "decode" => Color::Green,
            "prefill" => Color::Cyan,
            "queued" | "waiting" | "draining" => Color::Yellow,
            "swapped" => Color::Magenta,
            "failed" | "error" => Color::Red,
            _ => return self.dim(),
        };
        Style::new().fg(fg).add_modifier(Modifier::BOLD)
    }
    /// A request phase.
    pub fn phase(self, p: &str) -> Style {
        match p {
            "decode" => self.ok(),
            "prefill" => self.accent(),
            "queued" | "draining" => self.warn(),
            "swapped" => self.fg(Color::Magenta),
            "failed" | "error" => self.err(),
            "done" | "cancelled" => self.dim(),
            _ => Style::new(),
        }
    }
}
