//! The dashboard's command line and main loop, shared by the standalone `ww-top` binary and the engine
//! binary's `white-whale top` subcommand (docs/dashboard.md).
use crate::app::{self, Action, App, Page};
use crate::client::{Client, Sample};
use crate::{config, gpu, ui};
use clap::{CommandFactory, FromArgMatches, Parser};
use crossterm::event::{self, Event, KeyEventKind};
use std::ffi::OsString;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

/// Real-time terminal dashboard for the White Whale engine (`GET /metrics` + nvidia-smi).
#[derive(Parser, Debug)]
#[command(name = "ww-top", version)]
pub struct Args {
    /// Engine base URL [default: $WW_BASE, else http://127.0.0.1:${WW_PORT:-8001}]
    #[arg(long)]
    base: Option<String>,
    /// Bearer token [default: $WW_API_KEY, $LITELLM_MASTER_KEY, $DSV41_API_KEY, then the same names in
    /// $WW_ENV_FILE, or the file deploy/.env names in its WW_ENV_FILE line and deploy/.env]; an empty value sends
    /// no header. `env:NAME` reads the variable NAME, `file:PATH` the first line of PATH: a literal key would be
    /// visible to every user in the process list
    #[arg(long)]
    api_key: Option<String>,
    /// Seconds between samples (0.1 to 60)
    #[arg(long, default_value_t = 1.0)]
    interval: f64,
    /// GPUs for the GPU panel, indices or UUIDs as `nvidia-smi -i` takes them [default: $WW_GPUS, else 1,2]
    #[arg(long)]
    gpus: Option<String>,
    /// Do not run nvidia-smi (automatic when nvidia-smi is not on PATH)
    #[arg(long)]
    no_gpu: bool,
    /// Print one JSON snapshot (two samples one interval apart, so rates are filled) and exit
    #[arg(long)]
    json: bool,
    /// Print one rendered frame of COLSxROWS as plain text (two samples) and exit. Without a terminal
    /// (stdin or stdout not a TTY) this is the default, at $COLUMNS x $LINES, else 120x40
    #[arg(long, value_name = "COLSxROWS")]
    screen: Option<String>,
    /// Page to show first (live view) or to print (--screen): 1 overview (user), 2 engine (tuner summary),
    /// 3 requests, 4 steps (4a speculation, 4b timing), 5 GPUs, 6 memory (6a tiers, 6b prefix & restores,
    /// 6c expert cache), 7 counters, 8 flags, 9 errors [default: the mode's start page]
    /// (also by name: steps/speculation, memory/expert)
    #[arg(long, value_name = "N[a-c]|NAME[/SUB]", value_parser = parse_page)]
    page: Option<(Page, usize)>,
    /// Audience: sets only the start item, `user` page 1 (overview), `tuner` page 2 (engine summary). The
    /// navigation tree and the keys are the same in both
    #[arg(long, value_enum, default_value_t = ModeArg::User)]
    mode: ModeArg,
    /// No colours (also when $NO_COLOR is set and not empty); bold and reverse video stay
    #[arg(long)]
    no_color: bool,
    /// Keep the header whale still (also when $WW_TOP_NO_ANIMATION is set and not 0); it is still without
    /// colour and in --screen frames anyway
    #[arg(long)]
    no_animation: bool,
    /// The page-1 header whale: `braille` (a Braille silhouette) or `ascii` (for fonts without Braille)
    #[arg(long, value_enum, default_value_t = WhaleArg::Braille)]
    whale: WhaleArg,
    /// Append one CSV row per sample to FILE (header written when the file is empty)
    #[arg(long, value_name = "FILE")]
    log: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum WhaleArg {
    Braille,
    Ascii,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum ModeArg {
    User,
    Tuner,
}

/// `--page`: a page number 1-9 and, for pages with subpages, an optional letter (`4b`).
pub fn parse_page(s: &str) -> Result<(Page, usize), String> {
    let s = s.trim();
    // `steps/speculation`, `memory`, `memory/expert`: section and subsection by name (prefixes allowed).
    if s.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        let (sec, sub) = s.split_once('/').unwrap_or((s, ""));
        let sec = sec.to_lowercase();
        let page = Page::ALL
            .into_iter()
            .find(|p| p.name().to_lowercase().starts_with(&sec))
            .ok_or_else(|| format!("{s:?}: no page named {sec:?}"))?;
        if sub.is_empty() {
            return Ok((page, 0));
        }
        let sub = sub.to_lowercase();
        let i = page
            .subpages()
            .iter()
            .position(|n| n.starts_with(&sub))
            .ok_or_else(|| format!("{s:?}: page {} has no subpage {sub:?}", page.name()))?;
        return Ok((page, i));
    }
    let (num, letter) = match s.char_indices().last() {
        Some((i, c)) if c.is_ascii_alphabetic() => (&s[..i], Some(c.to_ascii_lowercase())),
        _ => (s, None),
    };
    let page = num
        .parse::<usize>()
        .ok()
        .and_then(Page::from_number)
        .ok_or_else(|| format!("{s:?}: a page is 1-9, optionally with a subpage letter (4b)"))?;
    let subs = page.subpages();
    let sub = match letter {
        None => 0,
        Some(c) => {
            let i = (c as u8 - b'a') as usize;
            if i >= subs.len() {
                return Err(if subs.is_empty() {
                    format!("{s:?}: page {} has no subpages", page.number())
                } else {
                    format!(
                        "{s:?}: page {} has subpages a-{}",
                        page.number(),
                        (b'a' + subs.len() as u8 - 1) as char
                    )
                });
            }
            i
        }
    };
    Ok((page, sub))
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Entry point of `ww-top` and `white-whale top`: parse `args` (the first item is the program name, as
/// `std::env::args_os()` yields it) with `bin_name` in usage, help and errors, then run the dashboard.
pub fn run<I, T>(bin_name: &str, args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    // clap's `name` wants a `&'static str` without its `string` feature; one small leak per process.
    let bin: &'static str = Box::leak(bin_name.to_string().into_boxed_str());
    let matches = match Args::command()
        .name(bin)
        .bin_name(bin)
        .try_get_matches_from(args)
    {
        Ok(m) => m,
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(e.exit_code().clamp(0, 255) as u8);
        }
    };
    let args = match Args::from_arg_matches(&matches) {
        Ok(a) => a,
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(2);
        }
    };
    if !(0.1..=60.0).contains(&args.interval) {
        eprintln!("{bin}: --interval must be between 0.1 and 60 seconds");
        return ExitCode::from(2);
    }
    let mut screen = args.screen.clone();
    if !args.json
        && screen.is_none()
        && !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal())
    {
        // `docker exec` without `-it`, a pipe or a cron job: the live view needs a terminal, so print one frame.
        let dim = format!(
            "{}x{}",
            env_dim("COLUMNS", 120, 40),
            env_dim("LINES", 40, 20)
        );
        eprintln!(
            "{bin}: no terminal (stdin/stdout is not a TTY; use `docker exec -it` for the live view), \
             printing one --screen {dim} frame; use --json for scripts"
        );
        screen = Some(dim);
    }
    let base = config::resolve_base(args.base.as_deref(), &env, container_serve_port());
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or(Path::new("."));
    let files = config::env_files(&env, repo);
    let (key, source) = config::resolve_key(args.api_key.as_deref(), &env, &files, &|p| {
        std::fs::read_to_string(p).ok()
    });
    let mut no_gpu = args.no_gpu;
    let mut note = None;
    if !no_gpu && !gpu::available(&env) {
        no_gpu = true;
        note = Some("nvidia-smi not on PATH: GPU panel off".to_string());
        if args.json || screen.is_some() {
            eprintln!("{bin}: nvidia-smi not on PATH, running as --no-gpu");
        }
    }
    let gpus = (!no_gpu).then(|| config::resolve_gpus(args.gpus.as_deref(), &env));
    let mut client = Client::new(base.clone(), key, gpus);
    let mut app = App::new(base, source.describe(), args.interval, !no_gpu);
    app.mode = match args.mode {
        ModeArg::User => app::Mode::User,
        ModeArg::Tuner => app::Mode::Tuner,
    };
    let (page, sub) = args.page.unwrap_or((app.mode.start(), 0));
    app.open(page, sub);
    app.whale = match args.whale {
        WhaleArg::Braille => crate::whale::Style::Braille,
        WhaleArg::Ascii => crate::whale::Style::Ascii,
    };
    app.theme.color = !args.no_color && env("NO_COLOR").is_none_or(|v| v.is_empty());

    if args.json || screen.is_some() {
        let first = client.sample();
        let ok = first.metrics.is_some();
        app.push(first);
        if ok {
            std::thread::sleep(Duration::from_secs_f64(args.interval));
            app.push(client.sample());
        }
        if let Some(path) = &args.log {
            log_row(path, &app);
        }
        if args.json {
            println!("{}", serde_json::to_string_pretty(&app.snapshot()).unwrap());
        } else if let Some(dim) = &screen {
            match parse_dim(dim) {
                Some((w, h)) => print!("{}", ui::render_text(&app, w, h)),
                None => {
                    eprintln!("{bin}: --screen wants COLSxROWS, e.g. 140x48");
                    return ExitCode::from(2);
                }
            }
        }
        return if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    if let Some(n) = note {
        app.message = Some((n, Instant::now()));
    }
    let animate = crate::whale::enabled(
        args.no_animation,
        env("WW_TOP_NO_ANIMATION").as_deref(),
        app.theme.color,
    );
    if let Err(e) = run_tui(client, app, args.log.as_deref(), animate) {
        eprintln!("{bin}: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

/// Inside a container (`/.dockerenv` or `/run/.containerenv`), the port of the `white-whale serve` process
/// it runs (under `init: true` that is not PID 1), when exactly one port is found. `None` on the host, where
/// the default stays 8001 whatever else runs there.
fn container_serve_port() -> Option<String> {
    if !Path::new("/.dockerenv").exists() && !Path::new("/run/.containerenv").exists() {
        return None;
    }
    let mut ports: Vec<String> = std::fs::read_dir("/proc")
        .ok()?
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .bytes()
                .all(|b| b.is_ascii_digit())
        })
        .filter_map(|e| std::fs::read(e.path().join("cmdline")).ok())
        .filter_map(|c| config::serve_port(&c))
        .collect();
    ports.sort();
    ports.dedup();
    (ports.len() == 1).then(|| ports.remove(0))
}

/// A terminal dimension from `name` (shells export `COLUMNS`/`LINES`), else `default`; at least `min`.
fn env_dim(name: &str, default: u16, min: u16) -> u16 {
    env(name)
        .and_then(|v| v.trim().parse::<u16>().ok())
        .unwrap_or(default)
        .max(min)
}

fn parse_dim(s: &str) -> Option<(u16, u16)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    let (w, h) = (w.parse().ok()?, h.parse().ok()?);
    (w >= 40 && h >= 20).then_some((w, h))
}

fn log_row(path: &Path, app: &App) {
    let fresh = std::fs::metadata(path)
        .map(|m| m.len() == 0)
        .unwrap_or(true);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        if fresh {
            let _ = writeln!(f, "{}", app::csv_header(app));
        }
        let _ = writeln!(f, "{}", app::csv_row(app));
    }
}

fn save_snapshot(app: &App) -> String {
    let ms = app.last.as_ref().map(|s| s.unix_ms).unwrap_or(0);
    let path = format!("ww-top-snapshot-{ms}.json");
    match std::fs::write(
        &path,
        serde_json::to_string_pretty(&app.snapshot()).unwrap(),
    ) {
        Ok(()) => format!("saved {path}"),
        Err(e) => format!("snapshot failed: {e}"),
    }
}

fn run_tui(
    mut client: Client,
    mut app: App,
    log: Option<&Path>,
    animate: bool,
) -> std::io::Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let paused = Arc::new(AtomicBool::new(false));
    let interval_ms = Arc::new(AtomicU64::new((app.interval_s * 1000.0) as u64));
    let (tx, rx) = mpsc::channel::<Sample>();
    let collector = {
        let (stop, paused, interval_ms) = (stop.clone(), paused.clone(), interval_ms.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let started = Instant::now();
                if !paused.load(Ordering::Relaxed) && tx.send(client.sample()).is_err() {
                    break;
                }
                // Sleep the rest of the interval in short slices so quit and interval changes apply fast.
                while !stop.load(Ordering::Relaxed)
                    && started.elapsed()
                        < Duration::from_millis(interval_ms.load(Ordering::Relaxed))
                {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        })
    };

    let mut terminal = ratatui::init();
    // The mouse wheel scrolls the content (Shift + drag still selects text in most terminals).
    let _ = crossterm::execute!(std::io::stdout(), crossterm::event::EnableMouseCapture);
    let tick = Duration::from_millis(crate::whale::TICK_MS);
    let mut last_tick = Instant::now();
    let result = (|| -> std::io::Result<()> {
        loop {
            // The whale's own frame clock (~4 fps), separate from the sampling interval; still while paused.
            if animate && last_tick.elapsed() >= tick {
                last_tick = Instant::now();
                if !app.paused {
                    app.anim_tick = app.anim_tick.wrapping_add(1);
                }
            }
            while let Ok(s) = rx.try_recv() {
                app.push(s);
                if let Some(p) = log {
                    log_row(p, &app);
                }
            }
            terminal.draw(|f| ui::draw(f, &app))?;
            let wait = if animate {
                tick.saturating_sub(last_tick.elapsed())
            } else {
                Duration::from_millis(200)
            };
            if !event::poll(wait)? {
                continue;
            }
            match event::read()? {
                Event::Key(k) if k.kind == KeyEventKind::Press => match app.handle_key(k) {
                    Action::Quit => return Ok(()),
                    Action::Pause => paused.store(app.paused, Ordering::Relaxed),
                    Action::Interval(f) => set_interval(&mut app, &interval_ms, f),
                    Action::Snapshot => app.message = Some((save_snapshot(&app), Instant::now())),
                    Action::None => {}
                },
                Event::Mouse(m) => app.handle_mouse(m.kind),
                _ => {} // Resize and other events: the next draw uses the new size.
            }
        }
    })();
    let _ = crossterm::execute!(std::io::stdout(), crossterm::event::DisableMouseCapture);
    ratatui::restore();
    stop.store(true, Ordering::Relaxed);
    let _ = collector.join();
    result
}

fn set_interval(app: &mut App, interval_ms: &AtomicU64, factor: f64) {
    app.interval_s = (app.interval_s * factor).clamp(0.25, 60.0);
    interval_ms.store((app.interval_s * 1000.0) as u64, Ordering::Relaxed);
    app.message = Some((format!("refresh {:.2} s", app.interval_s), Instant::now()));
}
