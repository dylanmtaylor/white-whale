use clap::Parser;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use ww_top::app::{self, App};
use ww_top::client::{Client, Sample};
use ww_top::{config, ui};

/// Real-time terminal dashboard for the White Whale engine (`GET /metrics` + nvidia-smi).
#[derive(Parser, Debug)]
#[command(name = "ww-top", version)]
struct Args {
    /// Engine base URL [default: $WW_BASE, else http://127.0.0.1:${WW_PORT:-8001}]
    #[arg(long)]
    base: Option<String>,
    /// Bearer token [default: $WW_API_KEY, $LITELLM_MASTER_KEY, $DSV41_API_KEY, then the same names in
    /// $WW_ENV_FILE, or the file deploy/.env names in its WW_ENV_FILE line and deploy/.env]; an empty value sends
    /// no header
    #[arg(long)]
    api_key: Option<String>,
    /// Seconds between samples (0.1 to 60)
    #[arg(long, default_value_t = 1.0)]
    interval: f64,
    /// GPUs for the GPU panel, indices or UUIDs as `nvidia-smi -i` takes them [default: $WW_GPUS, else 1,2]
    #[arg(long)]
    gpus: Option<String>,
    /// Do not run nvidia-smi
    #[arg(long)]
    no_gpu: bool,
    /// Print one JSON snapshot (two samples one interval apart, so rates are filled) and exit
    #[arg(long)]
    json: bool,
    /// Print one rendered frame of COLSxROWS as plain text (two samples) and exit
    #[arg(long, value_name = "COLSxROWS")]
    screen: Option<String>,
    /// Append one CSV row per sample to FILE (header written when the file is empty)
    #[arg(long, value_name = "FILE")]
    log: Option<PathBuf>,
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn main() {
    let args = Args::parse();
    if !(0.1..=60.0).contains(&args.interval) {
        eprintln!("ww-top: --interval must be between 0.1 and 60 seconds");
        std::process::exit(2);
    }
    let base = config::resolve_base(args.base.as_deref(), &env);
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or(Path::new("."));
    let files = config::env_files(&env, repo);
    let (key, source) = config::resolve_key(args.api_key.as_deref(), &env, &files, &|p| {
        std::fs::read_to_string(p).ok()
    });
    let gpus = (!args.no_gpu).then(|| config::resolve_gpus(args.gpus.as_deref(), &env));
    let mut client = Client::new(base.clone(), key, gpus);
    let mut app = App::new(base, source.describe(), args.interval, !args.no_gpu);

    if args.json || args.screen.is_some() {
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
        if let Some(dim) = &args.screen {
            match parse_dim(dim) {
                Some((w, h)) => print!("{}", render_text(&app, w, h)),
                None => {
                    eprintln!("ww-top: --screen wants COLSxROWS, e.g. 140x48");
                    std::process::exit(2);
                }
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&app.snapshot()).unwrap());
        }
        std::process::exit(if ok { 0 } else { 1 });
    }

    if let Err(e) = run_tui(client, app, args.log.as_deref()) {
        eprintln!("ww-top: {e}");
        std::process::exit(1);
    }
}

fn parse_dim(s: &str) -> Option<(u16, u16)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    let (w, h) = (w.parse().ok()?, h.parse().ok()?);
    (w >= 40 && h >= 20).then_some((w, h))
}

/// One frame drawn into a `TestBackend`, as text lines (trailing spaces trimmed).
fn render_text(app: &App, w: u16, h: u16) -> String {
    let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
    term.draw(|f| ui::draw(f, app)).unwrap();
    let buf = term.backend().buffer();
    let mut out = String::new();
    for y in 0..h {
        let line: String = (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect();
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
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

fn run_tui(mut client: Client, mut app: App, log: Option<&Path>) -> std::io::Result<()> {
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
    let result = (|| -> std::io::Result<()> {
        loop {
            while let Ok(s) = rx.try_recv() {
                app.push(s);
                if let Some(p) = log {
                    log_row(p, &app);
                }
            }
            terminal.draw(|f| ui::draw(f, &app))?;
            if !event::poll(Duration::from_millis(200))? {
                continue;
            }
            match event::read()? {
                Event::Key(k) if k.kind == KeyEventKind::Press => {
                    let now = Instant::now();
                    match k.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                            return Ok(());
                        }
                        KeyCode::Char('p') | KeyCode::Char(' ') => {
                            app.paused = !app.paused;
                            paused.store(app.paused, Ordering::Relaxed);
                            if !app.paused {
                                // The gap would read as one long, slow interval: restart the rates.
                                app.reset_baseline();
                            }
                        }
                        KeyCode::Char('+') | KeyCode::Char('=') => {
                            set_interval(&mut app, &interval_ms, 2.0)
                        }
                        KeyCode::Char('-') | KeyCode::Char('_') => {
                            set_interval(&mut app, &interval_ms, 0.5)
                        }
                        KeyCode::Char('j') | KeyCode::Down => {
                            app.scroll = app.scroll.saturating_add(1)
                        }
                        KeyCode::Char('k') | KeyCode::Up => {
                            app.scroll = app.scroll.saturating_sub(1)
                        }
                        KeyCode::PageDown => app.scroll = app.scroll.saturating_add(20),
                        KeyCode::PageUp => app.scroll = app.scroll.saturating_sub(20),
                        KeyCode::Home => app.scroll = 0,
                        KeyCode::Char('g') => app.show_gpu = !app.show_gpu,
                        KeyCode::Char('r') => {
                            app.reset_baseline();
                            app.message = Some(("rate baselines reset".into(), now));
                        }
                        KeyCode::Char('s') => app.message = Some((save_snapshot(&app), now)),
                        _ => {}
                    }
                    let max = app.counter_rows().len().saturating_sub(1);
                    app.scroll = app.scroll.min(max);
                }
                _ => {} // Resize and other events: the next draw uses the new size.
            }
        }
    })();
    ratatui::restore();
    stop.store(true, Ordering::Relaxed);
    let _ = collector.join();
    result
}

fn set_interval(app: &mut App, interval_ms: &AtomicU64, factor: f64) {
    app.interval_s = (app.interval_s * factor).clamp(0.25, 60.0);
    interval_ms.store((app.interval_s * 1000.0) as u64, Ordering::Relaxed);
    app.message = Some((format!("interval {:.2}s", app.interval_s), Instant::now()));
}
