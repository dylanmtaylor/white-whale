//! The standalone `ww-top` binary. `white-whale top` on the engine binary runs the same code (`ww_top::run`).
fn main() -> std::process::ExitCode {
    ww_top::run("ww-top", std::env::args_os())
}
