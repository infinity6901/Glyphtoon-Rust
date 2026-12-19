//! GlyphToon (pure Rust): scan, translate, review and re-letter comics.

// The port keeps the Python module's helper surface (some helpers are not wired up yet), and a few
// numeric kernels index several parallel buffers by channel, so these lints are allowed crate-wide.
#![allow(dead_code)]
#![allow(clippy::needless_range_loop, clippy::type_complexity, clippy::too_many_arguments)]

mod config;
mod engine;
mod imgops;
mod inpaint;
mod maskedit;
mod model;
mod ocr;
mod psd;
mod rapid;
mod render;
mod server;
mod sfx;
mod sfx_data;
mod telea;
mod text;
mod translate;

use std::time::Duration;

fn open_browser(url: &str) {
    let (cmd, args): (&str, Vec<&str>) = if cfg!(target_os = "windows") {
        ("cmd", vec!["/C", "start", "", url])
    } else if cfg!(target_os = "macos") {
        ("open", vec![url])
    } else {
        ("xdg-open", vec![url])
    };
    let _ = std::process::Command::new(cmd).args(args).spawn();
}

#[tokio::main]
async fn main() {
    let mut port: u16 = 8765;
    let mut no_browser = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" => port = args.next().and_then(|p| p.parse().ok()).unwrap_or(port),
            "--no-browser" => no_browser = true,
            "--browser" => {}
            "-h" | "--help" => {
                println!("GlyphToon {}\n\nUSAGE: glyphtoon [--port N] [--no-browser]\n\nSet GLYPHTOON_HOME to choose where fonts, models, output and settings.json live (default: current directory).", config::APP_VERSION);
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let _ = std::fs::create_dir_all(&config::PATHS.font_dir);
    let app = server::App::new(port);
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Could not listen on 127.0.0.1:{port}: {e}");
            std::process::exit(1);
        }
    };
    let url = format!("http://127.0.0.1:{port}");
    println!("GlyphToon running at {url}  (Ctrl+C to stop)");
    println!("Saved pages go to: {}", config::PATHS.out_dir.display());
    if !no_browser {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(800)).await;
            open_browser(&url);
        });
    }
    if let Err(e) = axum::serve(listener, server::router(app)).await {
        eprintln!("Server error: {e}");
    }
}
