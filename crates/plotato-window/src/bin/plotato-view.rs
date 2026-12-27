//! Standalone CLI viewer for Plotato `.json` `FigureSpec` files.

use std::path::PathBuf;
use std::process::ExitCode;

use plotato_core::FigureSpec;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut path: Option<String> = None;
    let mut title: Option<String> = None;
    let mut delete_after_read = false;
    let mut watch = false;
    let mut cleanup_on_exit = false;
    let mut stdio_ipc = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--title" => {
                title = args.next();
            }
            "--delete" => {
                delete_after_read = true;
            }
            "--watch" => {
                watch = true;
            }
            "--cleanup-on-exit" => {
                cleanup_on_exit = true;
            }
            "--stdio-ipc" => {
                stdio_ipc = true;
            }
            other if path.is_none() => {
                path = Some(other.to_string());
            }
            _ => {}
        }
    }

    let Some(path) = path else {
        eprintln!(
            "Usage: plotato-view <figure_spec.json> [--title <title>] [--delete] [--watch] [--cleanup-on-exit] [--stdio-ipc]"
        );
        return ExitCode::FAILURE;
    };

    let json = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(err) => {
            eprintln!("Failed to read '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };

    if delete_after_read && !watch {
        let _ = std::fs::remove_file(&path);
    }

    let spec = match FigureSpec::from_json(&json) {
        Ok(spec) => spec,
        Err(err) => {
            eprintln!("Failed to parse FigureSpec JSON from '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };

    let window_title = title.as_deref().unwrap_or("Plotato Viewer");
    let watch_path = watch.then(|| PathBuf::from(&path));
    let effective_cleanup = cleanup_on_exit || (watch && delete_after_read);
    let result = plotato_window::show_figure_with_ipc(
        spec,
        Some(window_title),
        watch_path,
        effective_cleanup,
        stdio_ipc,
    );

    if !watch && cleanup_on_exit {
        let _ = std::fs::remove_file(&path);
    }

    if let Err(err) = result {
        eprintln!("Failed to display figure: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
