//! Standalone CLI viewer for MegaPlot `.json` `FigureSpec` files.

use std::process::ExitCode;

use megaplot_core::FigureSpec;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut path: Option<String> = None;
    let mut title: Option<String> = None;
    let mut delete_after_read = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--title" => {
                title = args.next();
            }
            "--delete" => {
                delete_after_read = true;
            }
            other if path.is_none() => {
                path = Some(other.to_string());
            }
            _ => {}
        }
    }

    let Some(path) = path else {
        eprintln!("Usage: megaplot-view <figure_spec.json> [--title <title>] [--delete]");
        return ExitCode::FAILURE;
    };

    let json = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(err) => {
            eprintln!("Failed to read '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };

    if delete_after_read {
        let _ = std::fs::remove_file(&path);
    }

    let spec = match FigureSpec::from_json(&json) {
        Ok(spec) => spec,
        Err(err) => {
            eprintln!("Failed to parse FigureSpec JSON from '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };

    let window_title = title.as_deref().unwrap_or("MegaPlot Viewer");
    if let Err(err) = megaplot_window::show_figure(spec, Some(window_title)) {
        eprintln!("Failed to display figure: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
