use std::process::ExitCode;

use plotato_mcp::{CliAction, help_text, parse_cli_args, serve_stdio, version_string};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_cli_args(args) {
        Ok(CliAction::PrintVersion) => {
            println!("{}", version_string());
            ExitCode::SUCCESS
        }
        Ok(CliAction::PrintHelp) => {
            print!("{}", help_text());
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(config)) => {
            if let Err(err) = serve_stdio(config) {
                eprintln!("plotato-mcp fatal I/O error: {err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}
