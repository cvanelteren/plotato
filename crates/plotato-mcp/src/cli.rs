use std::path::PathBuf;

/// Default maximum number of cached figures retained in the LRU cache.
pub const DEFAULT_MAX_FIGURES: usize = 64;

/// Default maximum stdio frame size in bytes (32 MiB).
pub const DEFAULT_MAX_LINE_BYTES: usize = 32 * 1024 * 1024;

/// Minimum permitted `--max-line-bytes` setting so JSON-RPC envelopes can fit.
pub const MIN_MAX_LINE_BYTES: usize = 1024;

/// Runtime configuration for [`crate::McpServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    /// Optional sandbox directory permitting `output_path` file writes.
    /// When `None`, all file writes via `output_path` are disabled.
    pub allow_output_dir: Option<PathBuf>,
    /// Bounded LRU cache capacity for `figure_id` handles (minimum 1).
    pub max_figures: usize,
    /// Hard byte cap for a single stdio JSON-RPC line/frame (prevents OOM).
    pub max_line_bytes: usize,
    /// When `true` (the default), `tools/list` advertises only the 3 compact tools
    /// (`plotato_schema`, `plotato_exec`, `plotato_inspect`) to minimize prompt tokens.
    /// Set to `false` (`--all-tools` / `--legacy-tools`) to advertise all 10 tools.
    /// Every legacy tool name stays callable via `tools/call` in both modes.
    pub compact_tools: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            allow_output_dir: None,
            max_figures: DEFAULT_MAX_FIGURES,
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
            compact_tools: true,
        }
    }
}

/// Parsed CLI action for the `plotato-mcp` binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Run(ServerConfig),
    PrintVersion,
    PrintHelp,
}

/// Return the version string printed by `--version` / `-V`.
pub fn version_string() -> String {
    format!("plotato-mcp {}", env!("CARGO_PKG_VERSION"))
}

/// Return concise CLI usage text printed by `--help` / `-h`.
pub fn help_text() -> &'static str {
    concat!(
        "plotato-mcp - Standalone zero-Python native Rust MCP stdio server for Plotato\n\n",
        "USAGE:\n",
        "    plotato-mcp [OPTIONS]\n\n",
        "OPTIONS:\n",
        "    --allow-output-dir <DIR>   Enable sandboxed output_path writes inside DIR\n",
        "                               (disabled by default; inline base64/text only)\n",
        "    --compact-tools            Advertise only 3 token-efficient tools in tools/list\n",
        "                               (plotato_schema, plotato_exec, plotato_inspect; default)\n",
        "    --all-tools, --legacy-tools\n",
        "                               Advertise all 10 tools in tools/list (legacy tool names\n",
        "                               remain callable via tools/call in either mode)\n",
        "    --max-figures <N>          Max cached figure_id handles in LRU cache (default: 64)\n",
        "    --max-line-bytes <N>       Max stdio frame size in bytes (default: 33554432 = 32 MiB)\n",
        "    -V, --version              Print version information and exit\n",
        "    -h, --help                 Print this help message and exit\n",
    )
}

fn parse_usize_flag(flag: &str, raw: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| format!("Invalid integer value for {flag}: {raw:?}"))
}

/// Parse CLI arguments (excluding argv[0]) into a [`CliAction`].
pub fn parse_cli_args<I, S>(args: I) -> Result<CliAction, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut config = ServerConfig::default();
    let mut iter = args.into_iter().map(|s| s.as_ref().to_string());

    while let Some(arg) = iter.next() {
        if arg == "--version" || arg == "-V" {
            return Ok(CliAction::PrintVersion);
        }
        if arg == "--help" || arg == "-h" {
            return Ok(CliAction::PrintHelp);
        }
        if arg == "--compact-tools" {
            config.compact_tools = true;
            continue;
        }
        if arg == "--all-tools" || arg == "--legacy-tools" {
            config.compact_tools = false;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--allow-output-dir=") {
            if val.trim().is_empty() {
                return Err("--allow-output-dir requires a non-empty directory path".to_string());
            }
            config.allow_output_dir = Some(PathBuf::from(val));
            continue;
        }
        if arg == "--allow-output-dir" {
            let val = iter
                .next()
                .ok_or_else(|| "--allow-output-dir requires a directory argument".to_string())?;
            if val.trim().is_empty() {
                return Err("--allow-output-dir requires a non-empty directory path".to_string());
            }
            if val.starts_with('-') {
                return Err(format!(
                    "--allow-output-dir requires a directory path, got flag-like token {val:?} (use --allow-output-dir=<DIR> if the directory name starts with '-')"
                ));
            }
            config.allow_output_dir = Some(PathBuf::from(val));
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-figures=") {
            let n = parse_usize_flag("--max-figures", val)?;
            if n == 0 {
                return Err("--max-figures must be >= 1".to_string());
            }
            config.max_figures = n;
            continue;
        }
        if arg == "--max-figures" {
            let val = iter
                .next()
                .ok_or_else(|| "--max-figures requires an integer argument".to_string())?;
            let n = parse_usize_flag("--max-figures", &val)?;
            if n == 0 {
                return Err("--max-figures must be >= 1".to_string());
            }
            config.max_figures = n;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-line-bytes=") {
            let n = parse_usize_flag("--max-line-bytes", val)?;
            if n < MIN_MAX_LINE_BYTES {
                return Err(format!(
                    "--max-line-bytes must be >= {MIN_MAX_LINE_BYTES}, got {n}"
                ));
            }
            config.max_line_bytes = n;
            continue;
        }
        if arg == "--max-line-bytes" {
            let val = iter
                .next()
                .ok_or_else(|| "--max-line-bytes requires an integer argument".to_string())?;
            let n = parse_usize_flag("--max-line-bytes", &val)?;
            if n < MIN_MAX_LINE_BYTES {
                return Err(format!(
                    "--max-line-bytes must be >= {MIN_MAX_LINE_BYTES}, got {n}"
                ));
            }
            config.max_line_bytes = n;
            continue;
        }
        return Err(format!("Unknown argument: {arg:?} (run with --help)"));
    }

    Ok(CliAction::Run(config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_and_flags() {
        assert_eq!(
            parse_cli_args(Vec::<&str>::new()).unwrap(),
            CliAction::Run(ServerConfig::default())
        );
        assert_eq!(
            parse_cli_args(["--version"]).unwrap(),
            CliAction::PrintVersion
        );
        assert_eq!(parse_cli_args(["-V"]).unwrap(), CliAction::PrintVersion);
        assert_eq!(parse_cli_args(["--help"]).unwrap(), CliAction::PrintHelp);
        assert_eq!(parse_cli_args(["-h"]).unwrap(), CliAction::PrintHelp);

        let parsed = parse_cli_args([
            "--allow-output-dir",
            "/tmp/out",
            "--compact-tools",
            "--max-figures=12",
            "--max-line-bytes",
            "65536",
        ])
        .unwrap();
        assert_eq!(
            parsed,
            CliAction::Run(ServerConfig {
                allow_output_dir: Some(PathBuf::from("/tmp/out")),
                max_figures: 12,
                max_line_bytes: 65536,
                compact_tools: true,
            })
        );
    }

    #[test]
    fn cli_compact_tools_default_and_all_tools_opt_out() {
        assert!(ServerConfig::default().compact_tools);
        for flag in ["--all-tools", "--legacy-tools"] {
            let CliAction::Run(cfg) = parse_cli_args([flag]).unwrap() else {
                panic!("expected Run for {flag}");
            };
            assert!(!cfg.compact_tools, "{flag} must advertise all tools");
        }
        let CliAction::Run(cfg) = parse_cli_args(["--all-tools", "--compact-tools"]).unwrap()
        else {
            panic!("expected Run");
        };
        assert!(cfg.compact_tools);
    }

    #[test]
    fn cli_rejects_invalid_flags() {
        assert!(parse_cli_args(["--max-figures", "0"]).is_err());
        assert!(parse_cli_args(["--max-figures", "abc"]).is_err());
        assert!(parse_cli_args(["--max-line-bytes", "64"]).is_err());
        assert!(parse_cli_args(["--allow-output-dir"]).is_err());
        assert!(parse_cli_args(["--allow-output-dir="]).is_err());
        assert!(parse_cli_args(["--allow-output-dir", "--badflag"]).is_err());
        assert!(parse_cli_args(["--allow-output-dir", "--max-figures=0"]).is_err());
        assert!(parse_cli_args(["--unknown-flag"]).is_err());
    }
}
