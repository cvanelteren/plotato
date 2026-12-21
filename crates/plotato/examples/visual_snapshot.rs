//! Visual snapshot generator for `main`-vs-PR and cross-backend visual regression testing.
//!
//! Renders the shared Plotato visual regression suites across SVG/CPU PNG, WGPU PNG,
//! and PDF backends, writing artifacts and a `manifest.json` to `--out-dir`.
//!
//! Usage:
//! ```text
//! cargo run --release -p plotato --example visual_snapshot -- \
//!   --out-dir /tmp/plotato-snap --dpi 96 [--only a,b] [--skip-wgpu] [--skip-pdf]
//! ```

#[path = "../tests/common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

struct CliOptions {
    out_dir: PathBuf,
    dpi: f64,
    only: Option<BTreeSet<String>>,
    skip_wgpu: bool,
    skip_pdf: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: visual_snapshot --out-dir <path> [--dpi <f64>] [--only <name1,name2,...>] [--skip-wgpu] [--skip-pdf]"
    );
}

fn parse_args() -> Result<CliOptions, String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut dpi: f64 = 96.0;
    let mut only: Option<BTreeSet<String>> = None;
    let mut skip_wgpu = false;
    let mut skip_pdf = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            print_usage();
            process::exit(0);
        } else if arg == "--out-dir" {
            let val = args
                .next()
                .ok_or_else(|| "missing value for --out-dir".to_string())?;
            out_dir = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--out-dir=") {
            out_dir = Some(PathBuf::from(val));
        } else if arg == "--dpi" {
            let val = args
                .next()
                .ok_or_else(|| "missing value for --dpi".to_string())?;
            dpi = val
                .parse::<f64>()
                .map_err(|e| format!("invalid --dpi `{val}`: {e}"))?;
        } else if let Some(val) = arg.strip_prefix("--dpi=") {
            dpi = val
                .parse::<f64>()
                .map_err(|e| format!("invalid --dpi `{val}`: {e}"))?;
        } else if arg == "--only" {
            let val = args
                .next()
                .ok_or_else(|| "missing value for --only".to_string())?;
            let set = only.get_or_insert_with(BTreeSet::new);
            for item in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                set.insert(item.to_string());
            }
        } else if let Some(val) = arg.strip_prefix("--only=") {
            let set = only.get_or_insert_with(BTreeSet::new);
            for item in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                set.insert(item.to_string());
            }
        } else if arg == "--skip-wgpu" {
            skip_wgpu = true;
        } else if arg == "--skip-pdf" {
            skip_pdf = true;
        } else {
            return Err(format!("unknown argument: `{arg}`"));
        }
    }

    let out_dir = out_dir.ok_or_else(|| "missing required --out-dir <path>".to_string())?;
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(format!("--dpi must be a positive finite number, got {dpi}"));
    }

    Ok(CliOptions {
        out_dir,
        dpi,
        only,
        skip_wgpu,
        skip_pdf,
    })
}

fn png_dimensions(png: &[u8], context: &str) -> Result<(u32, u32), String> {
    if png.len() < 24 {
        return Err(format!(
            "{context}: PNG buffer too short ({} bytes)",
            png.len()
        ));
    }
    if &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(format!("{context}: invalid PNG signature"));
    }
    if &png[12..16] != b"IHDR" {
        return Err(format!("{context}: missing PNG IHDR chunk"));
    }
    let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    Ok((width, height))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct SuiteRecord {
    width: u32,
    height: u32,
    svg_digest: String,
    files: BTreeMap<&'static str, String>,
    bytes: BTreeMap<&'static str, usize>,
    render_ms: BTreeMap<&'static str, f64>,
}

fn format_manifest(dpi: f64, backends: &[&str], suites: &[(String, SuiteRecord)]) -> String {
    let mut out = String::from("{\n");
    let _ = writeln!(out, "  \"dpi\": {dpi},");

    out.push_str("  \"backends\": [");
    for (idx, backend) in backends.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&json_escape(backend));
    }
    out.push_str("],\n");

    out.push_str("  \"suites\": {\n");
    for (s_idx, (name, rec)) in suites.iter().enumerate() {
        let _ = writeln!(out, "    {}: {{", json_escape(name));
        let _ = writeln!(out, "      \"width\": {},", rec.width);
        let _ = writeln!(out, "      \"height\": {},", rec.height);
        let _ = writeln!(
            out,
            "      \"svg_digest\": {},",
            json_escape(&rec.svg_digest)
        );

        out.push_str("      \"files\": {\n");
        for (f_idx, (k, v)) in rec.files.iter().enumerate() {
            let comma = if f_idx + 1 < rec.files.len() { "," } else { "" };
            let _ = writeln!(out, "        {}: {}{comma}", json_escape(k), json_escape(v));
        }
        out.push_str("      },\n");

        out.push_str("      \"bytes\": {\n");
        for (b_idx, (k, v)) in rec.bytes.iter().enumerate() {
            let comma = if b_idx + 1 < rec.bytes.len() { "," } else { "" };
            let _ = writeln!(out, "        {}: {v}{comma}", json_escape(k));
        }
        out.push_str("      },\n");

        out.push_str("      \"render_ms\": {\n");
        for (t_idx, (k, v)) in rec.render_ms.iter().enumerate() {
            let comma = if t_idx + 1 < rec.render_ms.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(out, "        {}: {v:.2}{comma}", json_escape(k));
        }
        out.push_str("      }\n");

        let s_comma = if s_idx + 1 < suites.len() { "," } else { "" };
        let _ = writeln!(out, "    }}{s_comma}");
    }
    out.push_str("  }\n");
    out.push_str("}\n");
    out
}

fn run() -> Result<(), String> {
    let opts = parse_args()?;
    let total_start = Instant::now();

    let all_cases = common::build_snapshot_cases();
    if let Some(ref filter) = opts.only {
        let known: BTreeSet<&str> = all_cases.iter().map(|(name, _)| *name).collect();
        let unknown: Vec<&str> = filter
            .iter()
            .map(String::as_str)
            .filter(|name| !known.contains(name))
            .collect();
        if !unknown.is_empty() {
            let available: Vec<&str> = all_cases.iter().map(|(name, _)| *name).collect();
            return Err(format!(
                "unknown suite(s) in --only: {} (available: {})",
                unknown.join(", "),
                available.join(", ")
            ));
        }
    }

    let selected: Vec<(&'static str, plotato::Figure)> = all_cases
        .into_iter()
        .filter(|(name, _)| {
            opts.only
                .as_ref()
                .is_none_or(|filter| filter.contains(*name))
        })
        .collect();

    if selected.is_empty() {
        return Err("no suites selected".to_string());
    }

    fs::create_dir_all(&opts.out_dir).map_err(|e| {
        format!(
            "failed to create output directory `{}`: {e}",
            opts.out_dir.display()
        )
    })?;

    let mut backends = vec!["svg_cpu"];
    if !opts.skip_wgpu {
        backends.push("wgpu");
    }
    if !opts.skip_pdf {
        backends.push("pdf");
    }

    let mut records: Vec<(String, SuiteRecord)> = Vec::with_capacity(selected.len());

    for (name, fig) in &selected {
        let mut files = BTreeMap::new();
        let mut bytes = BTreeMap::new();
        let mut render_ms = BTreeMap::new();

        // 1. SVG + 128-bit FNV-1a digest
        let t0 = Instant::now();
        let svg = fig
            .to_svg()
            .map_err(|e| format!("{name}: to_svg failed: {e}"))?;
        let svg_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let svg_digest = common::fnv1a_hex(svg.as_bytes());
        bytes.insert("svg", svg.len());
        render_ms.insert("svg", svg_ms);

        // 2. CPU-rasterized SVG PNG
        let t1 = Instant::now();
        let svg_cpu_png = fig
            .to_png_cpu(opts.dpi)
            .map_err(|e| format!("{name}: to_png_cpu({}) failed: {e}", opts.dpi))?;
        let svg_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let (width, height) = png_dimensions(&svg_cpu_png, &format!("{name} svg_cpu"))?;
        let svg_cpu_file = format!("{name}__svg_cpu.png");
        fs::write(opts.out_dir.join(&svg_cpu_file), &svg_cpu_png)
            .map_err(|e| format!("{name}: failed to write `{svg_cpu_file}`: {e}"))?;
        files.insert("svg_cpu", svg_cpu_file);
        bytes.insert("svg_cpu", svg_cpu_png.len());
        render_ms.insert("svg_cpu", svg_cpu_ms);

        // 3. WGPU PNG (optional)
        if !opts.skip_wgpu {
            let t2 = Instant::now();
            let wgpu_png = fig
                .to_png(opts.dpi)
                .map_err(|e| format!("{name}: to_png({}) failed: {e}", opts.dpi))?;
            let wgpu_ms = t2.elapsed().as_secs_f64() * 1000.0;
            let _ = png_dimensions(&wgpu_png, &format!("{name} wgpu"))?;
            let wgpu_file = format!("{name}__wgpu.png");
            fs::write(opts.out_dir.join(&wgpu_file), &wgpu_png)
                .map_err(|e| format!("{name}: failed to write `{wgpu_file}`: {e}"))?;
            files.insert("wgpu", wgpu_file);
            bytes.insert("wgpu", wgpu_png.len());
            render_ms.insert("wgpu", wgpu_ms);
        }

        // 4. PDF (optional)
        if !opts.skip_pdf {
            let t3 = Instant::now();
            let pdf = fig
                .to_pdf()
                .map_err(|e| format!("{name}: to_pdf failed: {e}"))?;
            let pdf_ms = t3.elapsed().as_secs_f64() * 1000.0;
            let pdf_file = format!("{name}.pdf");
            fs::write(opts.out_dir.join(&pdf_file), &pdf)
                .map_err(|e| format!("{name}: failed to write `{pdf_file}`: {e}"))?;
            files.insert("pdf", pdf_file);
            bytes.insert("pdf", pdf.len());
            render_ms.insert("pdf", pdf_ms);
        }

        eprintln!(
            "[{name}] {width}x{height} svg={:.1}ms svg_cpu={:.1}ms{}{}",
            svg_ms,
            svg_cpu_ms,
            render_ms
                .get("wgpu")
                .map(|v| format!(" wgpu={v:.1}ms"))
                .unwrap_or_default(),
            render_ms
                .get("pdf")
                .map(|v| format!(" pdf={v:.1}ms"))
                .unwrap_or_default(),
        );

        records.push((
            (*name).to_string(),
            SuiteRecord {
                width,
                height,
                svg_digest,
                files,
                bytes,
                render_ms,
            },
        ));
    }

    let manifest = format_manifest(opts.dpi, &backends, &records);
    let manifest_path = opts.out_dir.join("manifest.json");
    fs::write(&manifest_path, &manifest)
        .map_err(|e| format!("failed to write `{}`: {e}", manifest_path.display()))?;

    let elapsed_s = total_start.elapsed().as_secs_f64();
    eprintln!(
        "Wrote {} suite(s) + manifest to {} in {:.2}s",
        records.len(),
        opts.out_dir.display(),
        elapsed_s
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("visual_snapshot error: {err}");
        print_usage();
        process::exit(1);
    }
}
