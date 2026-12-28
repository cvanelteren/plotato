//! Compact, token-efficient multi-language idioms derived from Plotato's unified schema.

use serde_json::{Value, json};

/// Supported `lang` values for `plotato_schema`.
pub const SUPPORTED_SCHEMA_LANGS: &[&str] = &["json", "python", "rust", "julia", "r", "ts"];

/// Language target for `plotato_schema(lang=...)` idioms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchemaLang {
    #[default]
    Json,
    Python,
    Rust,
    Julia,
    R,
    TypeScript,
}

impl SchemaLang {
    /// Parse a case-insensitive language identifier (accepts short aliases).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "json" | "spec" => Ok(Self::Json),
            "python" | "py" => Ok(Self::Python),
            "rust" | "rs" => Ok(Self::Rust),
            "julia" | "jl" => Ok(Self::Julia),
            "r" => Ok(Self::R),
            "ts" | "typescript" | "js" => Ok(Self::TypeScript),
            other => Err(format!(
                "Unsupported lang {other:?}. Valid languages: {}",
                SUPPORTED_SCHEMA_LANGS.join(", ")
            )),
        }
    }

    /// Canonical lowercase identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Python => "python",
            Self::Rust => "rust",
            Self::Julia => "julia",
            Self::R => "r",
            Self::TypeScript => "ts",
        }
    }
}

/// Return ultra-compact, token-efficient idioms for `(topic, lang)`.
pub(crate) fn idioms_for_topic(topic: &str, lang: SchemaLang) -> Value {
    match lang {
        SchemaLang::Json => json_idioms(topic),
        SchemaLang::Python => python_idioms(topic),
        SchemaLang::Rust => rust_idioms(topic),
        SchemaLang::Julia => julia_idioms(topic),
        SchemaLang::R => r_idioms(topic),
        SchemaLang::TypeScript => ts_idioms(topic),
    }
}

fn json_idioms(topic: &str) -> Value {
    match topic {
        "spec" | "overview" => json!({
            "exec": {"spec": {"schema_version": 1, "axes": [{"series": [{"Line": {"x": [0, 1], "y": [0, 1]}}]}]}, "fmt": "svg"},
            "patch": {"figure_id": "fig_1", "patch": [{"op": "replace", "path": "/axes/0/config/title", "value": "Updated"}], "fmt": "png"}
        }),
        "grammar" => json!({
            "exec": {"grammar": {"aes": {"x": "x", "y": "y"}, "layers": [{"geom": "point"}]}, "data": {"x": [1, 2], "y": [3, 4]}, "fmt": "svg"}
        }),
        "compose" => json!({
            "exec": {"compose": {"figures": ["fig_1", "fig_2"], "abc": "(a)"}, "fmt": "svg"}
        }),
        "layers" => json!({
            "layer": {"Layer": {"kind": "volume", "data": {"dims": [8, 8, 8], "values": []}, "map": {"colormap": "Viridis"}}}
        }),
        "controls" => json!({
            "control": {"kind": "slider", "id": "t", "label": "Time", "min": 0.0, "max": 10.0, "step": 0.5, "value": 0.0}
        }),
        "display_list" => json!({
            "exec": {"figure_id": "fig_1", "display_list": {"commands": [{"Circle": {"cx": 0.5, "cy": 0.5, "radius": 0.1}}]}, "fmt": "svg"}
        }),
        _ => json!({
            "patch": {"figure_id": "fig_1", "patch": [{"op": "replace", "path": "/axes/0/config/title", "value": "Title"}]}
        }),
    }
}

fn python_idioms(topic: &str) -> Value {
    match topic {
        "overview" | "spec" | "series" => json!({
            "plot": "fig, ax = plt.subplots(); ax.plot(x, y, label='s'); ax.format(xlabel='Time ($t$)', ylabel='Signal ($y$)'); fig.save('out.svg')",
            "patch": "fig.apply_patch([{'op': 'replace', 'path': '/axes/0/config/title', 'value': 'New'}])"
        }),
        "grammar" => json!({
            "ggplot": "fig = (plt.ggplot(df, plt.aes(x='x', y='y', color='g')) + plt.geom_point() + plt.geom_smooth()).to_figure()"
        }),
        "layers" => json!({
            "3d": "fig, ax = plt.subplots(proj='3d'); ax.volume(vol, cmap='viridis'); ax.isosurface(vol, levels=[0.5])"
        }),
        "controls" => json!({
            "interactive": "fig.add_slider('t', 0, 10, value=0); fig.add_toggle('grid', True); fig.link_axes([ax0, ax1])"
        }),
        "display_list" => json!({
            "recipe": "dl = plt.DisplayList(); dl.rect(0.1, 0.1, 0.8, 0.8); ax.add_display_list(dl)"
        }),
        "geo" => json!({
            "map": "fig, ax = plt.subplots(proj='robinson'); ax.add_basemap('physical'); ax.geo_stipple(lon, lat, mask)"
        }),
        "compose" => json!({
            "compose": "plate = plt.compose([fig1, fig2], abc='(a)', collect_legends='bottom')"
        }),
        "lint" | "cvd" | "journals" => json!({
            "qa": "fig.apply_journal('nature', columns=1); report = fig.check(journal='nature', cvd=True)"
        }),
        _ => json!({
            "snippet": "import plotato as plt; fig, ax = plt.subplots(); ax.plot(x, y); fig.save('fig.png')"
        }),
    }
}

fn rust_idioms(topic: &str) -> Value {
    match topic {
        "overview" | "spec" | "series" => json!({
            "plot": "let mut fig = plotato::subplots(1, 1); fig.axes(0).plot(&x, &y, Some(\"s\")).xlabel(\"Time ($t$)\"); fig.save(\"out.svg\")?;",
            "patch": "plotato::apply_json_patch_spec(&mut spec, &json!([{\"op\":\"replace\",\"path\":\"/axes/0/config/title\",\"value\":\"New\"}]))?;"
        }),
        "grammar" => json!({
            "compile": "let spec = plotato::compile_grammar(&table, &grammar_spec)?;"
        }),
        "layers" => json!({
            "layer": "fig.axes(0).add_layer(LayerSpec::Points(PointsLayer::new(positions)));"
        }),
        "controls" => json!({
            "slider": "fig.slider(\"t\", 0.0..=10.0).step(0.5).add();"
        }),
        "display_list" => json!({
            "builder": "let dl = DisplayList::builder().rect(r, Some(fill), None).build(); fig.axes(0).add_display_list(dl, None);"
        }),
        "compose" => json!({
            "compose": "let plate = plotato::compose_h(&[&f1, &f2], &ComposeOptions::default())?;"
        }),
        "lint" | "cvd" | "journals" => json!({
            "qa": "let report = plotato::check_figure_with(&spec, &CheckOptions { journal: Some(\"nature\".into()), cvd: true, ..Default::default() })?;"
        }),
        _ => json!({
            "snippet": "let mut fig = plotato::subplots(1, 1); fig.axes(0).plot(&x, &y, None); fig.save(\"out.png\")?;"
        }),
    }
}

fn julia_idioms(topic: &str) -> Value {
    match topic {
        "overview" | "spec" | "series" => json!({
            "plot": "fig = subplots(1, 1); plot!(fig, x, y; label=\"s\"); xlabel!(fig, \"Time (\\$t\\$)\"); save(fig, \"out.svg\")",
            "patch": "apply_patch!(fig, [Dict(\"op\"=>\"replace\",\"path\"=>\"/axes/0/config/title\",\"value\"=>\"New\")])"
        }),
        "grammar" => json!({
            "grammar": "fig = compile_grammar(table_json, grammar_json)"
        }),
        "compose" => json!({
            "compose": "plate = compose([fig1, fig2]; abc=\"(a)\")"
        }),
        "lint" | "cvd" | "journals" => json!({
            "qa": "report = check(fig; journal=\"nature\", cvd=true)"
        }),
        _ => json!({
            "snippet": "using Plotato; fig = subplots(1, 1); plot!(fig, x, y); save(fig, \"out.png\")"
        }),
    }
}

fn r_idioms(topic: &str) -> Value {
    match topic {
        "overview" | "spec" | "series" => json!({
            "plot": "fig <- plotato_subplots(1, 1); plotato_line(fig, x, y, label = 's'); plotato_save(fig, 'out.svg')",
            "patch": "plotato_apply_patch(fig, '[{\"op\":\"replace\",\"path\":\"/axes/0/config/title\",\"value\":\"New\"}]')"
        }),
        "grammar" => json!({
            "grammar": "fig <- plotato_grammar(df, aes(x = x, y = y)) + geom_point()"
        }),
        "compose" => json!({
            "compose": "plate <- plotato_compose(list(fig1, fig2), abc = '(a)')"
        }),
        "lint" | "cvd" | "journals" => json!({
            "qa": "rep <- plotato_check(fig, journal = 'nature', cvd = TRUE)"
        }),
        _ => json!({
            "snippet": "library(plotato); fig <- plotato_subplots(1, 1); plotato_line(fig, x, y); plotato_save(fig, 'out.png')"
        }),
    }
}

fn ts_idioms(topic: &str) -> Value {
    match topic {
        "overview" | "spec" | "series" | "wasm" => json!({
            "wasm": "const eng = PlotatoEngine.from_spec_json(specJson); const svg = eng.render_svg();",
            "patch": "eng.apply_json_patch(JSON.stringify([{ op: 'replace', path: '/axes/0/config/title', value: 'New' }]));"
        }),
        "controls" => json!({
            "interactive": "eng.set_control_value('t', 2.5); const svg = eng.render_svg();"
        }),
        "grammar" => json!({
            "grammar": "const res = await mcp.callTool('plotato_exec', { grammar, data, fmt: 'svg' });"
        }),
        _ => json!({
            "snippet": "import { PlotatoEngine } from '@plotato/wasm'; const eng = PlotatoEngine.from_spec_json(specJson);"
        }),
    }
}
