use super::interactive::resolve_dock_str;
use super::payload::InteractionPayload;
use super::svg_annotate::annotate_and_scope_svg_into;
use super::{EmbedHtmlOptions, color_to_css, write_escaped_html_text, write_escaped_json_into};
use crate::WasmError;
use plotato_core::{FigureSpec, is_dark_theme};
use plotato_layout::LayoutResult;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Portable Embed Fragment & Standalone Zero-Dependency HTML5 Builder
// ---------------------------------------------------------------------------

pub(super) fn write_html_document_header(
    out: &mut String,
    spec: &FigureSpec,
    layout: &LayoutResult,
) {
    let title = spec
        .suptitle
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Plotato Interactive Figure");
    let bg_css = color_to_css(layout.theme.figure_facecolor);

    out.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>");
    write_escaped_html_text(out, title);
    let _ = writeln!(
        out,
        "</title>\n</head>\n<body style=\"margin:0;padding:12px;background:{bg_css};\">"
    );
}

pub(super) fn write_html_document_footer(out: &mut String) {
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("</body>\n</html>\n");
}

pub(super) struct EmbedFragmentInput<'a> {
    pub(super) uid: &'a str,
    pub(super) spec: &'a FigureSpec,
    pub(super) layout: &'a LayoutResult,
    pub(super) raw_svg: &'a str,
    pub(super) payload: &'a InteractionPayload<'a>,
    pub(super) has_2d: bool,
    pub(super) has_3d: bool,
    pub(super) has_multi_2d: bool,
    pub(super) options: &'a EmbedHtmlOptions,
    pub(super) adaptive: bool,
}

fn write_3d_css(out: &mut String, embed_id: &str, p: &UiPalette) {
    let _ = write!(
        out,
        "#{embed_id} .mp-3d-canvas {{\n  position: absolute;\n  z-index: 4;\n  cursor: grab;\n  touch-action: none;\n}}\n\
         #{embed_id} .mp-3d-canvas:active {{ cursor: grabbing; }}\n\
         #{embed_id} .mp-3d-hud {{\n  position: absolute;\n  z-index: 6;\n  display: inline-flex;\n  align-items: center;\n  gap: 6px;\n  padding: 2px 7px;\n  background: {};\n  color: {};\n  border: 1px solid {};\n  border-radius: 999px;\n  font-size: 10px;\n  line-height: 1.3;\n  font-variant-numeric: tabular-nums;\n  box-shadow: {};\n  pointer-events: auto;\n  backdrop-filter: blur(4px);\n}}\n\
         #{embed_id} .mp-3d-hud-reset {{\n  appearance: none;\n  border: 1px solid {};\n  background: {};\n  color: {};\n  border-radius: 999px;\n  padding: 1px 6px;\n  font-size: 10px;\n  font-weight: 500;\n  cursor: pointer;\n}}\n\
         #{embed_id} .mp-3d-hud-reset:hover {{\n  background: {};\n  border-color: {};\n}}\n",
        p.hud_bg,
        p.ui_text,
        p.ui_border,
        p.tooltip_shadow,
        p.ui_border,
        p.ui_btn_bg,
        p.ui_text,
        p.ui_btn_hover,
        p.ui_accent,
    );
}

fn write_controls_css(out: &mut String, embed_id: &str, p: &UiPalette) {
    let _ = write!(
        out,
        "#{embed_id} .mp-body {{ display: flex; flex-direction: column; gap: 6px; }}\n\
         #{embed_id} .mp-body[data-dock=\"top\"] {{ flex-direction: column-reverse; }}\n\
         #{embed_id} .mp-body[data-dock=\"right\"] {{ flex-direction: row; align-items: flex-start; }}\n\
         #{embed_id} .mp-body[data-dock=\"left\"] {{ flex-direction: row-reverse; align-items: flex-start; }}\n\
         #{embed_id} .mp-body[data-dock=\"right\"] .mp-stage, #{embed_id} .mp-body[data-dock=\"left\"] .mp-stage {{ flex: 1 1 auto; min-width: 0; }}\n\
         #{embed_id} .mp-controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding: 6px 10px; background: {}; border: 1px solid {}; border-radius: 5px; font-size: 11px; color: {}; }}\n\
         #{embed_id} .mp-controls[data-dock=\"right\"], #{embed_id} .mp-controls[data-dock=\"left\"] {{ flex-direction: column; align-items: stretch; flex: 0 0 220px; max-width: 240px; }}\n\
         #{embed_id} .mp-ctrl-item {{ display: flex; align-items: center; gap: 6px; min-width: 0; }}\n\
         #{embed_id} .mp-ctrl-slider {{ flex: 1 1 180px; }}\n\
         #{embed_id} .mp-ctrl-label {{ font-weight: 500; white-space: nowrap; color: {}; }}\n\
         #{embed_id} .mp-ctrl-range {{ flex: 1 1 90px; min-width: 72px; accent-color: {}; cursor: pointer; }}\n\
         #{embed_id} .mp-ctrl-val {{ font-variant-numeric: tabular-nums; min-width: 36px; text-align: right; opacity: 0.85; }}\n\
         #{embed_id} .mp-ctrl-select {{ border: 1px solid {}; background: {}; color: {}; border-radius: 4px; padding: 2px 6px; font-size: 11px; cursor: pointer; }}\n\
         #{embed_id} .mp-ctrl-toggle {{ appearance: none; border: 1px solid {}; background: {}; color: {}; border-radius: 999px; padding: 2px 9px; font-size: 11px; font-weight: 500; cursor: pointer; }}\n\
         #{embed_id} .mp-ctrl-toggle[aria-checked=\"true\"] {{ background: {}; color: {}; border-color: {}; }}\n\
         #{embed_id} .mp-ctrl-badge {{ font-size: 10px; padding: 1px 5px; border-radius: 3px; border: 1px solid {}; opacity: 0.72; }}\n\
         @media (pointer: coarse), (max-width: 640px) {{\n  \
           #{embed_id} .mp-body[data-dock=\"right\"], #{embed_id} .mp-body[data-dock=\"left\"] {{ flex-direction: column; align-items: stretch; }}\n  \
           #{embed_id} .mp-controls[data-dock=\"right\"], #{embed_id} .mp-controls[data-dock=\"left\"] {{ flex: 1 1 auto; max-width: none; }}\n  \
           #{embed_id} .mp-ctrl-select, #{embed_id} .mp-ctrl-toggle {{ min-height: 36px; padding: 6px 10px; font-size: 13px; }}\n}}\n",
        p.ui_bg,
        p.ui_border,
        p.ui_text,
        p.ui_text,
        p.ui_accent,
        p.ui_border,
        p.ui_btn_bg,
        p.ui_text,
        p.ui_border,
        p.ui_btn_bg,
        p.ui_text,
        p.ui_accent,
        p.ui_accent_text,
        p.ui_accent,
        p.ui_border,
    );
}

pub(super) fn write_embed_fragment_into(
    out: &mut String,
    input: &EmbedFragmentInput<'_>,
) -> Result<(), WasmError> {
    let EmbedFragmentInput {
        uid,
        spec,
        layout,
        raw_svg,
        payload,
        has_2d,
        has_3d,
        has_multi_2d,
        options,
        adaptive,
    } = *input;
    let embed_id = format!("plotato-embed-{uid}");
    let fig_w = layout.figure_width_pt;
    let fig_h = layout.figure_height_pt;
    let max_w_px = (fig_w * 96.0 / 72.0).max(320.0);
    let bg_color = options.facecolor.unwrap_or(layout.theme.figure_facecolor);
    let bg_css = color_to_css(bg_color);
    let edge_hex = super::payload::HexColor::from_color(layout.theme.axes_edgecolor);
    let edge_hex = edge_hex.as_str();
    let dark = is_dark_theme(&spec.effective_theme());
    let theme_mode = if adaptive {
        "auto"
    } else if dark {
        "dark"
    } else {
        "light"
    };
    let palette = if adaptive {
        UiPalette::adaptive_vars()
    } else {
        UiPalette::fixed(dark)
    };
    let UiPalette {
        ui_bg,
        ui_text,
        ui_border,
        ui_btn_bg,
        ui_btn_hover,
        ui_accent,
        ui_accent_text,
        tooltip_bg,
        tooltip_shadow,
        zoom_fill,
        ..
    } = palette;
    let root_color = if adaptive { "inherit" } else { ui_text };
    let snap_bg = if adaptive { ui_btn_bg } else { bg_css.as_str() };
    let adaptive_attr = if adaptive { " data-adaptive=\"1\"" } else { "" };
    let controls_dock = spec
        .interactive
        .as_ref()
        .filter(|i| !i.controls.is_empty())
        .map(resolve_dock_str);

    let payload_est = payload.estimate_json_bytes();
    let js_reserve = if options.include_js {
        INTERACTIVE_JS.len() + 256
    } else {
        512
    };
    out.reserve(raw_svg.len() + payload_est + js_reserve + 16_384);

    // Self-contained embeddable fragment root (safe for Jupyter, Marimo, Quarto, Astro, dashboards)
    let _ = writeln!(
        out,
        "<div class=\"plotato-embed\" id=\"{embed_id}\" data-plotato-uid=\"{uid}\" data-plotato-theme=\"{theme_mode}\"{adaptive_attr} data-mp-root=\"1\" tabindex=\"0\" style=\"max-width:{max_w_px:.1}px;\">"
    );

    // Strictly scoped CSS — every rule is anchored to #{embed_id} so host pages are never affected
    let _ = write!(
        out,
        "<style>\n#{embed_id} {{\n  font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Helvetica, Arial, \"DejaVu Sans\", sans-serif;\n  color: {root_color};"
    );
    if options.facecolor.is_some() {
        let _ = write!(out, "\n  background: {bg_css};");
    } else if adaptive {
        out.push_str("\n  background: transparent;");
    }
    let _ = write!(
        out,
        r#"
  position: relative;
  margin: 0 auto;
  box-sizing: border-box;
  user-select: none;
  -webkit-user-select: none;
  outline: none;
}}
#{embed_id} * {{ box-sizing: border-box; }}
#{embed_id} .mp-toolbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 8px;
  margin-bottom: 4px;
  background: {ui_bg};
  border: 1px solid {ui_border};
  border-radius: 5px;
  font-size: 11px;
  line-height: 1.3;
  @media (pointer: coarse), (max-width: 640px) {{
    flex-direction: column;
    align-items: stretch;
    gap: 6px;
    padding: 6px 8px;
  }}
}}
#{embed_id} .mp-status {{
  color: {ui_text};
  opacity: 0.82;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  @media (pointer: coarse), (max-width: 640px) {{
    font-size: 12px;
  }}
}}
#{embed_id} .mp-actions {{
  display: flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
  flex-wrap: wrap;
  @media (pointer: coarse), (max-width: 640px) {{
    gap: 6px;
    justify-content: flex-start;
  }}
}}
#{embed_id} .mp-btn {{
  appearance: none;
  border: 1px solid {ui_border};
  background: {ui_btn_bg};
  color: {ui_text};
  border-radius: 4px;
  padding: 2px 7px;
  font-size: 11px;
  font-weight: 500;
  line-height: 1.4;
  cursor: pointer;
  -webkit-tap-highlight-color: transparent;
  transition: border-color 0.12s, background-color 0.12s, color 0.12s, transform 0.08s;
  @media (pointer: coarse), (max-width: 640px) {{
    min-height: 36px;
    min-width: 36px;
    padding: 6px 10px;
    font-size: 13px;
  }}
}}
#{embed_id} .mp-btn:hover {{
  background: {ui_btn_hover};
  border-color: {ui_accent};
}}
#{embed_id} .mp-btn:active {{
  transform: scale(0.96);
}}
#{embed_id} .mp-btn[aria-pressed="true"] {{
  background: {ui_accent};
  color: {ui_accent_text};
  border-color: {ui_accent};
}}
#{embed_id} .mp-btn-icon {{
  min-width: 24px;
  padding: 2px 6px;
  font-weight: 600;
  text-align: center;
  @media (pointer: coarse), (max-width: 640px) {{
    min-width: 38px;
    font-size: 16px;
    font-weight: 600;
  }}
}}
#{embed_id} .mp-stage {{
  position: relative;
  width: 100%;
  aspect-ratio: {fig_w:.4} / {fig_h:.4};
  background: {bg_css};
  overflow: hidden;
  border-radius: 3px;
  touch-action: none;
}}
#{embed_id} svg[data-mp-svg="1"] {{
  touch-action: none;
}}
#{embed_id} svg .mp-leg-item {{
  cursor: pointer;
  transition: opacity 0.15s ease;
}}
#{embed_id} svg .mp-leg-item[data-mp-hidden="true"] {{
  opacity: 0.35;
}}
#{embed_id} .mp-crosshair-v, #{embed_id} .mp-crosshair-h {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 5;
}}
#{embed_id} .mp-crosshair-v {{
  top: 0; bottom: 0; width: 0;
  border-left: 1px dashed {edge_hex};
  opacity: 0.42;
}}
#{embed_id} .mp-crosshair-h {{
  left: 0; right: 0; height: 0;
  border-top: 1px dashed {edge_hex};
  opacity: 0.42;
}}
#{embed_id} .mp-snap-dot {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 7;
  width: 9px;
  height: 9px;
  margin-left: -4.5px;
  margin-top: -4.5px;
  border-radius: 50%;
  border: 2px solid {ui_accent};
  background: {snap_bg};
  box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.18);
}}
#{embed_id} .mp-zoom-box {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 8;
  background: {zoom_fill};
  border: 1px dashed {ui_accent};
}}
#{embed_id} .mp-tooltip {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 10;
  background: {tooltip_bg};
  color: {ui_text};
  border: 1px solid {ui_border};
  border-radius: 4px;
  padding: 5px 8px;
  font-size: 11px;
  line-height: 1.38;
  font-variant-numeric: tabular-nums;
  box-shadow: {tooltip_shadow};
  white-space: nowrap;
  @media (pointer: coarse), (max-width: 640px) {{
    font-size: 12px;
    padding: 6px 10px;
  }}
}}
#{embed_id} .mp-swatch-dot {{
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-right: 5px;
  vertical-align: middle;
}}
#{embed_id} [data-mp-zoom-layer] path,
#{embed_id} [data-mp-zoom-layer] line {{
  vector-effect: non-scaling-stroke;
}}
#{embed_id} .mp-dyn-ticks,
#{embed_id} .mp-dyn-grid {{
  pointer-events: none;
}}
#{embed_id} svg .plotato-lasso {{
  fill: {zoom_fill};
  stroke: {ui_accent};
  stroke-width: 1.4;
  stroke-dasharray: 4 3;
  pointer-events: none;
}}
#{embed_id} svg .plotato-brush-highlights {{
  pointer-events: none;
}}
#{embed_id} svg .plotato-brush-point {{
  vector-effect: non-scaling-stroke;
}}
#{embed_id} svg [data-mp-brush-dimmed="1"] {{
  opacity: 0.2;
}}
"#
    );
    if has_3d {
        write_3d_css(out, &embed_id, &palette);
    }
    if controls_dock.is_some() {
        write_controls_css(out, &embed_id, &palette);
    }
    if adaptive {
        write_adaptive_theme_css(out, &embed_id);
    }
    out.push_str("</style>\n");

    // Toolbar
    let hint = match (has_2d, has_3d) {
        (true, true) => "Scroll/Shift+drag: zoom | Drag: pan (2D) / orbit (3D) | R: reset",
        (false, true) => "Drag: orbit 3D | Scroll: zoom | R / Double-click: reset",
        _ => "Drag: pan | Scroll/Shift+drag: zoom | Click legend: toggle | R: reset",
    };
    let has_linked_brush = options.linked_brush
        || spec
            .interactive
            .as_ref()
            .is_some_and(|i| i.brushes.iter().any(|b| b.linked));
    let _ = write!(
        out,
        "<div class=\"mp-toolbar\"><span class=\"mp-status\" data-mp-status=\"1\">{hint}</span><div class=\"mp-actions\">"
    );
    if has_2d || has_3d {
        out.push_str(
            "<button type=\"button\" class=\"mp-btn mp-btn-icon\" data-mp-action=\"zoom-in\" aria-label=\"Zoom in\" title=\"Zoom in (+)\">+</button>\
             <button type=\"button\" class=\"mp-btn mp-btn-icon\" data-mp-action=\"zoom-out\" aria-label=\"Zoom out\" title=\"Zoom out (−)\">−</button>",
        );
    }
    if has_2d {
        out.push_str(
            "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-zoom\" aria-pressed=\"false\" title=\"Box zoom (or Shift+drag)\">Box Zoom</button>\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-select\" aria-pressed=\"false\" title=\"Box select points\">Box Select</button>\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"lasso\" aria-pressed=\"false\" title=\"Freehand lasso selection\">Lasso</button>",
        );
        if has_multi_2d || has_linked_brush {
            let pressed = if has_linked_brush { "true" } else { "false" };
            let _ = write!(
                out,
                "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"linked-brush\" aria-pressed=\"{pressed}\" title=\"Toggle linked cross-panel brushing\">Link</button>"
            );
        }
        out.push_str(
            "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"clear-selection\" style=\"display:none;\" title=\"Clear active selection (Esc)\">Clear</button>",
        );
    }
    out.push_str(
        "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"crosshair\" aria-pressed=\"true\" title=\"Toggle hover crosshair\">Crosshair</button>\
         <button type=\"button\" class=\"mp-btn\" data-mp-action=\"reset\" title=\"Reset view (R)\">Reset</button>\
         <button type=\"button\" class=\"mp-btn\" data-mp-action=\"download-svg\" title=\"Download vector SVG\">SVG</button>\
         <button type=\"button\" class=\"mp-btn\" data-mp-action=\"download-png\" title=\"Download PNG image\">PNG</button>\
         </div></div>\n",
    );

    // Interactive Stage (+ optional docked reactive widget bar)
    if let Some(dock) = controls_dock {
        let _ = writeln!(out, "<div class=\"mp-body\" data-dock=\"{dock}\">");
    }
    out.push_str("<div class=\"mp-stage\" data-mp-stage=\"1\">\n");
    annotate_and_scope_svg_into(out, spec, layout, raw_svg, uid)?;
    out.push_str("<div class=\"mp-crosshair-v\" data-mp-xhair-v=\"1\"></div>");
    out.push_str("<div class=\"mp-crosshair-h\" data-mp-xhair-h=\"1\"></div>");
    out.push_str("<div class=\"mp-snap-dot\" data-mp-snap-dot=\"1\"></div>");
    out.push_str("<div class=\"mp-zoom-box\" data-mp-zoom-box=\"1\"></div>");
    out.push_str("<div class=\"mp-tooltip\" data-mp-tooltip=\"1\"></div>");
    out.push_str("</div>\n");
    if let Some(dock) = controls_dock {
        let _ = writeln!(
            out,
            "<div class=\"mp-controls\" data-mp-controls=\"1\" data-dock=\"{dock}\"></div>\n</div>"
        );
    }

    // Safely escaped interaction metadata JSON streamed directly into `out`
    let _ = write!(
        out,
        "<script type=\"application/json\" id=\"{embed_id}-data\">"
    );
    write_escaped_json_into(out, payload, payload_est)?;
    out.push_str("</script>\n");

    // Self-contained zero-dependency vanilla JS controller
    if options.include_js {
        out.push_str("<script>\n(function(){if(!window.__plotatoInitEmbed){\n");
        out.push_str(INTERACTIVE_JS.trim_end());
        let _ = writeln!(
            out,
            "\n}}window.__plotatoInitEmbed(\"{embed_id}\");}})();\n</script>"
        );
    } else {
        let _ = writeln!(
            out,
            "<script>(function(id){{if(window.__plotatoInitEmbed){{window.__plotatoInitEmbed(id);}}else{{(window.__plotatoEmbedQueue=window.__plotatoEmbedQueue||[]).push(id);}}}})(\"{embed_id}\");</script>"
        );
    }

    out.push_str("</div>\n");
    Ok(())
}

pub(super) const INTERACTIVE_JS: &str = concat!(
    include_str!("../embed_core.js"),
    include_str!("../embed_brush.js"),
    include_str!("../embed_scales.js"),
    include_str!("../embed_ticks.js"),
    include_str!("../embed_2d.js"),
    include_str!("../embed_2d_gestures.js"),
    include_str!("../embed_3d.js"),
    include_str!("../embed_3d_input.js"),
    include_str!("../embed_export.js"),
    "\n",
    include_str!("../embed_controls.js")
);

/// Toolbar / HUD / tooltip colors: literal values for fixed themes, CSS custom properties
/// (resolved by [`adaptive_theme_css`]) for adaptive host-themed embeds.
struct UiPalette {
    ui_bg: &'static str,
    ui_text: &'static str,
    ui_border: &'static str,
    ui_btn_bg: &'static str,
    ui_btn_hover: &'static str,
    ui_accent: &'static str,
    ui_accent_text: &'static str,
    tooltip_bg: &'static str,
    tooltip_shadow: &'static str,
    zoom_fill: &'static str,
    hud_bg: &'static str,
}

const LIGHT_UI: UiPalette = UiPalette {
    ui_bg: "#f7f8fa",
    ui_text: "#1f2328",
    ui_border: "#d0d7de",
    ui_btn_bg: "#ffffff",
    ui_btn_hover: "#eef2f6",
    ui_accent: "#2b5b84",
    ui_accent_text: "#ffffff",
    tooltip_bg: "rgba(255, 255, 255, 0.96)",
    tooltip_shadow: "0 2px 8px rgba(0, 0, 0, 0.14)",
    zoom_fill: "rgba(43, 91, 132, 0.14)",
    hud_bg: "rgba(255, 255, 255, 0.86)",
};

const DARK_UI: UiPalette = UiPalette {
    ui_bg: "#1b1f27",
    ui_text: "#e6edf3",
    ui_border: "#343b46",
    ui_btn_bg: "#242a35",
    ui_btn_hover: "#2e3644",
    ui_accent: "#58a6ff",
    ui_accent_text: "#0d1117",
    tooltip_bg: "rgba(22, 27, 34, 0.95)",
    tooltip_shadow: "0 4px 12px rgba(0, 0, 0, 0.45)",
    zoom_fill: "rgba(88, 166, 255, 0.18)",
    hud_bg: "rgba(22, 27, 34, 0.82)",
};

/// Dark-mode outer chrome ink (text / strokes) used when the host is detected as dark.
const DARK_CHROME_FG: &str = "#e6edf3";
const DARK_CHROME_STROKE: &str = "#c9d1d9";

impl UiPalette {
    fn fixed(dark: bool) -> Self {
        if dark { DARK_UI } else { LIGHT_UI }
    }

    fn adaptive_vars() -> Self {
        Self {
            ui_bg: "var(--plt-ui-bg)",
            ui_text: "var(--plt-ui-text)",
            ui_border: "var(--plt-ui-border)",
            ui_btn_bg: "var(--plt-ui-btn-bg)",
            ui_btn_hover: "var(--plt-ui-btn-hover)",
            ui_accent: "var(--plt-ui-accent)",
            ui_accent_text: "var(--plt-ui-accent-text)",
            tooltip_bg: "var(--plt-tooltip-bg)",
            tooltip_shadow: "var(--plt-tooltip-shadow)",
            zoom_fill: "var(--plt-zoom-fill)",
            hud_bg: "var(--plt-hud-bg)",
        }
    }
}

fn palette_vars(p: &UiPalette, chrome_fg: &str, chrome_stroke: &str) -> String {
    format!(
        "--plt-ui-bg: {}; --plt-ui-text: {}; --plt-ui-border: {}; --plt-ui-btn-bg: {}; \
         --plt-ui-btn-hover: {}; --plt-ui-accent: {}; --plt-ui-accent-text: {}; \
         --plt-tooltip-bg: {}; --plt-tooltip-shadow: {}; --plt-zoom-fill: {}; --plt-hud-bg: {}; \
         --plt-chrome-fg: {chrome_fg}; --plt-chrome-stroke: {chrome_stroke};",
        p.ui_bg,
        p.ui_text,
        p.ui_border,
        p.ui_btn_bg,
        p.ui_btn_hover,
        p.ui_accent,
        p.ui_accent_text,
        p.tooltip_bg,
        p.tooltip_shadow,
        p.zoom_fill,
        p.hud_bg,
    )
}

/// Host-adaptive CSS for adaptive embeds: light defaults that follow the host's
/// `currentColor`, dark overrides for `prefers-color-scheme: dark` (unless an explicit
/// light host ancestor is present), common dark host classes / attributes, and the
/// runtime `data-plotato-host-theme` luminance probe set by `embed_core.js` (which wins).
pub(super) fn write_adaptive_theme_css(out: &mut String, embed_id: &str) {
    // Host ancestors (as `X *` descendant forms usable inside `#id:is(...)`), so every rule
    // stays anchored to `#{embed_id}` and never styles the host page.
    const LIGHT_HOSTS: &str = ".light *, .theme-light *, [data-theme=\"light\"] *, \
         [data-bs-theme=\"light\"] *, [data-color-mode=\"light\"] *, .vscode-light *, \
         [data-jp-theme-light=\"true\"] *, .jp-mod-light *, .quarto-light *";
    const DARK_HOSTS: &str = ".dark *, .theme-dark *, [data-theme=\"dark\"] *, \
         [data-bs-theme=\"dark\"] *, [data-color-mode=\"dark\"] *, .vscode-dark *, \
         .vscode-high-contrast:not(.vscode-high-contrast-light) *, \
         [data-jp-theme-light=\"false\"] *, .jp-mod-dark *, .quarto-dark *";
    let light = palette_vars(&LIGHT_UI, "currentColor", "currentColor");
    let dark = palette_vars(&DARK_UI, DARK_CHROME_FG, DARK_CHROME_STROKE);
    let id = embed_id;
    let _ = write!(
        out,
        r#"#{id} {{
  color-scheme: light dark;
  {light}
  --plt-chrome-face: transparent;
}}
#{id} {{
  @media (prefers-color-scheme: dark) {{
    &:not(:is({LIGHT_HOSTS})) {{
      {dark}
    }}
  }}
}}
#{id} {{
  &:is({LIGHT_HOSTS}) {{
    {light}
  }}
}}
#{id} {{
  &:is({DARK_HOSTS}) {{
    {dark}
  }}
}}
#{id}#{id}[data-plotato-host-theme="light"] {{
  {light}
}}
#{id}#{id}[data-plotato-host-theme="dark"] {{
  {dark}
}}
#{id} svg .plt-chrome-text {{
  fill: var(--plt-chrome-fg, currentColor);
}}
#{id} svg .plt-chrome-stroke {{
  stroke: var(--plt-chrome-stroke, currentColor);
}}
#{id} svg .plt-chrome-face {{
  fill: var(--plt-chrome-face, transparent);
}}
"#
    );
}
