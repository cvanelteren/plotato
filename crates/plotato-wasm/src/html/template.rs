use super::{EmbedHtmlOptions, color_to_css, escape_html_text, escape_json_for_html_script};
use plotato_core::{FigureSpec, is_dark_theme};
use plotato_layout::LayoutResult;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Portable Embed Fragment & Standalone Zero-Dependency HTML5 Builder
// ---------------------------------------------------------------------------

pub(super) fn wrap_html_document(
    spec: &FigureSpec,
    layout: &LayoutResult,
    fragment: &str,
) -> String {
    let title = spec
        .suptitle
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Plotato Interactive Figure");
    let escaped_title = escape_html_text(title);
    let bg_css = color_to_css(layout.theme.figure_facecolor);

    let mut out = String::with_capacity(fragment.len() + 256);
    let _ = writeln!(
        out,
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{escaped_title}</title>\n</head>\n<body style=\"margin:0;padding:12px;background:{bg_css};\">"
    );
    out.push_str(fragment);
    if !fragment.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("</body>\n</html>\n");
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_embed_fragment(
    uid: &str,
    spec: &FigureSpec,
    layout: &LayoutResult,
    annotated_svg: &str,
    safe_json: &str,
    has_2d: bool,
    has_3d: bool,
    has_multi_2d: bool,
    options: &EmbedHtmlOptions,
) -> String {
    let embed_id = format!("plotato-embed-{uid}");
    let fig_w = layout.figure_width_pt;
    let fig_h = layout.figure_height_pt;
    let max_w_px = (fig_w * 96.0 / 72.0).max(320.0);
    let bg_color = options.facecolor.unwrap_or(layout.theme.figure_facecolor);
    let bg_css = color_to_css(bg_color);
    let wrapper_bg_rule = if options.facecolor.is_some() {
        format!("\n  background: {bg_css};")
    } else {
        String::new()
    };
    let edge_hex = layout.theme.axes_edgecolor.to_svg_rgb();
    let dark = is_dark_theme(&spec.effective_theme());
    let theme_mode = if dark { "dark" } else { "light" };
    let ui_bg = if dark { "#1b1f27" } else { "#f7f8fa" };
    let ui_text = if dark { "#e6edf3" } else { "#1f2328" };
    let ui_border = if dark { "#343b46" } else { "#d0d7de" };
    let ui_btn_bg = if dark { "#242a35" } else { "#ffffff" };
    let ui_btn_hover = if dark { "#2e3644" } else { "#eef2f6" };
    let ui_accent = if dark { "#58a6ff" } else { "#2b5b84" };
    let ui_accent_text = if dark { "#0d1117" } else { "#ffffff" };
    let tooltip_bg = if dark {
        "rgba(22, 27, 34, 0.95)"
    } else {
        "rgba(255, 255, 255, 0.96)"
    };
    let tooltip_shadow = if dark {
        "0 4px 12px rgba(0, 0, 0, 0.45)"
    } else {
        "0 2px 8px rgba(0, 0, 0, 0.14)"
    };
    let zoom_fill = if dark {
        "rgba(88, 166, 255, 0.18)"
    } else {
        "rgba(43, 91, 132, 0.14)"
    };
    let hud_bg = if dark {
        "rgba(22, 27, 34, 0.82)"
    } else {
        "rgba(255, 255, 255, 0.86)"
    };
    let css_3d = if has_3d {
        format!(
            r#"#{embed_id} .mp-3d-canvas {{
  position: absolute;
  z-index: 4;
  cursor: grab;
  touch-action: none;
}}
#{embed_id} .mp-3d-canvas:active {{
  cursor: grabbing;
}}
#{embed_id} .mp-3d-hud {{
  position: absolute;
  z-index: 6;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 7px;
  background: {hud_bg};
  color: {ui_text};
  border: 1px solid {ui_border};
  border-radius: 999px;
  font-size: 10px;
  line-height: 1.3;
  font-variant-numeric: tabular-nums;
  box-shadow: {tooltip_shadow};
  pointer-events: auto;
  backdrop-filter: blur(4px);
}}
#{embed_id} .mp-3d-hud-reset {{
  appearance: none;
  border: 1px solid {ui_border};
  background: {ui_btn_bg};
  color: {ui_text};
  border-radius: 999px;
  padding: 1px 6px;
  font-size: 10px;
  font-weight: 500;
  cursor: pointer;
}}
#{embed_id} .mp-3d-hud-reset:hover {{
  background: {ui_btn_hover};
  border-color: {ui_accent};
}}
"#
        )
    } else {
        String::new()
    };

    let mut out = String::with_capacity(annotated_svg.len() + safe_json.len() + 28_672);

    // Self-contained embeddable fragment root (safe for Jupyter, Marimo, Quarto, Astro, dashboards)
    let _ = writeln!(
        out,
        "<div class=\"plotato-embed\" id=\"{embed_id}\" data-plotato-uid=\"{uid}\" data-plotato-theme=\"{theme_mode}\" data-mp-root=\"1\" tabindex=\"0\" style=\"max-width:{max_w_px:.1}px;\">"
    );

    // Strictly scoped CSS — every rule is anchored to #{embed_id} so host pages are never affected
    let _ = write!(
        out,
        r#"<style>
#{embed_id} {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, "DejaVu Sans", sans-serif;
  color: {ui_text};{wrapper_bg_rule}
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
  background: {bg_css};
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
{css_3d}</style>
"#
    );

    // Toolbar
    let hint = match (has_2d, has_3d) {
        (true, true) => "Scroll/Shift+drag: zoom · Drag: pan (2D) / orbit (3D) · R: reset",
        (false, true) => "Drag: orbit 3D · Scroll: zoom · R / Double-click: reset",
        _ => "Drag: pan · Scroll/Shift+drag: zoom · Click legend: toggle · R: reset",
    };
    let zoom_step_btns = if has_2d || has_3d {
        "<button type=\"button\" class=\"mp-btn mp-btn-icon\" data-mp-action=\"zoom-in\" aria-label=\"Zoom in\" title=\"Zoom in (+)\">+</button>\
         <button type=\"button\" class=\"mp-btn mp-btn-icon\" data-mp-action=\"zoom-out\" aria-label=\"Zoom out\" title=\"Zoom out (−)\">−</button>"
    } else {
        ""
    };
    let zoom_btn = if has_2d {
        let link_btn = if has_multi_2d || options.linked_brush {
            let pressed = if options.linked_brush {
                "true"
            } else {
                "false"
            };
            format!(
                "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"linked-brush\" aria-pressed=\"{pressed}\" title=\"Toggle linked cross-panel brushing\">Link</button>"
            )
        } else {
            String::new()
        };
        format!(
            "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-zoom\" aria-pressed=\"false\" title=\"Box zoom (or Shift+drag)\">Box Zoom</button>\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-select\" aria-pressed=\"false\" title=\"Box select points\">Box Select</button>\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"lasso\" aria-pressed=\"false\" title=\"Freehand lasso selection\">Lasso</button>\
             {link_btn}\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"clear-selection\" style=\"display:none;\" title=\"Clear active selection (Esc)\">Clear</button>"
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "<div class=\"mp-toolbar\">\
         <span class=\"mp-status\" data-mp-status=\"1\">{hint}</span>\
         <div class=\"mp-actions\">\
           {zoom_step_btns}\
           {zoom_btn}\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"crosshair\" aria-pressed=\"true\" title=\"Toggle hover crosshair\">Crosshair</button>\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"reset\" title=\"Reset view (R)\">Reset</button>\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"download-svg\" title=\"Download vector SVG\">SVG</button>\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"download-png\" title=\"Download PNG image\">PNG</button>\
         </div>\
         </div>"
    );

    // Interactive Stage
    let _ = writeln!(out, "<div class=\"mp-stage\" data-mp-stage=\"1\">");
    out.push_str(annotated_svg);
    out.push_str("<div class=\"mp-crosshair-v\" data-mp-xhair-v=\"1\"></div>");
    out.push_str("<div class=\"mp-crosshair-h\" data-mp-xhair-h=\"1\"></div>");
    out.push_str("<div class=\"mp-snap-dot\" data-mp-snap-dot=\"1\"></div>");
    out.push_str("<div class=\"mp-zoom-box\" data-mp-zoom-box=\"1\"></div>");
    out.push_str("<div class=\"mp-tooltip\" data-mp-tooltip=\"1\"></div>");
    out.push_str("</div>\n");

    // Safely escaped interaction metadata JSON
    let _ = writeln!(
        out,
        "<script type=\"application/json\" id=\"{embed_id}-data\">{safe_json}</script>"
    );

    // Self-contained zero-dependency vanilla JS controller
    let embed_id_json = escape_json_for_html_script(
        &serde_json::to_string(&embed_id).unwrap_or_else(|_| format!("\"{embed_id}\"")),
    );
    if options.include_js {
        out.push_str("<script>\n(function(){if(!window.__plotatoInitEmbed){\n");
        out.push_str(INTERACTIVE_JS.trim_end());
        let _ = writeln!(
            out,
            "\n}}window.__plotatoInitEmbed({embed_id_json});}})();\n</script>"
        );
    } else {
        let _ = writeln!(
            out,
            "<script>(function(id){{if(window.__plotatoInitEmbed){{window.__plotatoInitEmbed(id);}}else{{(window.__plotatoEmbedQueue=window.__plotatoEmbedQueue||[]).push(id);}}}})({embed_id_json});</script>"
        );
    }

    out.push_str("</div>\n");
    out
}

pub(super) const INTERACTIVE_JS: &str = include_str!("../embed.js");
