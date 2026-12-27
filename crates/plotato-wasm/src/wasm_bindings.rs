//! `wasm-bindgen` JavaScript/WebAssembly surface for `@plotato/wasm`.

use crate::datashade::{
    datashade_scatter as datashade_scatter_impl,
    datashade_scatter_with_options_json as datashade_scatter_opts_impl,
};
use crate::engine::PlotatoEngine;
use crate::{
    WasmError, orbit_3d_svg_json, render_embed_html_json, render_interactive_html_json,
    render_svg_json, solve_layout_from_json,
};
use js_sys::Function;
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[inline]
fn to_js_err(err: WasmError) -> JsValue {
    JsValue::from_str(&err.to_string())
}

#[inline]
fn to_json_js<T: Serialize>(value: &T) -> Result<String, JsValue> {
    serde_json::to_string(value).map_err(|e| JsValue::from_str(&e.to_string()))
}

fn invoke_callback<T: Serialize>(cb: &Option<Function>, payload: &T) {
    let Some(func) = cb.as_ref() else {
        return;
    };
    let Ok(json_str) = serde_json::to_string(payload) else {
        return;
    };
    let arg = js_sys::JSON::parse(&json_str).unwrap_or_else(|_| JsValue::from_str(&json_str));
    let _ = func.call1(&JsValue::NULL, &arg);
}

/// Stateful client-side Plotato figure handle backed by Plotato's pure-Rust CPU/SVG engine.
#[wasm_bindgen]
pub struct PlotatoFigure {
    engine: PlotatoEngine,
    on_brush_cb: Option<Function>,
    on_hover_cb: Option<Function>,
    on_click_cb: Option<Function>,
    on_viewport_cb: Option<Function>,
    on_control_cb: Option<Function>,
}

#[wasm_bindgen]
impl PlotatoFigure {
    /// Construct a new interactive figure from a JSON-serialized `FigureSpec`.
    #[wasm_bindgen(constructor)]
    pub fn new(spec_json: &str) -> Result<PlotatoFigure, JsValue> {
        let engine = PlotatoEngine::from_json(spec_json).map_err(to_js_err)?;
        Ok(Self {
            engine,
            on_brush_cb: None,
            on_hover_cb: None,
            on_click_cb: None,
            on_viewport_cb: None,
            on_control_cb: None,
        })
    }

    /// Return the current figure specification as JSON.
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.engine.to_json().map_err(to_js_err)
    }

    /// Return the current solved layout metadata as JSON.
    pub fn layout_json(&self) -> Result<String, JsValue> {
        self.engine.layout_json().map_err(to_js_err)
    }

    /// Render the current figure state to publication SVG.
    pub fn render_svg(&self) -> Result<String, JsValue> {
        self.engine.render_svg().map_err(to_js_err)
    }

    /// Render the current figure state to a self-contained embeddable HTML fragment.
    pub fn render_embed_html(&self) -> Result<String, JsValue> {
        self.engine.render_embed_html().map_err(to_js_err)
    }

    /// Render the current figure state to a standalone interactive HTML5 document.
    pub fn render_interactive_html(&self) -> Result<String, JsValue> {
        self.engine.render_interactive_html().map_err(to_js_err)
    }

    /// Apply an RFC 6902 JSON Patch document atomically and return the re-rendered SVG string.
    pub fn apply_patch(&mut self, patch_json: &str) -> Result<String, JsValue> {
        let update = self.engine.apply_patch(patch_json).map_err(to_js_err)?;
        Ok(update.svg)
    }

    /// Apply an RFC 6902 JSON Patch document atomically and return a JSON `PatchUpdate` object.
    pub fn apply_patch_detailed(&mut self, patch_json: &str) -> Result<String, JsValue> {
        let update = self.engine.apply_patch(patch_json).map_err(to_js_err)?;
        to_json_js(&update)
    }

    /// Update a declarative interactive control value via `ReactiveRuntime`, optionally chaining
    /// into a smooth keyframe transition when `transition_ms > 0`, and fire `onControl`.
    pub fn set_control_value(
        &mut self,
        control_id: &str,
        value_json: &str,
        transition_ms: Option<f64>,
        easing: Option<String>,
    ) -> Result<String, JsValue> {
        let update = self
            .engine
            .set_control_value(control_id, value_json, transition_ms, easing.as_deref())
            .map_err(to_js_err)?;
        invoke_callback(&self.on_control_cb, &update);
        to_json_js(&update)
    }

    /// Return the current declarative interactive control values as a JSON object.
    pub fn get_control_state(&self) -> Result<String, JsValue> {
        let state = self.engine.get_control_state();
        to_json_js(&state)
    }

    /// Begin a smooth keyframe transition to a target `FigureSpec` JSON document.
    pub fn begin_transition_spec(
        &mut self,
        target_spec_json: &str,
        duration_ms: f64,
        easing: &str,
    ) -> Result<(), JsValue> {
        self.engine
            .begin_transition_spec(target_spec_json, duration_ms, easing)
            .map_err(to_js_err)
    }

    /// Begin a smooth keyframe transition to the state produced by an RFC 6902 JSON Patch.
    pub fn begin_transition_patch(
        &mut self,
        patch_json: &str,
        duration_ms: f64,
        easing: &str,
    ) -> Result<(), JsValue> {
        self.engine
            .begin_transition_patch(patch_json, duration_ms, easing)
            .map_err(to_js_err)
    }

    /// Advance the active transition to `elapsed_ms` and return JSON `TransitionFrame`.
    pub fn step_transition(&mut self, elapsed_ms: f64) -> Result<String, JsValue> {
        let frame = self.engine.step_transition(elapsed_ms).map_err(to_js_err)?;
        to_json_js(&frame)
    }

    /// Cancel any currently active keyframe transition.
    pub fn cancel_transition(&mut self) {
        self.engine.cancel_transition();
    }

    /// Return whether a keyframe transition is currently active.
    pub fn is_transitioning(&self) -> bool {
        self.engine.is_transitioning()
    }

    /// Invert SVG screen coordinates `(px, py)` on `axes_id` to data coordinates JSON `[x, y] | null`.
    pub fn screen_to_data(&self, axes_id: usize, px: f64, py: f64) -> Result<String, JsValue> {
        let res = self.engine.screen_to_data(axes_id, px, py);
        to_json_js(&res)
    }

    /// Project data coordinates `(x, y)` on `axes_id` to SVG screen coordinates JSON `[px, py] | null`.
    pub fn data_to_screen(&self, axes_id: usize, x: f64, y: f64) -> Result<String, JsValue> {
        let res = self.engine.data_to_screen(axes_id, x, y);
        to_json_js(&res)
    }

    /// Nearest-mark geometric hit-test returning JSON `MarkHit | null`.
    pub fn hit_test_mark(
        &self,
        px: f64,
        py: f64,
        radius_px: Option<f64>,
    ) -> Result<String, JsValue> {
        let res = self.engine.hit_test_mark(px, py, radius_px);
        to_json_js(&res)
    }

    /// Hit-test a pointer position `(x, y)` in SVG point coordinates, returning JSON `HitTestResult | null`.
    pub fn hit_test(&self, x: f64, y: f64) -> Result<String, JsValue> {
        let res = self.engine.hit_test(x, y, None);
        to_json_js(&res)
    }

    /// Hit-test a pointer position `(x, y)` with a custom snap radius in SVG points.
    pub fn hit_test_with_radius(
        &self,
        x: f64,
        y: f64,
        max_dist_pt: f64,
    ) -> Result<String, JsValue> {
        let res = self.engine.hit_test(x, y, Some(max_dist_pt));
        to_json_js(&res)
    }

    /// Hit-test `(x, y)` and fire the registered `onHover` callback if present.
    pub fn hover(&self, x: f64, y: f64) -> Result<String, JsValue> {
        let res = self.engine.hit_test(x, y, None);
        invoke_callback(&self.on_hover_cb, &res);
        to_json_js(&res)
    }

    /// Hit-test `(x, y)` and fire the registered `onClick` callback if present.
    pub fn click(&self, x: f64, y: f64) -> Result<String, JsValue> {
        let res = self.engine.hit_test(x, y, None);
        invoke_callback(&self.on_click_cb, &res);
        to_json_js(&res)
    }

    /// Perform rectangular brush selection in SVG point coordinates and fire `onBrush`.
    pub fn select_box(&mut self, x0: f64, y0: f64, x1: f64, y1: f64) -> Result<String, JsValue> {
        let sel = self.engine.select_box(x0, y0, x1, y1);
        invoke_callback(&self.on_brush_cb, &sel);
        to_json_js(&sel)
    }

    /// Perform rectangular brush selection in data coordinates on `axes_id` and fire `onBrush`.
    pub fn select_box_data(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
    ) -> Result<String, JsValue> {
        let sel = self
            .engine
            .select_box_data(axes_id, xmin, xmax, ymin, ymax)
            .map_err(to_js_err)?;
        invoke_callback(&self.on_brush_cb, &sel);
        to_json_js(&sel)
    }

    /// Clear active brush selection and fire `onBrush`.
    pub fn clear_selection(&mut self) -> Result<String, JsValue> {
        let sel = self.engine.clear_selection();
        invoke_callback(&self.on_brush_cb, &sel);
        to_json_js(&sel)
    }

    /// Enable or disable linked cross-panel brushing.
    pub fn set_linked_brush(&mut self, enabled: bool) {
        self.engine.set_linked_brush(enabled);
    }

    /// Set the data viewport on `axes_id`, re-render SVG, and fire `onViewportChange`.
    pub fn set_viewport(
        &mut self,
        axes_id: usize,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    ) -> Result<String, JsValue> {
        let ev = self
            .engine
            .set_viewport(axes_id, x_min, x_max, y_min, y_max)
            .map_err(to_js_err)?;
        invoke_callback(&self.on_viewport_cb, &ev);
        to_json_js(&ev)
    }

    /// Zoom the viewport of `axes_id` by `factor` around `(cx, cy)` in SVG points and fire `onViewportChange`.
    pub fn zoom(
        &mut self,
        axes_id: usize,
        factor: f64,
        cx: f64,
        cy: f64,
    ) -> Result<String, JsValue> {
        let ev = self
            .engine
            .zoom_viewport(axes_id, factor, cx, cy)
            .map_err(to_js_err)?;
        invoke_callback(&self.on_viewport_cb, &ev);
        to_json_js(&ev)
    }

    /// Pan the viewport of `axes_id` by `(dx, dy)` in SVG points and fire `onViewportChange`.
    pub fn pan(&mut self, axes_id: usize, dx: f64, dy: f64) -> Result<String, JsValue> {
        let ev = self
            .engine
            .pan_viewport(axes_id, dx, dy)
            .map_err(to_js_err)?;
        invoke_callback(&self.on_viewport_cb, &ev);
        to_json_js(&ev)
    }

    /// Reset viewport and 3D camera on `axes_id` (or all axes when `None`) and fire `onViewportChange`.
    pub fn reset_viewport(&mut self, axes_id: Option<usize>) -> Result<String, JsValue> {
        let events = self.engine.reset_viewport(axes_id).map_err(to_js_err)?;
        for ev in &events {
            invoke_callback(&self.on_viewport_cb, ev);
        }
        to_json_js(&events)
    }

    /// Update 3D or Globe3D camera elevation, azimuth, and optional distance on `axes_id`,
    /// fire `onViewportChange`, and return a JSON `Orbit3DEvent` including updated SVG.
    pub fn orbit_3d(
        &mut self,
        axes_id: usize,
        elev_deg: f64,
        azim_deg: f64,
        distance: Option<f64>,
    ) -> Result<String, JsValue> {
        let ev = self
            .engine
            .orbit_3d(axes_id, elev_deg, azim_deg, distance)
            .map_err(to_js_err)?;
        invoke_callback(&self.on_viewport_cb, &ev);
        to_json_js(&ev)
    }

    /// Inverse-project an SVG coordinate on a Geo axes to JSON `{ lon, lat } | null`.
    pub fn unproject_geo(&self, axes_id: usize, x: f64, y: f64) -> Result<String, JsValue> {
        let coord = self
            .engine
            .unproject_geo(axes_id, x, y)
            .map_err(to_js_err)?;
        to_json_js(&coord)
    }

    /// Compute Taylor diagram `{ std, corr, theta_deg, rmsd? } | null` at an SVG coordinate.
    pub fn taylor_readout(&self, axes_id: usize, x: f64, y: f64) -> Result<String, JsValue> {
        let readout = self
            .engine
            .taylor_readout(axes_id, x, y)
            .map_err(to_js_err)?;
        to_json_js(&readout)
    }

    /// Register or clear the `onBrush` JavaScript callback.
    #[wasm_bindgen(js_name = onBrush)]
    pub fn on_brush(&mut self, callback: Option<Function>) {
        self.on_brush_cb = callback;
    }

    /// Register or clear the `onHover` JavaScript callback.
    #[wasm_bindgen(js_name = onHover)]
    pub fn on_hover(&mut self, callback: Option<Function>) {
        self.on_hover_cb = callback;
    }

    /// Register or clear the `onClick` JavaScript callback.
    #[wasm_bindgen(js_name = onClick)]
    pub fn on_click(&mut self, callback: Option<Function>) {
        self.on_click_cb = callback;
    }

    /// Register or clear the `onViewportChange` JavaScript callback.
    #[wasm_bindgen(js_name = onViewportChange)]
    pub fn on_viewport_change(&mut self, callback: Option<Function>) {
        self.on_viewport_cb = callback;
    }

    /// Register or clear the `onControl` JavaScript callback.
    #[wasm_bindgen(js_name = onControl)]
    pub fn on_control(&mut self, callback: Option<Function>) {
        self.on_control_cb = callback;
    }
}

/// Fast 2D Datashader density binning returning a straight RGBA8 pixel buffer (`width * height * 4`).
#[wasm_bindgen(js_name = datashade_scatter)]
pub fn wasm_datashade_scatter(
    xs: &[f64],
    ys: &[f64],
    width: usize,
    height: usize,
    colormap: &str,
) -> Result<Vec<u8>, JsValue> {
    datashade_scatter_impl(xs, ys, width, height, colormap).map_err(to_js_err)
}

/// Extended Datashader density binning with JSON options, returning an RGBA8 pixel buffer.
#[wasm_bindgen(js_name = datashade_scatter_with_options)]
pub fn wasm_datashade_scatter_with_options(
    xs: &[f64],
    ys: &[f64],
    width: usize,
    height: usize,
    colormap: &str,
    options_json: &str,
) -> Result<Vec<u8>, JsValue> {
    let out = datashade_scatter_opts_impl(xs, ys, width, height, colormap, Some(options_json))
        .map_err(to_js_err)?;
    Ok(out.rgba)
}

/// Create a default JSON-serialized `FigureSpec` with an `nrows` by `ncols` subplot grid.
#[wasm_bindgen(js_name = create_subplots_spec_json)]
pub fn wasm_create_subplots_spec_json(nrows: usize, ncols: usize) -> Result<String, JsValue> {
    crate::create_subplots_spec_json(nrows, ncols).map_err(to_js_err)
}

/// Apply an RFC 6902 JSON Patch document to a JSON `FigureSpec` and render updated SVG.
#[wasm_bindgen]
pub fn apply_patch_svg(spec_json: &str, patch_json: &str) -> Result<String, JsValue> {
    let mut engine = PlotatoEngine::from_json(spec_json).map_err(to_js_err)?;
    let update = engine.apply_patch(patch_json).map_err(to_js_err)?;
    Ok(update.svg)
}

#[wasm_bindgen]
pub fn render_svg_from_json(spec_json: &str) -> Result<String, JsValue> {
    render_svg_json(spec_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn render_interactive_html_from_json(spec_json: &str) -> Result<String, JsValue> {
    render_interactive_html_json(spec_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn render_embed_html_from_json(spec_json: &str) -> Result<String, JsValue> {
    render_embed_html_json(spec_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn solve_layout_json(spec_json: &str) -> Result<String, JsValue> {
    solve_layout_from_json(spec_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn orbit_3d_svg(
    spec_json: &str,
    axes_id: usize,
    elev_deg: f64,
    azim_deg: f64,
) -> Result<String, JsValue> {
    orbit_3d_svg_json(spec_json, axes_id, elev_deg, azim_deg).map_err(to_js_err)
}
