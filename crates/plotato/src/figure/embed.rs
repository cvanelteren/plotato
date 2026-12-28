use super::*;

impl Figure {
    /// Render this figure to a standalone interactive HTML5 document.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let html = fig.to_html().unwrap();
    /// assert!(html.contains("<svg"));
    /// ```
    pub fn to_html(&self) -> Result<String, PlotatoError> {
        let layout = self.layout_for_raw()?;
        Ok(plotato_wasm::render_interactive_html_with_layout(
            &self.spec, &layout,
        )?)
    }

    /// Render this figure to a self-contained, collision-free embeddable HTML fragment
    /// (with no `<!doctype html>`/`<html>`/`<body>` wrapper) suitable for Jupyter,
    /// Marimo, Quarto, Astro, and multi-figure web pages.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let frag = fig.to_embed_html().unwrap();
    /// assert!(frag.contains("<svg"));
    /// ```
    pub fn to_embed_html(&self) -> Result<String, PlotatoError> {
        let layout = self.layout_for_raw()?;
        Ok(plotato_wasm::render_embed_html_with_layout(
            &self.spec, &layout,
        )?)
    }

    /// Render this figure to an embeddable HTML fragment with explicit options for
    /// omitting/inlining the shared JS runtime and overriding the container background color.
    ///
    /// # Arguments
    /// - `include_js`: Whether to inline the shared interactive JS runtime script.
    /// - `facecolor`: Optional container background [`Color`] override.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let frag = fig.to_embed_html_with_options(false, None).unwrap();
    /// assert!(frag.contains("<svg"));
    /// ```
    pub fn to_embed_html_with_options(
        &self,
        include_js: bool,
        facecolor: Option<Color>,
    ) -> Result<String, PlotatoError> {
        let opts = plotato_wasm::EmbedHtmlOptions {
            include_js,
            facecolor,
            linked_brush: false,
            ..plotato_wasm::EmbedHtmlOptions::default()
        };
        self.to_embed_html_configured(&opts)
    }

    /// Render this figure to an embeddable HTML fragment with full [`plotato_wasm::EmbedHtmlOptions`]
    /// (including `linked_brush` cross-panel selection).
    ///
    /// # Arguments
    /// - `opts`: Full [`plotato_wasm::EmbedHtmlOptions`] configuration.
    ///
    /// # Examples
    /// ```
    /// use plotato::{EmbedHtmlOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let frag = fig.to_embed_html_configured(&EmbedHtmlOptions::default()).unwrap();
    /// assert!(frag.contains("<svg"));
    /// ```
    pub fn to_embed_html_configured(
        &self,
        opts: &plotato_wasm::EmbedHtmlOptions,
    ) -> Result<String, PlotatoError> {
        let layout = self.layout_for_raw()?;
        Ok(plotato_wasm::render_embed_html_with_options_and_layout(
            &self.spec, &layout, opts,
        )?)
    }

    /// Render this figure to a self-contained Typst document with native math typesetting.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let typ = fig.to_typst().unwrap();
    /// assert!(!typ.is_empty());
    /// ```
    pub fn to_typst(&self) -> Result<String, PlotatoError> {
        self.to_typst_with_options(plotato_export_typst::TypstExportOptions::default())
    }

    /// Render this figure to Typst source using explicit [`plotato_export_typst::TypstExportOptions`].
    ///
    /// # Arguments
    /// - `options`: Typst document vs fragment and styling [`plotato_export_typst::TypstExportOptions`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TypstExportOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let typ = fig.to_typst_with_options(TypstExportOptions::default()).unwrap();
    /// assert!(!typ.is_empty());
    /// ```
    pub fn to_typst_with_options(
        &self,
        options: plotato_export_typst::TypstExportOptions,
    ) -> Result<String, PlotatoError> {
        let layout = if options.svg_passthrough {
            self.layout_for_native()?
        } else {
            self.layout_for_raw()?
        };
        Ok(plotato_export_typst::render_typst_with_layout_and_options(
            &self.spec, &layout, options,
        )?)
    }

    /// Render this figure as a Typst SVG passthrough fragment (`standalone = false`) or
    /// standalone Typst document (`standalone = true`), preserving Plotato's vector SVG
    /// text and mathtext metrics verbatim.
    ///
    /// # Arguments
    /// - `standalone`: `true` for a complete `#set page` document, `false` for an inline fragment.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let typ = fig.to_typst_svg_passthrough(false).unwrap();
    /// assert!(!typ.is_empty());
    /// ```
    pub fn to_typst_svg_passthrough(&self, standalone: bool) -> Result<String, PlotatoError> {
        self.to_typst_with_options(plotato_export_typst::TypstExportOptions {
            standalone,
            svg_passthrough: true,
        })
    }

    /// Save this figure to `path`, auto-dispatching on file extension:
    /// `.png`, `.svg`, `.pdf`, `.html`/`.htm`, `.typ`, or `.json`.
    ///
    /// # Arguments
    /// - `path`: Destination file path whose extension selects the output format.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|x| (1.5 * x).sin() * (-0.15 * x).exp()).collect();
    /// fig.axes(0).plot(&t, &y, Some("Response")).xlabel("Time ($t$, s)").ylabel("Amplitude ($A$)");
    /// fig.save("response.svg").unwrap();
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PlotatoError> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        match ext.as_str() {
            "svg" => {
                let svg = self.to_svg()?;
                std::fs::write(path, svg)?;
            }
            "png" => {
                let png = self.to_png(self.spec.dpi)?;
                std::fs::write(path, png)?;
            }
            "pdf" => {
                let pdf = self.to_pdf()?;
                std::fs::write(path, pdf)?;
            }
            "html" | "htm" => {
                let html = self.to_html()?;
                std::fs::write(path, html)?;
            }
            "typ" => {
                let typ = self.to_typst()?;
                std::fs::write(path, typ)?;
            }
            "json" => {
                let json = self.to_json()?;
                std::fs::write(path, json)?;
            }
            other => {
                return Err(PlotatoError::UnsupportedFormat(format!(
                    "`.{other}` for `{}` (expected .png, .svg, .pdf, .html, .typ, or .json)",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

impl Index<usize> for Figure {
    type Output = AxesSpec;

    fn index(&self, idx: usize) -> &Self::Output {
        let id = idx
            .resolve(&self.spec)
            .unwrap_or_else(|err| panic!("{err} (figure has {} axes)", self.spec.axes.len()));
        self.spec
            .axes_ref(id)
            .unwrap_or_else(|| panic!("resolved axes id {id} does not exist"))
    }
}

impl IndexMut<usize> for Figure {
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        self.invalidate_layout_cache();
        let id = idx
            .resolve(&self.spec)
            .unwrap_or_else(|err| panic!("{err} (figure has {} axes)", self.spec.axes.len()));
        self.spec
            .axes_mut(id)
            .unwrap_or_else(|| panic!("resolved axes id {id} does not exist"))
    }
}

impl Index<(usize, usize)> for Figure {
    type Output = AxesSpec;

    fn index(&self, idx: (usize, usize)) -> &Self::Output {
        let id = idx.resolve(&self.spec).unwrap_or_else(|err| {
            panic!(
                "{err} (figure grid is {}x{})",
                self.spec.grid.nrows, self.spec.grid.ncols
            )
        });
        self.spec
            .axes_ref(id)
            .unwrap_or_else(|| panic!("resolved axes id {id} does not exist"))
    }
}

impl IndexMut<(usize, usize)> for Figure {
    fn index_mut(&mut self, idx: (usize, usize)) -> &mut Self::Output {
        self.invalidate_layout_cache();
        let id = idx.resolve(&self.spec).unwrap_or_else(|err| {
            panic!(
                "{err} (figure grid is {}x{})",
                self.spec.grid.nrows, self.spec.grid.ncols
            )
        });
        self.spec
            .axes_mut(id)
            .unwrap_or_else(|| panic!("resolved axes id {id} does not exist"))
    }
}

/// Extension methods turning a [`ComposeNode`] patchwork tree into a composed [`Figure`].
pub trait ComposeNodeExt {
    /// Fallibly compose this patchwork tree using default [`ComposeOptions`].
    fn try_compose(&self) -> Result<Figure, PlotatoError>;

    /// Fallibly compose this patchwork tree with explicit [`ComposeOptions`].
    fn try_compose_with(&self, opts: &ComposeOptions) -> Result<Figure, PlotatoError>;

    /// Compose this patchwork tree using default [`ComposeOptions`], panicking on invalid layout.
    fn compose(&self) -> Figure {
        self.try_compose().unwrap_or_else(|e| {
            panic!("figure composition failed (use `.try_compose()` for fallible handling): {e}")
        })
    }

    /// Compose this patchwork tree with explicit [`ComposeOptions`], panicking on invalid layout.
    fn compose_with(&self, opts: &ComposeOptions) -> Figure {
        self.try_compose_with(opts).unwrap_or_else(|e| {
            panic!(
                "figure composition failed (use `.try_compose_with()` for fallible handling): {e}"
            )
        })
    }
}

impl ComposeNodeExt for ComposeNode {
    fn try_compose(&self) -> Result<Figure, PlotatoError> {
        Figure::try_compose(self, &ComposeOptions::default())
    }

    fn try_compose_with(&self, opts: &ComposeOptions) -> Result<Figure, PlotatoError> {
        Figure::try_compose(self, opts)
    }
}

impl From<Figure> for ComposeNode {
    fn from(fig: Figure) -> Self {
        ComposeNode::Figure(Box::new(fig.spec))
    }
}

impl From<&Figure> for ComposeNode {
    fn from(fig: &Figure) -> Self {
        fig.to_compose_node()
    }
}

// Infallible horizontal (`|`) patchwork tree operators returning `ComposeNode`.
impl BitOr<&Figure> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        self.to_compose_node() | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        ComposeNode::from(self) | ComposeNode::from(rhs)
    }
}

impl BitOr<&Figure> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        ComposeNode::from(self) | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        self.to_compose_node() | ComposeNode::from(rhs)
    }
}

impl BitOr<ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> ComposeNode {
        self.to_compose_node() | rhs
    }
}

impl BitOr<&ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> ComposeNode {
        self.to_compose_node() | rhs.clone()
    }
}

impl BitOr<ComposeNode> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> ComposeNode {
        ComposeNode::from(self) | rhs
    }
}

impl BitOr<&ComposeNode> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> ComposeNode {
        ComposeNode::from(self) | rhs.clone()
    }
}

impl BitOr<&Figure> for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        self | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        self | ComposeNode::from(rhs)
    }
}

impl BitOr<&Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        self.clone() | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        self.clone() | ComposeNode::from(rhs)
    }
}

// Infallible vertical (`/`) patchwork tree operators returning `ComposeNode`.
impl Div<&Figure> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        self.to_compose_node() / rhs.to_compose_node()
    }
}

impl Div<Figure> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        ComposeNode::from(self) / ComposeNode::from(rhs)
    }
}

impl Div<&Figure> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        ComposeNode::from(self) / rhs.to_compose_node()
    }
}

impl Div<Figure> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        self.to_compose_node() / ComposeNode::from(rhs)
    }
}

impl Div<ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> ComposeNode {
        self.to_compose_node() / rhs
    }
}

impl Div<&ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> ComposeNode {
        self.to_compose_node() / rhs.clone()
    }
}

impl Div<ComposeNode> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> ComposeNode {
        ComposeNode::from(self) / rhs
    }
}

impl Div<&ComposeNode> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> ComposeNode {
        ComposeNode::from(self) / rhs.clone()
    }
}

impl Div<&Figure> for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        self / rhs.to_compose_node()
    }
}

impl Div<Figure> for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        self / ComposeNode::from(rhs)
    }
}

impl Div<&Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        self.clone() / rhs.to_compose_node()
    }
}

impl Div<Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        self.clone() / ComposeNode::from(rhs)
    }
}

/// Return the shared zero-dependency JavaScript runtime defining `window.__plotatoInitEmbed`
/// for pages embedding multiple figures with `include_js = false`.
///
/// # Examples
/// ```
/// use plotato::embed_html_runtime_js;
///
/// let js = embed_html_runtime_js();
/// assert!(js.contains("__plotatoInitEmbed"));
/// assert!(js.len() > 100);
/// ```
pub fn embed_html_runtime_js() -> &'static str {
    plotato_wasm::embed_runtime_js()
}
