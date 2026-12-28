#[allow(unused_imports)]
use super::*;

impl Grammar {
    /// Set the figure super-title (`suptitle`).
    ///
    /// # Arguments
    /// - `title`: Figure title string rendered above the subplot grid.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .title("Reactor Kinetics")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().suptitle.as_deref(), Some("Reactor Kinetics"));
    /// ```
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.inner = self.inner.title(title);
        self
    }

    /// Set the shared horizontal axis label.
    ///
    /// # Arguments
    /// - `label`: X-axis label text (e.g. `"Time ($t$, s)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("c", vec![1.0, 0.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("c"))
    ///     .geom_line()
    ///     .xlabel("Time ($t$, s)")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.xlabel(label);
        self
    }

    /// Set the shared vertical axis label.
    ///
    /// # Arguments
    /// - `label`: Y-axis label text (e.g. `"Concentration ($c$, mM)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("c", vec![1.0, 0.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("c"))
    ///     .geom_line()
    ///     .ylabel("Concentration ($c$, mM)")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.ylabel(label);
        self
    }

    /// Configure the x-axis coordinate scale and optional limits.
    ///
    /// # Arguments
    /// - `scale`: Declarative [`AxisScaleSpec`] for the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, AxisScaleSpec, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("freq", vec![1.0, 10.0, 100.0]).unwrap()
    ///     .with_f64("gain", vec![0.0, -3.0, -20.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("freq").y("gain"))
    ///     .geom_line()
    ///     .scale_x(AxisScaleSpec::Log { base: 10.0 })
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_x(mut self, scale: AxisScaleSpec) -> Self {
        self.inner = self.inner.scale_x(scale);
        self
    }

    /// Configure the y-axis coordinate scale and optional limits.
    ///
    /// # Arguments
    /// - `scale`: Declarative [`AxisScaleSpec`] for the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, AxisScaleSpec, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("counts", vec![10.0, 100.0, 1000.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("counts"))
    ///     .geom_line()
    ///     .scale_y(AxisScaleSpec::Log { base: 10.0 })
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_y(mut self, scale: AxisScaleSpec) -> Self {
        self.inner = self.inner.scale_y(scale);
        self
    }

    /// Configure the discrete or continuous color scale.
    ///
    /// # Arguments
    /// - `scale`: Palette or colormap [`ColorScaleSpec`] applied to the `hue`/`color` aesthetic.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, ColorScaleSpec, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.1, 2.9]).unwrap()
    ///     .with_f64("temp", vec![280.0, 300.0, 320.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").color("temp"))
    ///     .geom_point()
    ///     .scale_color(ColorScaleSpec { palette: Some("Viridis".into()), ..ColorScaleSpec::default() })
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_color(mut self, scale: ColorScaleSpec) -> Self {
        self.inner = self.inner.scale_color(scale);
        self
    }

    /// Set the marker size mapping range in square points.
    ///
    /// # Arguments
    /// - `min_area`: Minimum marker area in square points corresponding to the lowest data value.
    /// - `max_area`: Maximum marker area in square points corresponding to the highest data value.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![1.0, 2.0, 3.0]).unwrap()
    ///     .with_f64("y", vec![2.0, 3.0, 4.5]).unwrap()
    ///     .with_f64("weight", vec![10.0, 40.0, 90.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").size("weight"))
    ///     .geom_point()
    ///     .scale_size_range(12.0, 120.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_size_range(mut self, min_area: f64, max_area: f64) -> Self {
        self.inner = self.inner.scale_size_range(min_area, max_area);
        self
    }

    /// Select a named Plotato publication theme.
    ///
    /// # Arguments
    /// - `name`: Theme preset name (e.g. `"ultraplot"`, `"publication"`, `"nature"`, `"dark"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.5]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .theme("nature")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn theme(mut self, name: impl Into<String>) -> Self {
        self.inner = self.inner.theme(name);
        self
    }

    /// Set explicit figure canvas dimensions in inches.
    ///
    /// # Arguments
    /// - `width_in`: Total figure width in inches.
    /// - `height_in`: Total figure height in inches.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.5]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .size_in(6.5, 4.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.inner = self.inner.size_in(width_in, height_in);
        self
    }

    /// Set explicit raster export resolution in dots per inch.
    ///
    /// # Arguments
    /// - `dpi`: Target dots-per-inch resolution (must be finite and positive).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.5]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .dpi(300.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn dpi(mut self, dpi: f64) -> Self {
        self.inner = self.inner.dpi(dpi);
        self
    }

    /// Set the unified figure legend or colorbar location.
    ///
    /// # Arguments
    /// - `loc`: Placement name (`"right"`, `"bottom"`, `"top"`, `"left"`, etc.).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.0, 1.5, 2.5]).unwrap()
    ///     .with_str("group", vec!["A", "A", "B", "B"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").color("group"))
    ///     .geom_line()
    ///     .legend_loc("bottom")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn legend_loc(mut self, loc: impl Into<String>) -> Self {
        self.inner = self.inner.legend_loc(loc);
        self
    }

    /// Toggle visibility of the unified figure legend or colorbar.
    ///
    /// # Arguments
    /// - `show`: `true` to display the automatic guide, `false` to suppress it.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.0]).unwrap()
    ///     .with_str("group", vec!["A", "B"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").color("group"))
    ///     .geom_point()
    ///     .show_legend(false)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn show_legend(mut self, show: bool) -> Self {
        self.inner = self.inner.show_legend(show);
        self
    }

    /// Enable automatic panel `a`/`b`/`c` labels across faceted subplots.
    ///
    /// # Arguments
    /// - `style`: Label format template (e.g. `"a"`, `"(a)"`, `"A."`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, FacetScales, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.1, 0.7, 1.6]).unwrap()
    ///     .with_str("panel", vec!["P1", "P1", "P2", "P2"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .facet_wrap("panel", Some(2), FacetScales::Fixed)
    ///     .abc("(a)")
    ///     .render()
    ///     .unwrap();
    /// assert!(fig.spec().abc.is_some());
    /// ```
    pub fn abc(mut self, style: impl Into<String>) -> Self {
        self.inner = self.inner.abc(style);
        self
    }

    /// Compile this declarative grammar specification into a native [`FigureSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.2, 1.9]).unwrap();
    /// let spec = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .build_spec()
    ///     .unwrap();
    /// assert_eq!(spec.axes.len(), 1);
    /// ```
    pub fn build_spec(&self) -> Result<FigureSpec, PlotatoError> {
        Ok(self.inner.build_spec()?)
    }

    /// Compile this declarative grammar specification into an ergonomic [`Figure`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.2, 1.9]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn render(&self) -> Result<Figure, PlotatoError> {
        Ok(Figure::from_spec(self.inner.build_spec()?))
    }

    /// Alias for [`Grammar::render`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.2, 1.9]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_point()
    ///     .build()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn build(&self) -> Result<Figure, PlotatoError> {
        self.render()
    }

    /// Compile and render directly to a vector SVG string.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// let svg = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .to_svg()
    ///     .unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        self.render()?.to_svg()
    }

    /// Compile and render directly to vector PDF bytes.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// let pdf = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .to_pdf()
    ///     .unwrap();
    /// assert!(pdf.starts_with(b"%PDF-"));
    /// ```
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        self.render()?.to_pdf()
    }

    /// Compile and render directly to CPU-rasterized PNG bytes.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// let png = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .to_png_cpu(96.0)
    ///     .unwrap();
    /// assert!(png.starts_with(b"\x89PNG"));
    /// ```
    pub fn to_png_cpu(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        self.render()?.to_png_cpu(dpi)
    }

    /// Compile and save directly to disk, inferring the format from the file extension.
    ///
    /// # Arguments
    /// - `path`: Output file path ending in `.svg`, `.pdf`, `.png`, `.tiff`, `.html`, or `.typ`.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .save("kinetics.svg")
    ///     .unwrap();
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PlotatoError> {
        self.render()?.save(path)
    }
}
