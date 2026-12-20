use plotato_core::{FigureSpec, FormatterSpec, LegendLocation, LocatorSpec, ScaleKind};

use crate::axes::AxesHandle;

/// Chainable broadcasting handle across a group of subplots (all axes, a row, a column, or a slice).
pub struct AxesGroup<'a> {
    pub(crate) spec: &'a mut FigureSpec,
    pub(crate) axes_ids: Vec<usize>,
}

impl<'a> AxesGroup<'a> {
    /// Number of subplots targeted by this group.
    pub fn len(&self) -> usize {
        self.axes_ids.len()
    }

    /// Returns `true` if no subplots matched the selector.
    pub fn is_empty(&self) -> bool {
        self.axes_ids.is_empty()
    }

    /// Apply a custom closure to each subplot handle in this group.
    pub fn each(&mut self, mut f: impl FnMut(&mut AxesHandle<'_>)) -> &mut Self {
        for &axes_id in &self.axes_ids {
            let mut handle = AxesHandle {
                spec: self.spec,
                axes_id,
            };
            f(&mut handle);
        }
        self
    }

    /// Broadcast a subplot title across all subplots in this group.
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        let title = title.into();
        self.each(|ax| {
            ax.title(title.clone());
        })
    }

    /// Broadcast an x-axis label across all subplots in this group.
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        let xlabel = xlabel.into();
        self.each(|ax| {
            ax.xlabel(xlabel.clone());
        })
    }

    /// Broadcast a y-axis label across all subplots in this group.
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        let ylabel = ylabel.into();
        self.each(|ax| {
            ax.ylabel(ylabel.clone());
        })
    }

    /// Broadcast explicit x-axis limits across all subplots in this group.
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.each(|ax| {
            ax.xlim(lo, hi);
        })
    }

    /// Broadcast explicit y-axis limits across all subplots in this group.
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.each(|ax| {
            ax.ylim(lo, hi);
        })
    }

    /// Broadcast an x-axis scale across all subplots in this group.
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.each(|ax| {
            ax.xscale(scale.clone());
        })
    }

    /// Broadcast a y-axis scale across all subplots in this group.
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.each(|ax| {
            ax.yscale(scale.clone());
        })
    }

    /// Broadcast an x-axis tick locator across all subplots in this group.
    pub fn xlocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.each(|ax| {
            ax.xlocator(loc.clone());
        })
    }

    /// Broadcast a y-axis tick locator across all subplots in this group.
    pub fn ylocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.each(|ax| {
            ax.ylocator(loc.clone());
        })
    }

    /// Broadcast an x-axis tick formatter across all subplots in this group.
    pub fn xformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.each(|ax| {
            ax.xformatter(fmt.clone());
        })
    }

    /// Broadcast a y-axis tick formatter across all subplots in this group.
    pub fn yformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.each(|ax| {
            ax.yformatter(fmt.clone());
        })
    }

    /// Broadcast x-axis inversion across all subplots in this group.
    pub fn invert_x(&mut self) -> &mut Self {
        self.each(|ax| {
            ax.invert_x();
        })
    }

    /// Broadcast y-axis inversion across all subplots in this group.
    pub fn invert_y(&mut self) -> &mut Self {
        self.each(|ax| {
            ax.invert_y();
        })
    }

    /// Broadcast explicit spine visibility across all subplots in this group.
    pub fn spines(&mut self, top: bool, right: bool, bottom: bool, left: bool) -> &mut Self {
        self.each(|ax| {
            ax.spines(top, right, bottom, left);
        })
    }

    /// Broadcast a fixed data aspect ratio across all subplots in this group.
    pub fn aspect(&mut self, ratio: f64) -> &mut Self {
        self.each(|ax| {
            ax.aspect(ratio);
        })
    }

    /// Broadcast a `chrono` date/time x-axis tick format across all subplots in this group.
    pub fn xdate_format(&mut self, fmt: impl Into<String>, tz_offset_secs: i32) -> &mut Self {
        let fmt = fmt.into();
        self.each(|ax| {
            ax.xdate_format(fmt.clone(), tz_offset_secs);
        })
    }

    /// Broadcast a horizontal reference line across all subplots in this group.
    pub fn axhline(&mut self, y: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        self.each(|ax| {
            ax.axhline(y, color, linewidth);
        })
    }

    /// Broadcast a vertical reference line across all subplots in this group.
    pub fn axvline(&mut self, x: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        self.each(|ax| {
            ax.axvline(x, color, linewidth);
        })
    }

    /// Broadcast major grid visibility across all subplots in this group.
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        self.each(|ax| {
            ax.grid(visible);
        })
    }

    /// Broadcast an automatic legend across all subplots in this group.
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        self.each(|ax| {
            ax.legend(loc);
        })
    }
}
