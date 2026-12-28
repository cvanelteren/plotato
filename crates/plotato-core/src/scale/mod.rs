mod logicle;
#[cfg(test)]
mod tests;
mod transform;

pub(crate) use logicle::{LogicleCoeffs, logicle_coeffs_cached};
pub use transform::{scale_forward, scale_inverse, scale_normalize};

use serde::{Deserialize, Serialize};

fn default_one() -> f64 {
    1.0
}

fn default_85() -> f64 {
    85.0
}

fn default_logicle_t() -> f64 {
    262_144.0
}

fn default_logicle_w() -> f64 {
    0.5
}

fn default_logicle_m() -> f64 {
    4.5
}

fn default_logicle_a() -> f64 {
    0.0
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ScaleKind {
    #[default]
    Linear,
    Log {
        base: f64,
    },
    Symlog {
        linthresh: f64,
        #[serde(default = "default_one")]
        linscale: f64,
        base: f64,
    },
    Categorical(Vec<String>),
    /// Unix timestamp in seconds (UTC).
    DateTime,
    /// Logit scale for open interval `(0, 1)`: `ln(x / (1 - x))`.
    Logit,
    /// Signed power scale: `sign(x) * |x|^gamma` (`gamma > 0`; when `inverse == true`, applies `1 / gamma`).
    Power {
        gamma: f64,
        #[serde(default)]
        inverse: bool,
    },
    /// Monotone inverse scale for `x > 0`: `-1 / x`.
    Inverse,
    /// Sine latitude scale for `lat in [-90, 90]`: `sin(lat_rad)`.
    SineLat,
    /// Mercator latitude scale for `lat in (-thresh, thresh)`: `ln(tan(pi/4 + lat_rad/2))`.
    MercatorLat {
        #[serde(default = "default_85")]
        thresh: f64,
    },
    /// UltraPlot exponential scale: `a^(b * x^c)` (or inverse log when `inverse == true`).
    Exp {
        a: f64,
        b: f64,
        c: f64,
        #[serde(default)]
        inverse: bool,
    },
    /// UltraPlot piecewise linear/stretched cutoff scale (supports `f64::INFINITY` jumps).
    Cutoff {
        thresholds: Vec<f64>,
        scales: Vec<f64>,
    },
    /// Matplotlib/UltraPlot `asinh(x / linear_width)` scale.
    Asinh {
        #[serde(default = "default_one")]
        linear_width: f64,
    },
    /// Parks / Moore / Roederer Logicle biexponential scale for flow cytometry.
    ///
    /// Defaults: `t = 262144.0` (top of scale), `w = 0.5` (linearization width in decades),
    /// `m = 4.5` (asymptotic display decades), `a = 0.0` (additional negative display decades).
    Logicle {
        #[serde(default = "default_logicle_t")]
        t: f64,
        #[serde(default = "default_logicle_w")]
        w: f64,
        #[serde(default = "default_logicle_m")]
        m: f64,
        #[serde(default = "default_logicle_a")]
        a: f64,
    },
}

impl ScaleKind {
    /// Standard Parks / Moore / Roederer Logicle scale (`t = 262144.0, w = 0.5, m = 4.5, a = 0.0`).
    #[inline]
    pub const fn logicle_default() -> Self {
        Self::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        }
    }
}
