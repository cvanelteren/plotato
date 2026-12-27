//! Publication-grade multi-band satellite RGB compositing and spectral index calculations.
//!
//! Operates directly on pure-Rust [`MultiBandGeoTiff`] rasters (Sentinel-2, Landsat, MODIS,
//! GOES ABI, Meteosat SEVIRI) with zero external C/GDAL dependencies and full
//! `wasm32-unknown-unknown` compatibility:
//! - [`StretchMode`]: `MinMax`, `Percentile { low, high }` (default `2.0..=98.0`),
//!   `LinearRange { min, max }`, and `SigmaClip { n_sigma }`.
//! - [`compose_rgb_rgba8`]: true-color and false-color (e.g. NIR-R-G) 8-bit straight RGBA
//!   compositing with gamma display correction and `nodata -> alpha = 0` masking.
//! - [`compute_ndvi`] & [`compute_normalized_difference`]: normalized difference spectral
//!   indices (NDVI, NDWI, NDSI, NBR) with nodata and zero-denominator safety.

use crate::geotiff::MultiBandGeoTiff;
use serde::{Deserialize, Serialize};

/// Contrast stretch mode mapping raw multi-band reflectance/radiance samples into `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum StretchMode {
    /// Stretch each selected band linearly across its finite non-nodata `[min, max]` range.
    MinMax,
    /// Stretch each selected band linearly across its `[low, high]` percentiles in `0.0..=100.0`
    /// (default `2.0..=98.0`, suppressing bright clouds and dark shadow outliers).
    Percentile { low: f64, high: f64 },
    /// Stretch all selected bands across a fixed physical or DN range `[min, max]`
    /// (e.g. `0.0..=3000.0` for Sentinel-2 L2A `uint16` surface reflectance `0.0..=0.3`,
    /// preserving inter-band color balance).
    LinearRange { min: f64, max: f64 },
    /// Stretch each selected band across `[mean - n_sigma * std, mean + n_sigma * std]`
    /// computed over finite non-nodata samples.
    SigmaClip { n_sigma: f64 },
}

impl Default for StretchMode {
    fn default() -> Self {
        Self::Percentile {
            low: 2.0,
            high: 98.0,
        }
    }
}

impl StretchMode {
    /// Standard remote-sensing 2%--98% linear percentile stretch.
    #[inline]
    pub const fn percentile_2_98() -> Self {
        Self::Percentile {
            low: 2.0,
            high: 98.0,
        }
    }

    /// Standard Sentinel-2 L2A `uint16` reflectance display window (`0.0..=3000.0`, i.e. `0..0.3`).
    #[inline]
    pub const fn sentinel2_reflectance() -> Self {
        Self::LinearRange {
            min: 0.0,
            max: 3_000.0,
        }
    }

    fn validate(&self) -> Result<(), String> {
        match *self {
            Self::MinMax => Ok(()),
            Self::Percentile { low, high } => {
                if !low.is_finite()
                    || !high.is_finite()
                    || !(0.0..=100.0).contains(&low)
                    || !(0.0..=100.0).contains(&high)
                    || low >= high
                {
                    return Err(format!(
                        "invalid Percentile stretch bounds (low={low}, high={high}); expected 0 <= low < high <= 100"
                    ));
                }
                Ok(())
            }
            Self::LinearRange { min, max } => {
                if !min.is_finite() || !max.is_finite() || max <= min {
                    return Err(format!(
                        "invalid LinearRange stretch bounds (min={min}, max={max}); expected finite min < max"
                    ));
                }
                Ok(())
            }
            Self::SigmaClip { n_sigma } => {
                if !n_sigma.is_finite() || n_sigma <= 0.0 {
                    return Err(format!(
                        "invalid SigmaClip n_sigma={n_sigma}; expected finite n_sigma > 0"
                    ));
                }
                Ok(())
            }
        }
    }
}

#[inline]
fn is_nodata(val: f64, nodata: Option<f64>) -> bool {
    if !val.is_finite() {
        return true;
    }
    if let Some(nd) = nodata {
        if nd.is_nan() {
            return false;
        }
        let tol = 1e-12 * nd.abs().max(1.0);
        if (val - nd).abs() <= tol {
            return true;
        }
    }
    false
}

/// Linear-interpolated quantile on a sorted non-empty slice (`p` in `0.0..=100.0`).
#[inline]
fn sorted_percentile(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (p / 100.0) * ((sorted.len() - 1) as f64);
    let lo = (pos.floor() as usize).min(sorted.len() - 1);
    let hi = (pos.ceil() as usize).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute the stretch interval `(lo, hi)` for a single band under `stretch`.
fn band_stretch_bounds(band: &[f64], nodata: Option<f64>, stretch: StretchMode) -> (f64, f64) {
    match stretch {
        StretchMode::LinearRange { min, max } => (min, max),
        StretchMode::MinMax => {
            let mut vmin = f64::INFINITY;
            let mut vmax = f64::NEG_INFINITY;
            for &v in band {
                if !is_nodata(v, nodata) {
                    if v < vmin {
                        vmin = v;
                    }
                    if v > vmax {
                        vmax = v;
                    }
                }
            }
            if vmin.is_finite() && vmax.is_finite() {
                (vmin, vmax)
            } else {
                (0.0, 1.0)
            }
        }
        StretchMode::Percentile { low, high } => {
            let mut valid: Vec<f64> = band
                .iter()
                .copied()
                .filter(|&v| !is_nodata(v, nodata))
                .collect();
            if valid.is_empty() {
                return (0.0, 1.0);
            }
            valid.sort_unstable_by(f64::total_cmp);
            let lo = sorted_percentile(&valid, low);
            let hi = sorted_percentile(&valid, high);
            if hi > lo {
                (lo, hi)
            } else {
                // Fall back to full finite min/max if percentile window collapses on highly peaked data.
                (valid[0], valid[valid.len() - 1])
            }
        }
        StretchMode::SigmaClip { n_sigma } => {
            let mut count = 0usize;
            let mut mean = 0.0_f64;
            let mut m2 = 0.0_f64;
            for &v in band {
                if !is_nodata(v, nodata) {
                    count += 1;
                    let delta = v - mean;
                    mean += delta / (count as f64);
                    let delta2 = v - mean;
                    m2 += delta * delta2;
                }
            }
            if count == 0 {
                return (0.0, 1.0);
            }
            let sigma = (m2 / (count as f64)).sqrt();
            (mean - n_sigma * sigma, mean + n_sigma * sigma)
        }
    }
}

#[inline]
fn stretch_to_u8(val: f64, lo: f64, hi: f64, inv_gamma: f64, apply_gamma: bool) -> u8 {
    let norm = if hi > lo {
        ((val - lo) / (hi - lo)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let corrected = if apply_gamma {
        norm.powf(inv_gamma)
    } else {
        norm
    };
    (corrected * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Apply linear radiometric scaling (`v * scale + offset`) to a band, mapping `nodata` to `f64::NAN`.
///
/// Useful for converting raw digital numbers into physical surface reflectance (e.g. Sentinel-2
/// L2A `scale = 1e-4, offset = 0.0`, or Landsat Collection-2 Level-2 `scale = 0.0000275, offset = -0.2`).
pub fn scale_band_reflectance(
    band: &[f64],
    scale: f64,
    offset: f64,
    nodata: Option<f64>,
) -> Vec<f64> {
    band.iter()
        .map(|&v| {
            if is_nodata(v, nodata) {
                f64::NAN
            } else {
                v * scale + offset
            }
        })
        .collect()
}

/// Compose a 3-band straight RGBA8 image (`width * height * 4` bytes) from a [`MultiBandGeoTiff`].
///
/// - `bands`: 0-based `[red_band, green_band, blue_band]` indices into `raster.bands`
///   (e.g. `[0, 1, 2]` for true-color RGB or `[3, 0, 1]` for NIR/Red/Green false-color CIR).
/// - `stretch`: contrast stretch mode ([`StretchMode::Percentile`], [`StretchMode::MinMax`],
///   [`StretchMode::LinearRange`], or [`StretchMode::SigmaClip`]).
/// - `gamma`: display gamma correction applied as `norm.powf(1.0 / gamma)` (`1.0` = linear,
///   `2.2` = sRGB-style shadow brightening; must be finite and `> 0.0`).
/// - Pixels where any selected band is non-finite or matches `raster.nodata` are encoded as
///   transparent `[0, 0, 0, 0]`, making the output directly compatible with
///   [`crate::reproject_rgba_raster_crs`].
pub fn compose_rgb_rgba8(
    raster: &MultiBandGeoTiff,
    bands: [usize; 3],
    stretch: StretchMode,
    gamma: f64,
) -> Result<Vec<u8>, String> {
    if raster.width == 0 || raster.height == 0 {
        return Err(format!(
            "invalid raster dimensions {}x{}",
            raster.width, raster.height
        ));
    }
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(format!(
            "invalid gamma={gamma}; expected finite gamma > 0.0"
        ));
    }
    stretch.validate()?;

    let n_pixels = raster
        .width
        .checked_mul(raster.height)
        .ok_or_else(|| "raster pixel count overflow".to_string())?;
    for (ch, &b_idx) in bands.iter().enumerate() {
        let Some(plane) = raster.bands.get(b_idx) else {
            return Err(format!(
                "RGB channel {ch} band index {b_idx} out of range (band_count={})",
                raster.bands.len()
            ));
        };
        if plane.len() != n_pixels {
            return Err(format!(
                "band {b_idx} length {} does not match raster size {}x{} ({n_pixels})",
                plane.len(),
                raster.width,
                raster.height
            ));
        }
    }

    let r_band = &raster.bands[bands[0]];
    let g_band = &raster.bands[bands[1]];
    let b_band = &raster.bands[bands[2]];

    let (r_lo, r_hi) = band_stretch_bounds(r_band, raster.nodata, stretch);
    let (g_lo, g_hi) = band_stretch_bounds(g_band, raster.nodata, stretch);
    let (b_lo, b_hi) = band_stretch_bounds(b_band, raster.nodata, stretch);

    let apply_gamma = (gamma - 1.0).abs() > 1e-12;
    let inv_gamma = 1.0 / gamma;

    let mut rgba = vec![0u8; n_pixels * 4];
    for i in 0..n_pixels {
        let rv = r_band[i];
        let gv = g_band[i];
        let bv = b_band[i];
        if is_nodata(rv, raster.nodata)
            || is_nodata(gv, raster.nodata)
            || is_nodata(bv, raster.nodata)
        {
            continue;
        }
        let base = i * 4;
        rgba[base] = stretch_to_u8(rv, r_lo, r_hi, inv_gamma, apply_gamma);
        rgba[base + 1] = stretch_to_u8(gv, g_lo, g_hi, inv_gamma, apply_gamma);
        rgba[base + 2] = stretch_to_u8(bv, b_lo, b_hi, inv_gamma, apply_gamma);
        rgba[base + 3] = 255;
    }

    Ok(rgba)
}

/// Compute a normalized difference spectral index `(band_a - band_b) / (band_a + band_b)`.
///
/// Works for NDVI `(NIR, Red)`, NDWI `(Green, NIR)`, NDSI `(Green, SWIR1)`, and NBR `(NIR, SWIR2)`.
/// Pixels where either input is non-finite, matches `nodata`, or has `|band_a + band_b| <= 1e-12`
/// produce `f64::NAN`.
pub fn compute_normalized_difference(
    band_a: &[f64],
    band_b: &[f64],
    nodata: Option<f64>,
) -> Vec<f64> {
    let n = band_a.len().min(band_b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = band_a[i];
        let b = band_b[i];
        if is_nodata(a, nodata) || is_nodata(b, nodata) {
            out.push(f64::NAN);
            continue;
        }
        let sum = a + b;
        if sum.abs() <= 1e-12 {
            out.push(f64::NAN);
        } else {
            out.push((a - b) / sum);
        }
    }
    out
}

/// Compute Normalized Difference Vegetation Index `NDVI = (NIR - Red) / (NIR + Red)`
/// from a [`MultiBandGeoTiff`] using 0-based `nir_band` and `red_band` indices.
pub fn compute_ndvi(
    raster: &MultiBandGeoTiff,
    nir_band: usize,
    red_band: usize,
) -> Result<Vec<f64>, String> {
    if raster.width == 0 || raster.height == 0 {
        return Err(format!(
            "invalid raster dimensions {}x{}",
            raster.width, raster.height
        ));
    }
    let n_pixels = raster
        .width
        .checked_mul(raster.height)
        .ok_or_else(|| "raster pixel count overflow".to_string())?;
    let Some(nir) = raster.bands.get(nir_band) else {
        return Err(format!(
            "nir_band index {nir_band} out of range (band_count={})",
            raster.bands.len()
        ));
    };
    let Some(red) = raster.bands.get(red_band) else {
        return Err(format!(
            "red_band index {red_band} out of range (band_count={})",
            raster.bands.len()
        ));
    };
    if nir.len() != n_pixels || red.len() != n_pixels {
        return Err(format!(
            "band lengths ({}, {}) do not match raster size {}x{} ({n_pixels})",
            nir.len(),
            red.len(),
            raster.width,
            raster.height
        ));
    }
    Ok(compute_normalized_difference(nir, red, raster.nodata))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crs::InputCrs;
    use crate::geotiff::{read_geotiff_multiband_bytes, tests::build_multiband_test_geotiff};
    use crate::projections::GeoProjection;
    use crate::raster::{GeoRasterExtent, RasterInterp, reproject_rgba_raster_crs};

    fn make_sentinel_u16_geotiff(
        width: usize,
        height: usize,
        compression: u16,
        planar: u16,
        epsg: u16,
        extent: GeoRasterExtent,
    ) -> Vec<u8> {
        let n = width * height;
        let mut r = vec![0u16; n];
        let mut g = vec![0u16; n];
        let mut b = vec![0u16; n];
        let mut nir = vec![0u16; n];

        for row in 0..height {
            for col in 0..width {
                let idx = row * width + col;
                // Mark top-left corner as nodata=0
                if row == 0 && col == 0 {
                    continue;
                }
                // Bright cloud outlier at bottom-right corner
                if row == height - 1 && col == width - 1 {
                    r[idx] = 9500;
                    g[idx] = 9500;
                    b[idx] = 9500;
                    nir[idx] = 9500;
                    continue;
                }
                let fx = (col as f64) / ((width - 1).max(1) as f64);
                let fy = (row as f64) / ((height - 1).max(1) as f64);
                if col < width / 2 {
                    // Dense vegetation: low red, moderate green, high NIR
                    r[idx] = (400.0 + 300.0 * fx) as u16;
                    g[idx] = (900.0 + 400.0 * fy) as u16;
                    b[idx] = (350.0 + 150.0 * fx) as u16;
                    nir[idx] = (4200.0 + 800.0 * fy) as u16;
                } else {
                    // Open water / bare soil: higher red/blue, low NIR
                    r[idx] = (1400.0 + 1000.0 * fx) as u16;
                    g[idx] = (1200.0 + 600.0 * fy) as u16;
                    b[idx] = (1600.0 + 700.0 * fx) as u16;
                    nir[idx] = (300.0 + 200.0 * fy) as u16;
                }
            }
        }

        let raw: Vec<Vec<u8>> = [&r, &g, &b, &nir]
            .iter()
            .map(|band| band.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();
        build_multiband_test_geotiff(
            width,
            height,
            &raw,
            16,
            1,
            planar,
            compression,
            2,
            None,
            false,
            extent,
            epsg,
            Some(0.0),
        )
    }

    #[test]
    fn sentinel2_u16_lzw_and_deflate_rgb_stretch_gamma_nodata_and_ndvi() {
        let w = 16usize;
        let h = 12usize;
        let ext = GeoRasterExtent::new(400_000.0, 480_000.0, 5_600_000.0, 5_660_000.0);

        for (comp, planar) in [(5u16, 1u16), (8u16, 2u16)] {
            let bytes = make_sentinel_u16_geotiff(w, h, comp, planar, 32631, ext);
            let raster = read_geotiff_multiband_bytes(&bytes).unwrap();
            assert_eq!(raster.band_count, 4);
            assert_eq!(raster.nodata, Some(0.0));

            // 1. Default 2..98% percentile true-color composite
            let rgba_pct =
                compose_rgb_rgba8(&raster, [0, 1, 2], StretchMode::default(), 1.0).unwrap();
            assert_eq!(rgba_pct.len(), w * h * 4);
            // Nodata pixel (0,0) must have alpha == 0
            assert_eq!(&rgba_pct[0..4], &[0, 0, 0, 0]);
            // Valid interior pixels must be opaque
            let veg_idx = (h / 2) * w + 2;
            assert_eq!(rgba_pct[veg_idx * 4 + 3], 255);
            // Cloud outlier at bottom-right saturates to 255 under 2..98% percentile stretch
            let cloud_idx = h * w - 1;
            assert_eq!(
                &rgba_pct[cloud_idx * 4..cloud_idx * 4 + 4],
                &[255, 255, 255, 255]
            );

            // 2. Gamma 2.2 brightens midtones relative to gamma 1.0
            let rgba_lin = compose_rgb_rgba8(
                &raster,
                [0, 1, 2],
                StretchMode::sentinel2_reflectance(),
                1.0,
            )
            .unwrap();
            let rgba_g22 = compose_rgb_rgba8(
                &raster,
                [0, 1, 2],
                StretchMode::sentinel2_reflectance(),
                2.2,
            )
            .unwrap();
            assert!(
                rgba_g22[veg_idx * 4 + 1] > rgba_lin[veg_idx * 4 + 1],
                "gamma 2.2 should brighten midtone green channel ({} vs {})",
                rgba_g22[veg_idx * 4 + 1],
                rgba_lin[veg_idx * 4 + 1]
            );

            // 3. False-color CIR composite [NIR=3, Red=0, Green=1] makes vegetation strongly red
            let rgba_cir = compose_rgb_rgba8(
                &raster,
                [3, 0, 1],
                StretchMode::LinearRange {
                    min: 0.0,
                    max: 6000.0,
                },
                1.0,
            )
            .unwrap();
            assert!(
                rgba_cir[veg_idx * 4] > rgba_cir[veg_idx * 4 + 1] + 100,
                "CIR vegetation pixel should have R (NIR) >> G (Red): {:?}",
                &rgba_cir[veg_idx * 4..veg_idx * 4 + 4]
            );

            // 4. MinMax and SigmaClip modes succeed cleanly
            let rgba_mm = compose_rgb_rgba8(&raster, [0, 1, 2], StretchMode::MinMax, 1.0).unwrap();
            let rgba_sc = compose_rgb_rgba8(
                &raster,
                [0, 1, 2],
                StretchMode::SigmaClip { n_sigma: 2.0 },
                1.0,
            )
            .unwrap();
            assert_eq!(rgba_mm[0..4], [0, 0, 0, 0]);
            assert_eq!(rgba_sc[0..4], [0, 0, 0, 0]);
            assert_eq!(rgba_mm[veg_idx * 4 + 3], 255);
            assert_eq!(rgba_sc[veg_idx * 4 + 3], 255);

            // 5. NDVI computation: vegetation > 0.65, water/bare < -0.5, nodata -> NaN
            let ndvi = compute_ndvi(&raster, 3, 0).unwrap();
            assert_eq!(ndvi.len(), w * h);
            assert!(ndvi[0].is_nan(), "nodata pixel must produce NaN NDVI");
            assert!(
                ndvi[veg_idx] > 0.65,
                "vegetation NDVI expected > 0.65, got {}",
                ndvi[veg_idx]
            );
            let water_idx = (h / 2) * w + (w - 3);
            assert!(
                ndvi[water_idx] < -0.5,
                "water/soil NDVI expected < -0.5, got {}",
                ndvi[water_idx]
            );
        }
    }

    #[test]
    fn f32_deflate_predictor3_spectral_indices_and_validation_errors() {
        let w = 4usize;
        let h = 2usize;
        let n = w * h;
        let nir = vec![0.8_f32, 0.1, 0.0, 0.5, -9999.0, 0.6, 0.2, 0.9];
        let red = vec![0.1_f32, 0.3, 0.0, 0.5, 0.2, 0.1, 0.2, 0.1];
        let green = vec![0.2_f32, 0.4, 0.0, 0.5, 0.2, 0.3, 0.2, 0.2];
        let swir = vec![0.1_f32, 0.05, 0.0, 0.5, 0.2, 0.4, 0.8, 0.05];

        let raw: Vec<Vec<u8>> = [&red, &green, &nir, &swir]
            .iter()
            .map(|b| b.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();
        let bytes = build_multiband_test_geotiff(
            w,
            h,
            &raw,
            32,
            3,
            1,
            8,
            3,
            None,
            false,
            GeoRasterExtent::new(-10.0, 10.0, 40.0, 50.0),
            4326,
            Some(-9999.0),
        );
        let raster = read_geotiff_multiband_bytes(&bytes).unwrap();
        assert_eq!(raster.band_count, 4);

        // NDVI (band 2 = NIR, band 0 = Red)
        let ndvi = compute_ndvi(&raster, 2, 0).unwrap();
        assert_eq!(ndvi.len(), n);
        assert!((ndvi[0] - (0.7 / 0.9)).abs() < 1e-6);
        assert!((ndvi[1] - (-0.2 / 0.4)).abs() < 1e-6);
        assert!(ndvi[2].is_nan(), "0 + 0 denominator must produce NaN");
        assert!((ndvi[3] - 0.0).abs() < 1e-12);
        assert!(ndvi[4].is_nan(), "nodata must produce NaN");

        // NDWI = (Green - NIR) / (Green + NIR) via compute_normalized_difference
        let ndwi = compute_normalized_difference(&raster.bands[1], &raster.bands[2], raster.nodata);
        assert!((ndwi[1] - (0.3 / 0.5)).abs() < 1e-6);
        assert!(ndwi[4].is_nan());

        // scale_band_reflectance
        let scaled = scale_band_reflectance(&[0.0, 1000.0, 2500.0], 1e-4, 0.0, Some(0.0));
        assert!(scaled[0].is_nan());
        assert!((scaled[1] - 0.1).abs() < 1e-12);
        assert!((scaled[2] - 0.25).abs() < 1e-12);

        // Validation error checks
        assert!(compose_rgb_rgba8(&raster, [0, 1, 9], StretchMode::MinMax, 1.0).is_err());
        assert!(compose_rgb_rgba8(&raster, [0, 1, 2], StretchMode::MinMax, 0.0).is_err());
        assert!(compose_rgb_rgba8(&raster, [0, 1, 2], StretchMode::MinMax, f64::NAN).is_err());
        assert!(
            compose_rgb_rgba8(
                &raster,
                [0, 1, 2],
                StretchMode::Percentile {
                    low: 90.0,
                    high: 10.0
                },
                1.0
            )
            .is_err()
        );
        assert!(
            compose_rgb_rgba8(
                &raster,
                [0, 1, 2],
                StretchMode::LinearRange { min: 5.0, max: 5.0 },
                1.0
            )
            .is_err()
        );
        assert!(
            compose_rgb_rgba8(
                &raster,
                [0, 1, 2],
                StretchMode::SigmaClip { n_sigma: -1.0 },
                1.0
            )
            .is_err()
        );
        assert!(compute_ndvi(&raster, 10, 0).is_err());
    }

    #[test]
    fn reprojects_satellite_rgb_from_ease_grid2_goes_and_euro_cordex() {
        let w = 24usize;
        let h = 24usize;

        // 1. EASE-Grid 2.0 North (EPSG:6931) 4-band uint16 GeoTIFF -> RGB -> NorthPolarStereo
        let ease_ext = GeoRasterExtent::new(-3_500_000.0, 3_500_000.0, -3_500_000.0, 3_500_000.0);
        let ease_bytes = make_sentinel_u16_geotiff(w, h, 8, 2, 6931, ease_ext);
        let ease_mb = read_geotiff_multiband_bytes(&ease_bytes).unwrap();
        assert_eq!(ease_mb.source_crs, Some(InputCrs::EaseGrid2North));
        let ease_rgba =
            compose_rgb_rgba8(&ease_mb, [0, 1, 2], StretchMode::percentile_2_98(), 1.8).unwrap();
        let ease_reproj = reproject_rgba_raster_crs(
            &ease_rgba,
            h,
            w,
            ease_mb.extent,
            ease_mb.source_crs.unwrap(),
            ease_mb.affine,
            &GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            40,
            40,
            None,
            None,
            0.0,
            Some(55.0),
            RasterInterp::Bilinear,
        );
        let ease_valid = ease_reproj.valid_mask.iter().filter(|&&v| v).count();
        assert!(
            ease_valid > 400,
            "EASE-Grid 2.0 North reprojection should fill Arctic cap (got {ease_valid} valid px)"
        );

        // 2. GOES-16 East full-disk-style 4-band composite -> PlateCarree
        let goes_ext = GeoRasterExtent::new(-5_434_894.0, 5_434_894.0, -5_434_894.0, 5_434_894.0);
        let goes_bytes = make_sentinel_u16_geotiff(w, h, 5, 1, 4326, goes_ext);
        let goes_mb = read_geotiff_multiband_bytes(&goes_bytes).unwrap();
        let goes_rgba =
            compose_rgb_rgba8(&goes_mb, [0, 1, 2], StretchMode::default(), 1.0).unwrap();
        let goes_reproj = reproject_rgba_raster_crs(
            &goes_rgba,
            h,
            w,
            goes_ext,
            InputCrs::GOES_EAST,
            None,
            &GeoProjection::PlateCarree,
            72,
            36,
            None,
            None,
            0.0,
            None,
            RasterInterp::Bilinear,
        );
        let goes_valid = goes_reproj.valid_mask.iter().filter(|&&v| v).count();
        assert!(
            goes_valid > 300 && goes_valid < 72 * 36,
            "GOES-16 East reprojection should fill Americas hemisphere and mask far side (got {goes_valid})"
        );
        // Far hemisphere pixel (lon ~ +105E, lat ~ 0) must remain unmapped / transparent
        let far_col = ((105.0 + 180.0) / 360.0 * 72.0) as usize;
        let far_row = 18usize;
        assert!(
            !goes_reproj.valid_mask[far_row * 72 + far_col],
            "GOES-16 East far hemisphere must be masked"
        );

        // 3. EURO-CORDEX rotated-pole composite -> PlateCarree over Europe
        let euro_ext = GeoRasterExtent::new(-28.0, 18.0, -23.0, 22.0);
        let euro_bytes = make_sentinel_u16_geotiff(w, h, 8, 1, 4326, euro_ext);
        let euro_mb = read_geotiff_multiband_bytes(&euro_bytes).unwrap();
        let euro_rgba =
            compose_rgb_rgba8(&euro_mb, [3, 0, 1], StretchMode::default(), 1.2).unwrap();
        let euro_reproj = reproject_rgba_raster_crs(
            &euro_rgba,
            h,
            w,
            euro_ext,
            InputCrs::EURO_CORDEX,
            None,
            &GeoProjection::PlateCarree,
            40,
            30,
            Some((-15.0, 35.0)),
            Some((35.0, 68.0)),
            0.0,
            None,
            RasterInterp::Bilinear,
        );
        let euro_valid = euro_reproj.valid_mask.iter().filter(|&&v| v).count();
        assert!(
            euro_valid > 600,
            "EURO-CORDEX reprojection should cover European domain (got {euro_valid} valid px)"
        );
    }
}
