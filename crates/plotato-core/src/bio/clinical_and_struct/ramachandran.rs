//! Ramachandran backbone-dihedral classification and plotting.

use super::*;

// ===========================================================================
// 4. Ramachandran Plot (Protein Backbone Torsion Angles)
// ===========================================================================

/// Structural region classification for a backbone $(\phi, \psi)$ torsion pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RamachandranClass {
    /// Core favored conformation ($\alpha_R$, $\beta$, or $\alpha_L$).
    Favored,
    /// Generously allowed structural conformation.
    Allowed,
    /// Sterically disallowed outlier conformation.
    Outlier,
}

/// Optional named residue observation for [`apply_ramachandran`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RamachandranResidue {
    /// Backbone $\phi$ torsion angle in degrees.
    pub phi: f64,
    /// Backbone $\psi$ torsion angle in degrees.
    pub psi: f64,
    /// Optional residue label (rendered for outliers when `label_outliers` is enabled).
    pub label: Option<String>,
}

impl RamachandranResidue {
    /// Create an unlabeled residue observation.
    pub fn new(phi: f64, psi: f64) -> Self {
        Self {
            phi,
            psi,
            label: None,
        }
    }

    /// Attach a residue identifier such as `"ALA 42"`.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

const RAMACHANDRAN_FAVORED: &[&[[f64; 2]]] = &[
    // Right-handed alpha-helix (alpha_R)
    &[
        [-118.0, -52.0],
        [-72.0, -60.0],
        [-48.0, -48.0],
        [-45.0, -25.0],
        [-56.0, -6.0],
        [-82.0, 6.0],
        [-108.0, -4.0],
        [-122.0, -28.0],
    ],
    // Beta-sheet and PPII region (beta)
    &[
        [-168.0, 112.0],
        [-122.0, 102.0],
        [-78.0, 110.0],
        [-56.0, 126.0],
        [-56.0, 158.0],
        [-84.0, 174.0],
        [-134.0, 174.0],
        [-168.0, 158.0],
    ],
    // Left-handed alpha-helix (alpha_L)
    &[
        [44.0, 18.0],
        [64.0, 12.0],
        [78.0, 28.0],
        [76.0, 54.0],
        [58.0, 62.0],
        [42.0, 44.0],
    ],
];

const RAMACHANDRAN_ALLOWED: &[&[[f64; 2]]] = &[
    // Right-handed alpha-helix + bridge allowed envelope
    &[
        [-175.0, -58.0],
        [-110.0, -76.0],
        [-52.0, -70.0],
        [-30.0, -46.0],
        [-28.0, -10.0],
        [-45.0, 24.0],
        [-75.0, 48.0],
        [-118.0, 52.0],
        [-162.0, 32.0],
        [-178.0, -12.0],
    ],
    // Beta-sheet + PPII allowed envelope (upper-left)
    &[
        [-180.0, 86.0],
        [-135.0, 74.0],
        [-72.0, 82.0],
        [-42.0, 106.0],
        [-38.0, 162.0],
        [-64.0, 180.0],
        [-180.0, 180.0],
    ],
    // Toroidal wrap-around beta continuation at bottom-left
    &[
        [-180.0, -180.0],
        [-65.0, -180.0],
        [-78.0, -162.0],
        [-145.0, -158.0],
        [-180.0, -162.0],
    ],
    // Left-handed alpha-helix allowed envelope
    &[
        [28.0, -12.0],
        [62.0, -18.0],
        [96.0, 6.0],
        [104.0, 54.0],
        [82.0, 82.0],
        [44.0, 82.0],
        [26.0, 46.0],
    ],
];

/// Built-in Lovell/Top500-inspired favored Ramachandran polygons:
/// 1. Right-handed $\alpha$-helix ($\alpha_R$)
/// 2. Extended $\beta$-sheet and polyproline II ($\beta$)
/// 3. Left-handed $\alpha$-helix ($\alpha_L$)
pub fn ramachandran_favored_regions() -> Vec<Vec<[f64; 2]>> {
    RAMACHANDRAN_FAVORED.iter().map(|p| p.to_vec()).collect()
}

/// Built-in allowed Ramachandran polygons enclosing the favored basins
/// (including the toroidal $\beta$ wrap-around strip at $\psi \in [-180^\circ, -158^\circ]$).
pub fn ramachandran_allowed_regions() -> Vec<Vec<[f64; 2]>> {
    RAMACHANDRAN_ALLOWED.iter().map(|p| p.to_vec()).collect()
}

/// Wrap an angle in degrees into `[-180.0, 180.0]`.
#[inline]
fn wrap_angle_deg(deg: f64) -> f64 {
    if !deg.is_finite() {
        return f64::NAN;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a == -180.0 && deg > 0.0 {
        a = 180.0;
    }
    a
}

/// Classify a single $(\phi, \psi)$ angle pair against the built-in Ramachandran regions.
pub fn classify_ramachandran(phi: f64, psi: f64) -> Option<RamachandranClass> {
    if !phi.is_finite() || !psi.is_finite() {
        return None;
    }
    let pt = [wrap_angle_deg(phi), wrap_angle_deg(psi)];
    if RAMACHANDRAN_FAVORED
        .iter()
        .any(|poly| point_in_polygon(pt, poly))
    {
        Some(RamachandranClass::Favored)
    } else if RAMACHANDRAN_ALLOWED
        .iter()
        .any(|poly| point_in_polygon(pt, poly))
    {
        Some(RamachandranClass::Allowed)
    } else {
        Some(RamachandranClass::Outlier)
    }
}

/// Configuration for [`apply_ramachandran`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RamachandranConfig {
    /// Fill color for favored structural basins (default soft steel blue `#2b6cb0`).
    pub favored_region_color: Option<Color>,
    /// Fill opacity for favored polygons (default `0.36`).
    pub favored_region_alpha: f32,
    /// Fill color for allowed structural envelopes (default soft sky blue `#63b3ed`).
    pub allowed_region_color: Option<Color>,
    /// Fill opacity for allowed polygons (default `0.20`).
    pub allowed_region_alpha: f32,
    /// Marker color for favored residues (default deep navy `#1e3a5f`).
    pub favored_point_color: Option<Color>,
    /// Marker color for allowed residues (default slate teal `#2c7a7b`).
    pub allowed_point_color: Option<Color>,
    /// Marker color for outlier residues (default warm red-orange `#e04f16`).
    pub outlier_point_color: Option<Color>,
    /// Marker size in pt^2 for favored/allowed residues (default `18.0`).
    pub marker_size: f64,
    /// Marker size in pt^2 for outlier residues (default `32.0`).
    pub outlier_marker_size: f64,
    /// Point opacity (default `0.82`).
    pub point_alpha: f32,
    /// Draw $\phi=0^\circ$ and $\psi=0^\circ$ crosshairs (default `true`).
    pub show_crosshairs: bool,
    /// Annotate $\alpha_R$, $\beta$, and $\alpha_L$ basin labels (default `true`).
    pub show_region_labels: bool,
    /// Annotate outlier residue names when provided on [`RamachandranResidue`] (default `true`).
    pub label_outliers: bool,
    /// Attach legend entries for favored, allowed, and outlier populations (default `true`).
    pub show_legend: bool,
    /// Base z-order for residue scatter layers (default `6`).
    pub zorder: Option<i32>,
}

impl Default for RamachandranConfig {
    fn default() -> Self {
        Self {
            favored_region_color: None,
            favored_region_alpha: 0.36,
            allowed_region_color: None,
            allowed_region_alpha: 0.20,
            favored_point_color: None,
            allowed_point_color: None,
            outlier_point_color: None,
            marker_size: 18.0,
            outlier_marker_size: 32.0,
            point_alpha: 0.82,
            show_crosshairs: true,
            show_region_labels: true,
            label_outliers: true,
            show_legend: true,
            zorder: None,
        }
    }
}

/// Summary layout returned by [`apply_ramachandran`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RamachandranLayout {
    pub favored_count: usize,
    pub allowed_count: usize,
    pub outlier_count: usize,
    pub total_valid: usize,
    pub favored_pct: f64,
    pub allowed_pct: f64,
    pub outlier_pct: f64,
    /// Per-input classification (`None` for non-finite inputs).
    pub classifications: Vec<Option<RamachandranClass>>,
}

/// Emit a publication-grade Ramachandran $(\phi, \psi)$ torsion plot into `ax`.
pub fn apply_ramachandran(
    ax: &mut AxesSpec,
    residues: &[RamachandranResidue],
    cfg: &RamachandranConfig,
    theme: &Theme,
) -> Result<RamachandranLayout, CoreError> {
    bio_validate_pos("ramachandran", "marker_size", cfg.marker_size)?;
    bio_validate_pos(
        "ramachandran",
        "outlier_marker_size",
        cfg.outlier_marker_size,
    )?;

    let dark = is_dark_theme(theme);
    let allowed_fill = cfg.allowed_region_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x4a, 0x90, 0xd9),
            Color::from_srgb_u8(0x63, 0xb3, 0xed),
        )
    });
    let favored_fill = cfg.favored_region_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x31, 0x82, 0xce),
            Color::from_srgb_u8(0x2b, 0x6c, 0xb0),
        )
    });
    let favored_pt = cfg.favored_point_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x90, 0xcd, 0xf4),
            Color::from_srgb_u8(0x1e, 0x3a, 0x5f),
        )
    });
    let allowed_pt = cfg.allowed_point_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x4f, 0xd1, 0xc5),
            Color::from_srgb_u8(0x2c, 0x7a, 0x7b),
        )
    });
    let outlier_pt = cfg
        .outlier_point_color
        .unwrap_or_else(|| Color::from_srgb_u8(0xe0, 0x4f, 0x16));

    // 1. Background allowed envelopes then favored core basins.
    for poly in RAMACHANDRAN_ALLOWED {
        push_polygon(
            ax,
            poly.to_vec(),
            allowed_fill,
            Some(allowed_fill.with_alpha(0.55)),
            0.7,
            cfg.allowed_region_alpha.clamp(0.0, 1.0),
        );
    }
    for poly in RAMACHANDRAN_FAVORED {
        push_polygon(
            ax,
            poly.to_vec(),
            favored_fill,
            Some(favored_fill.with_alpha(0.75)),
            0.85,
            cfg.favored_region_alpha.clamp(0.0, 1.0),
        );
    }

    // 2. phi = 0 and psi = 0 crosshairs.
    let z = cfg.zorder.unwrap_or(6);
    let muted = theme_muted_color(theme);
    if cfg.show_crosshairs {
        ax.patches.push(PatchSpec::VLine {
            x: 0.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: muted,
            linewidth: 0.9,
            linestyle: LineStyle::Dashed,
            alpha: 0.65,
            label: None,
            zorder: Some(z - 1),
            dash_pattern: None,
            dash_offset: None,
        });
        bio_push_hline(ax, 0.0, muted, 0.9, LineStyle::Dashed, 0.65, z - 1);
    }

    // 3. Classify residues and scatter by class.
    let (mut fav_x, mut fav_y) = (Vec::new(), Vec::new());
    let (mut all_x, mut all_y) = (Vec::new(), Vec::new());
    let (mut out_x, mut out_y) = (Vec::new(), Vec::new());
    let mut classifications = Vec::with_capacity(residues.len());

    for r in residues {
        let Some(cls) = classify_ramachandran(r.phi, r.psi) else {
            classifications.push(None);
            continue;
        };
        let (phi, psi) = (wrap_angle_deg(r.phi), wrap_angle_deg(r.psi));
        match cls {
            RamachandranClass::Favored => {
                fav_x.push(phi);
                fav_y.push(psi);
            }
            RamachandranClass::Allowed => {
                all_x.push(phi);
                all_y.push(psi);
            }
            RamachandranClass::Outlier => {
                out_x.push(phi);
                out_y.push(psi);
                if cfg.label_outliers
                    && let Some(ref lbl) = r.label
                    && !lbl.trim().is_empty()
                {
                    bio_push_text(
                        ax,
                        lbl.clone(),
                        phi + 4.5,
                        psi + 4.5,
                        outlier_pt,
                        7.4,
                        TextAlign::Left,
                        TextVAlign::Bottom,
                        FontWeight::Medium,
                        0.0,
                    );
                }
            }
        }
        classifications.push(Some(cls));
    }

    let (favored_count, allowed_count, outlier_count) = (fav_x.len(), all_x.len(), out_x.len());
    let total_valid = favored_count + allowed_count + outlier_count;
    let pt_alpha = cfg.point_alpha.clamp(0.0, 1.0);

    if favored_count > 0 {
        bio_push_scatter(
            ax,
            fav_x,
            fav_y,
            cfg.marker_size,
            favored_pt,
            MarkerShape::Circle,
            None,
            0.0,
            pt_alpha,
            cfg.show_legend.then(|| "Favored".to_string()),
            z,
        );
    }
    if allowed_count > 0 {
        bio_push_scatter(
            ax,
            all_x,
            all_y,
            cfg.marker_size,
            allowed_pt,
            MarkerShape::Circle,
            None,
            0.0,
            pt_alpha,
            cfg.show_legend.then(|| "Allowed".to_string()),
            z + 1,
        );
    }
    if outlier_count > 0 {
        let out_edge = if dark { Color::BLACK } else { Color::WHITE };
        bio_push_scatter(
            ax,
            out_x,
            out_y,
            cfg.outlier_marker_size,
            outlier_pt,
            MarkerShape::Diamond,
            Some(out_edge),
            0.85,
            0.96,
            cfg.show_legend.then(|| "Outlier".to_string()),
            z + 2,
        );
    }

    // 4. Optional structural basin labels.
    if cfg.show_region_labels {
        let lbl_col = favored_fill.with_alpha(0.95);
        for &(text, x, y) in &[
            (r"$\beta$", -115.0, 142.0),
            (r"$\alpha_R$", -78.0, -32.0),
            (r"$\alpha_L$", 60.0, 38.0),
        ] {
            bio_push_text(
                ax,
                text.to_string(),
                x,
                y,
                lbl_col,
                10.5,
                TextAlign::Center,
                TextVAlign::Center,
                FontWeight::Bold,
                0.0,
            );
        }
    }

    // 5. Standard [-180, 180]^2 square torsion framing.
    ax.config.xlim = Some((-180.0, 180.0));
    ax.config.ylim = Some((-180.0, 180.0));
    ax.config.aspect = Some(1.0);
    let ticks = vec![-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 180.0];
    ax.config.xticks.get_or_insert_with(|| ticks.clone());
    ax.config.yticks.get_or_insert(ticks);
    ax.config
        .xlabel
        .get_or_insert_with(|| r"Backbone torsion ($\phi$, deg)".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| r"Backbone torsion ($\psi$, deg)".to_string());

    let (favored_pct, allowed_pct, outlier_pct) = if total_valid > 0 {
        let t = total_valid as f64;
        (
            100.0 * (favored_count as f64) / t,
            100.0 * (allowed_count as f64) / t,
            100.0 * (outlier_count as f64) / t,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(RamachandranLayout {
        favored_count,
        allowed_count,
        outlier_count,
        total_valid,
        favored_pct,
        allowed_pct,
        outlier_pct,
        classifications,
    })
}
