//! Sequence alphabets, symbol colors, and sequence logos.

use super::*;

// ===========================================================================
// 5. Sequence Logo (Shannon Information Content + Vector Polygonal Glyphs)
// ===========================================================================

/// Standard DNA alphabet (`A, C, G, T`).
pub const DNA_ALPHABET: [char; 4] = ['A', 'C', 'G', 'T'];

/// Standard RNA alphabet (`A, C, G, U`).
pub const RNA_ALPHABET: [char; 4] = ['A', 'C', 'G', 'U'];

/// Standard 20-letter IUPAC protein amino-acid alphabet.
pub const PROTEIN_ALPHABET: [char; 20] = [
    'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W',
    'Y',
];

/// Sequence alphabet determining $K$ and maximum Shannon information $\log_2(K)$ bits.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SeqAlphabet {
    #[default]
    Dna,
    Rna,
    Protein,
    Custom(Vec<char>),
}

impl SeqAlphabet {
    /// Ordered symbols in this alphabet.
    pub fn symbols(&self) -> &[char] {
        match self {
            Self::Dna => &DNA_ALPHABET,
            Self::Rna => &RNA_ALPHABET,
            Self::Protein => &PROTEIN_ALPHABET,
            Self::Custom(v) => v.as_slice(),
        }
    }

    /// Alphabet cardinality $K$.
    pub fn len(&self) -> usize {
        self.symbols().len()
    }

    /// Returns `true` if the alphabet has zero symbols.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Theoretical maximum Shannon information $\log_2(K)$ in bits.
    pub fn max_bits(&self) -> f64 {
        let k = self.len();
        if k <= 1 { 0.0 } else { (k as f64).log2() }
    }
}

/// Standard biological color for a nucleotide or amino-acid symbol.
///
/// - **DNA / RNA**: `A` green, `C` blue, `G` amber, `T`/`U` red.
/// - **Protein chemistry palette**:
///   - Polar neutral (`G, S, T, Y, C`): green
///   - Amide (`Q, N`): purple
///   - Basic / positive (`K, R, H`): blue
///   - Acidic / negative (`D, E`): red
///   - Hydrophobic / nonpolar (`A, V, L, I, P, W, F, M`): charcoal (light) / slate-white (dark)
pub fn bio_symbol_color(ch: char, alphabet: &SeqAlphabet, dark: bool) -> Color {
    let up = ch.to_ascii_uppercase();
    match alphabet {
        SeqAlphabet::Protein => match up {
            'G' | 'S' | 'T' | 'Y' | 'C' => Color::from_srgb_u8(0x10, 0x96, 0x48),
            'Q' | 'N' => Color::from_srgb_u8(0x7b, 0x2c, 0xbf),
            'K' | 'R' | 'H' => Color::from_srgb_u8(0x25, 0x5c, 0x99),
            'D' | 'E' => Color::from_srgb_u8(0xd6, 0x28, 0x39),
            'A' | 'V' | 'L' | 'I' | 'P' | 'W' | 'F' | 'M' => {
                pick_rgb(dark, [0xdc, 0xe3, 0xec], [0x22, 0x26, 0x2c])
            }
            _ => Color::from_srgb_u8(0x64, 0x74, 0x8b),
        },
        SeqAlphabet::Dna | SeqAlphabet::Rna | SeqAlphabet::Custom(_) => match up {
            'A' => Color::from_srgb_u8(0x10, 0x96, 0x48),
            'C' => Color::from_srgb_u8(0x25, 0x5c, 0x99),
            'G' => Color::from_srgb_u8(0xf2, 0xa9, 0x1d),
            'T' | 'U' => Color::from_srgb_u8(0xd6, 0x28, 0x39),
            _ if matches!(alphabet, SeqAlphabet::Custom(_)) => {
                pick_rgb(dark, [0x7d, 0xd3, 0xfc], [0x33, 0x41, 0x55])
            }
            _ => pick_rgb(dark, [0xcb, 0xd5, 0xe1], [0x47, 0x55, 0x69]),
        },
    }
}

/// Computed probability and stacked bit-height for a single letter in a sequence logo column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeqLogoLetter {
    pub symbol: char,
    pub probability: f64,
    pub height: f64,
}

/// Computed Shannon entropy, information content ($R_i$), and ascending-height stacked letters
/// for a single motif position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeqLogoColumn {
    pub position: i64,
    pub entropy_bits: f64,
    pub information_bits: f64,
    /// Letters sorted in ascending height order (tallest consensus letter on top).
    pub letters: Vec<SeqLogoLetter>,
}

/// Configuration for a Shannon sequence logo ([`compute_seqlogo_heights`], [`apply_seqlogo`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeqLogoConfig {
    /// Alphabet determining $K$ and color palette (default [`SeqAlphabet::Dna`]).
    pub alphabet: SeqAlphabet,
    /// Fractional horizontal width of each letter column in `(0.1, 1.0]` (default `0.86`).
    pub column_width: f64,
    /// Starting sequence position index for x-axis ticks (default `1`).
    pub start_position: i64,
    /// Optional explicit x-tick labels overriding numeric `start_position..`.
    pub position_labels: Option<Vec<String>>,
    /// Optional sequence count $N$ for Schneider small-sample correction $e_n = (K-1)/(2 \ln(2) N)$.
    /// Default `None` uses exact Shannon information $R_i = \log_2(K) - H_i$.
    pub sample_size: Option<usize>,
    /// Minimum letter height in bits required to draw a glyph (default `0.015`).
    pub min_letter_height: f64,
    /// Optional per-symbol color overrides.
    pub custom_colors: Option<HashMap<char, Color>>,
    /// Glyph fill opacity in `[0.0, 1.0]` (default `0.96`).
    pub alpha: f32,
    /// Show subtle horizontal y-grid lines (default `false`).
    pub show_grid: bool,
}

impl Default for SeqLogoConfig {
    fn default() -> Self {
        Self {
            alphabet: SeqAlphabet::Dna,
            column_width: 0.86,
            start_position: 1,
            position_labels: None,
            sample_size: None,
            min_letter_height: 0.015,
            custom_colors: None,
            alpha: 0.96,
            show_grid: false,
        }
    }
}

/// Compute exact Shannon information content $R_i = \log_2(K) - H_i$ (bits) and
/// ascending-height letter stacks from a row-major `(n_positions x K)` position
/// weight or frequency matrix.
pub fn compute_seqlogo_heights(
    pwm: &[f64],
    n_positions: usize,
    cfg: &SeqLogoConfig,
) -> Result<Vec<SeqLogoColumn>, CoreError> {
    if let SeqAlphabet::Custom(ref custom_syms) = cfg.alphabet {
        let mut seen = HashSet::with_capacity(custom_syms.len());
        for &sym in custom_syms {
            if !seen.insert(sym) {
                return Err(CoreError::InvalidSpec(format!(
                    "seqlogo: custom alphabet contains duplicate symbol '{sym}'"
                )));
            }
        }
    }
    let symbols = cfg.alphabet.symbols();
    let k = symbols.len();
    if k < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "seqlogo: alphabet must have at least 2 symbols, got {k}"
        )));
    }
    let expected = n_positions.checked_mul(k).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "seqlogo: matrix dimensions {n_positions}x{k} overflow"
        ))
    })?;
    if pwm.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "seqlogo: pwm length ({}) != n_positions*K ({expected})",
            pwm.len()
        )));
    }

    let max_bits = (k as f64).log2();
    let e_n = match cfg.sample_size {
        Some(0) => {
            return Err(CoreError::InvalidSpec(
                "seqlogo: sample_size must be >= 1 when specified, got 0".to_string(),
            ));
        }
        Some(n) => ((k - 1) as f64) / (2.0 * LN_2 * (n as f64)),
        None => 0.0,
    };

    let mut columns = Vec::with_capacity(n_positions);
    for pos_idx in 0..n_positions {
        let row = &pwm[pos_idx * k..(pos_idx + 1) * k];
        let max_w = row
            .iter()
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .fold(0.0_f64, f64::max);

        let position = cfg.start_position.saturating_add(pos_idx as i64);
        if max_w <= 0.0 {
            columns.push(SeqLogoColumn {
                position,
                entropy_bits: max_bits,
                information_bits: 0.0,
                letters: Vec::new(),
            });
            continue;
        }

        let mut probs = vec![0.0_f64; k];
        let mut sum_scaled = 0.0_f64;
        for (p, &w) in probs.iter_mut().zip(row) {
            if w.is_finite() && w > 0.0 {
                let s = w / max_w;
                *p = s;
                sum_scaled += s;
            }
        }
        let mut entropy = 0.0_f64;
        for p in &mut probs {
            if *p > 0.0 {
                *p /= sum_scaled;
                entropy -= *p * p.log2();
            }
        }
        let entropy = entropy.clamp(0.0, max_bits);
        let info_bits = (max_bits - entropy - e_n).max(0.0);

        let mut letters: Vec<SeqLogoLetter> = symbols
            .iter()
            .zip(&probs)
            .filter_map(|(&sym, &p)| {
                let h = p * info_bits;
                (p > 0.0 && h > 0.0).then_some(SeqLogoLetter {
                    symbol: sym,
                    probability: p,
                    height: h,
                })
            })
            .collect();
        letters.sort_by(|a, b| {
            a.height
                .total_cmp(&b.height)
                .then_with(|| a.symbol.cmp(&b.symbol))
        });

        columns.push(SeqLogoColumn {
            position,
            entropy_bits: entropy,
            information_bits: info_bits,
            letters,
        });
    }

    Ok(columns)
}

#[inline]
fn poly(coords: &[f64]) -> Vec<[f64; 2]> {
    coords.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

#[inline]
fn rect_poly(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

/// Build an elliptical arc ring strip (single simple closed polygon, zero holes).
fn arc_strip_polygon(
    center: [f64; 2],
    outer_r: [f64; 2],
    inner_r: [f64; 2],
    deg_range: [f64; 2],
    steps: usize,
) -> Vec<[f64; 2]> {
    let ([cx, cy], [rx_o, ry_o], [rx_i, ry_i], [d0, d1]) = (center, outer_r, inner_r, deg_range);
    let n = steps.max(4);
    let pt = |i: usize, rx: f64, ry: f64| {
        let rad = (d0 + (i as f64 / n as f64) * (d1 - d0)) * PI / 180.0;
        [
            (cx + rx * rad.cos()).clamp(0.0, 1.0),
            (cy + ry * rad.sin()).clamp(0.0, 1.0),
        ]
    };
    (0..=n)
        .map(|i| pt(i, rx_o, ry_o))
        .chain((0..=n).rev().map(|i| pt(i, rx_i, ry_i)))
        .collect()
}

/// Thicken an open 2D centerline polyline into a single closed ribbon polygon inside `[0, 1]^2`.
fn ribbon_polygon(centerline: &[[f64; 2]], half_wx: f64, half_wy: f64) -> Vec<[f64; 2]> {
    let n = centerline.len();
    if n < 2 {
        return Vec::new();
    }
    let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let prev = centerline[i.saturating_sub(1)];
        let next = centerline[(i + 1).min(n - 1)];
        let (dx, dy) = (next[0] - prev[0], next[1] - prev[1]);
        let len = dx.hypot(dy).max(1e-9);
        let (nx, ny) = (-dy / len, dx / len);
        let [px, py] = centerline[i];
        left.push([
            (px + nx * half_wx).clamp(0.0, 1.0),
            (py + ny * half_wy).clamp(0.0, 1.0),
        ]);
        right.push([
            (px - nx * half_wx).clamp(0.0, 1.0),
            (py - ny * half_wy).clamp(0.0, 1.0),
        ]);
    }
    left.extend(right.into_iter().rev());
    left
}

/// Return one or more simple non-self-intersecting filled polygons in `[0, 1] x [0, 1]`
/// representing a crisp sans-serif uppercase glyph for all 21 DNA/RNA/protein symbols.
pub(super) fn glyph_polygons(ch: char) -> Option<Vec<Vec<[f64; 2]>>> {
    let polys = match ch.to_ascii_uppercase() {
        'A' => vec![
            poly(&[
                0.02, 0.0, 0.23, 0.0, 0.50, 0.78, 0.77, 0.0, 0.98, 0.0, 0.62, 1.0, 0.38, 1.0,
            ]),
            poly(&[0.19, 0.24, 0.81, 0.24, 0.75, 0.40, 0.25, 0.40]),
        ],
        'C' => vec![arc_strip_polygon(
            [0.54, 0.50],
            [0.50, 0.50],
            [0.29, 0.32],
            [38.0, 322.0],
            20,
        )],
        'D' => vec![
            rect_poly(0.04, 0.0, 0.26, 1.0),
            arc_strip_polygon([0.26, 0.50], [0.70, 0.50], [0.48, 0.33], [-90.0, 90.0], 16),
        ],
        'E' => vec![poly(&[
            0.06, 0.0, 0.96, 0.0, 0.96, 0.16, 0.28, 0.16, 0.28, 0.43, 0.86, 0.43, 0.86, 0.59, 0.28,
            0.59, 0.28, 0.84, 0.96, 0.84, 0.96, 1.0, 0.06, 1.0,
        ])],
        'F' => vec![poly(&[
            0.06, 0.0, 0.28, 0.0, 0.28, 0.44, 0.86, 0.44, 0.86, 0.60, 0.28, 0.60, 0.28, 0.84, 0.96,
            0.84, 0.96, 1.0, 0.06, 1.0,
        ])],
        'G' => vec![
            arc_strip_polygon([0.54, 0.50], [0.50, 0.50], [0.29, 0.32], [38.0, 344.0], 22),
            rect_poly(0.52, 0.38, 0.98, 0.54),
            rect_poly(0.77, 0.06, 0.98, 0.54),
        ],
        'H' => vec![poly(&[
            0.04, 0.0, 0.26, 0.0, 0.26, 0.42, 0.74, 0.42, 0.74, 0.0, 0.96, 0.0, 0.96, 1.0, 0.74,
            1.0, 0.74, 0.58, 0.26, 0.58, 0.26, 1.0, 0.04, 1.0,
        ])],
        'I' => vec![poly(&[
            0.14, 0.0, 0.86, 0.0, 0.86, 0.16, 0.61, 0.16, 0.61, 0.84, 0.86, 0.84, 0.86, 1.0, 0.14,
            1.0, 0.14, 0.84, 0.39, 0.84, 0.39, 0.16, 0.14, 0.16,
        ])],
        'K' => vec![
            rect_poly(0.04, 0.0, 0.26, 1.0),
            poly(&[0.24, 0.42, 0.73, 1.0, 0.98, 1.0, 0.43, 0.42]),
            poly(&[0.32, 0.54, 0.51, 0.54, 0.98, 0.0, 0.73, 0.0]),
        ],
        'L' => vec![poly(&[
            0.06, 0.0, 0.96, 0.0, 0.96, 0.17, 0.28, 0.17, 0.28, 1.0, 0.06, 1.0,
        ])],
        'M' => vec![poly(&[
            0.02, 0.0, 0.21, 0.0, 0.21, 0.68, 0.44, 0.18, 0.56, 0.18, 0.79, 0.68, 0.79, 0.0, 0.98,
            0.0, 0.98, 1.0, 0.74, 1.0, 0.50, 0.46, 0.26, 1.0, 0.02, 1.0,
        ])],
        'N' => vec![poly(&[
            0.04, 0.0, 0.25, 0.0, 0.25, 0.66, 0.74, 0.0, 0.96, 0.0, 0.96, 1.0, 0.75, 1.0, 0.75,
            0.34, 0.26, 1.0, 0.04, 1.0,
        ])],
        'P' => vec![
            rect_poly(0.06, 0.0, 0.28, 1.0),
            arc_strip_polygon([0.28, 0.70], [0.66, 0.30], [0.44, 0.15], [-90.0, 90.0], 14),
        ],
        'Q' => vec![
            arc_strip_polygon([0.50, 0.52], [0.46, 0.48], [0.25, 0.31], [90.0, 270.0], 14),
            arc_strip_polygon([0.50, 0.52], [0.46, 0.48], [0.25, 0.31], [-90.0, 90.0], 14),
            poly(&[0.56, 0.26, 0.73, 0.34, 0.98, 0.0, 0.79, 0.0]),
        ],
        'R' => vec![
            rect_poly(0.06, 0.0, 0.28, 1.0),
            arc_strip_polygon([0.28, 0.70], [0.66, 0.30], [0.44, 0.15], [-90.0, 90.0], 14),
            poly(&[0.44, 0.46, 0.65, 0.46, 0.96, 0.0, 0.72, 0.0]),
        ],
        'S' => vec![ribbon_polygon(
            &poly(&[
                0.86, 0.80, 0.72, 0.90, 0.48, 0.92, 0.25, 0.86, 0.16, 0.73, 0.24, 0.59, 0.50, 0.50,
                0.76, 0.41, 0.84, 0.27, 0.74, 0.13, 0.50, 0.08, 0.25, 0.11, 0.12, 0.21,
            ]),
            0.11,
            0.085,
        )],
        'T' => vec![poly(&[
            0.02, 1.0, 0.98, 1.0, 0.98, 0.83, 0.61, 0.83, 0.61, 0.0, 0.39, 0.0, 0.39, 0.83, 0.02,
            0.83,
        ])],
        'U' => {
            let steps = 14usize;
            let arc = |i: usize, rx: f64, ry: f64| {
                let rad = PI + (i as f64) * PI / (steps as f64);
                [0.50 + rx * rad.cos(), 0.36 + ry * rad.sin()]
            };
            let mut pts = vec![[0.04, 1.0], [0.04, 0.36]];
            pts.extend((1..steps).map(|i| arc(i, 0.46, 0.36)));
            pts.extend([[0.96, 0.36], [0.96, 1.0], [0.74, 1.0], [0.74, 0.36]]);
            pts.extend((1..steps).rev().map(|i| arc(i, 0.24, 0.19)));
            pts.extend([[0.26, 0.36], [0.26, 1.0]]);
            vec![pts]
        }
        'V' => vec![poly(&[
            0.02, 1.0, 0.24, 1.0, 0.50, 0.20, 0.76, 1.0, 0.98, 1.0, 0.62, 0.0, 0.38, 0.0,
        ])],
        'W' => vec![poly(&[
            0.01, 1.0, 0.19, 1.0, 0.30, 0.26, 0.43, 0.82, 0.57, 0.82, 0.70, 0.26, 0.81, 1.0, 0.99,
            1.0, 0.79, 0.0, 0.61, 0.0, 0.50, 0.50, 0.39, 0.0, 0.21, 0.0,
        ])],
        'Y' => vec![poly(&[
            0.02, 1.0, 0.26, 1.0, 0.50, 0.56, 0.74, 1.0, 0.98, 1.0, 0.61, 0.42, 0.61, 0.0, 0.39,
            0.0, 0.39, 0.42,
        ])],
        _ => return None,
    };
    Some(polys)
}

/// Emit a publication-grade Shannon information sequence logo into `ax`.
///
/// `pwm` is a row-major flat array of shape `(n_positions, cfg.alphabet.len())` containing
/// raw counts, weights, or probabilities at each motif position. Letters are stacked in
/// ascending height order using crisp vector-polygonal `PatchSpec::Polygon` glyphs
/// (with automatic scaled text fallback for custom non-standard symbols).
pub fn apply_seqlogo(
    ax: &mut AxesSpec,
    pwm: &[f64],
    n_positions: usize,
    cfg: &SeqLogoConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if !cfg.column_width.is_finite() || cfg.column_width <= 0.05 || cfg.column_width > 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "seqlogo: column_width must be in (0.05, 1.0], got {}",
            cfg.column_width
        )));
    }
    require_nonneg_finite("seqlogo", "min_letter_height", cfg.min_letter_height)?;
    require_alpha("seqlogo", "alpha", cfg.alpha)?;

    let columns = compute_seqlogo_heights(pwm, n_positions, cfg)?;
    if columns.is_empty() {
        return Ok(());
    }

    let dark = is_dark_theme(theme);
    let half_w = 0.5 * cfg.column_width;
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let max_bits = cfg.alphabet.max_bits().max(1.0);

    let mut xticks = Vec::with_capacity(n_positions);
    let mut xticklabels = Vec::with_capacity(n_positions);

    for (idx, col) in columns.iter().enumerate() {
        let cx = col.position as f64;
        xticks.push(cx);
        xticklabels.push(
            cfg.position_labels
                .as_ref()
                .and_then(|v| v.get(idx))
                .cloned()
                .unwrap_or_else(|| col.position.to_string()),
        );

        let (x0, dx) = (cx - half_w, cfg.column_width);
        let mut y_cursor = 0.0_f64;
        for letter in &col.letters {
            let y0 = y_cursor;
            let y1 = y_cursor + letter.height;
            y_cursor = y1;
            if letter.height < cfg.min_letter_height {
                continue;
            }

            let color = cfg
                .custom_colors
                .as_ref()
                .and_then(|map| {
                    map.get(&letter.symbol)
                        .or_else(|| map.get(&letter.symbol.to_ascii_uppercase()))
                })
                .copied()
                .unwrap_or_else(|| bio_symbol_color(letter.symbol, &cfg.alphabet, dark));

            if let Some(polys) = glyph_polygons(letter.symbol) {
                let dy = y1 - y0;
                for poly in polys {
                    ax.patches.push(PatchSpec::Polygon {
                        points: poly
                            .into_iter()
                            .map(|[u, v]| [x0 + u * dx, y0 + v * dy])
                            .collect(),
                        facecolor: color,
                        edgecolor: None,
                        edgewidth: 0.0,
                        alpha,
                        hatch: HatchPattern::None,
                        zorder: None,
                        exclude_from_bounds: false,
                    });
                }
            } else {
                let fs = (6.0 + 18.0 * (letter.height / max_bits)).clamp(6.0, 26.0);
                push_text(
                    ax,
                    letter.symbol.to_string(),
                    (cx, 0.5 * (y0 + y1)),
                    color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Center,
                )
                .font_weight = FontWeight::Bold;
            }
        }
    }

    let first_x = columns[0].position as f64;
    let last_x = columns[columns.len() - 1].position as f64;
    ax.config.xticks = Some(xticks);
    ax.config.xticklabels = Some(xticklabels);
    ax.config.xlim.get_or_insert((first_x - 0.6, last_x + 0.6));
    ax.config.ylim.get_or_insert((0.0, max_bits * 1.05));
    ax.config
        .xlabel
        .get_or_insert_with(|| "Position".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| r"Information ($R_i$, bits)".to_string());
    ax.config.grid_x = Some(false);
    ax.config.grid_y.get_or_insert(cfg.show_grid);
    ax.config
        .spines
        .get_or_insert(spines(true, false, false, true));
    Ok(())
}
