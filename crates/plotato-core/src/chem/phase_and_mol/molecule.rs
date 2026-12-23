use super::*;

// ============================================================================
// 2. Pure-Rust 2D Skeletal Molecule Primitive
// ============================================================================

/// Chemical bond order and stereochemical representation for [`Bond2D`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BondOrder {
    /// Standard single covalent bond.
    Single,
    /// Double covalent bond (two parallel lines; ring-inward when endocyclic).
    Double,
    /// Triple covalent bond (three parallel lines).
    Triple,
    /// Aromatic bond (solid perimeter line paired with a dashed parallel inner line).
    Aromatic,
    /// Solid filled stereochemical wedge projecting toward the viewer (`from -> to`).
    Wedge,
    /// Hashed stereochemical dash receding away from the viewer (`from -> to`).
    Dash,
}

impl BondOrder {
    /// Parse a bond order from a human-friendly name or shorthand string.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "single" | "1" | "-" => Ok(Self::Single),
            "double" | "2" | "=" => Ok(Self::Double),
            "triple" | "3" | "#" => Ok(Self::Triple),
            "aromatic" | "ar" | "1.5" | ":" => Ok(Self::Aromatic),
            "wedge" | "up" | "solid_wedge" | "solid-wedge" => Ok(Self::Wedge),
            "dash" | "down" | "hash" | "hashed" | "wedged_dash" | "wedged-dash" => Ok(Self::Dash),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid bond order {other:?}; expected 'single', 'double', 'triple', 'aromatic', 'wedge', or 'dash'"
            ))),
        }
    }
}

/// A 2D atom vertex in a [`Molecule2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom2D {
    /// Element symbol (e.g. `"C"`, `"O"`, `"N"`, `"S"`, `"F"`, `"Cl"`, `"P"`, `"H"`).
    pub element: String,
    /// 2D horizontal coordinate in molecular space (typically Angstroms).
    pub x: f64,
    /// 2D vertical coordinate in molecular space (typically Angstroms).
    pub y: f64,
    /// Optional explicit label override (rendered verbatim when `Some`).
    pub label: Option<String>,
    /// Formal charge (e.g. `+1`, `-1`, `0`).
    pub charge: i8,
    /// Explicit attached hydrogen count rendered next to the element symbol (e.g. `OH`, `CH$_3$`).
    pub explicit_hydrogens: u8,
    /// Optional visibility override (`None` = automatic skeletal convention: hide interior `C`).
    pub show_label: Option<bool>,
}

impl Atom2D {
    /// Construct an atom with element symbol and 2D coordinates.
    pub fn new(element: impl Into<String>, x: f64, y: f64) -> Self {
        Self {
            element: element.into(),
            x,
            y,
            label: None,
            charge: 0,
            explicit_hydrogens: 0,
            show_label: None,
        }
    }

    /// Set an explicit verbatim display label for this atom.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }

    /// Attach explicit hydrogens (e.g. `1` -> `OH`, `3` -> `CH$_3$` / `H$_3$C`).
    pub fn with_hydrogens(mut self, count: u8) -> Self {
        self.explicit_hydrogens = count;
        self
    }

    /// Set the formal atomic charge.
    pub fn with_charge(mut self, charge: i8) -> Self {
        self.charge = charge;
        self
    }

    /// Force-show or force-hide this atom's text label.
    pub fn with_show_label(mut self, show: bool) -> Self {
        self.show_label = Some(show);
        self
    }
}

/// A covalent or stereochemical bond connecting two atom indices in a [`Molecule2D`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Bond2D {
    /// Source atom index (for `Wedge`/`Dash`, this is the narrow stereocenter end).
    pub from: usize,
    /// Target atom index (for `Wedge`/`Dash`, this is the wide substituent end).
    pub to: usize,
    /// Covalent bond order or stereobond style.
    pub order: BondOrder,
}

impl Bond2D {
    /// Construct a bond between `from` and `to` with the given [`BondOrder`].
    pub fn new(from: usize, to: usize, order: BondOrder) -> Self {
        Self { from, to, order }
    }
}

/// A pure-Rust 2D skeletal chemical structure specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Molecule2D {
    pub atoms: Vec<Atom2D>,
    pub bonds: Vec<Bond2D>,
    pub name: Option<String>,
    pub formula: Option<String>,
}

impl Molecule2D {
    /// Construct a molecule from explicit atoms and bonds.
    pub fn new(atoms: Vec<Atom2D>, bonds: Vec<Bond2D>) -> Self {
        Self {
            atoms,
            bonds,
            name: None,
            formula: None,
        }
    }

    /// Attach a display name (e.g. `"Caffeine"`).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        let s = name.into();
        if !s.trim().is_empty() {
            self.name = Some(s);
        }
        self
    }

    /// Attach a chemical formula caption (e.g. `"C$_8$H$_{10}$N$_4$O$_2$"`).
    pub fn with_formula(mut self, formula: impl Into<String>) -> Self {
        let s = formula.into();
        if !s.trim().is_empty() {
            self.formula = Some(s);
        }
        self
    }

    /// Return the finite bounding box `(xmin, xmax, ymin, ymax)` of all atoms, or `None` if empty.
    pub fn bounds(&self) -> Option<(f64, f64, f64, f64)> {
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        let mut any = false;
        for a in &self.atoms {
            if a.x.is_finite() && a.y.is_finite() {
                xmin = xmin.min(a.x);
                xmax = xmax.max(a.x);
                ymin = ymin.min(a.y);
                ymax = ymax.max(a.y);
                any = true;
            }
        }
        any.then_some((xmin, xmax, ymin, ymax))
    }

    /// Built-in preset: Water (`H2O`, bent 104.5 deg geometry).
    pub fn water() -> Self {
        let r = 1.05;
        let half_angle = (104.5_f64 * 0.5).to_radians();
        let dx = r * half_angle.sin();
        let dy = r * half_angle.cos();
        let atoms = vec![
            Atom2D::new("O", 0.0, 0.32),
            Atom2D::new("H", -dx, 0.32 - dy),
            Atom2D::new("H", dx, 0.32 - dy),
        ];
        let bonds = vec![
            Bond2D::new(0, 1, BondOrder::Single),
            Bond2D::new(0, 2, BondOrder::Single),
        ];
        Self::new(atoms, bonds)
            .with_name("Water")
            .with_formula("H$_2$O")
    }

    /// Built-in preset: Benzene (`C6H6`, regular aromatic hexagon).
    pub fn benzene() -> Self {
        let r = 1.40;
        let mut atoms = Vec::with_capacity(6);
        for k in 0..6 {
            let theta = (90.0 - 60.0 * k as f64).to_radians();
            atoms.push(Atom2D::new("C", r * theta.cos(), r * theta.sin()));
        }
        let bonds = (0..6)
            .map(|k| Bond2D::new(k, (k + 1) % 6, BondOrder::Aromatic))
            .collect();
        Self::new(atoms, bonds)
            .with_name("Benzene")
            .with_formula("C$_6$H$_6$")
    }

    /// Built-in preset: Caffeine (`C8H10N4O2`, 1,3,7-trimethylxanthine).
    pub fn caffeine() -> Self {
        let l = 1.40;
        let hex_pt = |deg: f64| -> (f64, f64) {
            let rad = deg.to_radians();
            (l * rad.cos(), l * rad.sin())
        };

        // 6-membered pyrimidinedione ring (clockwise from C6 at top):
        let (c6x, c6y) = hex_pt(90.0);
        let (c5x, c5y) = hex_pt(30.0);
        let (c4x, c4y) = hex_pt(-30.0);
        let (n3x, n3y) = hex_pt(-90.0);
        let (c2x, c2y) = hex_pt(-150.0);
        let (n1x, n1y) = hex_pt(150.0);

        // Fused regular 5-membered imidazole ring on the right of C5-C4:
        let a18 = 18.0_f64.to_radians();
        let a54 = 54.0_f64.to_radians();
        let (n7x, n7y) = (c5x + l * a18.cos(), c5y + l * a18.sin());
        let (n9x, n9y) = (c4x + l * a18.cos(), c4y - l * a18.sin());
        let (c8x, c8y) = (n7x + l * a54.cos(), 0.0);

        // Exocyclic carbonyls and N-methyl groups:
        let (o6x, o6y) = (c6x, c6y + l);
        let a150 = 150.0_f64.to_radians();
        let (o2x, o2y) = (c2x + l * (-a150).cos(), c2y + l * (-a150).sin());
        let (m1x, m1y) = (n1x + l * a150.cos(), n1y + l * a150.sin());
        let (m3x, m3y) = (n3x, n3y - l);
        let a72 = 72.0_f64.to_radians();
        let (m7x, m7y) = (n7x + l * a72.cos(), n7y + l * a72.sin());

        let atoms = vec![
            Atom2D::new("C", c6x, c6y),                   // 0: C6
            Atom2D::new("C", c5x, c5y),                   // 1: C5
            Atom2D::new("C", c4x, c4y),                   // 2: C4
            Atom2D::new("N", n3x, n3y),                   // 3: N3
            Atom2D::new("C", c2x, c2y),                   // 4: C2
            Atom2D::new("N", n1x, n1y),                   // 5: N1
            Atom2D::new("N", n7x, n7y),                   // 6: N7
            Atom2D::new("C", c8x, c8y),                   // 7: C8
            Atom2D::new("N", n9x, n9y),                   // 8: N9
            Atom2D::new("O", o6x, o6y),                   // 9: =O on C6
            Atom2D::new("O", o2x, o2y),                   // 10: =O on C2
            Atom2D::new("C", m1x, m1y).with_hydrogens(3), // 11: CH3 on N1
            Atom2D::new("C", m3x, m3y).with_hydrogens(3), // 12: CH3 on N3
            Atom2D::new("C", m7x, m7y).with_hydrogens(3), // 13: CH3 on N7
        ];

        let bonds = vec![
            // 6-ring
            Bond2D::new(0, 1, BondOrder::Single),
            Bond2D::new(1, 2, BondOrder::Double),
            Bond2D::new(2, 3, BondOrder::Single),
            Bond2D::new(3, 4, BondOrder::Single),
            Bond2D::new(4, 5, BondOrder::Single),
            Bond2D::new(5, 0, BondOrder::Single),
            // 5-ring
            Bond2D::new(1, 6, BondOrder::Single),
            Bond2D::new(6, 7, BondOrder::Single),
            Bond2D::new(7, 8, BondOrder::Double),
            Bond2D::new(8, 2, BondOrder::Single),
            // Exocyclic substituents
            Bond2D::new(0, 9, BondOrder::Double),
            Bond2D::new(4, 10, BondOrder::Double),
            Bond2D::new(5, 11, BondOrder::Single),
            Bond2D::new(3, 12, BondOrder::Single),
            Bond2D::new(6, 13, BondOrder::Single),
        ];

        Self::new(atoms, bonds)
            .with_name("Caffeine")
            .with_formula("C$_8$H$_{10}$N$_4$O$_2$")
    }

    /// Built-in preset: Aspirin (`C9H8O4`, acetylsalicylic acid).
    pub fn aspirin() -> Self {
        let l = 1.40;
        let dx = l * SQRT3_OVER_2;
        let dy = 0.5 * l;

        // Pointy-top phenyl ring (C1 top, C2 top-right, ..., C6 top-left):
        let atoms = vec![
            Atom2D::new("C", 0.0, l),   // 0: C1
            Atom2D::new("C", dx, dy),   // 1: C2
            Atom2D::new("C", dx, -dy),  // 2: C3
            Atom2D::new("C", 0.0, -l),  // 3: C4
            Atom2D::new("C", -dx, -dy), // 4: C5
            Atom2D::new("C", -dx, dy),  // 5: C6
            // Carboxylic acid (-COOH) on C1:
            Atom2D::new("C", 0.0, 2.0 * l), // 6: C_acid
            Atom2D::new("O", -dx, 2.5 * l), // 7: =O (acid)
            Atom2D::new("O", dx, 2.5 * l).with_hydrogens(1), // 8: -OH
            // Acetoxy ester (-O-C(=O)-CH3) on C2:
            Atom2D::new("O", 2.0 * dx, l),   // 9: -O- (ester)
            Atom2D::new("C", 3.0 * dx, dy),  // 10: C_acetyl
            Atom2D::new("O", 3.0 * dx, -dy), // 11: =O (acetyl)
            Atom2D::new("C", 4.0 * dx, l).with_hydrogens(3), // 12: -CH3
        ];

        let bonds = vec![
            // Phenyl ring (Kekule alternating double/single)
            Bond2D::new(0, 1, BondOrder::Double),
            Bond2D::new(1, 2, BondOrder::Single),
            Bond2D::new(2, 3, BondOrder::Double),
            Bond2D::new(3, 4, BondOrder::Single),
            Bond2D::new(4, 5, BondOrder::Double),
            Bond2D::new(5, 0, BondOrder::Single),
            // Carboxylic acid
            Bond2D::new(0, 6, BondOrder::Single),
            Bond2D::new(6, 7, BondOrder::Double),
            Bond2D::new(6, 8, BondOrder::Single),
            // Acetoxy ester
            Bond2D::new(1, 9, BondOrder::Single),
            Bond2D::new(9, 10, BondOrder::Single),
            Bond2D::new(10, 11, BondOrder::Double),
            Bond2D::new(10, 12, BondOrder::Single),
        ];

        Self::new(atoms, bonds)
            .with_name("Aspirin")
            .with_formula("C$_9$H$_8$O$_4$")
    }
}

/// Standard publication-grade CPK heteroatom color mapping.
///
/// - `O` -> red (`#d62728`)
/// - `N` -> blue (`#2563eb`)
/// - `S` -> amber (`#d97706`)
/// - `F` / `Cl` -> green (`#16a34a`)
/// - `P` -> orange (`#ea580c`)
/// - `Br` -> dark crimson (`#991b1b`), `I` -> purple (`#7e22ce`), `B` -> rose (`#e11d48`)
/// - `C`, `H`, and other elements -> `default_ink`
pub fn cpk_color(element: &str, default_ink: Color) -> Color {
    match element.trim().to_ascii_uppercase().as_str() {
        "O" => Color::from_srgb_u8(0xd6, 0x27, 0x28),
        "N" => Color::from_srgb_u8(0x25, 0x63, 0xeb),
        "S" => Color::from_srgb_u8(0xd9, 0x77, 0x06),
        "F" | "CL" => Color::from_srgb_u8(0x16, 0xa3, 0x4a),
        "P" => Color::from_srgb_u8(0xea, 0x58, 0x0c),
        "BR" => Color::from_srgb_u8(0x99, 0x1b, 0x1b),
        "I" => Color::from_srgb_u8(0x7e, 0x22, 0xce),
        "B" => Color::from_srgb_u8(0xe1, 0x1d, 0x48),
        _ => default_ink,
    }
}

/// Coordinate placement mode for [`apply_molecule2d`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum MoleculePlacement {
    /// Emit geometry directly into `ax` in data coordinates (applying `scale` and `offset`).
    ///
    /// Scales isotropically in data space; on a fresh empty axes with `auto_configure_axes = true`,
    /// `apply_molecule2d` configures `aspect = 1.0` for distortion-free rendering. On an existing
    /// axes with unequal x/y data-to-pixel aspect, use [`Self::AxesInset`] to preserve 1:1 visual
    /// bond angles and parallel offsets.
    #[default]
    Direct,
    /// Fit the molecule with isotropic data-coordinate scaling inside a data-coordinate rectangle
    /// `[x, x + width] x [y, y + height]`.
    ///
    /// Preserves 1:1 visual aspect only when the host axes itself uses equal data-to-pixel aspect
    /// (`aspect = 1.0`). When overlaying a molecule on a host plot with unequal x/y data scales,
    /// prefer [`Self::AxesInset`] for true 1:1 visual aspect.
    DataBox {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// Emit the molecule inside a borderless (or optionally framed) 1:1-aspect [`InsetSpec`]
    /// positioned at `bounds_frac = [x0, y0, width, height]` in axes-fraction coordinates.
    AxesInset { bounds_frac: [f64; 4] },
}

/// Visual and layout configuration for [`apply_molecule2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Molecule2DConfig {
    /// Placement mode (direct data space, data box, or axes-fraction 1:1 inset).
    pub placement: MoleculePlacement,
    /// Primary bond stroke color (defaults to `theme.label_color`).
    pub bond_color: Option<Color>,
    /// Primary bond line width in pt (default `1.6`).
    pub bond_width: f64,
    /// Parallel line separation for double/triple/aromatic bonds as a fraction of mean bond length
    /// (default `0.15`).
    pub bond_offset: f64,
    /// Maximum half-width of filled `Wedge` and hashed `Dash` stereobonds as a fraction of mean
    /// bond length (default `0.11`).
    pub wedge_half_width: f64,
    /// Number of transverse hash bars drawn for [`BondOrder::Dash`] stereobonds (default `6`).
    pub dash_count: usize,
    /// Endpoint trim distance around visible atom labels as a fraction of mean bond length
    /// (default `0.24`).
    pub label_trim: f64,
    /// Atom symbol font size in pt (default `10.0`).
    pub font_size: f64,
    /// Halo outline color behind atom labels (defaults to `Color::WHITE` on light/transparent
    /// backgrounds or the axes background on dark themes).
    pub halo_color: Option<Color>,
    /// Halo stroke width in pt around atom labels (default `2.8`).
    pub halo_width: f64,
    /// Show terminal carbons (degree <= 1) while keeping interior skeletal carbons implicit
    /// (default `true`).
    pub show_terminal_carbons: bool,
    /// Show every carbon atom explicitly (default `false`).
    pub show_all_carbons: bool,
    /// Color heteroatom labels using CPK colors (default `true`).
    pub cpk_coloring: bool,
    /// Split single bonds at their midpoint into each endpoint's CPK color (default `false`).
    pub color_bonds_by_atom: bool,
    /// Render the molecule's `name` caption below the structure when available (default `false`).
    pub show_title: bool,
    /// Optional background fill color for `DataBox` or `AxesInset` frames.
    pub box_facecolor: Option<Color>,
    /// Optional border stroke color for `DataBox` or `AxesInset` frames.
    pub box_edgecolor: Option<Color>,
    /// Border stroke width in pt for `DataBox` or `AxesInset` frames (default `0.9`).
    pub box_edgewidth: f64,
    /// Relative margin inside `DataBox`, `AxesInset`, or auto-fitted `Direct` axes (default `0.16`).
    pub padding: f64,
    /// Uniform scale multiplier for [`MoleculePlacement::Direct`] (default `1.0`).
    pub scale: f64,
    /// Translation `(dx, dy)` for [`MoleculePlacement::Direct`] (default `(0.0, 0.0)`).
    pub offset: (f64, f64),
    /// In `Direct` mode on a fresh empty axes, automatically configure 1:1 aspect, clean limits,
    /// and hidden spines/ticks/grid (default `true`).
    pub auto_configure_axes: bool,
    /// Global opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Base z-order (default `10`).
    pub zorder: Option<i32>,
}

impl Default for Molecule2DConfig {
    fn default() -> Self {
        Self {
            placement: MoleculePlacement::Direct,
            bond_color: None,
            bond_width: 1.6,
            bond_offset: 0.15,
            wedge_half_width: 0.11,
            dash_count: 6,
            label_trim: 0.24,
            font_size: 10.0,
            halo_color: None,
            halo_width: 2.8,
            show_terminal_carbons: true,
            show_all_carbons: false,
            cpk_coloring: true,
            color_bonds_by_atom: false,
            show_title: false,
            box_facecolor: None,
            box_edgecolor: None,
            box_edgewidth: 0.9,
            padding: 0.16,
            scale: 1.0,
            offset: (0.0, 0.0),
            auto_configure_axes: true,
            alpha: 1.0,
            zorder: None,
        }
    }
}
