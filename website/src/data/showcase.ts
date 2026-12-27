export interface ShowcaseItem {
  slug: string;
  title: string;
  image: string;
  alt: string;
  span: 12 | 6 | 4;
  dark?: boolean;
  featured?: boolean;
  renderTime: string;
  dimensions: readonly [number, number];
  dpi: number;
  code: string;
}

export const FEATURED_SHOWCASE: ShowcaseItem = {
  slug: "symmetry-geometry-chaos",
  title: "Symmetry, Geometry & Chaos",
  image: "/images/showcase/symmetry-geometry-chaos.png",
  alt: "Five-panel scientific poster rendered natively in Plotato combining a 1.56M-point 5-fold symmetric chaotic rosette, a hyperbolic {7, 3} Poincare disk, a Spilhaus unbroken world ocean with great-circle routes, a coupled double-gyre vortex streamfield with equilibria, and a 1.22M-point Feigenbaum period-doubling cascade",
  span: 12,
  dark: true,
  featured: true,
  renderTime: "1.72 s",
  dimensions: [2784, 1968],
  dpi: 240,
  code: String.raw`"""Render the 'Symmetry, Geometry & Chaos' five-panel showcase poster in Plotato.

Combines pure-Rust datashader density aggregation (2.78M points across a
5-fold symmetric chaotic icon and a Feigenbaum period-doubling cascade),
a hyperbolic {7, 3} Poincare disk with conformal node scaling, a Spilhaus
unbroken world ocean projection with great-circle routes, and a coupled
double-gyre vortex streamfield with classified equilibria.

Usage:
    python examples/symmetry_geometry_chaos.py
    python examples/symmetry_geometry_chaos.py --out symmetry_geometry_chaos.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import plotato as plt

# Dark espresso poster palette
BG_STAGE = "#110E0C"
BG_ELEV = "#16120F"
BORDER_STRONG = "#4B3A30"
INK = "#FAF4EC"
INK_SEC = "#DDD0C3"
INK_MUTED = "#AC9988"

AMBER = "#EBB04D"
AMBER_HI = "#F7C971"
TEAL = "#28B7B4"
TERRA = "#D95840"
SAGE = "#9EC165"

# Custom perceptual colormaps harmonized with the dark canvas
cmap_cosmos = plt.ContinuousColormap(
    [
        "#110E0C",  # espresso void
        "#13373B",  # abyssal teal
        "#28B7B4",  # teal data-trail
        "#7D7246",  # warm bronze transition
        "#D95840",  # terracotta highlight
        "#EBB04D",  # golden amber
        "#F7C971",  # bright gold
        "#FAF4EC",  # ivory core
    ],
    name="espresso_cosmos",
)

cmap_flow = plt.ContinuousColormap(
    ["#1D6A6C", "#28B7B4", "#9EC165", "#EBB04D", "#D95840"],
    name="espresso_flow",
)

plt.register_cmaps({"espresso_cosmos": cmap_cosmos, "espresso_flow": cmap_flow})

POSTER_RC = {
    "theme": "dark",
    "figure.facecolor": BG_STAGE,
    "axes.facecolor": BG_ELEV,
    "axes.edgecolor": BORDER_STRONG,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "meta.color": INK_SEC,
    "grid": False,
    "tick.dir": "out",
    "tick.len": 2.6,
    "tick.width": 0.6,
    "tick.color": BORDER_STRONG,
    "tick.labelcolor": INK_MUTED,
    "tick.labelsize": 6.9,
    "tick.minor": False,
    "legend.frameon": False,
    "legend.fontsize": 7.0,
    "title.color": INK,
    "title.size": 9.1,
    "title.pad": 7.5,
    "label.color": INK_SEC,
    "label.size": 7.8,
    "label.pad": 4.5,
    "font.size": 8.0,
    "cycle": [AMBER, TEAL, TERRA, SAGE],
}


def generate_symmetric_icon(
    n_orbits: int = 2400,
    warmup: int = 80,
    steps: int = 650,
    m: int = 5,
    lam: float = -2.5,
    alpha: float = 5.0,
    beta: float = -1.9,
    gamma: float = 1.0,
    omega: float = 0.188,
):
    """Vectorized Field & Golubitsky (1992) 5-fold symmetric chaotic icon (~1.56M pts)."""
    rng = np.random.default_rng(7)
    angles = rng.uniform(0.0, 2.0 * np.pi, n_orbits)
    radii = rng.uniform(0.05, 0.35, n_orbits)
    z = radii * np.exp(1j * angles)

    for _ in range(warmup):
        zz = z.real * z.real + z.imag * z.imag
        zm = z**m
        z = (lam + alpha * zz + beta * zm.real + 1j * omega) * z + gamma * np.conj(
            z
        ) ** (m - 1)

    xs = np.empty((steps, n_orbits), dtype=np.float64)
    ys = np.empty((steps, n_orbits), dtype=np.float64)
    for k in range(steps):
        zz = z.real * z.real + z.imag * z.imag
        zm = z**m
        z = (lam + alpha * zz + beta * zm.real + 1j * omega) * z + gamma * np.conj(
            z
        ) ** (m - 1)
        xs[k] = z.real
        ys[k] = z.imag

    xf = xs.ravel()
    yf = ys.ravel()
    mask = np.isfinite(xf) & np.isfinite(yf) & (xf * xf + yf * yf < 1.2)
    return xf[mask], yf[mask]


def generate_feigenbaum_cascade(n_r: int = 3200, warmup: int = 300, keep: int = 380):
    """Vectorized logistic-map period-doubling cascade (~1.22M pts)."""
    r = np.linspace(2.86, 4.0, n_r)
    x = np.full(n_r, 0.314159, dtype=np.float64)
    for _ in range(warmup):
        x = r * x * (1.0 - x)

    rs = np.broadcast_to(r, (keep, n_r)).copy()
    xs = np.empty((keep, n_r), dtype=np.float64)
    for k in range(keep):
        x = r * x * (1.0 - x)
        xs[k] = x
    return rs.ravel(), xs.ravel()


def build_hyperbolic_tree():
    """Construct a 5-branch, 3-tier geodesic tree inside the Poincare unit disk."""
    pts = [(0.0, 0.0)]
    colors = [AMBER]
    edges = []

    n_primary = 5
    r1, r2, r3 = 0.42, 0.74, 0.89
    for i in range(n_primary):
        th1 = 2.0 * np.pi * i / n_primary + np.pi / 10.0
        p1 = (r1 * np.cos(th1), r1 * np.sin(th1))
        pts.append(p1)
        colors.append(TEAL)
        edges.append([pts[0], p1])

        for j in (-1, 0, 1):
            th2 = th1 + j * 0.31
            p2 = (r2 * np.cos(th2), r2 * np.sin(th2))
            pts.append(p2)
            colors.append(AMBER_HI if j == 0 else SAGE)
            edges.append([p1, p2])

            for k in (-1, 1):
                th3 = th2 + k * 0.12
                p3 = (r3 * np.cos(th3), r3 * np.sin(th3))
                pts.append(p3)
                colors.append(TERRA)
                edges.append([p2, p3])

    return np.array(pts, dtype=float), colors, edges


def build_poster(out_path: Path, dpi: int = 240) -> None:
    t0 = time.perf_counter()

    ix, iy = generate_symmetric_icon()
    fr, fx = generate_feigenbaum_cascade()
    h_pts, h_cols, h_edges = build_hyperbolic_tree()

    with plt.rc.context(POSTER_RC):
        fig, axs = plt.subplots(
            [[1, 1, 2, 3], [1, 1, 4, 4], [5, 5, 5, 5]],
            proj=[None, None, "spilhaus", None, None],
            figsize=(11.6, 8.2),
            height_ratios=[1.15, 1.0, 0.92],
            share=False,
        )

        # (a) Centerpiece 2x2: 1.56M-point 5-fold symmetry-in-chaos rosette
        ax0 = axs[0]
        ax0.set_facecolor(BG_STAGE)
        ax0.datashade(
            ix,
            iy,
            nx=900,
            ny=900,
            how="log",
            cmap="espresso_cosmos",
            vmin=1.0,
            vmax=62.0,
            min_alpha=0.05,
        )
        theta = np.linspace(0.0, 2.0 * np.pi, 240)
        ax0.plot(
            0.76 * np.cos(theta),
            0.76 * np.sin(theta),
            color=BORDER_STRONG,
            lw=0.6,
            ls="--",
            alpha=0.55,
        )
        ax0.format(
            xlim=(-0.82, 0.82),
            ylim=(-0.82, 0.82),
            aspect="equal",
            xlabel=r"Real part ($\mathrm{Re}\,z$)",
            ylabel=r"Imaginary part ($\mathrm{Im}\,z$)",
            title="(a) 5-fold chaotic rosette (1.56M pts, Rust datashade)",
        )

        # (b) Top-right left: Hyperbolic {7, 3} Poincare disk
        ax1 = axs[1]
        ax1.set_facecolor(BG_STAGE)
        ax1.poincare(
            distance_rings=[1.0, 2.0],
            tiling=(7, 3, 2),
            show_ring_labels=False,
            disk_facecolor=None,
            disk_face_alpha=0.0,
            boundary_color=AMBER,
            boundary_linewidth=1.5,
            grid_color="#5C483B",
            grid_alpha=0.55,
        )
        ax1.poincare_geodesics(h_edges, color=TEAL, lw=1.45, alpha=0.95, zorder=20)
        ax1.poincare_nodes(
            h_pts,
            colors=h_cols,
            marker_size=56.0,
            min_marker_size=9.0,
            scale_by_conformal_factor=True,
            edgecolor=BG_STAGE,
            edgewidth=0.7,
            show_labels=False,
            zorder=25,
        )
        ax1.format(title="(b) Hyperbolic {7, 3} Poincaré disk")

        # (c) Top-right far: Spilhaus unbroken world ocean
        ax2 = axs[2]
        ax2.set_facecolor(BG_STAGE)
        ax2.format(
            ocean=True,
            oceancolor="#0E2226",
            land=True,
            landcolor="#251C16",
            coast=True,
            coastcolor="#8E7866",
            coastlinewidth=0.55,
            grid=True,
            gridcolor="#1F3A3F",
            lonlines=45,
            latlines=30,
            title="(c) Spilhaus unbroken ocean",
        )
        ocean_routes = [
            (18.4, -33.9, 151.2, -33.9, AMBER, 1),     # Cape Town -> Sydney
            (151.2, -33.9, -71.6, -33.0, TEAL, 1),     # Sydney -> Valparaiso
            (-71.6, -33.0, 18.4, -33.9, TERRA, 1),     # Valparaiso -> Cape Town
            (139.7, 35.7, -122.4, 37.8, AMBER_HI, 1),  # Tokyo -> San Francisco
        ]
        for lon0, lat0, lon1, lat1, col, narr in ocean_routes:
            ax2.great_circle(
                lon0,
                lat0,
                lon1,
                lat1,
                color=col,
                lw=1.45,
                n_arrows=narr,
                arrow_size=4.8,
                endpoint_markers=True,
                marker_size=14.0,
                alpha=0.92,
            )

        # (d) Mid-right wide: Coupled double-gyre vortex streamfield
        ax3 = axs[3]
        gx = np.linspace(0.0, 2.0, 80)
        gy = np.linspace(0.0, 1.0, 44)
        Xg, Yg = np.meshgrid(gx, gy)
        U = -np.pi * np.sin(np.pi * Xg) * np.cos(np.pi * Yg) + 0.16 * np.sin(
            2.0 * np.pi * Yg
        )
        V = np.pi * np.cos(np.pi * Xg) * np.sin(np.pi * Yg)
        speed = np.hypot(U, V)
        ax3.streamplot(
            x=gx,
            y=gy,
            u=U,
            v=V,
            color=speed,
            cmap="espresso_flow",
            density=1.45,
            linewidth=1.15,
        )
        ax3.fixed_points(
            [0.5, 1.5, 1.0],
            [0.5, 0.5, 0.5],
            ["stable", "stable", "saddle"],
            color=INK,
            bifurcation_color=AMBER,
            s=40.0,
        )
        ax3.format(
            xlim=(0.0, 2.0),
            ylim=(0.0, 1.0),
            xlabel="Channel coordinate ($x$)",
            ylabel="Span ($y$)",
            title="(d) Coupled double-gyre vortex field & equilibria",
        )

        # (e) Bottom panorama: 1.22M-point Feigenbaum bifurcation cascade
        ax4 = axs[4]
        ax4.set_facecolor(BG_STAGE)
        ax4.datashade(
            fr,
            fx,
            nx=1600,
            ny=380,
            how="log",
            cmap="espresso_cosmos",
            vmin=1.0,
            vmax=55.0,
            min_alpha=0.06,
        )
        landmarks = [
            (3.000, "Period-2 (r = 3.0)", 0.12, TEAL),
            (3.449, "Period-4", 0.12, SAGE),
            (3.5699, "Chaos onset", 0.12, AMBER),
            (3.8284, "Period-3 window", 0.62, TERRA),
        ]
        for r_val, txt, y_pos, col in landmarks:
            ax4.axvline(r_val, color=col, ls="--", lw=0.85, alpha=0.72)
            ax4.text(r_val + 0.010, y_pos, txt, color=col, fontsize=7.2)

        ax4.format(
            xlim=(2.86, 4.00),
            ylim=(0.0, 1.02),
            xlabel="Control parameter ($r$)",
            ylabel="Attractor state ($x^*$)",
            title="(e) Feigenbaum period-doubling cascade (1.22M pts, Rust datashade)",
        )

        fig.format(
            suptitle="SYMMETRY, GEOMETRY & CHAOS   |   2.78 million points rendered natively in Plotato",
            suptitle_size=13.0,
            suptitle_color=AMBER,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".png":
            fig.save(str(out_path), dpi=dpi, backend="cpu")
        else:
            fig.save(str(out_path))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Rendered {out_path} in {elapsed_ms:.1f} ms ({len(ix) + len(fr):,} points)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the Symmetry, Geometry & Chaos poster with Plotato."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("symmetry_geometry_chaos.png"),
        help="Output image path (default: symmetry_geometry_chaos.png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=240,
        help="Raster output DPI when writing PNG (default: 240)",
    )
    args = parser.parse_args()
    build_poster(args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()`,
};

export const SHOWCASE_ITEMS: readonly ShowcaseItem[] = [
  {
    slug: "complexity-science",
    title: "Complexity Science",
    image: "/images/showcase/complexity-science.png",
    alt: "Three-panel complexity science figure showing a modular community network, hysteresis critical transition bifurcation diagram, and log-log power-law cascade CCDF rendered by Plotato",
    span: 6,
    renderTime: "762 ms",
    dimensions: [1644, 792],
    dpi: 240,
    code: `import numpy as np
import plotato as plt

fig, axs = plt.subplots(ncols=3, figsize=(6.85, 3.3), share=False)

# (a) Emergent modular network with inter-community bridges
axs[0].graph(
    edges,
    nodes=nodes,
    pos=layout,
    node_color=community_colors,
    node_size=node_sizes,
    edge_color=edge_colors,
    edge_width=0.9,
)
axs[0].format(title="Modular network", grid=False)

# (b) Critical transition with bistable hysteresis window
axs[1].axvspan(r_minus, r_plus, color="#e8eef5", alpha=0.65)
axs[1].plot(r_upper, x_upper, color="#1D3557", lw=2.2, label="Stable branch")
axs[1].plot(r_lower, x_lower, color="#1D3557", lw=2.2)
axs[1].plot(r_unstable, x_unstable, color="#C84B31", ls="--", lw=1.6, label="Unstable")
axs[1].legend(loc="ul", frameon=False)
axs[1].format(xlabel="Control parameter (r)", ylabel="Order parameter (x)", title="Hysteresis")

# (c) Scale-free avalanche cascade CCDF
axs[2].plot(sizes, ccdf_critical, color="#C84B31", lw=2.2, label="Critical")
axs[2].plot(sizes, ccdf_subcrit, color="#5C6B73", ls="--", lw=1.6, label="Subcritical")
axs[2].format(xscale="log", yscale="log", xlabel="Cascade size (s)", ylabel="P(S >= s)")

fig.save("complexity-science.png", dpi=240)`,
  },
  {
    slug: "atmospheric-climate",
    title: "Atmospheric & Climate",
    image: "/images/showcase/atmospheric-climate.png",
    alt: "Two-panel atmospheric and climate science figure pairing a Skew-T log-P thermodynamic sounding with CAPE shading and a global wind field with spherical streamlines and wind barbs rendered by Plotato",
    span: 6,
    renderTime: "426 ms",
    dimensions: [1596, 893],
    dpi: 240,
    code: `import plotato as plt
from plotato.sci_proj import skewt_grid, skewt_sounding

fig, axs = plt.subplots(ncols=2, figsize=(6.65, 3.72), share=False)

# (a) Skew-T log-P radiosonde sounding with CAPE shading
skewt_grid(axs[0], p_min=100, p_max=1000)
skewt_sounding(
    axs[0],
    pressure_hpa,
    temp_c,
    dewpoint_c,
    parcel=parcel_c,
    shade_cape=True,
)
axs[0].format(title="Skew-T log-P sounding")

# (b) Pole-safe spherical streamlines and meteorological wind barbs
axs[1].geo_streamplot(
    x=lon,
    y=lat,
    u=u_wind,
    v=v_wind,
    color=wind_speed,
    cmap="wada_sunset_r",
    density=1.4,
)
axs[1].barbs(lon_b, lat_b, u_b, v_b, length=11.0, flip_barb="auto")
axs[1].format(title="Upper-level jet stream & barbs")

fig.save("atmospheric-climate.png", dpi=240)`,
  },
  {
    slug: "astrophysics-cosmology",
    title: "Astrophysics & Cosmology",
    image: "/images/showcase/astrophysics-cosmology.png",
    alt: "Two-panel astrophysics and cosmology figure showing a full-sky HEALPix CMB temperature map in Mollweide projection alongside the angular power spectrum with cosmic variance envelope rendered by Plotato",
    span: 4,
    renderTime: "644 ms",
    dimensions: [1596, 852],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(
    ncols=2,
    proj=["moll", None],
    figsize=(6.65, 3.55),
    share=False,
)

# (a) Full-sky HEALPix CMB anisotropy map (NSIDE=32)
axs[0].healpix(
    cmb_microkelvin,
    cmap="wada_fjord_sunset",
    colorbar="b",
    colorbar_kw={"label": "Temperature anomaly (uK)"},
)
axs[0].format(title="CMB temperature map (HEALPix)")

# (b) Angular power spectrum with cosmic-variance envelope
axs[1].fill_between(
    ell,
    dl_model - sigma_cv,
    dl_model + sigma_cv,
    color="#1D3557",
    alpha=0.22,
)
axs[1].plot(ell, dl_model, color="#1D3557", lw=2.0, label="Lambda-CDM")
axs[1].errorbar(ell_obs, dl_obs, yerr=dl_err, fmt="o", color="#C84B31", ms=3.5)
axs[1].format(xscale="log", xlabel="Multipole (l)", ylabel="D_l (uK^2)")

fig.save("astrophysics-cosmology.png", dpi=240)`,
  },
  {
    slug: "geology-materials",
    title: "Geology & Materials",
    image: "/images/showcase/geology-materials.png",
    alt: "Three-panel geology and materials science figure combining an equal-area structural stereonet, a silicate ternary phase diagram, and Swiss multi-directional terrain hillshading rendered by Plotato",
    span: 4,
    renderTime: "453 ms",
    dimensions: [1644, 811],
    dpi: 240,
    code: `import plotato as plt
from plotato import LightSource, SeaLevelNorm
from plotato.sci_proj import stereonet_grid, stereonet_planes, stereonet_poles
from plotato.ternary import barycentric_to_cartesian, init_ternary_axes

fig, axs = plt.subplots(ncols=3, figsize=(6.85, 3.38), share=False)

# (a) Equal-area structural stereonet with planes and poles
stereonet_grid(axs[0], kind="schmidt")
stereonet_planes(axs[0], strikes, dips, color="#1D3557", lw=1.3)
stereonet_poles(axs[0], strikes, dips, from_planes=True, color="#C84B31")

# (b) Forsterite-Diopside-Anorthite ternary phase diagram
init_ternary_axes(
    axs[1],
    tlabel="Forsterite",
    llabel="Diopside",
    rlabel="Anorthite",
)
tx, ty = barycentric_to_cartesian(forsterite, diopside, anorthite)
axs[1].scatter(tx, ty, c=temp_k, cmap="wada_sunset_r", s=26)

# (c) Swiss multi-directional terrain relief with sea-level break
ls = LightSource.swiss(azdeg=315, altdeg=45)
axs[2].hillshade(
    dem_meters,
    lightsource=ls,
    cmap="swiss_relief",
    norm=SeaLevelNorm(0.0, vmin=-3000, vmax=4200),
    vert_exag=2.4,
)

fig.save("geology-materials.png", dpi=240)`,
  },
  {
    slug: "cartography-spatial",
    title: "Cartography & Spatial",
    image: "/images/showcase/cartography-spatial.png",
    alt: "Two-panel cartography and spatial data science figure with a 3x3 bivariate choropleth map with diamond legend and European inset zoom next to a Dorling area cartogram rendered by Plotato",
    span: 4,
    renderTime: "409 ms",
    dimensions: [1596, 845],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(
    ncols=2,
    proj=["robin", "robin"],
    figsize=(6.65, 3.52),
    share=False,
)

# (a) 3x3 bivariate choropleth with diamond legend and regional inset
axs[0].bivariate_choropleth(
    country_codes,
    gdp_per_capita,
    renewable_share,
    country=True,
    legend_shape="diamond",
    x_label="GDP / capita",
    y_label="Renewables",
)
axs[0].geo_inset_zoom(
    extent=(-12, 34, 35, 62),
    bounds=(0.56, 0.04, 0.34, 0.34),
    title="Europe",
)

# (b) Pure-Rust Dorling circle cartogram sized by population
axs[1].cartogram(
    country_codes,
    population,
    kind="dorling",
    color_values=gdp_per_capita,
    country=True,
    cmap="wada_fjord_sunset",
    colorbar="b",
)

fig.save("cartography-spatial.png", dpi=240)`,
  },
  {
    slug: "biosciences-clinical",
    title: "Biosciences & Clinical",
    image: "/images/showcase/biosciences-clinical.png",
    alt: "Two-panel biosciences and clinical oncology figure with Kaplan-Meier survival curves, confidence bands, and risk table alongside a differential gene expression volcano plot rendered by Plotato",
    span: 6,
    renderTime: "380 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt
from plotato.bio import kaplan_meier

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Kaplan-Meier survival curves with confidence intervals and log-rank test
kaplan_meier(
    axs[0],
    time=survival_months,
    event=event_observed,
    group=treatment_arm,
    ci=True,
    censor_markers=True,
    logrank=True,
    risk_table=True,
    xlabel="Time (months)",
    ylabel="Survival probability",
)

# (b) Differential expression volcano plot with top hit annotations
axs[1].volcano(
    log2fc,
    pvalues,
    labels=gene_symbols,
    fc_thresh=1.0,
    p_thresh=0.05,
    top_n_labels=8,
)
axs[1].format(xlabel="log2(fold change)", ylabel="-log10(p-value)")

fig.check(strict=True)
fig.save("biosciences-clinical.png", dpi=240)`,
  },
  {
    slug: "chemistry-electrochem",
    title: "Chemistry & Electrochemistry",
    image: "/images/showcase/chemistry-electrochem.png",
    alt: "Two-panel chemistry and electrochemistry figure showing a catalytic reaction coordinate energy diagram with 2D molecular inset and a cyclic voltammogram rendered by Plotato",
    span: 6,
    renderTime: "16 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt
from plotato.chem import cyclic_voltammetry, energy_diagram, molecule2d

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Catalytic vs. uncatalyzed reaction coordinate with 2D structure inset
energy_diagram(
    axs[0],
    [pd_pathway, uncatalyzed_pathway],
    show_values=True,
    units="kJ/mol",
    title=f"Catalytic cycle ({plt.ce('Pd(PPh3)2')})",
)
molecule2d(
    axs[0],
    atoms,
    bonds,
    box=(0.62, 0.58, 0.34, 0.36),
)

# (b) Cyclic voltammogram with sweep arrows and peak markers
cyclic_voltammetry(
    axs[1],
    potential_v,
    current_ma,
    arrows=True,
    annotate_peaks=True,
    reference_electrode="Ag/AgCl",
)

fig.save("chemistry-electrochem.png", dpi=240)`,
  },
  {
    slug: "dynamical-systems",
    title: "Dynamical Systems",
    image: "/images/showcase/dynamical-systems.png",
    alt: "Two-panel dynamical systems and nonlinear physics figure pairing a phase portrait with streamlines and classified fixed points next to a depth-buffered 3D potential energy landscape rendered by Plotato",
    span: 4,
    renderTime: "66 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(
    ncols=2,
    proj=[None, "3d"],
    figsize=(6.6, 3.65),
    share=False,
)

# (a) Phase-plane flow with classified equilibria
axs[0].streamplot(x=X, y=V, u=dX, v=dV, color="#9aa5b1", density=1.35)
axs[0].fixed_points(
    [-1.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    stability=["stable", "saddle", "stable"],
)
axs[0].format(xlabel="Position (x)", ylabel="Velocity (v)", title="Duffing phase portrait")

# (b) Depth-buffered 3D energy surface with trajectory overlay
axs[1].plot_surface(Xg, Yg, U, cmap="wada_fjord_terra")
axs[1].plot3d(traj_x, traj_y, traj_u, color="#1D3557", lw=2.0)
axs[1].scatter3d([min_x], [min_y], [min_u], color="#C84B31", s=42)
axs[1].format(title="Double-well potential")

fig.save("dynamical-systems.png", dpi=240)`,
  },
  {
    slug: "rf-photonics",
    title: "RF & Electrical Engineering",
    image: "/images/showcase/rf-photonics.png",
    alt: "Two-panel RF and electrical engineering figure pairing a Smith impedance chart with VSWR circles and frequency markers next to a Bode magnitude and phase response rendered by Plotato",
    span: 4,
    renderTime: "22 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt
from plotato.sci_proj import smith_grid, smith_impedance

fig, axs = plt.subplots(
    [[1, 2], [1, 3]],
    figsize=(6.6, 3.65),
    share=False,
)

# (a) Smith chart with constant-VSWR circles and swept impedance locus
smith_grid(axs[0], vswr=[1.5, 2.5], admittance=True)
smith_impedance(
    axs[0],
    z_matched,
    z0=50.0,
    freqs=freqs_ghz,
    freq_unit="GHz",
    color="#1D3557",
    label="Matched network",
)

# (b) Linked Bode magnitude and phase response
plt.bode(
    freq_hz,
    z_baseline,
    axes=(axs[1], axs[2]),
    color="#7a8896",
    ls="--",
    label="Baseline",
)
plt.bode(
    freq_hz,
    z_matched,
    axes=(axs[1], axs[2]),
    color="#C84B31",
    label="Tuned",
)

fig.save("rf-photonics.png", dpi=240)`,
  },
  {
    slug: "networks-flow",
    title: "Networks & Flow",
    image: "/images/showcase/networks-flow.png",
    alt: "Two-panel complex networks and systems flow figure showing a circular chord diagram of sector couplings alongside a multi-stage Sankey energy flow diagram rendered by Plotato",
    span: 4,
    renderTime: "15 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Circular chord diagram of inter-sector coupling weights
axs[0].chord(
    coupling_matrix,
    labels=sectors,
    colors=sector_colors,
    gap_deg=4.0,
)
axs[0].format(title="Cross-sector coupling")

# (b) Multi-stage Sankey energy flow diagram
axs[1].sankey(
    nodes=stages,
    links=twh_flows,
    flow_cycle=sector_colors,
    show_values=True,
    unit="TWh",
)
axs[1].format(title="Primary-to-end-use energy flow")

fig.check(strict=True)
fig.save("networks-flow.png", dpi=240)`,
  },
  {
    slug: "statistics-econometrics",
    title: "Statistics & Econometrics",
    image: "/images/showcase/statistics-econometrics.png",
    alt: "Two-panel statistics and econometrics figure pairing a meta-analysis forest plot with pooled effect diamond next to multi-group raincloud distributions rendered by Plotato",
    span: 6,
    renderTime: "401 ms",
    dimensions: [1584, 876],
    dpi: 240,
    code: `import plotato as plt

fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.65), share=False)

# (a) Random-effects meta-analysis forest plot with pooled summary diamond
axs[0].forest(
    studies,
    effect_sizes,
    ci_low,
    ci_high,
    show_pooled=True,
    show_ci_text=True,
    xlabel="Standardized mean difference",
)
axs[0].format(title="Meta-analysis forest plot")

# (b) Half-violin, boxplot, and jittered raw observations (raincloud)
axs[1].raincloud(
    outcome_groups,
    labels=regimes,
    colors=regime_colors,
    show_box=True,
    show_means=True,
)
axs[1].format(ylabel="Treatment gain", title="Distribution across regimes")

fig.check(strict=True)
fig.save("statistics-econometrics.png", dpi=240)`,
  },
  {
    slug: "datashader-density",
    title: "High-Density Datashader",
    image: "/images/showcase/datashader-density.png",
    alt: "High-density strange attractor rasterized from 1.2 million points in pure Rust using Plotato datashade logarithmic RGBA aggregation",
    span: 6,
    renderTime: "181 ms",
    dimensions: [1392, 960],
    dpi: 240,
    code: `import numpy as np
import plotato as plt

# 1.2 million points rasterized directly in pure Rust
fig, ax = plt.subplots(figsize=(5.8, 4.0))

ax.datashade(
    x_points,
    y_points,
    nx=840,
    ny=620,
    how="log",
    cmap="wada_sunset_r",
    vmin=1.0,
    vmax=45.0,
    colorbar="r",
    colorbar_kw={"label": "Point density (log counts)"},
)
ax.format(
    xlabel="Attractor coordinate (x)",
    ylabel="Attractor coordinate (y)",
    title="1.2M-point Clifford attractor (pure-Rust datashade)",
)

fig.save("datashader-density.png", dpi=240, backend="cpu")`,
  },
];

export const ALL_SHOWCASE_ITEMS: readonly ShowcaseItem[] = [
  FEATURED_SHOWCASE,
  ...SHOWCASE_ITEMS,
];
