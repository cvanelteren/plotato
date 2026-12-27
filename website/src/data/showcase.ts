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
  {
    slug: "neuroscience-electrophysiology",
    title: "Neuroscience & Electrophysiology",
    image: "/images/showcase/neuroscience-electrophysiology.png",
    alt: "Four-panel neuroscience and electrophysiology figure combining a left-lateral human brain with masked BOLD activation contours, sulci, functional connectivity arcs, and M1 probe alongside an M1 population spike raster, trial-averaged PSTH with confidence bands, and an evoked LFP Morlet time-frequency spectrogram rendered by Plotato",
    span: 6,
    renderTime: "820 ms",
    dimensions: [1728, 1104],
    dpi: 240,
    code: String.raw`"""Render a four-panel Neuroscience & Electrophysiology showcase plate in Plotato.

Synthesizes deterministic cortical electrophysiology data (seed 42) across four
linked publication panels:
  (a) Anatomical left-lateral human brain with masked BOLD cortical activation
      contours (wada_terra), anatomical sulci, functional-connectivity arcs
      between cortical ROIs (PFC, M1, S1, PPC, V1), and M1 recording probe
  (b) Cortical population spike raster (30 excitatory RS and 10 fast-spiking FS units)
  (c) Trial-averaged population firing rate (PSTH) with 95% confidence bands
  (d) Stimulus-evoked local field potential (LFP) Morlet time-frequency spectrogram
      with overlaid grand-average evoked LFP trace

Usage:
    python examples/neuroscience_electrophysiology.py
    python examples/neuroscience_electrophysiology.py --out neuroscience_electrophysiology.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import plotato as plt

# Sanzo Wada editorial color palette on pure white canvas
BG_WHITE = "#FFFFFF"
BRAIN_FILL = "#F4F2ED"
CEREB_FILL = "#EAE6DE"
STEM_FILL = "#EFECE6"
SULCUS_INK = "#3A424E"
FOLIA_INK = "#9B948A"
INK = "#1A1D21"
INK_MUTED = "#5C6470"
SLATE = "#6B7280"
GRID_LIGHT = "#ECEFF3"
SPINE_COLOR = "#333A45"

INDIGO = "#1D3557"      # Excitatory (RS) / functional connectivity arcs
VERMILION = "#C84B31"   # Inhibitory (FS) / recording probe tip
SAGE = "#2D6A4F"        # Secondary accent
OCHRE = "#D49A2A"       # Accent
STIM_WASH = "#F3E8E2"   # Soft stimulus window highlight
CREAM = "#F8EFE2"       # Crisp contrast overlay on dark spectrogram

EDITORIAL_RC = {
    "figure.facecolor": BG_WHITE,
    "axes.facecolor": BG_WHITE,
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "meta.color": INK,
    "grid": False,
    "grid.color": GRID_LIGHT,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.9,
    "tick.dir": "out",
    "tick.len": 2.6,
    "tick.width": 0.65,
    "tick.color": SPINE_COLOR,
    "tick.labelcolor": "#374151",
    "tick.labelsize": 6.5,
    "tick.minor": False,
    "legend.frameon": False,
    "legend.fontsize": 6.2,
    "title.color": INK,
    "title.size": 8.0,
    "title.weight": "bold",
    "title.pad": 5.5,
    "label.color": INK,
    "label.size": 7.0,
    "label.pad": 3.5,
    "font.size": 7.2,
}


def catmull_rom_spline(
    pts: np.ndarray,
    *,
    closed: bool = False,
    samples_per_seg: int = 18,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Centripetal Catmull-Rom cubic interpolation for smooth anatomical curves."""
    p = np.asarray(pts, dtype=np.float64)
    n = len(p)
    if closed:
        ctrl = np.vstack([p[-1], p, p[0], p[1]])
        n_seg = n
    else:
        p_start = 2.0 * p[0] - p[1]
        p_end = 2.0 * p[-1] - p[-2]
        ctrl = np.vstack([p_start, p, p_end])
        n_seg = n - 1

    xs = []
    ys = []
    for i in range(n_seg):
        p0, p1, p2, p3 = ctrl[i], ctrl[i + 1], ctrl[i + 2], ctrl[i + 3]

        def _tj(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
            d = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            return ti + max(d, 1e-6) ** alpha

        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        ts = np.linspace(t1, t2, samples_per_seg, endpoint=(i == n_seg - 1 and not closed))
        ts = ts[:, None]

        a1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
        a2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
        a3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3

        b1 = (t2 - ts) / (t2 - t0) * a1 + (ts - t0) / (t2 - t0) * a2
        b2 = (t3 - ts) / (t3 - t1) * a2 + (ts - t1) / (t3 - t1) * a3
        c = (t2 - ts) / (t2 - t1) * b1 + (ts - t1) / (t2 - t1) * b2
        xs.append(c[:, 0])
        ys.append(c[:, 1])

    x_out = np.concatenate(xs)
    y_out = np.concatenate(ys)
    if closed:
        x_out = np.append(x_out, x_out[0])
        y_out = np.append(y_out, y_out[0])
    return x_out, y_out


def points_in_polygon(
    xg: np.ndarray, yg: np.ndarray, poly_x: np.ndarray, poly_y: np.ndarray
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon mask for cortical activation clipping."""
    inside = np.zeros(xg.shape, dtype=bool)
    n = poly_x.size
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        cond = ((yi > yg) != (yj > yg)) & (
            xg < (xj - xi) * (yg - yi) / ((yj - yi) + 1e-15) + xi
        )
        inside ^= cond
        j = i
    return inside


def build_anatomical_brain():
    """Construct smooth left-lateral human brain geometry, sulci, BOLD map, and ROIs."""
    # Left-lateral cerebrum contour (anterior frontal pole left -> posterior occipital right)
    cerebrum_ctrl = np.array(
        [
            (-0.96, 0.04),   # frontal pole
            (-0.90, -0.12),  # orbital frontal curve
            (-0.73, -0.22),
            (-0.50, -0.25),
            (-0.33, -0.23),  # Sylvian stem entry
            (-0.37, -0.34),  # temporal pole
            (-0.34, -0.45),
            (-0.18, -0.52),  # inferior temporal lobe
            (0.06, -0.50),
            (0.28, -0.43),
            (0.46, -0.34),   # pre-occipital notch
            (0.60, -0.31),
            (0.80, -0.26),   # inferior occipital
            (0.93, -0.15),
            (0.97, 0.00),    # occipital pole
            (0.92, 0.18),
            (0.79, 0.37),    # parieto-occipital contour
            (0.59, 0.52),
            (0.36, 0.62),
            (0.10, 0.66),    # superior central convexity
            (-0.18, 0.64),
            (-0.46, 0.56),   # superior frontal arch
            (-0.70, 0.43),
            (-0.86, 0.27),
            (-0.94, 0.15),
        ],
        dtype=np.float64,
    )
    cx, cy = catmull_rom_spline(cerebrum_ctrl, closed=True, samples_per_seg=18)

    # Cerebellum tucked beneath the posterior temporal and occipital lobes
    cereb_ctrl = np.array(
        [
            (0.18, -0.43),
            (0.24, -0.57),
            (0.38, -0.65),
            (0.56, -0.63),
            (0.70, -0.53),
            (0.74, -0.39),
            (0.62, -0.31),
            (0.42, -0.33),
            (0.26, -0.39),
        ],
        dtype=np.float64,
    )
    cbx, cby = catmull_rom_spline(cereb_ctrl, closed=True, samples_per_seg=16)

    # Brainstem (pons bulge + tapered medulla) drawn behind cerebrum and cerebellum
    stem_ctrl = np.array(
        [
            (-0.04, -0.44),
            (-0.06, -0.55),
            (0.01, -0.63),
            (0.05, -0.73),
            (0.17, -0.73),
            (0.18, -0.61),
            (0.23, -0.49),
            (0.17, -0.40),
        ],
        dtype=np.float64,
    )
    stx, sty = catmull_rom_spline(stem_ctrl, closed=True, samples_per_seg=14)

    # Anatomical sulcal landmarks (lateral view)
    sulci_defs = [
        # Central sulcus (Rolando): separates M1 and S1
        (
            [
                (0.11, 0.64),
                (0.06, 0.49),
                (0.08, 0.35),
                (0.00, 0.21),
                (-0.04, 0.06),
                (-0.07, -0.06),
            ],
            0.90,
            0.78,
        ),
        # Lateral sulcus (Sylvian fissure)
        (
            [
                (-0.31, -0.24),
                (-0.14, -0.17),
                (0.08, -0.10),
                (0.29, -0.02),
                (0.41, 0.09),
            ],
            0.95,
            0.82,
        ),
        # Ascending ramus of Sylvian fissure
        (
            [(-0.22, -0.20), (-0.25, -0.11), (-0.30, -0.03)],
            0.65,
            0.65,
        ),
        # Precentral sulcus (anterior border of M1)
        (
            [(-0.08, 0.60), (-0.14, 0.44), (-0.13, 0.26), (-0.19, 0.09)],
            0.68,
            0.62,
        ),
        # Postcentral sulcus (posterior border of S1)
        (
            [(0.28, 0.59), (0.22, 0.43), (0.24, 0.25), (0.15, 0.08)],
            0.68,
            0.62,
        ),
        # Superior frontal sulcus
        (
            [(-0.15, 0.46), (-0.37, 0.42), (-0.59, 0.34), (-0.77, 0.22)],
            0.62,
            0.58,
        ),
        # Inferior frontal sulcus
        (
            [(-0.21, 0.24), (-0.43, 0.20), (-0.63, 0.13), (-0.79, 0.03)],
            0.62,
            0.58,
        ),
        # Intraparietal sulcus (IPS)
        (
            [(0.25, 0.32), (0.45, 0.30), (0.63, 0.23), (0.77, 0.12)],
            0.68,
            0.64,
        ),
        # Superior temporal sulcus (STS)
        (
            [
                (-0.24, -0.37),
                (-0.02, -0.32),
                (0.21, -0.23),
                (0.43, -0.12),
                (0.57, 0.01),
            ],
            0.68,
            0.62,
        ),
        # Inferior temporal sulcus
        (
            [(-0.12, -0.45), (0.11, -0.40), (0.34, -0.31)],
            0.58,
            0.52,
        ),
        # Parieto-occipital sulcus
        (
            [(0.68, 0.44), (0.74, 0.29), (0.81, 0.14)],
            0.65,
            0.60,
        ),
    ]
    sulci = [
        (*catmull_rom_spline(np.asarray(pts), closed=False, samples_per_seg=14), lw, al)
        for pts, lw, al in sulci_defs
    ]

    # Cerebellar folia lines clipped strictly inside the cerebellum
    folia = []
    for y_off in (-0.38, -0.43, -0.48, -0.53, -0.58):
        fx = np.linspace(0.20, 0.74, 90)
        fy = y_off + 0.028 * np.sin((fx - 0.20) * np.pi / 0.54)
        mask = points_in_polygon(fx, fy, cbx, cby)
        if np.count_nonzero(mask) > 4:
            idx = np.flatnonzero(mask)
            folia.append((fx[idx[1:-1]], fy[idx[1:-1]]))

    # Cortical ROIs in textbook left-lateral locations
    rois = {
        "PFC": (-0.56, 0.27),
        "M1": (-0.05, 0.40),
        "S1": (0.17, 0.22),
        "PPC": (0.50, 0.37),
        "V1": (0.83, 0.01),
    }

    # Smooth BOLD cortical activation field (z-score) masked strictly inside cerebrum
    gx = np.linspace(-1.02, 1.02, 220)
    gy = np.linspace(-0.56, 0.70, 160)
    xg, yg = np.meshgrid(gx, gy)

    hotspots = [
        # (x0, y0, sx, sy, angle_rad, amplitude)
        (-0.04, 0.38, 0.13, 0.17, 0.25, 5.1),   # M1 primary motor hotspot
        (0.16, 0.24, 0.12, 0.16, 0.20, 4.0),    # S1 somatosensory cluster
        (0.50, 0.36, 0.16, 0.13, -0.30, 3.8),   # PPC dorsal attention cluster
        (0.81, 0.01, 0.13, 0.16, 0.15, 4.6),    # V1 evoked visual pole
        (-0.56, 0.26, 0.17, 0.14, 0.35, 3.3),   # PFC executive cluster
        (-0.18, -0.28, 0.14, 0.09, -0.25, 2.0), # mild auditory/temporal activation
    ]
    bold = np.zeros_like(xg)
    for x0, y0, sx, sy, ang, amp in hotspots:
        dx = xg - x0
        dy = yg - y0
        xr = dx * np.cos(ang) + dy * np.sin(ang)
        yr = -dx * np.sin(ang) + dy * np.cos(ang)
        bold += amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))

    # Shrink polygon slightly inward so contours stay strictly inside the ink outline
    cx_m = float(np.mean(cx[:-1]))
    cy_m = float(np.mean(cy[:-1]))
    in_x = cx_m + 0.975 * (cx - cx_m)
    in_y = cy_m + 0.975 * (cy - cy_m)
    inside_cortex = points_in_polygon(xg, yg, in_x, in_y)
    bold_masked = np.where(inside_cortex & (bold >= 1.35), np.clip(bold, 0.0, 5.2), np.nan)

    # Functional-connectivity edges (src, dst, bend, linewidth, alpha)
    connections = [
        ("V1", "PPC", 0.12, 1.35, 0.86),
        ("PPC", "M1", 0.13, 1.45, 0.90),
        ("S1", "M1", -0.07, 1.25, 0.84),
        ("PFC", "M1", 0.14, 1.20, 0.82),
        ("PFC", "S1", -0.14, 0.95, 0.62),
    ]

    return (cx, cy), (cbx, cby), (stx, sty), sulci, folia, (gx, gy, bold_masked), rois, connections


def quadratic_arc(
    p0: tuple[float, float], p1: tuple[float, float], bend: float, n_pts: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth quadratic Bezier connectivity arc between two cortical ROIs."""
    x0, y0 = p0
    x1, y1 = p1
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = x1 - x0, y1 - y0
    norm = max(float(np.hypot(dx, dy)), 1e-6)
    nx, ny = -dy / norm, dx / norm
    cx = mx + bend * nx
    cy = my + bend * ny
    t = np.linspace(0.0, 1.0, n_pts)
    bx = (1.0 - t) ** 2 * x0 + 2.0 * (1.0 - t) * t * cx + t**2 * x1
    by = (1.0 - t) ** 2 * y0 + 2.0 * (1.0 - t) * t * cy + t**2 * y1
    return bx, by


def rate_profile(
    t_ms: np.ndarray,
    *,
    baseline: float,
    peak_gain: float,
    peak_t: float,
    rise_sigma: float,
    decay_tau: float,
    rebound_depth: float,
    rebound_t: float,
    rebound_sigma: float,
) -> np.ndarray:
    """Biophysically inspired asymmetric evoked firing rate envelope (Hz)."""
    dt = t_ms - peak_t
    evoked = np.where(
        dt < 0.0,
        np.exp(-0.5 * (dt / rise_sigma) ** 2),
        np.exp(-dt / decay_tau),
    )
    onset_gate = 0.5 * (1.0 + np.tanh((t_ms - 26.0) / 8.0))
    rebound = rebound_depth * np.exp(-0.5 * ((t_ms - rebound_t) / rebound_sigma) ** 2)
    rate = baseline + peak_gain * evoked * onset_gate - rebound
    return np.clip(rate, 0.8, None)


def simulate_spiking_population(
    rng: np.random.Generator,
    n_exc: int = 30,
    n_inh: int = 10,
    n_trials: int = 36,
    t_start: float = -200.0,
    t_end: float = 600.0,
    dt_ms: float = 1.0,
):
    """Simulate inhomogeneous Poisson spike trains with refractory periods."""
    pad_ms = 80.0
    t_pad = np.arange(t_start - pad_ms, t_end + pad_ms + dt_ms, dt_ms)
    keep = (t_pad >= t_start) & (t_pad <= t_end)
    t_ms = t_pad[keep]
    n_bins = t_ms.size
    dt_s = dt_ms * 1e-3

    exc_lat = np.sort(rng.normal(76.0, 12.0, n_exc))
    exc_gain = rng.uniform(0.78, 1.28, n_exc)
    exc_base = rng.uniform(5.0, 9.5, n_exc)

    inh_lat = np.sort(rng.normal(66.0, 9.0, n_inh))
    inh_gain = rng.uniform(0.84, 1.22, n_inh)
    inh_base = rng.uniform(13.0, 19.0, n_inh)

    def _draw_raster(lats, gains, bases, peak_amp, rise_s, decay_t, reb_d, reb_t):
        spikes = []
        for lat, gain, base in zip(lats, gains, bases):
            r = rate_profile(
                t_ms,
                baseline=base,
                peak_gain=peak_amp * gain,
                peak_t=lat,
                rise_sigma=rise_s,
                decay_tau=decay_t,
                rebound_depth=reb_d,
                rebound_t=reb_t,
                rebound_sigma=58.0,
            )
            raw = rng.random(n_bins) < (r * dt_s)
            idx = np.flatnonzero(raw)
            kept = []
            last = -10
            for k in idx:
                if k - last >= 3:
                    kept.append(t_ms[k])
                    last = k
            spikes.append(np.asarray(kept, dtype=np.float64))
        return spikes

    exc_raster = _draw_raster(
        exc_lat, exc_gain, exc_base, peak_amp=46.0, rise_s=18.0, decay_t=56.0, reb_d=4.6, reb_t=255.0
    )
    inh_raster = _draw_raster(
        inh_lat, inh_gain, inh_base, peak_amp=68.0, rise_s=15.0, decay_t=50.0, reb_d=7.8, reb_t=250.0
    )

    sigma_ms = 14.0
    half_w = int(4 * sigma_ms)
    k_grid = np.arange(-half_w, half_w + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k_grid / sigma_ms) ** 2)
    kernel /= kernel.sum()

    def _simulate_psth(lats, gains, bases, peak_amp, rise_s, decay_t, reb_d, reb_t):
        unit_rates = np.vstack(
            [
                rate_profile(
                    t_pad,
                    baseline=base,
                    peak_gain=peak_amp * gain,
                    peak_t=lat,
                    rise_sigma=rise_s,
                    decay_tau=decay_t,
                    rebound_depth=reb_d,
                    rebound_t=reb_t,
                    rebound_sigma=58.0,
                )
                for lat, gain, base in zip(lats, gains, bases)
            ]
        )
        trial_psth = np.empty((n_trials, n_bins), dtype=np.float64)
        for tr in range(n_trials):
            trial_mod = rng.normal(1.0, 0.14)
            counts = rng.poisson(np.clip(unit_rates * trial_mod * dt_s, 0.0, None))
            pop_rate = counts.mean(axis=0) / dt_s
            smooth = np.convolve(pop_rate, kernel, mode="same")
            trial_psth[tr] = smooth[keep]
        mean = trial_psth.mean(axis=0)
        sem = trial_psth.std(axis=0, ddof=1) / np.sqrt(n_trials)
        return mean, 1.96 * sem

    exc_mean, exc_ci = _simulate_psth(
        exc_lat, exc_gain, exc_base, peak_amp=46.0, rise_s=18.0, decay_t=56.0, reb_d=4.6, reb_t=255.0
    )
    inh_mean, inh_ci = _simulate_psth(
        inh_lat, inh_gain, inh_base, peak_amp=68.0, rise_s=15.0, decay_t=50.0, reb_d=7.8, reb_t=250.0
    )

    return t_ms, exc_raster, inh_raster, exc_mean, exc_ci, inh_mean, inh_ci


def simulate_lfp_spectrogram(
    rng: np.random.Generator,
    n_trials: int = 32,
    fs: float = 1000.0,
    t_start: float = -200.0,
    t_end: float = 600.0,
):
    """Synthesize multi-trial LFP signals and compute Morlet wavelet power (dB)."""
    pad_ms = 200.0
    t_pad = np.arange(t_start - pad_ms, t_end + pad_ms + 1.0, 1.0)
    t_s = t_pad * 1e-3
    n_pts = t_pad.size

    freqs = np.linspace(4.0, 100.0, 88)
    fft_freqs = np.fft.rfftfreq(n_pts, d=1.0 / fs)
    pink_scale = 1.0 / np.maximum(fft_freqs, 1.5) ** 0.72
    pink_scale[0] = 0.0

    gamma_env = (
        np.exp(-0.5 * ((t_pad - 148.0) / 66.0) ** 2)
        * 0.5
        * (1.0 + np.tanh((t_pad - 42.0) / 14.0))
    )
    erp_wave = (
        -1.35 * np.exp(-0.5 * ((t_pad - 72.0) / 19.0) ** 2)
        + 0.95 * np.exp(-0.5 * ((t_pad - 148.0) / 34.0) ** 2)
        - 0.25 * np.exp(-0.5 * ((t_pad - 255.0) / 48.0) ** 2)
    )

    w_len = 513
    t_w = (np.arange(w_len) - w_len // 2) / fs
    n_fft = 1 << int(np.ceil(np.log2(n_pts + w_len - 1)))
    wavelets_fft = np.empty((freqs.size, n_fft), dtype=np.complex128)
    for idx, f0 in enumerate(freqs):
        n_cycles = np.clip(3.2 + 0.055 * f0, 3.5, 8.5)
        sigma_t = n_cycles / (2.0 * np.pi * f0)
        w = np.exp(-0.5 * (t_w / sigma_t) ** 2) * np.exp(2.0j * np.pi * f0 * t_w)
        w /= np.sqrt(np.sum(np.abs(w) ** 2))
        wavelets_fft[idx] = np.fft.fft(w, n=n_fft)

    power_accum = np.zeros((freqs.size, n_pts), dtype=np.float64)
    lfp_sum = np.zeros(n_pts, dtype=np.float64)

    for _ in range(n_trials):
        white = rng.standard_normal(n_pts)
        pink = np.fft.irfft(np.fft.rfft(white) * pink_scale, n=n_pts)
        pink = 0.54 * pink / np.std(pink)

        f_theta = rng.uniform(6.4, 7.6)
        phi_theta = rng.uniform(0.0, 2.0 * np.pi)
        theta_amp = 0.44 + 0.12 * np.exp(-0.5 * ((t_pad - 115.0) / 135.0) ** 2)
        theta = theta_amp * np.sin(2.0 * np.pi * f_theta * t_s + phi_theta)

        f_gamma = rng.uniform(47.0, 56.0)
        phi_gamma = rng.uniform(0.0, 2.0 * np.pi)
        gamma = (1.12 * gamma_env) * np.sin(2.0 * np.pi * f_gamma * t_s + phi_gamma)

        lfp = pink + theta + gamma + rng.normal(1.0, 0.12) * erp_wave
        lfp_sum += lfp

        sig_fft = np.fft.fft(lfp, n=n_fft)
        conv = np.fft.ifft(sig_fft[None, :] * wavelets_fft, axis=1)
        start = w_len // 2
        spec = conv[:, start : start + n_pts]
        power_accum += np.abs(spec) ** 2

    mean_power = power_accum / n_trials
    mean_lfp = lfp_sum / n_trials

    keep = (t_pad >= t_start) & (t_pad <= t_end)
    t_out = t_pad[keep]
    power_crop = mean_power[:, keep]
    lfp_crop = mean_lfp[keep]

    whitened = power_crop * (freqs[:, None] / 14.0) ** 0.56
    power_db = 10.0 * np.log10(np.maximum(whitened, 1e-9))
    power_db -= np.percentile(power_db, 10.0)
    max_p = float(np.percentile(power_db, 99.8))
    if max_p > 1e-6:
        power_db = power_db * (18.8 / max_p)
    power_db = np.clip(power_db, 0.0, 20.0)

    return t_out, freqs, power_db, lfp_crop


def build_figure(out_path: Path, dpi: int = 240) -> tuple[float, tuple[int, int]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    (
        (cx, cy),
        (cbx, cby),
        (stx, sty),
        sulci,
        folia,
        (gx, gy, bold_masked),
        rois,
        connections,
    ) = build_anatomical_brain()
    t_ms, exc_raster, inh_raster, exc_mean, exc_ci, inh_mean, inh_ci = (
        simulate_spiking_population(rng)
    )
    t_lfp, freqs, power_db, mean_lfp = simulate_lfp_spectrogram(rng)

    with plt.rc.context(EDITORIAL_RC):
        fig, axs = plt.subplots(
            nrows=2,
            ncols=2,
            figsize=(7.2, 4.6),
            share=False,
        )
        fig.subplots_adjust(
            left=0.072,
            right=0.925,
            bottom=0.095,
            top=0.795,
            wspace=0.30,
            hspace=0.47,
        )

        # Editorial header matching Plotato showcase plates
        fig.text(
            0.032,
            0.955,
            "Neuroscience and Electrophysiology",
            fontsize=12.6,
            weight="bold",
            color=INK,
            ha="left",
            va="top",
        )
        fig.text(
            0.032,
            0.896,
            "Cortical BOLD activation, functional connectivity, population spiking, and evoked LFP oscillations",
            fontsize=7.45,
            color=INK_MUTED,
            ha="left",
            va="top",
        )

        # ------------------------------------------------------------------
        # (a) Anatomical Left-Lateral Human Brain: BOLD Map, Connectivity & Probe
        # ------------------------------------------------------------------
        ax0 = axs[0]
        ax0.axis("off")

        # Brainstem & cerebellum tucked cleanly behind cerebrum
        ax0.add_polygon(
            np.column_stack([stx, sty]),
            facecolor=STEM_FILL,
            edgecolor=INK,
            linewidth=0.82,
            alpha=1.0,
            zorder=1,
        )
        ax0.add_polygon(
            np.column_stack([cbx, cby]),
            facecolor=CEREB_FILL,
            edgecolor=INK,
            linewidth=0.88,
            alpha=1.0,
            zorder=2,
        )
        for fx, fy in folia:
            ax0.plot(fx, fy, color=FOLIA_INK, lw=0.48, alpha=0.88, zorder=3)

        # Archival stone cerebrum surface fill
        ax0.add_polygon(
            np.column_stack([cx, cy]),
            facecolor=BRAIN_FILL,
            edgecolor="none",
            alpha=1.0,
            zorder=4,
        )

        # Masked BOLD cortical activation hotspots strictly inside cerebrum (silky wada_terra)
        ax0.contourf(
            gx,
            gy,
            bold_masked,
            levels=np.linspace(1.4, 5.1, 16),
            cmap="wada_terra",
            vmin=-2.6,
            vmax=5.1,
            alpha=0.82,
            discrete=False,
            zorder=5,
        )

        # Crisp anatomical sulcal landmarks rendered over the cortical wash
        for sx_arr, sy_arr, slw, sal in sulci:
            ax0.plot(sx_arr, sy_arr, color=SULCUS_INK, lw=slw, alpha=sal, zorder=6)

        # Crisp outer cerebrum ink silhouette
        ax0.plot(cx, cy, color=INK, lw=1.15, zorder=7)

        # Functional-connectivity curved arcs between labeled cortical ROIs
        for src, dst, bend, lw_arc, al_arc in connections:
            bx, by = quadratic_arc(rois[src], rois[dst], bend=bend)
            ax0.plot(bx, by, color=BG_WHITE, lw=lw_arc + 1.0, alpha=0.62, zorder=8)
            ax0.plot(bx, by, color=INDIGO, lw=lw_arc, alpha=al_arc, zorder=9)

        # Cortical ROI nodes and clean non-overlapping labels
        roi_label_offsets = {
            "PFC": (-0.04, -0.14, "center", "top"),
            "M1": (-0.15, 0.04, "right", "bottom"),
            "S1": (0.06, -0.09, "left", "top"),
            "PPC": (0.10, 0.08, "left", "bottom"),
            "V1": (-0.06, -0.12, "right", "top"),
        }
        for name, (rx, ry) in rois.items():
            is_probe = name == "M1"
            ax0.scatter(
                [rx],
                [ry],
                color=VERMILION if is_probe else INDIGO,
                edgecolor=BG_WHITE,
                linewidth=0.95,
                s=28.0 if is_probe else 19.0,
                zorder=11,
            )
            ox, oy, ha_l, va_l = roi_label_offsets[name]
            ax0.text(
                rx + ox,
                ry + oy,
                name,
                color=VERMILION if is_probe else INK,
                fontsize=6.1,
                weight="bold",
                ha=ha_l,
                va=va_l,
                bbox={
                    "facecolor": BG_WHITE,
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 0.7,
                },
                zorder=12,
            )

        # Subtle microelectrode recording probe descending into M1 gyrus
        m1x, m1y = rois["M1"]
        probe_top = (m1x - 0.07, 0.78)
        ax0.plot(
            [probe_top[0], m1x],
            [probe_top[1], m1y],
            color=INK,
            lw=1.35,
            zorder=10,
        )
        ax0.scatter(
            [probe_top[0]],
            [probe_top[1]],
            color=INK,
            marker="s",
            s=11.0,
            zorder=11,
        )
        ax0.text(
            probe_top[0] - 0.07,
            probe_top[1] - 0.01,
            "M1 probe",
            color=VERMILION,
            fontsize=5.9,
            weight="bold",
            ha="right",
            va="center",
            zorder=12,
        )

        # Subtle anatomical orientation (A = Anterior, P = Posterior) and clean visual key
        ax0.text(-1.02, 0.01, "A", color=SLATE, fontsize=5.8, weight="bold", ha="right", va="center")
        ax0.text(1.03, 0.01, "P", color=SLATE, fontsize=5.8, weight="bold", ha="left", va="center")

        # Compact inline visual key tucked cleanly in lower-left empty whitespace
        ax0.scatter([-1.36], [-0.55], color="#C85D3B", s=17.0, alpha=0.88, zorder=10)
        ax0.text(
            -1.27,
            -0.55,
            r"BOLD ($z > 1.4$)",
            color="#8A2A22",
            fontsize=5.7,
            ha="left",
            va="center",
        )
        ax0.plot([-1.41, -1.31], [-0.68, -0.68], color=INDIGO, lw=1.3, zorder=10)
        ax0.text(
            -1.27,
            -0.68,
            "Coupling",
            color=INDIGO,
            fontsize=5.7,
            ha="left",
            va="center",
        )

        ax0.format(
            xlim=(-1.46, 1.38),
            ylim=(-0.78, 0.84),
            aspect="equal",
            title="(a) Cortical activation & functional network",
            titleloc="l",
            grid=False,
        )

        # ------------------------------------------------------------------
        # (b) Cortical Population Spike Raster (n = 40 units from M1 probe)
        # ------------------------------------------------------------------
        ax1 = axs[1]
        ax1.axvspan(0.0, 200.0, color=STIM_WASH, alpha=0.85, zorder=0)
        ax1.axvline(0.0, color=SLATE, ls="--", lw=0.85, alpha=0.9, zorder=2)

        exc_x = np.concatenate(exc_raster)
        exc_y = np.concatenate(
            [np.full(sp.size, i + 1.0) for i, sp in enumerate(exc_raster)]
        )
        ax1.vlines(
            exc_x,
            exc_y - 0.36,
            exc_y + 0.36,
            color=INDIGO,
            lw=0.72,
            alpha=0.9,
            zorder=4,
        )

        inh_x = np.concatenate(inh_raster)
        inh_y = np.concatenate(
            [np.full(sp.size, 31.0 + i) for i, sp in enumerate(inh_raster)]
        )
        ax1.vlines(
            inh_x,
            inh_y - 0.36,
            inh_y + 0.36,
            color=VERMILION,
            lw=0.78,
            alpha=0.92,
            zorder=4,
        )

        ax1.axhline(30.5, color="#CBD5E1", ls=":", lw=0.75, zorder=3)
        ax1.text(
            580.0,
            35.5,
            r"FS inhibitory ($n = 10$)",
            color=VERMILION,
            fontsize=6.0,
            weight="bold",
            ha="right",
            va="center",
            bbox={"facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 1.6},
        )
        ax1.text(
            580.0,
            5.0,
            r"RS excitatory ($n = 30$)",
            color=INDIGO,
            fontsize=6.0,
            weight="bold",
            ha="right",
            va="center",
            bbox={"facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 1.6},
        )
        ax1.text(
            100.0,
            45.6,
            "Stimulus",
            color="#8C5A44",
            fontsize=5.9,
            ha="center",
            va="top",
        )

        ax1.format(
            xlim=(-200.0, 600.0),
            ylim=(0.0, 47.0),
            xticks=[-200, 0, 200, 400, 600],
            yticks=[1, 10, 20, 30, 40],
            xlabel=r"Time ($t$, ms)",
            ylabel=r"Neuron index ($n$)",
            title="(b) M1 population spike raster",
            titleloc="l",
            grid=False,
        )

        # ------------------------------------------------------------------
        # (c) Trial-Averaged Firing Rate (PSTH) & Population Response
        # ------------------------------------------------------------------
        ax2 = axs[2]
        ax2.axvspan(0.0, 200.0, color=STIM_WASH, alpha=0.85, zorder=0)
        ax2.axvline(0.0, color=SLATE, ls="--", lw=0.85, alpha=0.9, zorder=2)

        ax2.fill_between(
            t_ms,
            np.clip(inh_mean - inh_ci, 0.0, None),
            inh_mean + inh_ci,
            color=VERMILION,
            alpha=0.18,
            zorder=3,
        )
        ax2.fill_between(
            t_ms,
            np.clip(exc_mean - exc_ci, 0.0, None),
            exc_mean + exc_ci,
            color=INDIGO,
            alpha=0.18,
            zorder=3,
        )
        ax2.plot(
            t_ms,
            inh_mean,
            color=VERMILION,
            lw=1.7,
            label="Inhibitory (FS)",
            zorder=5,
        )
        ax2.plot(
            t_ms,
            exc_mean,
            color=INDIGO,
            lw=1.7,
            label="Excitatory (RS)",
            zorder=5,
        )

        peak_i = int(np.argmax(inh_mean))
        t_pk = float(t_ms[peak_i])
        r_pk = float(inh_mean[peak_i])
        ax2.scatter(
            [t_pk],
            [r_pk],
            color=VERMILION,
            edgecolor=BG_WHITE,
            linewidth=0.8,
            s=22.0,
            zorder=6,
        )
        ax2.annotate(
            f"Peak ({t_pk:.0f} ms)",
            xy=(t_pk + 5.0, r_pk - 1.5),
            xytext=(150.0, 49.0),
            fontsize=6.1,
            color=VERMILION,
            weight="bold",
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.75},
        )
        ax2.text(
            100.0,
            92.5,
            "Stimulus",
            color="#8C5A44",
            fontsize=5.9,
            ha="center",
            va="top",
        )
        ax2.legend(loc="ur", frameon=False, fontsize=6.2)
        ax2.format(
            xlim=(-200.0, 600.0),
            ylim=(0.0, 96.0),
            xticks=[-200, 0, 200, 400, 600],
            yticks=[0, 20, 40, 60, 80],
            xlabel=r"Time ($t$, ms)",
            ylabel=r"Firing rate ($r$, Hz)",
            title="(c) Trial-averaged population PSTH",
            titleloc="l",
            grid=True,
            gridcolor=GRID_LIGHT,
            gridlinewidth=0.5,
        )

        # ------------------------------------------------------------------
        # (d) Stimulus-Evoked LFP Time-Frequency Spectrogram & Mean LFP Trace
        # ------------------------------------------------------------------
        ax3 = axs[3]
        ax3.pcolormesh(
            t_lfp,
            freqs,
            power_db,
            cmap="wada_sunset",
            vmin=0.0,
            vmax=20.0,
            discrete=False,
            colorbar="r",
            colorbar_kw={
                "label": "Power (dB)",
                "width": 0.08,
                "pad": 0.06,
                "ticks": [0, 5, 10, 15, 20],
            },
        )
        ax3.contour(
            t_lfp,
            freqs,
            power_db,
            levels=[11.0, 15.0],
            colors=[CREAM],
            linewidths=0.6,
            alpha=0.68,
            discrete=False,
            zorder=4,
        )
        ax3.axvline(0.0, color=CREAM, ls="--", lw=0.9, alpha=0.92, zorder=5)
        ax3.axvline(200.0, color=CREAM, ls=":", lw=0.7, alpha=0.55, zorder=5)

        lfp_scaled = 85.5 + 4.2 * (mean_lfp / np.max(np.abs(mean_lfp)))
        ax3.plot(t_lfp, lfp_scaled, color=CREAM, lw=0.95, alpha=0.9, zorder=6)
        ax3.text(
            582.0,
            97.5,
            "Mean LFP",
            color=CREAM,
            fontsize=5.7,
            ha="right",
            va="top",
        )
        ax3.text(
            152.0,
            71.0,
            r"$\gamma$ burst",
            color=CREAM,
            fontsize=6.2,
            weight="bold",
            ha="center",
            va="bottom",
        )
        ax3.text(
            475.0,
            16.5,
            r"$\theta$ baseline",
            color=CREAM,
            fontsize=5.9,
            ha="center",
            va="bottom",
        )

        ax3.format(
            xlim=(-200.0, 600.0),
            ylim=(4.0, 100.0),
            xticks=[-200, 0, 200, 400, 600],
            yticks=[10, 30, 50, 70, 90],
            xlabel=r"Time ($t$, ms)",
            ylabel=r"Frequency ($f$, Hz)",
            title="(d) Evoked LFP spectrogram & mean trace",
            titleloc="l",
            grid=False,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.save(str(out_path), dpi=dpi, facecolor=BG_WHITE)

    elapsed = time.perf_counter() - t0
    return elapsed, (int(round(7.2 * dpi)), int(round(4.6 * dpi)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the Neuroscience & Electrophysiology showcase figure in Plotato."
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional output image path (defaults to neuroscience_electrophysiology.png)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (default: neuroscience_electrophysiology.png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=240,
        help="Output PNG resolution in DPI (default: 240)",
    )
    args = parser.parse_args()
    out_path = args.out or args.output or Path("neuroscience_electrophysiology.png")
    elapsed, dims = build_figure(out_path, dpi=args.dpi)
    print(f"Rendered {out_path} ({dims[0]}x{dims[1]} px @ {args.dpi} DPI) in {elapsed:.3f} s")


if __name__ == "__main__":
    main()`,
  },
  {
    slug: "neuroscience-3d-brain",
    title: "Human Cortical Surface & 3D Connectome",
    image: "/images/showcase/neuroscience-3d-brain.png",
    alt: "Standalone 3D anatomical two-hemisphere human brain in MNI152 coordinates with sculpted gyri and sulci, cerebellum, brainstem, task-evoked cortical BOLD activation, and intra- and inter-hemispheric functional connectome pathways rendered natively in Plotato",
    span: 6,
    renderTime: "480 ms",
    dimensions: [1632, 1248],
    dpi: 240,
    code: String.raw`"""Render a standalone 3D Anatomical Human Brain showcase plate natively in Plotato.

Constructs a high-resolution, anatomically proportioned two-hemisphere human
cerebral cortex, sculpted gyral/sulcal relief (including longitudinal
interhemispheric fissure, Sylvian fissure, central sulcus, STS, and IPS),
bilateral cerebellar lobes with horizontal folia, and brainstem in MNI152
stereotactic millimeter coordinates. Overlays mocked task-evoked cortical BOLD
activation (z-score) with 3-point studio lighting and sulcal ambient occlusion,
plus 3D intra- and inter-hemispheric functional connectome arcs linking labeled
cortical ROIs (PFC, M1, S1, PPC, V1).

Usage:
    python examples/neuroscience_3d_brain.py
    python examples/neuroscience_3d_brain.py --out neuroscience_3d_brain.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import plotato as plt

# Pure white archival canvas & Sanzo Wada editorial tones
BG_WHITE = "#FFFFFF"
INK = "#1A1D21"
INK_MUTED = "#5C6470"
SLATE = "#6B7280"
SPINE_COLOR = "#333A45"

INDIGO = "#1D3557"      # Intra-hemispheric connectome pathways
VERMILION = "#C84B31"   # Primary active hub accent
TEAL = "#2D6A4F"        # Inter-hemispheric callosal bridges
OCHRE = "#D49A2A"       # Secondary highlight

# Register a cohesive Sanzo Wada archival-stone-to-terracotta cortical BOLD colormap
CORTEX_BOLD_STOPS = [
    (0.00, (0.925, 0.902, 0.863)),  # #ECE6DC archival cortical parchment
    (0.24, (0.918, 0.875, 0.816)),  # warm sandstone threshold transition
    (0.45, (0.894, 0.706, 0.514)),  # soft amber-terracotta
    (0.68, (0.824, 0.447, 0.286)),  # wada_terra vermilion-terracotta (#D27249)
    (0.86, (0.702, 0.247, 0.180)),  # deep vermilion oxide
    (1.00, (0.490, 0.118, 0.102)),  # deep wada_terra crimson (#7D1E1A)
]

cmap_cortex_bold = plt.ContinuousColormap(
    ["#ECE6DC", "#EADFD0", "#E4B483", "#D27249", "#B33F2E", "#7D1E1A"],
    name="wada_cortex_bold",
)
plt.register_cmaps({"wada_cortex_bold": cmap_cortex_bold})

EDITORIAL_RC = {
    "figure.facecolor": BG_WHITE,
    "axes.facecolor": BG_WHITE,
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.65,
    "text.color": INK,
    "meta.color": INK,
    "tick.dir": "out",
    "tick.len": 2.6,
    "tick.width": 0.6,
    "tick.color": SPINE_COLOR,
    "tick.labelcolor": "#374151",
    "tick.labelsize": 6.6,
    "tick.minor": False,
    "legend.frameon": False,
    "legend.fontsize": 6.5,
    "title.color": INK,
    "title.size": 8.4,
    "title.weight": "bold",
    "label.color": INK,
    "label.size": 7.2,
    "label.pad": 4.0,
    "font.size": 7.4,
}


def sample_bold_cmap(vals: np.ndarray, vmin: float = 0.0, vmax: float = 5.2) -> np.ndarray:
    """Evaluate the archival-to-terracotta cortical BOLD colormap in RGB (0..1)."""
    t = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    stops_t = np.array([s[0] for s in CORTEX_BOLD_STOPS], dtype=np.float64)
    stops_rgb = np.array([s[1] for s in CORTEX_BOLD_STOPS], dtype=np.float64)
    rgb = np.empty(t.shape + (3,), dtype=np.float64)
    for ch in range(3):
        rgb[..., ch] = np.interp(t, stops_t, stops_rgb[:, ch])
    return rgb


def compute_grid_normals(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, flip_outward: bool = True
) -> np.ndarray:
    """Compute smooth unit outward surface normals on a 2D parametric mesh grid."""
    dx_u, dx_v = np.gradient(x)
    dy_u, dy_v = np.gradient(y)
    dz_u, dz_v = np.gradient(z)

    nx = dy_u * dz_v - dz_u * dy_v
    ny = dz_u * dx_v - dx_u * dz_v
    nz = dx_u * dy_v - dy_u * dx_v

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    n = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)

    if flip_outward:
        cx, cy, cz = float(np.mean(x)), float(np.mean(y)), float(np.mean(z))
        radial = np.stack([x - cx, y - cy, z - cz], axis=-1)
        if float(np.mean(np.sum(n * radial, axis=-1))) < 0.0:
            n = -n
    return n


def studio_shade(
    base_rgb: np.ndarray,
    normals: np.ndarray,
    sulc_depth: np.ndarray,
    view_dir: np.ndarray,
    *,
    ao_strength: float = 0.42,
    spec_strength: float = 0.13,
) -> np.ndarray:
    """Apply museum-grade 3-point studio lighting + sulcal ambient occlusion."""
    key_l = np.array([-0.46, 0.52, 0.72], dtype=np.float64)
    key_l /= np.linalg.norm(key_l)
    fill_l = np.array([0.65, -0.28, 0.40], dtype=np.float64)
    fill_l /= np.linalg.norm(fill_l)
    rim_l = np.array([0.25, -0.82, 0.51], dtype=np.float64)
    rim_l /= np.linalg.norm(rim_l)

    ndotl_key = np.clip(np.sum(normals * key_l, axis=-1), 0.0, 1.0)
    diff_key = 0.56 * (0.40 + 0.60 * ndotl_key)
    diff_fill = 0.24 * np.clip(np.sum(normals * fill_l, axis=-1), 0.0, 1.0)
    diff_rim = 0.14 * np.clip(np.sum(normals * rim_l, axis=-1), 0.0, 1.0)
    ambient = 0.24

    half_v = key_l + view_dir
    half_v /= np.linalg.norm(half_v)
    ndoth = np.clip(np.sum(normals * half_v, axis=-1), 0.0, 1.0)
    spec = spec_strength * (ndoth ** 18.0) * (1.0 - 0.75 * sulc_depth)

    ndotv = np.clip(np.sum(normals * view_dir, axis=-1), 0.0, 1.0)
    fresnel = 0.07 * ((1.0 - ndotv) ** 2.6)

    ao = 1.0 - ao_strength * np.clip(sulc_depth, 0.0, 1.0)
    illum = (ambient + diff_key + diff_fill + diff_rim) * ao

    rgb = base_rgb * illum[..., None] + (spec + fresnel)[..., None] * np.array(
        [1.0, 0.985, 0.96]
    )
    rgb -= (0.055 * sulc_depth)[..., None] * np.array([0.55, 0.44, 0.34])
    rgb = np.clip(rgb, 0.0, 1.0)

    rgba = np.ones(base_rgb.shape[:-1] + (4,), dtype=np.float64)
    rgba[..., :3] = rgb
    return rgba


def cortical_bold_field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Evaluate mocked task-evoked bilateral cortical BOLD z-score in MNI152 mm."""
    clusters = [
        # (x0, y0, z0, sx, sy, sz, amp)
        (-38.0, -14.0, 52.0, 17.0, 16.0, 15.0, 5.15),  # Left M1 (primary motor peak)
        (36.0, -16.0, 51.0, 16.0, 15.0, 14.0, 3.85),   # Right M1 (contralateral)
        (-48.0, -32.0, 44.0, 15.0, 14.0, 14.0, 4.15),  # Left S1 (somatosensory)
        (-36.0, -62.0, 44.0, 18.0, 17.0, 15.0, 4.10),  # Left PPC (dorsal attention)
        (34.0, -64.0, 44.0, 17.0, 16.0, 14.0, 3.45),   # Right PPC
        (-38.0, 38.0, 22.0, 18.0, 20.0, 16.0, 4.05),   # Left DLPFC (executive)
        (36.0, 40.0, 21.0, 17.0, 18.0, 15.0, 3.25),    # Right DLPFC
        (-16.0, -92.0, 4.0, 16.0, 15.0, 15.0, 4.80),   # Left V1 (visual pole)
        (16.0, -92.0, 4.0, 16.0, 15.0, 15.0, 4.50),    # Right V1
    ]
    field = np.zeros_like(x, dtype=np.float64)
    for x0, y0, z0, sx, sy, sz, amp in clusters:
        d2 = ((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2 + ((z - z0) / sz) ** 2
        field = np.maximum(field, amp * np.exp(-0.5 * d2))
    gate = 1.0 / (1.0 + np.exp(-2.8 * (field - 1.35)))
    return np.clip(field * gate, 0.0, 5.2)


def build_hemisphere(
    side: int,
    n_u: int = 112,
    n_v: int = 136,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a sculpted 3D cerebral hemisphere in MNI152 mm (side=-1 Left, +1 Right)."""
    theta = np.linspace(0.02, np.pi - 0.02, n_u)
    phi = np.linspace(0.0, 2.0 * np.pi, n_v)
    th, ph = np.meshgrid(theta, phi, indexing="ij")

    sy = np.cos(th)                  # -1 posterior (occipital) .. +1 anterior (frontal)
    sx = np.sin(th) * np.cos(ph)     # medial-lateral direction
    sz = np.sin(th) * np.sin(ph)     # inferior-superior direction

    lat = side * sx

    # Smooth medial-wall flattening with crisp dorsal parasagittal roll into longitudinal fissure
    med_blend = 0.5 * (1.0 + np.tanh(lat * 5.0))
    lat_shaped = med_blend * (np.maximum(lat, 0.0) ** 0.88) - (
        1.0 - med_blend
    ) * 0.055 * np.abs(np.minimum(lat, 0.0))

    # Realistic human A-P proportions: ~174 mm long, ~136 mm bilateral width, ~110 mm tall
    w_ap = 1.0 - 0.20 * np.maximum(sy, 0.0) ** 1.55 - 0.26 * np.maximum(-sy, 0.0) ** 1.65
    w_ap += 0.08 * np.exp(-((sy + 0.12) / 0.42) ** 2)

    h_ap = 1.0 - 0.16 * np.maximum(sy, 0.0) ** 1.75 - 0.24 * np.maximum(-sy, 0.0) ** 1.55
    h_ap += 0.07 * np.exp(-((sy + 0.06) / 0.44) ** 2)

    # Distinct longitudinal interhemispheric fissure widening gently toward poles
    fissure_gap = 3.6 + 3.4 * (sy ** 4) + 2.0 * np.maximum(-sz, 0.0) ** 2
    x = side * (
        fissure_gap
        + 63.0 * w_ap * np.maximum(lat_shaped, 0.0)
        + 63.0 * np.minimum(lat_shaped, 0.0)
    )
    y = -15.0 + 88.0 * sy
    z = 11.0 + 52.5 * h_ap * sz

    # Gentle parasagittal dip right along the longitudinal fissure rim for unmistakable cleft
    fissure_rim = np.exp(-((np.abs(x) - 5.5) / 6.5) ** 2) * np.maximum(sz, 0.0)
    z -= 4.2 * fissure_rim

    # Temporal lobe lateral-inferior bulge + rounded anterior temporal pole
    temp_y = np.exp(-((sy + 0.05) / 0.34) ** 2)
    temp_z = np.exp(-((sz + 0.48) / 0.34) ** 2)
    temp_lat = np.clip((lat - 0.16) / 0.65, 0.0, 1.0) ** 1.2
    temp_mask = temp_y * temp_z * temp_lat
    z -= 15.5 * temp_mask
    x += side * 6.0 * temp_mask
    y += 5.5 * temp_mask * np.exp(-((sy - 0.12) / 0.22) ** 2)

    # Orbital frontal upward concavity anterior to temporal pole
    orb_mask = 0.5 * (1.0 + np.tanh((sy - 0.28) * 5.0)) * np.maximum(-sz, 0.0) ** 1.35
    z += 16.0 * orb_mask

    # Tentorial bevel underneath occipital lobe to cradle cerebellum
    tent_mask = 0.5 * (1.0 + np.tanh((-sy - 0.30) * 4.5)) * np.maximum(-sz, 0.0) ** 1.25
    z += 22.0 * tent_mask

    # Gentle dorsal-pole curvature
    z -= 5.5 * np.maximum(sy, 0.0) ** 2.2 * (1.0 - 0.35 * np.maximum(sz, 0.0))
    z -= 4.5 * np.maximum(-sy, 0.0) ** 2.4 * np.maximum(sz, 0.0)

    # ------------------------------------------------------------------
    # Anatomical sulcal landmarks + crisp domain-warped cortical gyri/sulci
    # ------------------------------------------------------------------
    lat_vis = np.clip((lat + 0.08) / 0.42, 0.0, 1.0)

    # 1. Sylvian fissure (lateral sulcus)
    sylv_z = -7.0 - 0.32 * (y - 12.0) + 0.0020 * (y - 12.0) ** 2
    sylv_env = (
        np.exp(-((y + 8.0) / 34.0) ** 2)
        * np.clip((lat - 0.35) / 0.45, 0.0, 1.0)
        * (0.5 * (1.0 + np.tanh((y + 44.0) / 8.0)))
        * (0.5 * (1.0 + np.tanh((32.0 - y) / 8.0)))
    )
    sylv_groove = np.exp(-((z - sylv_z) / 4.8) ** 2) * sylv_env

    # 2. Central sulcus (Rolando) separating M1 and S1
    cent_y = -22.0 + 0.38 * (60.0 - z) + 3.0 * np.sin((z - 24.0) * 0.15)
    cent_env = (
        0.5 * (1.0 + np.tanh((z - 12.0) / 6.0))
        * np.clip((lat + 0.06) / 0.34, 0.0, 1.0)
    )
    cent_groove = np.exp(-((y - cent_y) / 4.0) ** 2) * cent_env

    # 3. Superior temporal sulcus (STS)
    sts_z = sylv_z - 15.5
    sts_env = np.exp(-((y + 14.0) / 34.0) ** 2) * np.clip((lat - 0.42) / 0.45, 0.0, 1.0)
    sts_groove = np.exp(-((z - sts_z) / 3.9) ** 2) * sts_env

    # 4. Intraparietal sulcus (IPS)
    ips_z = 42.0 - 0.22 * (-36.0 - y)
    ips_env = (
        0.5 * (1.0 + np.tanh((-26.0 - y) / 7.0))
        * 0.5 * (1.0 + np.tanh((y + 84.0) / 7.0))
        * np.clip((lat - 0.20) / 0.45, 0.0, 1.0)
    )
    ips_groove = np.exp(-((z - ips_z) / 4.0) ** 2) * ips_env

    # 5. Crisp multi-scale domain-warped gyral/sulcal folding
    xw = x * 0.125 + 0.58 * np.sin(y * 0.072 + z * 0.062)
    yw = y * 0.122 + 0.58 * np.cos(z * 0.070 - x * 0.058)
    zw = z * 0.125 + 0.52 * np.sin(x * 0.065 + y * 0.065)

    w1 = np.abs(np.sin(1.42 * yw + 0.92 * zw + 0.68 * np.sin(1.12 * xw)))
    w2 = np.abs(np.sin(1.34 * xw - 1.12 * zw + 0.72 * np.cos(1.16 * yw)))
    w3 = np.abs(np.sin(1.72 * yw - 0.84 * xw + 0.56 * np.sin(1.28 * zw)))
    sulc_organic = (
        0.46 * np.exp(-4.0 * w1)
        + 0.34 * np.exp(-4.0 * w2)
        + 0.20 * np.exp(-4.2 * w3)
    )
    pole_fade = np.clip(np.sin(th) / 0.22, 0.0, 1.0)
    sulc_organic *= (0.24 + 0.76 * lat_vis) * pole_fade

    # Add deep ambient occlusion along the medial longitudinal fissure wall
    fissure_ao = 0.55 * np.exp(-((np.abs(x) - 4.5) / 5.5) ** 2) * (1.0 - 0.5 * med_blend)

    total_sulc = np.clip(
        0.92 * sulc_organic
        + 0.98 * sylv_groove
        + 0.82 * cent_groove
        + 0.54 * sts_groove
        + 0.50 * ips_groove,
        0.0,
        1.25,
    )

    cx_h = side * 26.0
    cy_h = -15.0
    cz_h = 8.0
    rx, ry, rz = x - cx_h, y - cy_h, z - cz_h
    rn = np.sqrt(rx * rx + ry * ry + rz * rz) + 1e-9
    disp_mm = -4.0 * total_sulc
    x += disp_mm * (rx / rn)
    y += disp_mm * (ry / rn)
    z += disp_mm * (rz / rn)

    sulc_norm = np.clip(total_sulc / 1.02 + fissure_ao, 0.0, 1.0)
    return x, y, z, sulc_norm


def build_cerebellum_lobe(
    side: int, n_u: int = 46, n_v: int = 66
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct one sculpted cerebellar hemisphere with fine horizontal folia."""
    theta = np.linspace(0.03, np.pi - 0.03, n_u)
    phi = np.linspace(0.0, 2.0 * np.pi, n_v)
    th, ph = np.meshgrid(theta, phi, indexing="ij")

    sx = np.sin(th) * np.cos(ph)
    sy = np.sin(th) * np.sin(ph)
    sz = np.cos(th)

    x = side * (25.0 + 25.5 * sx)
    y = -65.0 + 22.5 * sy - 3.0 * np.abs(sx)
    z = -33.0 + 16.5 * sz - 2.5 * sy

    folia = 0.5 * (1.0 - np.cos(1.05 * (z + 0.08 * y)))
    folia *= np.clip(np.sin(th) / 0.24, 0.0, 1.0)
    r_disp = -1.25 * folia
    x += r_disp * sx
    y += r_disp * sy
    z += r_disp * sz
    return x, y, z, 0.62 * folia


def build_brainstem(
    n_u: int = 36, n_v: int = 44
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct an understated anatomical pons and tapering medulla."""
    u = np.linspace(0.0, 1.0, n_u)
    v = np.linspace(0.0, 2.0 * np.pi, n_v)
    uu, vv = np.meshgrid(u, v, indexing="ij")

    z = -18.0 - 44.0 * uu
    y_center = -24.0 - 11.5 * uu
    pons_bulge = 4.8 * np.exp(-((uu - 0.34) / 0.20) ** 2)
    rad_x = 13.5 * (1.0 - 0.40 * uu) + 0.55 * pons_bulge
    rad_y = 12.5 * (1.0 - 0.38 * uu) + pons_bulge * (0.5 + 0.5 * np.sin(vv))

    x = rad_x * np.cos(vv)
    y = y_center + rad_y * np.sin(vv)
    sulc = 0.14 * np.exp(-((np.cos(vv)) / 0.18) ** 2) * np.exp(-((uu - 0.35) / 0.25) ** 2)
    return x, y, z, sulc


def snap_to_surface(
    target: tuple[float, float, float],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    normals: np.ndarray,
    lift_mm: float = 3.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap a target MNI coordinate to the nearest cortical mesh vertex + outward lift."""
    tx, ty, tz = target
    d2 = (x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2
    idx = np.unravel_index(int(np.argmin(d2)), x.shape)
    pt = np.array([x[idx], y[idx], z[idx]], dtype=np.float64)
    nrm = normals[idx]
    return pt + lift_mm * nrm, nrm


def elevated_arc_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    arch_mm: float = 20.0,
    center: tuple[float, float, float] = (0.0, -15.0, 8.0),
    n_pts: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth 3D cubic Bezier connectome arc curving cleanly over the cortex."""
    c = np.array(center, dtype=np.float64)
    m = 0.5 * (p0 + p1)
    out = m - c
    out_norm = float(np.linalg.norm(out))
    out = np.array([0.0, 0.0, 1.0]) if out_norm < 1e-6 else out / out_norm

    c1 = 0.68 * p0 + 0.32 * p1 + arch_mm * out
    c2 = 0.32 * p0 + 0.68 * p1 + arch_mm * out
    t = np.linspace(0.0, 1.0, n_pts)[:, None]
    pts = (
        (1.0 - t) ** 3 * p0
        + 3.0 * (1.0 - t) ** 2 * t * c1
        + 3.0 * (1.0 - t) * t**2 * c2
        + t**3 * p1
    )
    return pts[:, 0], pts[:, 1], pts[:, 2]


def project_3d_to_axes_frac(
    pt: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    elev_deg: float,
    azim_deg: float,
    distance: float,
    aspect: float = 1.38,
    fov_deg: float = 38.0,
) -> tuple[float, float]:
    """Mirror Plotato's Camera3D perspective projection into 3D axes-fraction coordinates."""
    nx = (pt[0] - xlim[0]) / (xlim[1] - xlim[0]) - 0.5
    ny = (pt[1] - ylim[0]) / (ylim[1] - ylim[0]) - 0.5
    nz = (pt[2] - zlim[0]) / (zlim[1] - zlim[0]) - 0.5
    p = np.array([nx, ny, nz], dtype=np.float64)

    er = np.deg2rad(elev_deg)
    ar = np.deg2rad(azim_deg)
    eye = distance * np.array([np.cos(er) * np.cos(ar), np.cos(er) * np.sin(ar), np.sin(er)])
    f = -eye / np.linalg.norm(eye)
    up = np.array([0.0, 0.0, 1.0])
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)

    rel = p - eye
    xc = float(np.dot(rel, s))
    yc = float(np.dot(rel, u))
    zc = float(np.dot(rel, f))
    scale = 1.0 / np.tan(0.5 * np.deg2rad(fov_deg))
    ndc_x = (xc * scale / aspect) / max(zc, 1e-6)
    ndc_y = (yc * scale) / max(zc, 1e-6)
    return 0.5 + 0.5 * ndc_x, 0.5 + 0.5 * ndc_y


def build_figure(out_path: Path, dpi: int = 240) -> tuple[float, tuple[int, int]]:
    t0 = time.perf_counter()

    # 3/4 oblique left-anterior-superior view displaying BOTH hemispheres,
    # longitudinal interhemispheric fissure, Sylvian/temporal anatomy, and cerebellum
    elev_deg = 25.0
    azim_deg = 138.0
    distance = 2.24
    elev_r = np.deg2rad(elev_deg)
    azim_r = np.deg2rad(azim_deg)
    view_dir = np.array(
        [np.cos(elev_r) * np.cos(azim_r), np.cos(elev_r) * np.sin(azim_r), np.sin(elev_r)],
        dtype=np.float64,
    )

    # Build sculpted anatomical 3D surfaces in MNI152 stereotactic mm
    lx, ly, lz, l_sulc = build_hemisphere(-1)
    rx, ry, rz, r_sulc = build_hemisphere(+1)
    l_nrm = compute_grid_normals(lx, ly, lz)
    r_nrm = compute_grid_normals(rx, ry, rz)

    l_bold = cortical_bold_field(lx, ly, lz)
    r_bold = cortical_bold_field(rx, ry, rz)

    l_rgba = studio_shade(sample_bold_cmap(l_bold), l_nrm, l_sulc, view_dir)
    r_rgba = studio_shade(sample_bold_cmap(r_bold), r_nrm, r_sulc, view_dir)

    cb_parts = []
    for side in (-1, +1):
        cbx, cby, cbz, cb_sulc = build_cerebellum_lobe(side)
        cb_nrm = compute_grid_normals(cbx, cby, cbz)
        cb_base = np.broadcast_to(
            np.array([0.848, 0.816, 0.768], dtype=np.float64), cbx.shape + (3,)
        ).copy()
        cb_rgba = studio_shade(
            cb_base, cb_nrm, cb_sulc, view_dir, ao_strength=0.40, spec_strength=0.06
        )
        cb_parts.append((cbx, cby, cbz, cb_rgba))

    stx, sty, stz, st_sulc = build_brainstem()
    st_nrm = compute_grid_normals(stx, sty, stz)
    st_base = np.broadcast_to(
        np.array([0.884, 0.860, 0.824], dtype=np.float64), stx.shape + (3,)
    ).copy()
    st_rgba = studio_shade(
        st_base, st_nrm, st_sulc, view_dir, ao_strength=0.22, spec_strength=0.06
    )

    # Snap 3D cortical ROIs directly onto the sculpted hemisphere surfaces
    left_targets = {
        "PFC": (-42.0, 40.0, 22.0),
        "M1": (-40.0, -14.0, 52.0),
        "S1": (-50.0, -32.0, 44.0),
        "PPC": (-38.0, -64.0, 42.0),
        "V1": (-28.0, -86.0, 12.0),
    }
    right_targets = {
        "PFC_R": (40.0, 40.0, 21.0),
        "M1_R": (38.0, -16.0, 51.0),
        "PPC_R": (36.0, -64.0, 44.0),
    }
    roi_pts: dict[str, np.ndarray] = {}
    roi_nrms: dict[str, np.ndarray] = {}
    for name, tgt in left_targets.items():
        roi_pts[name], roi_nrms[name] = snap_to_surface(tgt, lx, ly, lz, l_nrm, lift_mm=3.5)
    for name, tgt in right_targets.items():
        roi_pts[name], roi_nrms[name] = snap_to_surface(tgt, rx, ry, rz, r_nrm, lift_mm=3.5)

    # Equal cubic MNI spans (176 mm each) keep 3D cortical proportions 100% undistorted
    xlim = (-88.0, 88.0)
    ylim = (-103.0, 73.0)
    zlim = (-78.0, 98.0)

    with plt.rc.context(EDITORIAL_RC):
        fig, ax = plt.subplots(
            nrows=1,
            ncols=1,
            proj="3d",
            figsize=(6.8, 5.2),
        )
        fig.subplots_adjust(left=0.05, right=0.80, bottom=0.10, top=0.79)
        axes_aspect = (0.75 * 6.8) / (0.69 * 5.2)

        # Editorial header matching Plotato showcase plates
        fig.text(
            0.036,
            0.955,
            "Human Cortical Surface & 3D Functional Connectome",
            fontsize=12.4,
            weight="bold",
            color=INK,
            ha="left",
            va="top",
        )
        fig.text(
            0.036,
            0.898,
            "Parametric two-hemisphere MNI152 cortex with task-evoked BOLD activation and white-matter pathways",
            fontsize=7.45,
            color=INK_MUTED,
            ha="left",
            va="top",
        )

        # Render brainstem, cerebellum, and both cerebral hemispheres via native Z-buffered 3D surface
        ax.plot_surface(stx, sty, stz, facecolors=st_rgba)
        for cbx, cby, cbz, cb_rgba in cb_parts:
            ax.plot_surface(cbx, cby, cbz, facecolors=cb_rgba)
        ax.plot_surface(rx, ry, rz, facecolors=r_rgba)
        ax.plot_surface(
            lx,
            ly,
            lz,
            facecolors=l_rgba,
            cmap="wada_cortex_bold",
            vmin=0.0,
            vmax=5.2,
            colorbar="r",
            colorbar_kw={
                "label": r"Cortical BOLD ($z$-score)",
                "width": 0.10,
                "pad": 0.14,
                "ticks": [0, 1, 2, 3, 4, 5],
            },
        )

        # 3D intra-hemispheric functional connectome pathways (deep indigo)
        intra_arcs = [
            ("V1", "PPC", 18.0, 3.2),
            ("PPC", "M1", 21.0, 3.4),
            ("S1", "M1", 12.0, 2.9),
            ("PFC", "M1", 23.0, 3.2),
            ("PFC", "PPC", 28.0, 2.2),
        ]
        for idx_a, (u, v, arch, lw_a) in enumerate(intra_arcs):
            ax_x, ax_y, ax_z = elevated_arc_3d(roi_pts[u], roi_pts[v], arch_mm=arch)
            ax.plot3d(
                ax_x,
                ax_y,
                ax_z,
                color=INDIGO,
                lw=lw_a,
                alpha=0.95,
                label="Intra-hemispheric pathway" if idx_a == 0 else None,
            )

        # 3D inter-hemispheric callosal bridges arching cleanly over longitudinal fissure (sage teal)
        callosal_arcs = [
            ("M1", "M1_R", 24.0, 3.0),
            ("PFC", "PFC_R", 22.0, 2.6),
            ("PPC", "PPC_R", 21.0, 2.5),
        ]
        for idx_c, (u, v, arch, lw_c) in enumerate(callosal_arcs):
            ax_x, ax_y, ax_z = elevated_arc_3d(roi_pts[u], roi_pts[v], arch_mm=arch)
            ax.plot3d(
                ax_x,
                ax_y,
                ax_z,
                color=TEAL,
                lw=lw_c,
                alpha=0.94,
                label="Callosal bridge (L to R)" if idx_c == 0 else None,
            )

        # 3D cortical ROI hub markers
        l_hub_coords = np.array([roi_pts[k] for k in ("PFC", "S1", "PPC", "V1")])
        ax.scatter3d(
            l_hub_coords[:, 0],
            l_hub_coords[:, 1],
            l_hub_coords[:, 2],
            color=INDIGO,
            s=48.0,
            alpha=0.98,
            label="Cortical ROI hub",
        )
        m1_pt = roi_pts["M1"]
        ax.scatter3d(
            [m1_pt[0]],
            [m1_pt[1]],
            [m1_pt[2]],
            color=VERMILION,
            s=64.0,
            alpha=0.98,
            label="Primary motor peak (M1)",
        )
        r_hub_coords = np.array([roi_pts[k] for k in ("PFC_R", "M1_R", "PPC_R")])
        ax.scatter3d(
            r_hub_coords[:, 0],
            r_hub_coords[:, 1],
            r_hub_coords[:, 2],
            color=TEAL,
            s=38.0,
            alpha=0.96,
        )

        # Crisp 3D leader stems and exact-projected non-overlapping ROI callout labels
        callout_specs = {
            "PFC": (np.array([-10.0, 20.0, -18.0]), "right", "top", INK),
            "M1": (np.array([-6.0, 6.0, 26.0]), "center", "bottom", VERMILION),
            "S1": (np.array([-20.0, -4.0, -24.0]), "left", "top", INK),
            "PPC": (np.array([-6.0, -16.0, 22.0]), "left", "bottom", INK),
            "V1": (np.array([-8.0, -24.0, 4.0]), "left", "center", INK),
        }
        for name, (offset_mm, ha_l, va_l, col_l) in callout_specs.items():
            p_start = roi_pts[name]
            p_end = p_start + offset_mm
            ax.plot3d(
                [p_start[0], p_end[0]],
                [p_start[1], p_end[1]],
                [p_start[2], p_end[2]],
                color=SPINE_COLOR,
                lw=0.9,
                alpha=0.85,
            )
            fx, fy = project_3d_to_axes_frac(
                p_end, xlim, ylim, zlim, elev_deg, azim_deg, distance, aspect=axes_aspect
            )
            ax.text(
                fx,
                fy,
                name,
                color=col_l,
                fontsize=7.0,
                weight="bold",
                ha=ha_l,
                va=va_l,
                bbox={"facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.86, "pad": 1.2},
                in_axes_fraction=True,
            )

        ax.view_init(elev=elev_deg, azim=azim_deg, distance=distance)
        ax.format(
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
            xticks=[-50, 0, 50],
            yticks=[-80, -40, 0, 40],
            xlabel=r"MNI $x$ (mm)",
            ylabel="",
            zlabel=r"MNI $z$ (mm)",
        )
        # Position MNI y label neatly along the lower-right projected Y-axis edge
        ax.text(
            0.78,
            0.04,
            r"MNI $y$ (mm)",
            fontsize=7.2,
            color=INK,
            ha="center",
            va="center",
            in_axes_fraction=True,
        )
        ax.legend(loc="ul", frameon=False, fontsize=6.4, bbox_to_anchor=(-0.07, 1.09))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.save(str(out_path), dpi=dpi, facecolor=BG_WHITE)

    elapsed = time.perf_counter() - t0
    return elapsed, (int(round(6.8 * dpi)), int(round(5.2 * dpi)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a standalone 3D Anatomical Human Brain figure in Plotato."
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional output image path (defaults to neuroscience_3d_brain.png)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (default: neuroscience_3d_brain.png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=240,
        help="Output PNG resolution in DPI (default: 240)",
    )
    args = parser.parse_args()
    out_path = args.out or args.output or Path("neuroscience_3d_brain.png")
    elapsed, dims = build_figure(out_path, dpi=args.dpi)
    print(f"Rendered {out_path} ({dims[0]}x{dims[1]} px @ {args.dpi} DPI) in {elapsed:.3f} s")


if __name__ == "__main__":
    main()`,
  },
];

export const ALL_SHOWCASE_ITEMS: readonly ShowcaseItem[] = [
  FEATURED_SHOWCASE,
  ...SHOWCASE_ITEMS,
];
