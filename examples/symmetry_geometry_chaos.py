"""Render the 'Symmetry, Geometry & Chaos' five-panel showcase poster in Plotato.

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
    main()
