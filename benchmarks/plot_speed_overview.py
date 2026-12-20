"""Generate the MegaPlot v0.3.0 speed overview figure using MegaPlot itself."""

from pathlib import Path
import numpy as np
import megaplot as mplt


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    fig, axs = mplt.subplots(
        ncols=3,
        share=False,
        size_in=(13.2, 4.7),
        dpi=200,
    )
    fig.format(
        suptitle="MegaPlot v0.3.0 Performance Overview — Static Export, Embedded Ecosystems & Retained-GPU Interactivity",
        abc="(a)",
        abcloc="ul",
    )

    # Colorblind-safe scientific palette
    c_uplt = "#C44E52"     # muted crimson
    c_mpl = "#DD8452"      # warm amber
    c_emb = "#4C72B0"      # steel blue (MegaPlot + Embedded MPL)
    c_native = "#2A9D8F"   # crisp teal (MegaPlot Native Rust/GPU)
    c_inter = "#1D7874"    # deep teal (RetainedGpuScene)

    # ------------------------------------------------------------------
    # Panel (a): Static 150 DPI PNG Export (2D / Grid / 100k Scatter)
    # ------------------------------------------------------------------
    ax0 = axs[0, 0]
    cats_a = ["2×2 × 10k\nLine", "imshow\n1000×1000", "scatter\n100k pts"]
    x_a = np.arange(len(cats_a), dtype=float)
    w = 0.24

    vals_uplt = [258.5, 313.0, 232.7]
    vals_mpl = [135.3, 125.0, 139.4]
    vals_mplt = [9.9, 12.7, 24.0]

    ax0.bar(x_a - w, vals_uplt, width=w, color=c_uplt, label="UltraPlot (MPL)")
    ax0.bar(x_a, vals_mpl, width=w, color=c_mpl, label="Matplotlib")
    ax0.bar(x_a + w, vals_mplt, width=w, color=c_native, label="MegaPlot (Rust/GPU)")

    for i in range(len(cats_a)):
        ax0.annotate(f"{vals_uplt[i]:.0f}", xy=(x_a[i] - w, vals_uplt[i] * 1.18), ha="center", fontsize=7.0, color=c_uplt)
        ax0.annotate(f"{vals_mpl[i]:.0f}", xy=(x_a[i], vals_mpl[i] * 1.18), ha="center", fontsize=7.0, color=c_mpl)
        speedup = vals_uplt[i] / vals_mplt[i]
        ax0.annotate(f"{vals_mplt[i]:.1f}\n({speedup:.0f}×)", xy=(x_a[i] + w, vals_mplt[i] * 1.38), ha="center", fontsize=6.8, color=c_native)

    ax0.format(
        title="2D & Large-Data PNG Export (150 DPI)",
        ylabel="Render time (ms, log scale — lower is better)",
        yscale="log",
        ylim=(3.0, 900.0),
        xticks=x_a.tolist(),
        xticklabels=cats_a,
    )

    # ------------------------------------------------------------------
    # Panel (b): Geo & Astronomy Pipelines (1x2 PNG, 150 DPI)
    # ------------------------------------------------------------------
    ax1 = axs[0, 1]
    labels_b = [
        "UPLT+\nCartopy",
        "MPL+\nCartopy",
        "Mega+\nCartopy",
        "Mega\nOrtho",
        "MPL+\nAstropy",
        "Mega+\nAstropy",
        "Mega\nWCS",
        "Mega\nGlobe3D",
    ]
    vals_b = [1401.4, 155.4, 118.6, 5.74, 127.7, 72.9, 3.95, 5.51]
    cols_b = [c_uplt, c_mpl, c_emb, c_native, c_mpl, c_emb, c_native, c_native]
    x_b = np.arange(len(labels_b), dtype=float)

    ax1.bar([x_b[2]], [vals_b[2]], width=0.62, color=c_emb, label="MegaPlot + Embedded MPL")
    for i, (xv, yv, col) in enumerate(zip(x_b, vals_b, cols_b)):
        if i == 2:
            continue
        ax1.bar([xv], [yv], width=0.62, color=col)

    for i, (xv, yv, col) in enumerate(zip(x_b, vals_b, cols_b)):
        txt = f"{yv:.0f}" if yv >= 20 else f"{yv:.1f}"
        ax1.annotate(txt, xy=(xv, yv * 1.24), ha="center", fontsize=6.7, color=col)

    ax1.annotate("244×\nvs UPLT", xy=(3.0, 17.5), ha="center", fontsize=6.3, color=c_native)
    ax1.annotate("32×\nvs MPL", xy=(6.0, 13.5), ha="center", fontsize=6.3, color=c_native)

    ax1.format(
        title="Geo & Astronomy (1×2 PNG, 150 DPI)",
        ylabel="Render time (ms, log scale)",
        yscale="log",
        ylim=(2.0, 3500.0),
        xticks=x_b.tolist(),
        xticklabels=labels_b,
        tick_rotation_x=0,
    )

    # ------------------------------------------------------------------
    # Panel (c): Interactive RetainedGpuScene Pan / Zoom / Orbit
    # ------------------------------------------------------------------
    ax2 = axs[0, 2]
    labels_c = [
        "Globe3D\norbit",
        "Surf3D\n1000²",
        "WCS\n1000²",
        "Line\n1k",
        "imshow\n1000²",
        "Contf\n1000²",
        "Scat\n100k",
        "Rand\n100k",
    ]
    vals_c = [0.34, 0.44, 0.51, 0.78, 0.83, 0.85, 1.68, 6.38]
    x_c = np.arange(len(labels_c), dtype=float)

    ax2.bar(x_c, vals_c, width=0.60, color=c_inter, label="RetainedGpuScene (110 DPI BGRA)")
    ax2.axhline(6.94, color="#E76F51", linestyle="--", linewidth=1.0)
    ax2.axhline(16.67, color="#8D99AE", linestyle=":", linewidth=1.0)
    ax2.annotate("144 Hz budget (6.94 ms)", xy=(-0.3, 8.3), ha="left", fontsize=6.8, color="#C8553D")
    ax2.annotate("60 Hz budget (16.7 ms)", xy=(-0.3, 20.0), ha="left", fontsize=6.8, color="#6C757D")

    for xv, yv in zip(x_c, vals_c):
        fps = int(round(1000.0 / yv))
        y_pos = 9.4 if yv > 5.0 else yv * 1.38
        ax2.annotate(f"{yv:.2f}\n({fps}fps)", xy=(xv, y_pos), ha="center", fontsize=6.1, color=c_inter)

    ax2.format(
        title="Interactive Pan/Zoom/Orbit (GPUI)",
        ylabel="Frame latency (ms, log scale)",
        yscale="log",
        ylim=(0.2, 35.0),
        xticks=x_c.tolist(),
        xticklabels=labels_c,
    )

    fig.legend(loc="b", ncols=5)

    png_path = out_dir / "speed_overview_v030.png"
    svg_path = out_dir / "speed_overview_v030.svg"
    fig.save(png_path, dpi=200)
    fig.save(svg_path)
    print(f"Saved {png_path} and {svg_path}")


if __name__ == "__main__":
    main()
