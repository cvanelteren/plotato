"""Tests for hierarchical clustering, dendrogram orientations, color tracks, z-scoring, and clustermaps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotato as plt
import pytest
import xarray as xr
from plotato.bio import clustermap, hierarchical_cluster
from plotato.colors import parse_color_rgba


def _assert_svg_pdf_png(
    fig_or_grid: plt.Figure | object,
    expected_svg_substrings: tuple[str, ...] = (),
    tmp_path: Path | None = None,
    stem: str = "clustermap",
) -> None:
    """Render to SVG, PDF, and PNG (memory and optional disk files) and validate outputs."""
    svg = fig_or_grid.to_svg()
    pdf = fig_or_grid.to_pdf()
    png = fig_or_grid.to_png(dpi=96.0, backend="cpu")

    assert "<svg" in svg and "</svg>" in svg
    for snippet in expected_svg_substrings:
        assert snippet in svg
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 500

    if tmp_path is not None:
        svg_path = tmp_path / f"{stem}.svg"
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        fig_or_grid.save(svg_path)
        fig_or_grid.save(pdf_path)
        fig_or_grid.save(png_path, dpi=96.0, backend="cpu")
        assert "<svg" in svg_path.read_text(encoding="utf-8")
        assert pdf_path.read_bytes().startswith(b"%PDF-")
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _planted_block_matrix(seed: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a shuffled 12x8 matrix with 3 row clusters and 2 column clusters."""
    rng = np.random.default_rng(seed)
    base = np.zeros((12, 8), dtype=np.float64)
    # 3 distinct row clusters (4 rows each) across 2 column blocks (4 cols each)
    base[0:4, 0:4] = 4.0
    base[0:4, 4:8] = -2.0
    base[4:8, 0:4] = -3.0
    base[4:8, 4:8] = 3.5
    base[8:12, 0:4] = 0.5
    base[8:12, 4:8] = 0.5
    base += rng.normal(0.0, 0.15, size=base.shape)

    row_perm = rng.permutation(12)
    col_perm = rng.permutation(8)
    shuffled = base[np.ix_(row_perm, col_perm)]
    true_row_group = row_perm // 4
    true_col_group = col_perm // 4
    return shuffled, true_row_group, true_col_group


def _count_contiguous_runs(labels: list[int]) -> int:
    """Count contiguous runs in a sequence of cluster labels."""
    if not labels:
        return 0
    runs = 1
    for prev, curr in zip(labels, labels[1:]):
        if curr != prev:
            runs += 1
    return runs


# ============================================================================
# 1. Linkage methods: Ward, average, complete (and single)
# ============================================================================


@pytest.mark.parametrize(
    ("method", "alias"),
    [
        ("ward", "ward"),
        ("average", "upgma"),
        ("complete", "max"),
        ("single", "min"),
    ],
)
def test_hierarchical_cluster_linkage_methods_and_planted_blocks(
    method: str,
    alias: str,
) -> None:
    mat, true_row_group, _ = _planted_block_matrix(seed=23)
    res = hierarchical_cluster(mat, metric="euclidean", method=method)
    res_alias = hierarchical_cluster(mat, metric="euclidean", method=alias)

    assert res["leaf_order"] == res_alias["leaf_order"]
    assert res["max_height"] == pytest.approx(res_alias["max_height"], rel=1e-12)

    order = res["leaf_order"]
    assert sorted(order) == list(range(mat.shape[0]))
    assert len(res["segments"]) == mat.shape[0] - 1
    assert res["max_height"] > 0.0

    # All 3 planted row clusters must remain contiguous after clustering.
    ordered_groups = [int(true_row_group[idx]) for idx in order]
    assert _count_contiguous_runs(ordered_groups) == 3

    # Each dendrogram segment is a 4-point U-shaped polyline with a horizontal merge bar.
    bar_heights = []
    for xs, ys in res["segments"]:
        assert len(xs) == 4 and len(ys) == 4
        assert np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))
        assert ys[1] == pytest.approx(ys[2], abs=1e-12)
        assert ys[1] >= ys[0] - 1e-12 and ys[2] >= ys[3] - 1e-12
        bar_heights.append(ys[1])
    assert max(bar_heights) == pytest.approx(res["max_height"], rel=1e-12)


def test_linkage_height_ordering_single_average_complete_and_ward() -> None:
    # Four points on the real line: [0], [1], [5], [8].
    # Between {0, 1} and {5, 8}: single=4, average=(5+8+4+7)/4=6.0, complete=8.
    pts = np.array([[0.0], [1.0], [5.0], [8.0]])
    h_single = hierarchical_cluster(pts, metric="euclidean", method="single")[
        "max_height"
    ]
    h_avg = hierarchical_cluster(pts, metric="euclidean", method="average")[
        "max_height"
    ]
    h_comp = hierarchical_cluster(pts, metric="euclidean", method="complete")[
        "max_height"
    ]
    h_ward = hierarchical_cluster(pts, metric="euclidean", method="ward")["max_height"]

    assert h_single == pytest.approx(4.0, rel=1e-12)
    assert h_avg == pytest.approx(6.0, rel=1e-12)
    assert h_comp == pytest.approx(8.0, rel=1e-12)
    assert h_single < h_avg < h_comp
    assert h_ward > 0.0


@pytest.mark.parametrize("method", ["ward", "average", "complete"])
def test_clustermap_renders_across_linkage_methods_and_backends(
    method: str,
    tmp_path: Path,
) -> None:
    mat, true_row_group, true_col_group = _planted_block_matrix(seed=11)
    grid = clustermap(
        mat,
        metric="euclidean",
        method=method,
        title=f"Clustermap ({method})",
        xlabel="Feature index ($j$)",
        ylabel="Sample index ($i$)",
        cbar_label="Signal intensity ($I$)",
    )

    assert sorted(grid.row_order) == list(range(mat.shape[0]))
    assert sorted(grid.col_order) == list(range(mat.shape[1]))
    assert _count_contiguous_runs([int(true_row_group[r]) for r in grid.row_order]) == 3
    assert _count_contiguous_runs([int(true_col_group[c]) for c in grid.col_order]) == 2
    assert grid.data2d.shape == mat.shape
    np.testing.assert_allclose(
        grid.data2d,
        mat[np.ix_(grid.row_order, grid.col_order)],
    )

    _assert_svg_pdf_png(
        grid,
        expected_svg_substrings=(
            f"Clustermap ({method})",
            "Feature index",
            "Sample index",
        ),
        tmp_path=tmp_path,
        stem=f"clustermap_{method}",
    )


# ============================================================================
# 2. Distance metrics: Euclidean vs correlation
# ============================================================================


def test_correlation_vs_euclidean_metric_separation() -> None:
    # Row 0 and Row 1 share an identical profile up to scale+offset (correlation distance = 0),
    # whereas Row 2 has smaller Euclidean distance to Row 0 but anti-correlated shape.
    base = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    mat = np.vstack(
        [
            base,
            10.0 * base + 50.0,  # perfect positive correlation with row 0, large L2 gap
            np.array(
                [0.2, 0.0, -0.1, 0.0, -0.2]
            ),  # close to row 0 in L2, negative correlation
        ]
    )

    corr_res = hierarchical_cluster(mat, metric="correlation", method="average")
    pearson_res = hierarchical_cluster(mat, metric="pearson", method="average")
    eucl_res = hierarchical_cluster(mat, metric="euclidean", method="ward")

    assert corr_res["leaf_order"] == pearson_res["leaf_order"]
    assert corr_res["max_height"] == pytest.approx(pearson_res["max_height"], rel=1e-12)

    # Under correlation distance, rows 0 and 1 merge at height ~0 before merging with row 2.
    corr_heights = sorted(seg[1][1] for seg in corr_res["segments"])
    assert corr_heights[0] == pytest.approx(0.0, abs=1e-12)
    assert corr_heights[1] > 1.0
    pos_0_corr = corr_res["leaf_order"].index(0)
    pos_1_corr = corr_res["leaf_order"].index(1)
    assert abs(pos_0_corr - pos_1_corr) == 1

    # Under Euclidean distance, rows 0 and 2 are adjacent (row 1 is far away).
    pos_0_eucl = eucl_res["leaf_order"].index(0)
    pos_2_eucl = eucl_res["leaf_order"].index(2)
    assert abs(pos_0_eucl - pos_2_eucl) == 1


def test_clustermap_correlation_vs_euclidean_dataframe(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    t = np.linspace(0.0, 2.0 * np.pi, 8)
    wave_a = np.sin(t)
    wave_b = np.cos(t)
    rows = np.vstack(
        [
            wave_a + rng.normal(0.0, 0.02, 8),
            5.0 * wave_a + 12.0 + rng.normal(0.0, 0.02, 8),
            wave_b + rng.normal(0.0, 0.02, 8),
            5.0 * wave_b + 12.0 + rng.normal(0.0, 0.02, 8),
        ]
    )
    df = pd.DataFrame(
        rows,
        index=["A_low", "A_high", "B_low", "B_high"],
        columns=[f"T{i}" for i in range(8)],
    )
    df.index.name = "Condition"
    df.columns.name = "Timepoint ($t$)"

    grid_corr = clustermap(
        df, metric="correlation", method="average", title="Correlation Metric"
    )
    grid_eucl = clustermap(
        df, metric="euclidean", method="complete", title="Euclidean Metric"
    )

    # Correlation groups A_low with A_high and B_low with B_high despite the 5x+12 offset.
    assert (
        abs(grid_corr.row_labels.index("A_low") - grid_corr.row_labels.index("A_high"))
        == 1
    )
    assert (
        abs(grid_corr.row_labels.index("B_low") - grid_corr.row_labels.index("B_high"))
        == 1
    )

    # Euclidean groups low-magnitude profiles together and high-magnitude profiles together.
    assert (
        abs(grid_eucl.row_labels.index("A_low") - grid_eucl.row_labels.index("B_low"))
        == 1
    )
    assert (
        abs(grid_eucl.row_labels.index("A_high") - grid_eucl.row_labels.index("B_high"))
        == 1
    )

    _assert_svg_pdf_png(
        grid_corr,
        expected_svg_substrings=("Correlation Metric", "A_low", "A_high", "Condition"),
        tmp_path=tmp_path,
        stem="clustermap_corr",
    )
    _assert_svg_pdf_png(
        grid_eucl,
        expected_svg_substrings=("Euclidean Metric", "B_low", "B_high"),
    )


# ============================================================================
# 3. Dendrogram orientations (top, bottom, left, right) & axis toggles
# ============================================================================


@pytest.mark.parametrize("orientation", ["top", "bottom", "left", "right"])
def test_add_dendrogram_all_four_orientations(orientation: str, tmp_path: Path) -> None:
    mat, _, _ = _planted_block_matrix(seed=5)
    n_rows = mat.shape[0]

    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    leaf_order = fig._handle.add_dendrogram(
        ax._id,
        mat,
        orientation=orientation,
        color="#1e293b",
        linewidth=1.5,
        metric="euclidean",
        method="ward",
    )
    ax.format(title=f"Dendrogram ({orientation})")

    assert sorted(leaf_order) == list(range(n_rows))

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    cfg = ax_spec["config"]
    assert cfg["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }
    assert cfg["xticks"] == []
    assert cfg["yticks"] == []
    assert len(ax_spec["series"]) == n_rows - 1

    all_x = [x for s in ax_spec["series"] for x in s["Line"]["x"]]
    all_y = [y for s in ax_spec["series"] for y in s["Line"]["y"]]

    if orientation == "top":
        assert cfg["xlim"] == pytest.approx([-0.5, n_rows - 0.5])
        assert cfg["ylim"][0] == pytest.approx(0.0)
        assert cfg["ylim"][1] > 0.0
        assert min(all_y) >= -1e-12
    elif orientation == "bottom":
        assert cfg["xlim"] == pytest.approx([-0.5, n_rows - 0.5])
        assert cfg["ylim"][0] < 0.0
        assert cfg["ylim"][1] == pytest.approx(0.0)
        assert max(all_y) <= 1e-12
    elif orientation == "left":
        assert cfg["ylim"] == pytest.approx([-0.5, n_rows - 0.5])
        assert cfg["xlim"][0] < 0.0
        assert cfg["xlim"][1] == pytest.approx(0.0)
        assert max(all_x) <= 1e-12
    elif orientation == "right":
        assert cfg["ylim"] == pytest.approx([-0.5, n_rows - 0.5])
        assert cfg["xlim"][0] == pytest.approx(0.0)
        assert cfg["xlim"][1] > 0.0
        assert min(all_x) >= -1e-12

    _assert_svg_pdf_png(
        fig,
        expected_svg_substrings=(f"Dendrogram ({orientation})",),
        tmp_path=tmp_path,
        stem=f"dendrogram_{orientation}",
    )


def test_clustermap_row_col_cluster_toggles_and_orientation_alignment() -> None:
    mat, _, _ = _planted_block_matrix(seed=7)

    # Row clustering only
    g_row = clustermap(
        mat,
        row_cluster=True,
        col_cluster=False,
        tree_kws={"color": "#0f766e", "lw": 1.6},
    )
    assert g_row.ax_row_dendrogram is not None
    assert g_row.ax_col_dendrogram is None
    assert g_row.row_linkage is not None
    assert g_row.col_linkage is None
    assert g_row.col_order == list(range(mat.shape[1]))

    spec_row = json.loads(g_row.fig.to_json())
    # Row dendrogram axis must use negative x (left orientation) and inverted y to match heatmap.
    row_dend_ax = spec_row["axes"][0]
    assert row_dend_ax["config"]["xlim"][0] < 0.0
    assert row_dend_ax["config"]["xlim"][1] == pytest.approx(0.0)
    assert row_dend_ax["config"]["invert_y"] is True
    assert row_dend_ax["series"][0]["Line"]["linewidth"] == pytest.approx(1.6)

    # Column clustering only
    g_col = clustermap(mat, row_cluster=False, col_cluster=True)
    assert g_col.ax_row_dendrogram is None
    assert g_col.ax_col_dendrogram is not None
    assert g_col.row_order == list(range(mat.shape[0]))
    spec_col = json.loads(g_col.fig.to_json())
    col_dend_ax = spec_col["axes"][0]
    assert col_dend_ax["config"]["ylim"][0] == pytest.approx(0.0)
    assert col_dend_ax["config"]["ylim"][1] > 0.0

    # Neither axis clustered
    g_none = clustermap(mat, row_cluster=False, col_cluster=False)
    assert g_none.ax_row_dendrogram is None
    assert g_none.ax_col_dendrogram is None
    assert g_none.row_order == list(range(mat.shape[0]))
    assert g_none.col_order == list(range(mat.shape[1]))
    np.testing.assert_allclose(g_none.data2d, mat)

    _assert_svg_pdf_png(g_row)
    _assert_svg_pdf_png(g_col)
    _assert_svg_pdf_png(g_none)


# ============================================================================
# 4. Row and column annotation color tracks
# ============================================================================


def _rgba_tuple(color_dict: dict[str, float]) -> tuple[float, float, float, float]:
    return (
        float(color_dict["r"]),
        float(color_dict["g"]),
        float(color_dict["b"]),
        float(color_dict["a"]),
    )


def test_row_and_col_color_tracks_categorical_and_explicit_reordering(
    tmp_path: Path,
) -> None:
    mat, true_row_group, true_col_group = _planted_block_matrix(seed=19)
    row_names = [f"Sample_{i}" for i in range(mat.shape[0])]
    col_names = [f"Gene_{j}" for j in range(mat.shape[1])]
    df = pd.DataFrame(mat, index=row_names, columns=col_names)

    # Pass row_colors in shuffled index order to verify index-based alignment before reordering.
    group_labels = pd.Series(
        [f"Cohort_{g}" for g in true_row_group],
        index=row_names,
        name="Cohort",
    ).iloc[::-1]
    explicit_row_hex = [
        "#e11d48" if i % 2 == 0 else "#0284c7" for i in range(mat.shape[0])
    ]
    row_tracks_df = pd.DataFrame(
        {
            "Cohort": group_labels,
            "BatchHex": pd.Series(explicit_row_hex, index=row_names),
        }
    )

    col_tracks = {
        "Module": [f"Mod_{g}" for g in true_col_group],
        "PanelRGB": [(0.1 + 0.1 * j, 0.5, 0.8) for j in range(mat.shape[1])],
    }

    grid = clustermap(
        df,
        metric="euclidean",
        method="ward",
        row_colors=row_tracks_df,
        col_colors=col_tracks,
        row_color_edgecolor="#ffffff",
        col_color_edgecolor="#ffffff",
        title="Annotated Clustermap",
    )

    assert grid.ax_row_colors is not None
    assert grid.ax_col_colors is not None
    assert "Cohort" in grid.row_color_palettes
    assert "BatchHex" not in grid.row_color_palettes
    assert "Module" in grid.col_color_palettes
    assert "PanelRGB" not in grid.col_color_palettes
    assert len(grid.row_color_palettes["Cohort"]) == 3
    assert len(grid.col_color_palettes["Module"]) == 2

    spec = json.loads(grid.fig.to_json())
    row_color_ax = next(
        ax
        for ax in spec["axes"]
        if ax["config"]["xticklabels"] == ["Cohort", "BatchHex"]
    )
    col_color_ax = next(
        ax
        for ax in spec["axes"]
        if ax["config"]["yticklabels"] == ["Module", "PanelRGB"]
    )

    # Track 0 (Cohort) has 12 rectangles, Track 1 (BatchHex) has 12 rectangles.
    assert len(row_color_ax["patches"]) == 2 * mat.shape[0]
    assert len(col_color_ax["patches"]) == 2 * mat.shape[1]

    # Verify Cohort colors appear in contiguous blocks after row clustering,
    # and BatchHex colors match explicit_row_hex[orig_r] in exact row_order.
    cohort_rects = row_color_ax["patches"][: mat.shape[0]]
    batch_rects = row_color_ax["patches"][mat.shape[0] :]
    cohort_rgba = [_rgba_tuple(p["Rect"]["facecolor"]) for p in cohort_rects]
    assert (
        _count_contiguous_runs(
            [tuple(round(c, 4) for c in rgba) for rgba in cohort_rgba]
        )
        == 3
    )

    for disp_i, orig_r in enumerate(grid.row_order):
        expected_rgba = parse_color_rgba(explicit_row_hex[orig_r])
        actual_rgba = _rgba_tuple(batch_rects[disp_i]["Rect"]["facecolor"])
        assert actual_rgba == pytest.approx(expected_rgba, abs=1e-4)

    _assert_svg_pdf_png(
        grid,
        expected_svg_substrings=(
            "Annotated Clustermap",
            "Cohort",
            "BatchHex",
            "Module",
            "PanelRGB",
        ),
        tmp_path=tmp_path,
        stem="clustermap_tracks",
    )


def test_color_tracks_missing_values_and_explicit_labels() -> None:
    mat = np.arange(20, dtype=np.float64).reshape(5, 4)
    row_cols = [
        ["red", None, "blue", float("nan"), "green"],
        ["Alpha", "Beta", None, "Alpha", "Beta"],
    ]
    col_cols = np.array(
        [
            [0.2, 0.4, 0.6],
            [0.8, 0.2, 0.3],
            [0.1, 0.7, 0.5],
            [0.9, 0.8, 0.1],
        ]
    )

    grid = clustermap(
        mat,
        row_colors=row_cols,
        col_colors=col_cols,
        row_color_labels=["Marker ($m$)", "Stratum ($s$)"],
        col_color_labels=["RGB Track"],
    )

    assert "Stratum ($s$)" in grid.row_color_palettes
    assert grid.col_color_palettes == {}
    spec = json.loads(grid.fig.to_json())
    row_ax = next(
        ax
        for ax in spec["axes"]
        if ax["config"]["xticklabels"] == ["Marker ($m$)", "Stratum ($s$)"]
    )
    # Missing color entries use neutral gray (#D9D9D9) without raising.
    missing_rgba = parse_color_rgba("#D9D9D9")
    first_track_patches = row_ax["patches"][:5]
    orig_missing_pos = [grid.row_order.index(1), grid.row_order.index(3)]
    for pos in orig_missing_pos:
        assert _rgba_tuple(
            first_track_patches[pos]["Rect"]["facecolor"]
        ) == pytest.approx(missing_rgba, abs=1e-4)
    _assert_svg_pdf_png(grid)


# ============================================================================
# 5. Z-scoring (and standard scaling)
# ============================================================================


@pytest.mark.parametrize("z_arg", [0, "row", 1, "col"])
def test_z_score_normalization_properties_and_defaults(
    z_arg: int | str, tmp_path: Path
) -> None:
    rng = np.random.default_rng(42)
    # Deliberately vary row and column scales/offsets so z-scoring has strong effect.
    raw = rng.normal(loc=0.0, scale=1.0, size=(6, 5))
    raw *= np.array([[1.0], [5.0], [10.0], [0.5], [20.0], [2.0]])
    raw += np.array([[0.0, 100.0, -50.0, 25.0, 10.0]])

    grid = clustermap(
        raw,
        z_score=z_arg,
        metric="euclidean",
        method="ward",
        title=f"Z-scored Clustermap ({z_arg})",
    )

    is_row = z_arg in (0, "row")
    reduce_axis = 1 if is_row else 0
    means = np.mean(grid.data, axis=reduce_axis)
    stds = np.std(grid.data, axis=reduce_axis, ddof=0)
    np.testing.assert_allclose(means, np.zeros_like(means), atol=1e-12)
    np.testing.assert_allclose(stds, np.ones_like(stds), atol=1e-12)

    # Reordered data2d preserves z-scoring along the same axis.
    means_2d = np.mean(grid.data2d, axis=reduce_axis)
    stds_2d = np.std(grid.data2d, axis=reduce_axis, ddof=0)
    np.testing.assert_allclose(means_2d, np.zeros_like(means_2d), atol=1e-12)
    np.testing.assert_allclose(stds_2d, np.ones_like(stds_2d), atol=1e-12)

    # Default centering at 0 and math-mode Z-score colorbar label.
    spec = json.loads(grid.fig.to_json())
    cbar_guides = [g["Colorbar"] for g in spec.get("guides", []) if "Colorbar" in g]
    assert len(cbar_guides) == 1
    assert cbar_guides[0]["label"] == "Z-score ($z$)"
    assert cbar_guides[0]["norm"] == {"Diverging": {"vcenter": 0.0, "fair": True}}
    assert grid.mappable.vmin == pytest.approx(-grid.mappable.vmax, rel=1e-12)

    _assert_svg_pdf_png(
        grid,
        expected_svg_substrings=(f"Z-score",),
        tmp_path=tmp_path,
        stem=f"clustermap_z_{z_arg}",
    )


def test_z_score_handles_constant_slices_and_nonfinite_entries() -> None:
    mat = np.array(
        [
            [5.0, 5.0, 5.0, 5.0],  # constant row -> all 0.0
            [1.0, 2.0, np.nan, 3.0],  # NaN ignored in mean/std and preserved
            [10.0, np.inf, 14.0, 18.0],  # Inf coerced to NaN and ignored
            [-2.0, 0.0, 2.0, 4.0],
        ],
        dtype=np.float64,
    )

    grid = clustermap(mat, z_score=0, metric="euclidean", method="average")
    np.testing.assert_allclose(grid.data[0], np.zeros(4), atol=1e-12)
    assert np.isnan(grid.data[1, 2])
    assert np.isnan(grid.data[2, 1])

    # Finite entries of row 1 ([1, 2, 3]) standardize to [-sqrt(3/2), 0, +sqrt(3/2)].
    finite_r1 = grid.data[1, [0, 1, 3]]
    assert np.mean(finite_r1) == pytest.approx(0.0, abs=1e-12)
    assert np.std(finite_r1, ddof=0) == pytest.approx(1.0, abs=1e-12)

    _assert_svg_pdf_png(grid)


def test_standard_scale_and_xarray_annotations_and_mask() -> None:
    da = xr.DataArray(
        np.array(
            [
                [1.0, 3.0, 5.0, 7.0],
                [10.0, 20.0, 30.0, 40.0],
                [8.0, 6.0, 4.0, 2.0],
            ]
        ),
        dims=("Metabolite ($m$)", "Dosage ($c$)"),
        coords={
            "Metabolite ($m$)": ["Lactate", "Pyruvate", "Citrate"],
            "Dosage ($c$)": ["0 uM", "1 uM", "5 uM", "10 uM"],
        },
    )
    mask = np.array(
        [
            [False, False, False, True],
            [False, False, False, False],
            [False, True, False, False],
        ]
    )

    grid = clustermap(
        da,
        standard_scale="row",
        annot=True,
        fmt=".2f",
        mask=mask,
        linewidths=0.6,
        theme="dark",
        title="Metabolite Scaling",
    )

    assert np.nanmin(grid.data) == pytest.approx(0.0, abs=1e-12)
    assert np.nanmax(grid.data) == pytest.approx(1.0, abs=1e-12)
    assert np.sum(np.isnan(grid.data2d)) == 2
    assert grid.mappable.vmin == pytest.approx(0.0)
    assert grid.mappable.vmax == pytest.approx(1.0)

    _assert_svg_pdf_png(
        grid,
        expected_svg_substrings=(
            "Metabolite Scaling",
            "Scaled value",
            "Lactate",
            "Pyruvate",
        ),
    )


# ============================================================================
# 6. Validation and edge cases
# ============================================================================


def test_clustermap_and_hierarchical_cluster_validation() -> None:
    mat = np.eye(3)

    with pytest.raises(ValueError, match="z_score.*standard_scale"):
        clustermap(mat, z_score=0, standard_scale=1)

    with pytest.raises(ValueError, match="non-empty"):
        clustermap(np.empty((0, 3)))

    with pytest.raises(ValueError, match="2D"):
        clustermap(np.ones((2, 2, 2)))

    with pytest.raises(ValueError, match="length"):
        clustermap(mat, row_colors=["red", "blue"])

    with pytest.raises(ValueError, match="mask shape"):
        clustermap(mat, mask=np.zeros((2, 2), dtype=bool))

    with pytest.raises(ValueError):
        hierarchical_cluster(mat, metric="unknown_metric")

    with pytest.raises(ValueError):
        hierarchical_cluster(mat, method="unknown_method")

    # 1x1 singleton matrix must succeed cleanly without panicking.
    singleton = clustermap(np.array([[3.14]]))
    assert singleton.row_order == [0]
    assert singleton.col_order == [0]
    _assert_svg_pdf_png(singleton)
