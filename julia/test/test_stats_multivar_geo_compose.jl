using Test
using Plotato

@testset "Plotato.jl statistics unlabelled and validation branches" begin
    fig, axs = subplots(2, 3; figsize=(11.0, 6.5), dpi=96.0)
    groups = [[1.0, 1.5, 2.0, 2.5], [2.2, 2.8, 3.3, 3.9]]
    hue_data = [
        [[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]],
        [[1.3, 1.8, 2.3], [2.4, 2.9, 3.4]],
    ]

    # Exercise labels=nothing / hue_labels=nothing / weights=nothing / explicit bandwidth branches
    # Place grouped_boxplot! on the bottom row so category xticklabels ("C1", "C2") render on the outer bottom edge
    beeswarm!(axs[1, 1], groups)
    ridgeline!(axs[1, 2], groups; overlap=1.2, bandwidth=0.35, show_medians=false)
    grouped_violin!(axs[1, 3], ["C1", "C2"], hue_data; horizontal=false)
    raincloud!(axs[2, 1], groups; horizontal=false, show_box=true, show_means=false, show_rain=true)
    grouped_boxplot!(axs[2, 2], ["C1", "C2"], hue_data)
    volcano!(axs[2, 3], [-2.0, -0.5, 0.3, 2.5], [1e-4, 0.2, 0.5, 1e-6])

    spec_stats = to_json(fig)
    @test fig.nrows == 2 && fig.ncols == 3
    @test !occursin("\"series\": []", spec_stats)
    @test occursin("C1", spec_stats) && occursin("C2", spec_stats)
    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg") && occursin("</svg>", svg) && length(svg) > 2000
    @test length(collect(eachmatch(r"<circle\b", svg))) >= 10
    @test length(collect(eachmatch(r"<path\b", svg))) >= 5
    @test length(collect(eachmatch(r"<rect\b", svg))) >= 10
    @test occursin("C2", svg) && occursin("log2 Fold Change", svg)

    # Validation checks across all statistical functions
    @test_throws DimensionMismatch beeswarm!(axs[1, 1], groups; labels=["OnlyOne"])
    @test_throws DimensionMismatch grouped_boxplot!(axs[1, 2], ["C1", "C2"], hue_data; hue_labels=["OnlyOne"])
    @test_throws DimensionMismatch grouped_boxplot!(axs[1, 2], ["C1", "C2", "C3"], hue_data)
    @test_throws DimensionMismatch raincloud!(axs[2, 1], groups; labels=["OnlyOne"])
    @test_throws DimensionMismatch ridgeline!(axs[2, 2], groups; labels=["OnlyOne"])
    @test_throws DimensionMismatch volcano!(axs[2, 3], [1.0, 2.0], [0.1])
    @test_throws DimensionMismatch volcano!(axs[2, 3], [1.0, 2.0], [0.1, 0.2]; labels=["OnlyOne"])
    @test_throws ArgumentError volcano!(axs[2, 3], [1.0], [0.1]; top_n_labels=-1)

    fig_f, ax_f = subplots(1, 1; figsize=(5.0, 3.5), dpi=96.0)
    forest!(ax_f, ["S1", "S2"], [0.5, 1.2], [0.1, 0.7], [0.9, 1.7]; weights=nothing, show_pooled=false)
    @test occursin("S1", to_svg(fig_f))
    @test_throws DimensionMismatch forest!(ax_f, ["S1"], [0.5, 1.2], [0.1, 0.7], [0.9, 1.7])
    @test_throws DimensionMismatch forest!(ax_f, ["S1", "S2"], [0.5, 1.2], [0.1, 0.7], [0.9, 1.7]; weights=[1.0])
    @test_throws DimensionMismatch bland_altman!(ax_f, [1.0, 2.0], [1.0])

    free!(fig_f)
    free!(fig)
end

@testset "Plotato.jl multivariate overloads and validation branches" begin
    fig, axs = subplots(2, 3; figsize=(12.0, 7.0), dpi=96.0)

    # treemap! without labels and with keyword labels
    treemap!(axs[1, 1], [40.0, 35.0, 25.0]; pad=0.02, show_values=true)
    treemap!(axs[1, 2], [50.0, 50.0]; labels=["Left", "Right"], show_values=false)

    # sankey! 4-argument vector form
    sankey!(axs[1, 3], ["A", "A", "B"], ["B", "C", "C"], [5.0, 3.0, 4.0]; show_values=true)

    # chord! without labels
    chord!(axs[2, 1], [0.0 3.0; 2.0 0.0]; gap_deg=2.0, alpha=0.5)

    # parallel_coords! without group_ids and with 0-based group_ids
    parallel_coords!(axs[2, 2], ["F1", "F2", "F3"], [1.0 2.0 3.0; 2.0 1.0 4.0]; normalize=false, curved=false)
    parallel_coords!(axs[2, 2], ["F1", "F2", "F3"], [1.0 2.0 3.0; 2.0 1.0 4.0]; group_ids=[0, 1])

    # radar! single-vector overload and matrix without series_labels
    radar!(axs[2, 3], ["A", "B", "C", "D"], [0.8, 0.6, 0.9, 0.7]; label="Single", circular=true)
    radar!(axs[2, 3], ["A", "B", "C", "D"], [0.5 0.7 0.6 0.8; 0.9 0.4 0.8 0.6])
    legend!(axs[2, 3]; loc="upper right")

    spec_mv = to_json(fig)
    @test occursin("\"Polygon\"", spec_mv) && occursin("\"Line\"", spec_mv) &&
          occursin("Left", spec_mv) && occursin("Single", spec_mv)
    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg") && occursin("</svg>", svg) && length(svg) > 2000
    @test occursin("<rect", svg) && occursin("<path", svg) && occursin("<polygon", svg)
    @test occursin("Left", svg)
    @test occursin("Single", svg)

    # Validation checks
    @test_throws ArgumentError ternary!(axs[1, 1]; nticks=-1)
    @test_throws DimensionMismatch ternary_scatter!(axs[1, 1], [1.0, 2.0], [1.0], [1.0, 2.0])
    @test_throws DimensionMismatch treemap!(axs[1, 1], ["A"], [1.0, 2.0])
    @test_throws DimensionMismatch sankey!(axs[1, 3], ["A", "B"], ["C"], [1.0, 2.0])
    @test_throws DimensionMismatch chord!(axs[2, 1], [1.0 2.0 3.0; 4.0 5.0 6.0])
    @test_throws DimensionMismatch chord!(axs[2, 1], [0.0 1.0; 1.0 0.0]; labels=["OnlyOne"])
    @test_throws DimensionMismatch parallel_coords!(axs[2, 2], ["F1"], [1.0 2.0; 3.0 4.0])
    @test_throws DimensionMismatch parallel_coords!(axs[2, 2], ["F1", "F2"], [1.0 2.0; 3.0 4.0]; group_ids=[1])
    @test_throws ArgumentError parallel_coords!(axs[2, 2], ["F1", "F2"], [1.0 2.0; 3.0 4.0]; group_ids=[-1, 0])
    @test_throws DimensionMismatch radar!(axs[2, 3], ["A", "B"], [0.5 0.6 0.7])
    @test_throws DimensionMismatch radar!(axs[2, 3], ["A", "B", "C"], [0.5 0.6 0.7]; series_labels=["S1", "S2"])
    @test_throws ArgumentError radar!(axs[2, 3], ["A", "B", "C"], [0.5 0.6 0.7]; n_rings=-1)

    free!(fig)
end

@testset "Plotato.jl geo_projection_names, normalize_lon_180, and add_cyclic edges" begin
    projs = geo_projection_names()
    @test length(projs) >= 51
    @test "robinson" in projs
    @test "mollweide" in projs
    @test "mercator" in projs

    # Positive odd multiple of 180 (> 180) preserves +180.0; non-finite passes through
    @test normalize_lon_180(540.0) == 180.0
    @test normalize_lon_180(-200.0) ≈ 160.0
    @test isnan(normalize_lon_180(NaN))

    # Descending longitudes wrap with dir = -1.0
    lons_desc = [350.0, 260.0, 170.0, 80.0]
    vals_desc = [1.0, 2.0, 3.0, 4.0]
    vc, lc = add_cyclic(vals_desc, lons_desc)
    @test lc[end] ≈ -10.0
    @test vc[end] == 1.0

    z_desc = [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0]
    zc, lzc = add_cyclic(z_desc, lons_desc)
    @test size(zc) == (2, 5)
    @test lzc[end] ≈ -10.0

    @test_throws ArgumentError add_cyclic([1.0, 2.0], [0.0, 10.0]; period=0.0)
    @test_throws DimensionMismatch add_cyclic([1.0], [0.0, 10.0])
    @test_throws ArgumentError add_cyclic(ones(2, 2), [0.0, 10.0]; period=-10.0)
    @test_throws DimensionMismatch add_cyclic(ones(2, 2), [0.0, 10.0, 20.0])

    fig, ax = subplots(1, 1; figsize=(5.0, 3.0), dpi=96.0)
    geo!(ax, "robinson")
    @test_throws ArgumentError geo_raster!(ax, zeros(0, 4))
    @test_throws ArgumentError geo_raster!(ax, ones(4, 4); out_shape=(-1, 10))
    free!(fig)
end

@testset "Plotato.jl compose_h, compose_v, uniform/1D grids, CVD achromatopsia, and errors" begin
    f1, a1 = subplots(1, 1; figsize=(3.2, 2.4), dpi=100.0)
    plot!(a1, [0.0, 1.0], [1.0, 2.0]; label="A")
    format!(a1; title="F1")

    f2, a2 = subplots(1, 1; figsize=(3.2, 2.4), dpi=100.0)
    plot!(a2, [0.0, 1.0], [2.0, 1.0]; label="B")
    format!(a2; title="F2")

    f3, a3 = subplots(1, 1; figsize=(3.2, 2.4), dpi=100.0)
    plot!(a3, [0.0, 1.0], [0.5, 1.5]; label="C")
    format!(a3; title="F3")

    # Direct compose_h and compose_v with ratios
    ch = compose_h(Any[f1, f2]; width_ratios=[1.5, 1.0])
    @test ch.ncols == 2 && occursin("F1", to_svg(ch)) && occursin("F2", to_svg(ch))
    free!(ch)

    cv = compose_v(Any[f1, f2]; height_ratios=[1.2, 0.8])
    @test cv.nrows == 2 && occursin("F1", to_svg(cv)) && occursin("F2", to_svg(cv))
    free!(cv)

    # Uniform 2D vector-of-vectors + abc=true + collect_legends=true
    uniform_plate = compose(
        Any[Any[f1, f2], Any[f3, nothing]];
        width_ratios=[1.0, 1.0],
        height_ratios=[1.0, 1.0],
        abc=true,
        collect_legends=true,
    )
    svg_u = to_svg(uniform_plate)
    @test occursin("F1", svg_u) && occursin("F3", svg_u)
    free!(uniform_plate)

    # 1D vector compose + jagged without width_ratios
    row_plate = compose(Any[f1, f2]; abc=false, collect_legends=false)
    @test occursin("F1", to_svg(row_plate)) && occursin("F2", to_svg(row_plate))
    free!(row_plate)

    jagged_no_wr = compose(Any[Any[f1, f2], Any[f3]])
    @test occursin("F3", to_svg(jagged_no_wr))
    free!(jagged_no_wr)

    # _first_dpi fallback when no Figure is present
    @test Plotato._first_dpi(Any[spacer(), nothing]) == 150.0

    # Validation errors in compose_h, compose_v, compose
    @test_throws ArgumentError compose_h(Any[])
    @test_throws ArgumentError compose_h(Any[f1, f2]; width_ratios=[1.0])
    @test_throws ArgumentError compose_v(Any[])
    @test_throws ArgumentError compose_v(Any[f1, f2]; height_ratios=[1.0])
    @test_throws ArgumentError compose(Any["not_a_figure"])
    @test_throws ArgumentError compose(Any[])
    @test_throws ArgumentError compose(Matrix{Any}(undef, 0, 0))
    @test_throws ArgumentError compose(Any[Any[f1], Any[]])
    @test_throws ArgumentError compose(Any[f1, f2]; width_ratios=[1.0])
    @test_throws ArgumentError compose(Any[f1, f2]; height_ratios=[1.0, 2.0])
    @test_throws ArgumentError compose(Any[Any[spacer(), spacer()], Any[f1]]; width_ratios=[1.0, 1.0, 1.0])
    @test_throws ArgumentError compose(Any[Any[f1, f2], Any[f3]]; width_ratios=[1.0, 1.0, 1.0])

    # CVD achromatopsia + bounds + check_figure min_font_pt + to_cvd_png default dpi
    achrom = simulate_cvd(255, 100, 50; kind="achromatopsia", severity=1.0)
    @test achrom[1] == achrom[2] == achrom[3]
    @test_throws ArgumentError simulate_cvd(-1, 0, 0)
    @test_throws ArgumentError simulate_cvd(0, 256, 0)

    rep = check_figure(f1; journal="nature", cvd=true, min_font_pt=6.0)
    @test occursin("{", rep)
    @test_throws ArgumentError check_figure(f1; min_font_pt=0.0)
    @test_throws ArgumentError check_figure(f1; min_font_pt=NaN)

    cvd_default_dpi = to_cvd_png(f1; kind=:tritanopia, severity=0.7)
    @test length(cvd_default_dpi) > 300
    @test cvd_default_dpi[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    free!(f1)
    free!(f2)
    free!(f3)
end
