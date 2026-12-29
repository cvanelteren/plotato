using Dates
using Test
using Plotato

@testset "Plotato.jl smoke" begin
    fig, ax = subplots(1, 1; figsize=(4.5, 3.0), dpi=150.0)
    x = collect(range(0.0, 2π; length=64))
    plot!(ax, x, sin.(x); label="sin(x)", color="#ebb04d", linewidth=1.8)
    scatter!(ax, x[1:8:end], cos.(x[1:8:end]); size=18.0, label="cos(x)")
    format!(ax; title="Plotato.jl smoke test", xlabel="x", ylabel="y")
    legend!(ax; loc="upper right")

    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg")
    @test occursin("</svg>", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    png = to_png(fig)
    @test length(png) > 500
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    free!(fig)
end

@testset "Plotato.jl ternary and card" begin
    fig, axs = subplots(1, 2; figsize=(8.0, 4.0), dpi=150.0)
    ternary!(axs[1]; scale=100.0, nticks=5, tlabel="Clay (%)", llabel="Silt (%)", rlabel="Sand (%)")
    ternary_scatter!(axs[1], [70.0, 35.0, 20.0], [20.0, 45.0, 60.0], [10.0, 20.0, 20.0]; color="#e8a355", size=28.0)

    card!(axs[2], 0.1, 0.2, 0.8, 0.5; title="Julia Card", body="Native rounded callout via C99 FFI.", accent="#2b5b84")

    svg = to_svg(fig)
    @test occursin("Clay (%)", svg)
    @test occursin("Silt (%)", svg)
    @test occursin("Sand (%)", svg)
    @test occursin("Julia Card", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl treemap, sankey, and curved_quiver" begin
    fig, axs = subplots(1, 3; figsize=(12.0, 4.0), dpi=150.0)
    treemap!(axs[1], ["Compute", "Storage", "Network"], [55.0, 30.0, 15.0]; show_values=true)
    sankey!(
        axs[2],
        [("Budget", "R&D", 6.0), ("Budget", "Ops", 4.0), ("R&D", "Launch", 6.0)];
        show_values=true,
    )
    gx = collect(range(-2.0, 2.0; length=10))
    gy = collect(range(-2.0, 2.0; length=10))
    u = [-y for y in gy, x in gx]
    v = [x for y in gy, x in gx]
    curved_quiver!(axs[3], gx, gy, u, v; density=1.0, cmap="Viridis")

    svg = to_svg(fig)
    @test occursin("Compute", svg)
    @test occursin("Budget", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl GC, finalizer, and library safety" begin
    # Verify Base.unsafe_convert and double-free safety
    fig, ax = subplots(1, 1; figsize=(3.5, 2.5), dpi=100.0)
    @test Base.unsafe_convert(Ptr{Cvoid}, fig) != C_NULL
    free!(fig)
    free!(fig) # idempotent
    @test_throws ErrorException Base.unsafe_convert(Ptr{Cvoid}, fig)
    @test_throws ErrorException to_svg(fig)

    # Repeated create/plot/render/GC stress without explicit free!
    x = collect(range(0.0, 2π; length=32))
    for i in 1:40
        local_fig, local_ax = subplots(1, 1; figsize=(3.0, 2.0), dpi=96.0)
        plot!(local_ax, x, sin.(x .+ 0.1 * i); label="s$i")
        svg = to_svg(local_fig)
        @test occursin("</svg>", svg)
        if i % 8 == 0
            GC.gc()
        end
    end
    GC.gc()

    # Transient figure handle preserved across ccall even under immediate GC
    svg_transient = to_svg(first(subplots(1, 1; figsize=(2.5, 2.0), dpi=96.0)))
    GC.gc()
    @test occursin("</svg>", svg_transient)

    # Calling set_library! after figures exist keeps old handle mapped so finalizers stay safe
    live_fig, live_ax = subplots(1, 1; figsize=(3.0, 2.0), dpi=96.0)
    plot!(live_ax, [0.0, 1.0], [1.0, 2.0])
    current_lib = library_path()
    set_library!(current_lib)
    @test occursin("</svg>", to_svg(live_fig))
    live_fig = nothing
    live_ax = nothing
    GC.gc()

    # Huge subplot grid rejected cleanly by C ABI
    @test_throws ErrorException Figure(200, 200)
end

@testset "Plotato.jl categorical beeswarm, grouped boxplot, and grouped violin" begin
    fig, axs = subplots(1, 3; figsize=(10.5, 3.6), dpi=120.0)
    beeswarm!(
        axs[1],
        [[1.0, 1.05, 1.1, 1.4, 1.9], [2.0, 2.02, 2.1, 2.5, 2.8]];
        labels=["Ctrl", "Drug"],
    )
    format!(axs[1]; title="Julia Beeswarm")

    cats = ["Q1", "Q2"]
    hue_data = [
        [[1.0, 1.5, 2.0, 2.5], [2.0, 2.5, 3.0, 3.5]],
        [[1.3, 1.8, 2.3, 2.8], [2.4, 2.9, 3.4, 3.9]],
    ]
    grouped_boxplot!(axs[2], cats, hue_data; hue_labels=["Run A", "Run B"])
    legend!(axs[2]; loc="upper left")
    grouped_violin!(axs[3], cats, hue_data; hue_labels=["Run A", "Run B"], horizontal=true)

    svg = to_svg(fig)
    @test occursin("Julia Beeswarm", svg)
    @test occursin("Ctrl", svg)
    @test occursin("Run A", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl portable embed HTML and text/html show" begin
    fig, ax = subplots(1, 1; figsize=(4.5, 3.0), dpi=150.0)
    x = collect(range(0.0, 2π; length=40))
    plot!(ax, x, sin.(x); label="sin(x)", color="#2b5b84", linewidth=1.6)
    format!(ax; title="Julia Embed", xlabel="x", ylabel="sin(x)")
    legend!(ax; loc="upper right")

    full_html = to_html(fig)
    @test startswith(full_html, "<!doctype html>")
    @test occursin("class=\"plotato-embed\"", full_html)

    embed1 = to_embed_html(fig)
    embed2 = to_embed_html(fig)
    @test startswith(lstrip(embed1), "<div class=\"plotato-embed\"")
    @test !occursin("<!doctype", lowercase(embed1))
    @test !occursin("<html", lowercase(embed1))
    @test !occursin("<body", lowercase(embed1))
    @test occursin("data-mp-action=\"download-svg\"", embed1)
    @test occursin("data-mp-action=\"download-png\"", embed1)

    # Base.show(::IO, ::MIME"text/html", fig) emits the portable embed fragment
    mime_html = sprint(show, MIME("text/html"), fig)
    @test startswith(lstrip(mime_html), "<div class=\"plotato-embed\"")
    @test !occursin("<!doctype", lowercase(mime_html))

    # Zero duplicate id="..." collisions when concatenating two embeds on one page
    combined = embed1 * "\n" * embed2
    ids = [m.captures[1] for m in eachmatch(r"\bid=\"([^\"]+)\"", combined)]
    @test length(ids) >= 6
    @test length(ids) == length(unique(ids))
end

@testset "Plotato.jl raincloud and ridgeline" begin
    fig, axs = subplots(1, 2; figsize=(10.0, 4.2), dpi=120.0)
    groups = [
        [-1.0, -0.4, 0.0, 0.3, 0.7, 1.1, 1.4],
        [0.6, 1.0, 1.4, 1.8, 2.2, 2.5, 2.9],
        [1.8, 2.2, 2.6, 3.0, 3.3, 3.7, 4.1],
    ]
    labels = ["Control", "Low Dose", "High Dose"]

    raincloud!(axs[1], groups; labels=labels, horizontal=true, show_means=true)
    format!(axs[1]; title="Julia Raincloud", xlabel="Response")

    ridgeline!(axs[2], groups; labels=labels, overlap=1.5, show_medians=true, cmap="Viridis")
    format!(axs[2]; title="Julia Ridgeline", xlabel="Response")

    svg = to_svg(fig)
    @test occursin("Julia Raincloud", svg)
    @test occursin("Julia Ridgeline", svg)
    @test occursin("Control", svg)
    @test occursin("High Dose", svg)
    free!(fig)
end

@testset "Plotato.jl statistical publication plots (volcano, forest, qqplot, bland_altman)" begin
    fig, axs = subplots(2, 2; figsize=(10.0, 8.0), dpi=120.0)

    volcano!(
        axs[1, 1],
        [-2.6, -1.4, -0.3, 0.2, 1.5, 3.1],
        [1e-6, 0.008, 0.04, 0.6, 0.015, 1e-8];
        labels=["TP53", "BRCA1", "ACTB", "GAPDH", "EGFR", "HER2"],
        fc_thresh=1.0,
        p_thresh=0.05,
        top_n_labels=3,
    )
    legend!(axs[1, 1]; loc="upper left")
    format!(axs[1, 1]; title="Julia Volcano")

    bland_altman!(
        axs[1, 2],
        [10.2, 12.5, 14.1, 16.0, 18.4, 20.1, 22.3, 24.0],
        [9.8, 12.0, 14.3, 15.2, 17.9, 19.6, 21.5, 23.4];
        loa_sd=1.96,
        show_band=true,
    )
    format!(axs[1, 2]; title="Julia Bland-Altman")

    forest!(
        axs[2, 1],
        ["Alpha 2021", "Beta 2022", "Gamma 2023"],
        [1.42, 1.18, 1.65],
        [1.10, 0.92, 1.20],
        [1.74, 1.51, 2.25];
        weights=[12.0, 28.0, 8.0],
        null_value=1.0,
        show_pooled=true,
    )
    format!(axs[2, 1]; title="Julia Forest")

    qqplot!(
        axs[2, 2],
        [-2.1, -1.5, -1.0, -0.6, -0.2, 0.1, 0.5, 0.9, 1.4, 2.0];
        show_ci=true,
        ci_level=0.95,
    )
    format!(axs[2, 2]; title="Julia Q-Q")

    svg = to_svg(fig)
    @test occursin("HER2", svg)
    @test occursin("Alpha 2021", svg)
    @test occursin("Theoretical Quantiles", svg)
    @test occursin("Mean:", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl chord, parallel_coords, and radar" begin
    fig, axs = subplots(1, 3; figsize=(12.0, 4.0), dpi=120.0)

    cmat = [
        0.0 5.0 2.0
        3.0 0.0 4.0
        1.0 6.0 0.0
    ]
    chord!(axs[1], cmat; labels=["North", "East", "West"], gap_deg=1.5, alpha=0.55)
    format!(axs[1]; title="Julia Chord")

    cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"]
    rows = [
        5.1 3.5 1.4 0.2
        4.9 3.0 1.4 0.2
        7.0 3.2 4.7 1.4
        6.3 3.3 6.0 2.5
    ]
    parallel_coords!(
        axs[2],
        cols,
        rows;
        group_ids=[1, 1, 2, 3],
        group_labels=["Setosa", "Versicolor", "Virginica"],
        normalize=true,
        curved=true,
    )
    format!(axs[2]; title="Julia Parallel")
    legend!(axs[2]; loc="upper right")

    rmat = [
        0.90 0.70 0.85 0.65 0.80
        0.60 0.95 0.70 0.90 0.72
    ]
    radar!(
        axs[3],
        ["Acc", "Speed", "Mem", "Robust", "Scale"],
        rmat;
        series_labels=["Model A", "Model B"],
        n_rings=4,
        circular=false,
        fill_alpha=0.24,
    )
    format!(axs[3]; title="Julia Radar")
    legend!(axs[3]; loc="upper right")

    svg = to_svg(fig)
    @test occursin("North", svg)
    @test occursin("Sepal L", svg)
    @test occursin("Setosa", svg)
    @test occursin("Speed", svg)
    @test occursin("Model A", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl figure/axes configuration and CPU PNG" begin
    fig, axs = subplots(2, 2; figsize=(9.0, 6.5), dpi=120.0)
    set_theme!(fig, "paper")
    set_theme!(fig, "presentation")
    set_theme!(fig, "light")
    set_theme!(fig, "dark")
    suptitle!(fig, "Wave 4B Julia Config")
    spacing!(fig; wspace=14.0, hspace=18.0)

    x = collect(range(1.0, 100.0; length=40))
    plot!(axs[1, 1], x, x .^ 1.5; label="Power", linestyle="--", marker="o", alpha=0.85)
    xscale!(axs[1, 1], "log")
    yscale!(axs[1, 1], "log")
    xlim!(axs[1, 1], 1.0, 100.0)
    ylim!(axs[1, 1], 1.0, 1200.0)
    grid!(axs[1, 1], true)
    format!(axs[1, 1]; title="Log-Log")

    plot!(axs[1, 2], [-10.0, -1.0, 0.0, 1.0, 10.0], [-5.0, -0.5, 0.0, 0.5, 5.0]; step="post")
    xscale!(axs[1, 2], "symlog")
    grid!(axs[1, 2], false)
    format!(axs[1, 2]; title="Symlog Step")

    # Place horizontal bars in bottom-left so category yticklabels sit on the outer left edge
    bx = [0.0, 1.0, 2.0]
    bh = [3.0, 5.0, 4.0]
    bar!(
        axs[2, 1],
        bx,
        bh;
        width=0.6,
        horizontal=true,
        bottoms=[0.5, 1.0, 0.2],
        hatch="/",
        category_labels=["Alpha", "Beta", "Gamma"],
        label="Stacked",
    )

    hist!(axs[2, 2], [-1.2, -0.5, 0.0, 0.2, 0.4, 0.7, 1.0, 1.4, 1.9, 0.3]; bins=0, density=true, label="PDF")
    annotate!(axs[2, 2], "Mode Peak", 0.3, 0.4; fontsize=9.0, color="#f59e0b")
    legend!(axs[2, 2]; loc="upper right")

    json = to_json(fig)
    @test occursin("Wave 4B Julia Config", json)
    @test occursin("\"wspace_pt\": 14.0", json)
    @test occursin("\"hspace_pt\": 18.0", json)

    svg = to_svg(fig)
    @test occursin("Wave 4B Julia Config", svg)
    @test occursin("Mode Peak", svg)
    @test occursin("Alpha", svg)
    @test occursin("hatch-slash", svg)

    png_cpu = to_png_cpu(fig; dpi=96.0)
    @test length(png_cpu) > 500
    @test png_cpu[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    @test_throws ErrorException set_theme!(fig, "unknown_theme_xyz")
    @test_throws ErrorException xscale!(axs[1, 1], "bogus_scale")

    free!(fig)
end

@testset "Plotato.jl core series, styled options, contours, and series_colorbar!" begin
    fig, axs = subplots(2, 2; figsize=(10.0, 8.0), dpi=110.0)

    # Errorbar + fill_between
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [1.0, 2.1, 1.9, 3.2, 2.8]
    yerr = [0.2, 0.3, 0.25, 0.3, 0.2]
    fill_between!(axs[1, 1], x, y .- yerr, y .+ yerr; label="Band", color="#3b82f6", alpha=0.28)
    errorbar!(axs[1, 1], x, y, yerr; label="Obs", color="#1e3a8a", linewidth=1.4)
    legend!(axs[1, 1]; loc="upper left")

    # Styled scatter with c + cmap + series_colorbar!
    scatter!(
        axs[1, 2],
        x,
        y;
        size=40.0,
        marker="D",
        alpha=0.9,
        c=[10.0, 20.0, 30.0, 45.0, 60.0],
        cmap="Viridis",
    )
    series_colorbar!(axs[1, 2]; label="Scatter C")

    # Styled heatmap + series_colorbar!
    z = [
        0.0 1.0 2.0
        3.0 4.0 5.0
        6.0 7.0 8.0
    ]
    heatmap!(
        axs[2, 1],
        z;
        cmap="Plasma",
        vmin=-1.0,
        vmax=9.0,
        extent=(0.0, 10.0, 0.0, 20.0),
        origin_lower=true,
        interpolation="bilinear",
    )
    series_colorbar!(axs[2, 1]; series_idx=0, side="right", label="Heat Val")

    # Filled contour + line contour + series_colorbar!
    cx = collect(range(-2.0, 2.0; length=8))
    cy = collect(range(-1.5, 1.5; length=6))
    cz = [exp(-(xv^2 + yv^2)) for yv in cy, xv in cx]
    contourf!(axs[2, 2], cx, cy, cz; levels=[0.1, 0.3, 0.5, 0.7, 0.9], extend="both", cmap="Viridis", alpha=0.9)
    contour!(axs[2, 2], cx, cy, cz; levels=4, cmap="Inferno", alpha=0.8)
    series_colorbar!(axs[2, 2]; series_idx=0, label="Gaussian")

    json = to_json(fig)
    @test occursin("\"vmin\": 10.0", json)
    @test occursin("\"vmax\": 60.0", json)
    @test occursin("\"vmin\": -1.0", json)
    @test occursin("\"vmax\": 9.0", json)
    @test occursin("\"extend\": \"Both\"", json)

    svg = to_svg(fig)
    @test occursin("Scatter C", svg)
    @test occursin("Heat Val", svg)
    @test occursin("Gaussian", svg)

    # Error when no colormapped series on axes
    @test_throws ErrorException series_colorbar!(axs[1, 1])

    free!(fig)
end

@testset "Plotato.jl native Dates.Date and Dates.DateTime support" begin
    fig, axs = subplots(1, 2; figsize=(10.0, 4.0), dpi=110.0)

    dates = [Date(2024, 1, 1), Date(2024, 2, 1), Date(2024, 3, 1), Date(2024, 4, 1)]
    vals = Union{Missing, Float64}[10.0, 14.5, missing, 18.2]
    plot!(axs[1], dates, vals; label="Monthly", color="#2563eb")
    scatter!(axs[1], dates, [10.5, 14.0, 16.0, 18.0]; size=24.0)
    xlim!(axs[1], Date(2023, 12, 15), Date(2024, 4, 15))
    date_format!(axs[1], "%Y-%m"; axis=:x, tz_offset_secs=0)
    annotate!(axs[1], "Q1 Spike", Date(2024, 2, 1), 15.5)

    dts = [
        DateTime(2024, 6, 1, 0, 0),
        DateTime(2024, 6, 1, 6, 0),
        DateTime(2024, 6, 1, 12, 0),
        DateTime(2024, 6, 1, 18, 0),
    ]
    lo = [1.0, 1.5, 2.0, 1.8]
    hi = [2.0, 2.8, 3.4, 2.9]
    fill_between!(axs[2], dts, lo, hi; alpha=0.3)
    errorbar!(axs[2], dts, [1.5, 2.1, 2.7, 2.3], [0.2, 0.25, 0.3, 0.2])
    date_format!(axs[2]; axis=:x, fmt="%H:%M", tz_offset_secs=3600)

    json = to_json(fig)
    @test occursin("\"xscale\": \"DateTime\"", json)
    @test occursin("%Y-%m", json)
    @test occursin("\"tz_offset_secs\": 3600", json)

    svg = to_svg(fig)
    @test occursin("2024-01", svg) || occursin("2024-02", svg)
    @test occursin("Q1 Spike", svg)

    # Also test Dates on Y-axis
    fig_y, ax_y = subplots(1, 1; figsize=(4.0, 3.0), dpi=100.0)
    plot!(ax_y, [1.0, 2.0, 3.0, 4.0], dates)
    ylim!(ax_y, Date(2024, 1, 1), Date(2024, 5, 1))
    date_format!(ax_y, "%b %Y"; axis=:y)
    @test occursin("\"yscale\": \"DateTime\"", to_json(fig_y))

    free!(fig_y)
    free!(fig)
end

struct MockDataFrame
    cols::Dict{Symbol, AbstractVector}
end

Base.propertynames(df::MockDataFrame) = collect(keys(getfield(df, :cols)))
function Base.getproperty(df::MockDataFrame, name::Symbol)
    cols = getfield(df, :cols)
    haskey(cols, name) && return cols[name]
    return getfield(df, name)
end
Base.getindex(df::MockDataFrame, ::Colon, key::Symbol) = getfield(df, :cols)[key]
Base.getindex(df::MockDataFrame, ::Colon, key::AbstractString) = getfield(df, :cols)[Symbol(key)]

struct MockBracketTable
    cols::Dict{String, AbstractVector}
end
Base.getindex(t::MockBracketTable, ::Colon, key::AbstractString) = t.cols[String(key)]
Base.getindex(t::MockBracketTable, ::Colon, key::Symbol) = t.cols[String(key)]

@testset "Plotato.jl duck-typed Tables.jl / DataFrames.jl support" begin
    fig, axs = subplots(2, 3; figsize=(12.0, 7.5), dpi=100.0)

    # 1. NamedTuple column table (positional & data= kwarg)
    nt = (
        t = [Date(2024, 1, 1), Date(2024, 1, 2), Date(2024, 1, 3), Date(2024, 1, 4)],
        y = Union{Missing, Float64}[1.0, 2.5, missing, 4.0],
        lo = [0.5, 2.0, 2.5, 3.5],
        hi = [1.5, 3.0, 3.5, 4.5],
    )
    plot!(axs[1, 1], nt, :t, :y; label="NT Line")
    fill_between!(axs[1, 1], :t, :lo, :hi; data=nt, alpha=0.25)

    # 2. Dict with String & Symbol keys
    dict_tbl = Dict{String, Any}(
        "x" => [1.0, 2.0, 3.0, 4.0],
        "y" => [2.0, 3.5, 2.8, 5.1],
        "c" => [0.1, 0.4, 0.7, 1.0],
    )
    scatter!(axs[1, 2], dict_tbl, :x, "y"; c=:c, cmap="Viridis", size=32.0)
    scatter!(axs[1, 2], :x, :y; data=dict_tbl, color="#ef4444", size=14.0)
    series_colorbar!(axs[1, 2]; series_idx=0, label="Dict C")

    # 3. Row table (Vector{NamedTuple}) with Missing values
    row_tbl = [
        (x = 1.0, h = 2.0, err = 0.2),
        (x = 2.0, h = 3.5, err = 0.3),
        (x = 3.0, h = missing, err = 0.1),
        (x = 4.0, h = 4.2, err = 0.25),
    ]
    bar!(axs[1, 3], row_tbl, :x, :h; width=0.6, label="Row Bar")
    bar!(axs[1, 3], :x, :h; data=row_tbl, width=0.3, color="#f59e0b")

    # 4. Custom DataFrame-like column table (getproperty + getindex) with Missing
    df = MockDataFrame(
        Dict{Symbol, AbstractVector}(
            :x => [0.0, 1.0, 2.0, 3.0, 4.0],
            :y => Union{Missing, Float64}[1.2, 2.4, missing, 3.8, 4.5],
            :e => [0.15, 0.2, 0.1, 0.25, 0.2],
            :samples => Union{Missing, Float64}[-1.0, -0.3, 0.1, missing, 0.4, 0.9, 1.5, 2.1],
        ),
    )
    errorbar!(axs[2, 1], df, :x, :y; yerr=:e, label="DF Err")
    errorbar!(axs[2, 1], :x, :y, :e; data=df, color="#10b981")

    # 5. Histogram from table (both positional & data= kwarg)
    hist!(axs[2, 2], df, :samples; bins=5, label="DF Hist")
    hist!(axs[2, 2], :samples; data=df, bins=5, density=false, color="#8b5cf6")

    # 6. Bracket-indexed table (`t[:, key]`)
    bt = MockBracketTable(
        Dict{String, AbstractVector}(
            "x" => [1.0, 2.0, 3.0, 4.0],
            "y1" => [0.5, 1.0, 1.5, 2.0],
            "y2" => [1.5, 2.2, 2.8, 3.4],
        ),
    )
    fill_between!(axs[2, 3], bt, :x, :y1, :y2; label="Bracket Band")
    plot!(axs[2, 3], :x, :y2; data=bt, label="Bracket Top")

    svg = to_svg(fig)
    @test occursin("<svg", svg)
    @test occursin("Dict C", svg)

    # Zero method ambiguities across the entire Plotato module
    @test isempty(Test.detect_ambiguities(Plotato))

    free!(fig)
end

@testset "Plotato.jl spine bounds, inbounds, and font registration" begin
    fig, axs = subplots(1, 2; figsize=(9.0, 3.8), dpi=110.0)

    # Subplot 1: Tufte spine clipping with xbounds! and ybounds!
    plot!(axs[1], [0.0, 5.0, 10.0], [0.0, 50.0, 100.0]; label="Full")
    xlim!(axs[1], 0.0, 10.0)
    ylim!(axs[1], 0.0, 100.0)
    xbounds!(axs[1], 2.0, 8.0)
    ybounds!(axs[1], (20.0, 80.0))
    format!(axs[1]; title="Julia Tufte Spines")

    # Subplot 2: 1D inbounds! auto-scaling
    plot!(axs[2], [0.0, 2.0, 3.0, 4.0, 10.0], [-500.0, 10.0, 15.0, 20.0, 500.0]; label="Slice")
    xlim!(axs[2], 2.0, 4.0)
    inbounds!(axs[2], true)
    format!(axs[2]; title="Julia Inbounds")

    json = to_json(fig)
    @test occursin("\"x_bounds\"", json)
    @test occursin("\"y_bounds\"", json)
    @test occursin("\"inbounds\": true", json)

    svg = to_svg(fig)
    @test occursin("<svg", svg)
    @test occursin("Julia Tufte Spines", svg)
    @test occursin("Julia Inbounds", svg)
    # Inbounds subplot must NOT include the extreme -500/500 tick labels
    @test !occursin(">500</text>", svg)
    @test !occursin(">-500</text>", svg)

    # Toggle inbounds! back off
    inbounds!(axs[2], false)
    @test occursin("\"inbounds\": false", to_json(fig))

    # Runtime custom font registration APIs
    @test_throws ErrorException register_font_file!("/nonexistent/plotato_julia_missing.ttf")
    @test_throws ErrorException register_font_dir!("/nonexistent/plotato_julia_missing_dir")
    mktempdir() do dir
        @test register_font_dir!(dir) == 0
        # Write a minimal file with valid SFNT magic bytes to verify register_font_file!
        fake_font = joinpath(dir, "test_custom.ttf")
        write(fake_font, UInt8[0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        @test register_font_file!(fake_font) == 1
        @test register_font_file!(fake_font) == 0 # deduplicated
        @test register_font_dir!(dir) == 0 # already registered
    end

    @test isempty(Test.detect_ambiguities(Plotato))

    free!(fig)
end

@testset "Plotato.jl dynamical systems primitives (fixed_points!, bifurcation!, trajectory!)" begin
    fig, axs = subplots(1, 3; figsize=(11.5, 3.8), dpi=110.0)

    # Subplot 1: fixed points across all 4 stability kinds
    fixed_points!(
        axs[1],
        [-1.0, 0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0, 0.5],
        [:stable, "unstable", "half-stable", :fold];
        labels=["Sink", "Source", "Saddle", "SN"],
        marker_size=50.0,
    )
    format!(axs[1]; title="Equilibria", xlabel="x", ylabel="y")

    # Subplot 2: bifurcation diagram with stability transition
    r = collect(range(-2.0, 2.0; length=41))
    bifurcation!(axs[2], r, zeros(length(r)), r .< 0.0; color="#1e293b", linewidth=2.0)
    r_pos = collect(range(0.0, 2.0; length=21))
    bifurcation!(axs[2], r_pos, sqrt.(r_pos), fill(true, length(r_pos)); color="#2b5b84")
    format!(axs[2]; title="Pitchfork", xlabel="r", ylabel="x*")
    legend!(axs[2]; loc="upper left")

    # Subplot 3: phase-space trajectory with directional arrows
    t = collect(range(0.0, 3π; length=120))
    tx = exp.(-0.15 .* t) .* cos.(t)
    ty = exp.(-0.15 .* t) .* sin.(t)
    trajectory!(axs[3], tx, ty; color="#2b5b84", linewidth=1.6, n_arrows=4, label="Spiral")
    format!(axs[3]; title="Phase Portrait", xlabel="x", ylabel="v")
    legend!(axs[3]; loc="upper right")

    svg = to_svg(fig)
    @test occursin("<svg", svg)
    @test occursin("Sink", svg)
    @test occursin("Saddle", svg)
    @test occursin("SN", svg)
    @test occursin("Pitchfork", svg)
    @test occursin("Spiral", svg)

    pdf = to_pdf(fig)
    @test pdf[1:5] == UInt8['%', 'P', 'D', 'F', '-']

    png = to_png_cpu(fig; dpi=96.0)
    @test length(png) > 500
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    @test_throws ArgumentError fixed_points!(axs[1], [0.0], [0.0], [:bogus])
    @test_throws DimensionMismatch bifurcation!(axs[2], [0.0, 1.0], [0.0], [true, false])
    @test_throws DimensionMismatch trajectory!(axs[3], [0.0, 1.0], [0.0])
    @test isempty(Test.detect_ambiguities(Plotato))

    free!(fig)
end

@testset "Plotato.jl geospatial choropleth, geodesics, tissot, basemap, scalebar & north arrow" begin
    fig, axs = subplots(1, 3; figsize=(13.5, 4.2), dpi=100.0)

    # Subplot 1: Dict-based country choropleth + great circle + north arrow + auto km scalebar + physical basemap
    basemap!(axs[1], "physical")
    choropleth!(
        axs[1],
        Dict("USA" => 42.0, "FRA" => 68.0, "DEU" => 74.0, "JPN" => 91.0, "BRA" => 35.0);
        colormap="Viridis",
        missing_color="#d8d4cc",
    )
    great_circle!(
        axs[1],
        -74.006,
        40.7128,
        139.6917,
        35.6895;
        color="#e11d48",
        linewidth=2.0,
        n_arrows=2,
        label="NYC -> Tokyo",
    )
    north_arrow!(axs[1]; x=0.92, y=0.86, size=0.10, label="N")
    geo_scalebar!(axs[1]; x=0.08, y=0.08, length_km=0.0, units="km")
    format!(axs[1]; title="Country Choropleth")

    # Subplot 2: Vector-based country choropleth with explicit vmin/vmax + dark basemap
    basemap!(axs[2], :dark)
    choropleth!(
        axs[2],
        ["CAN", "GBR", "AUS", "IND"],
        [15.0, 55.0, 70.0, 95.0];
        colormap="Plasma",
        vmin=0.0,
        vmax=100.0,
    )
    format!(axs[2]; title="Vector Choropleth")

    # Subplot 3: GeoJSON choropleth + Tissot's indicatrices + explicit miles scalebar + voyager basemap
    basemap!(axs[3], "voyager")
    geojson = """
    {
      "type": "FeatureCollection",
      "features": [
        {
          "type": "Feature",
          "properties": {"score": 20.0},
          "geometry": {
            "type": "Polygon",
            "coordinates": [[[-15, 35], [15, 35], [15, 55], [-15, 55], [-15, 35]]]
          }
        },
        {
          "type": "Feature",
          "properties": {"score": 80.0},
          "geometry": {
            "type": "Polygon",
            "coordinates": [[[15, 35], [45, 35], [45, 55], [15, 55], [15, 35]]]
          }
        }
      ]
    }
    """
    choropleth_geojson!(axs[3], geojson, "score"; colormap="Viridis", vmin=0.0, vmax=100.0)
    tissot!(axs[3], [-60.0, 0.0, 60.0], [-20.0, 0.0, 40.0]; radius_km=500.0, color="#2563eb", alpha=0.35)
    geo_scalebar!(axs[3]; x=0.08, y=0.08, length_km=1000.0, units=:mi)
    north_arrow!(axs[3])
    format!(axs[3]; title="GeoJSON & Tissot")

    svg = to_svg(fig)
    @test occursin("<svg", svg)
    @test occursin("Country Choropleth", svg)
    @test occursin("Vector Choropleth", svg)
    @test occursin("GeoJSON", svg)
    @test occursin("km", svg)
    @test occursin("mi", svg)

    pdf = to_pdf(fig)
    @test pdf[1:5] == UInt8['%', 'P', 'D', 'F', '-']

    png = to_png_cpu(fig; dpi=96.0)
    @test length(png) > 500
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    # Error handling checks
    @test_throws ErrorException basemap!(axs[1], "not_a_basemap")
    @test_throws DimensionMismatch choropleth!(axs[1], ["USA", "FRA"], [1.0])
    @test_throws DimensionMismatch tissot!(axs[3], [0.0, 10.0], [0.0])
    @test_throws ArgumentError great_circle!(axs[1], 0.0, 0.0, 10.0, 10.0; n_arrows=-1)
    @test_throws ErrorException geo_scalebar!(axs[3]; units="furlongs")

    @test isempty(Test.detect_ambiguities(Plotato))

    free!(fig)
end

@testset "Plotato.jl full 4-language scientific parity (projections, chemistry, biosciences)" begin
    # 1. Scientific projections (5) + Chemistry (4)
    fig1, axs1 = subplots(3, 3; figsize=(13.5, 11.0), dpi=96.0)

    stereonet_grid!(axs1[1, 1]; kind="schmidt", grid_spacing_deg=15.0)
    stereonet_small_circle!(axs1[1, 1], 120.0, 40.0, 20.0; kind="schmidt", linewidth=1.4)

    ipf_triangle!(
        axs1[1, 2],
        [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (1.0, 2.0, 3.0)];
        labels=["G1", "G2", "G3", "G4"],
    )

    poincare_grid!(axs1[1, 3]; show_rings=true)
    poincare_geodesics!(axs1[1, 3], [((-0.4, 0.0), (0.4, 0.3)), ((0.4, 0.3), (-0.2, -0.5))])
    poincare_nodes!(axs1[1, 3], [-0.4, 0.4, -0.2], [0.0, 0.3, -0.5]; labels=["Root", "LeafA", "LeafB"], scale_by_conformal=true)

    quaternary_frame!(axs1[2, 1]; azim_deg=-45.0, elev_deg=20.0)
    quaternary_line!(axs1[2, 1], [0.7, 0.4, 0.1], [0.1, 0.3, 0.5], [0.1, 0.2, 0.2], [0.1, 0.1, 0.2]; linewidth=1.8)

    energy_diagram!(
        axs1[2, 2],
        [
            (
                name = "Uncatalyzed",
                color = "#2b5b84",
                states = [
                    (label = "R", energy = 0.0),
                    (label = "TS1", energy = 22.0, is_transition_state = true),
                    (label = "P", energy = -6.0),
                ],
            ),
        ];
        brackets = [(from_state = 0, to_state = 1, pathway = 0)],
        connector_style = "smooth",
        show_zero_line = true,
    )
    legend!(axs1[2, 2]; loc="upper right")

    ms_mirror!(
        axs1[2, 3],
        [55.05, 91.05, 119.08, 150.10],
        [30.0, 100.0, 45.0, 20.0],
        [55.05, 91.06, 105.07, 150.10],
        [28.0, 95.0, 50.0, 18.0];
        mz_tolerance = 0.02,
    )

    freqs = [0.1, 1.0, 10.0, 100.0, 1000.0]
    bzr = [100.0, 95.0, 60.0, 20.0, 10.0]
    bzi = [-5.0, -25.0, -45.0, -20.0, -2.0]
    bode!(axs1[3, 1], axs1[3, 2], freqs, bzr, bzi; show_45deg_line=true)

    cl_mat = [
        0.0 0.1 0.2
        0.1 0.0 0.1
        5.0 5.1 4.9
        5.2 4.9 5.1
    ]
    order = hierarchical_cluster(cl_mat)
    @test sort(order) == [1, 2, 3, 4]
    dendrogram!(axs1[3, 3], cl_mat; orientation="top")

    svg1 = to_svg(fig1)
    @test occursin("<svg", svg1)
    @test occursin("Root", svg1)
    @test occursin("Uncatalyzed", svg1)

    # Clustermap convenience helper
    cm_fig, cm_axs, r_ord, c_ord = clustermap(cl_mat; title="Julia Clustermap", colorbar_label="Val", dpi=96.0)
    @test sort(r_ord) == [1, 2, 3, 4]
    @test sort(c_ord) == [1, 2, 3]
    @test occursin("Julia Clustermap", to_svg(cm_fig))
    free!(cm_fig)
    free!(fig1)

    # 2. Biosciences & Clinical (11 functions)
    fig2, axs2 = subplots(4, 3; figsize=(15.0, 15.0), dpi=96.0)

    risk_table!(axs2[1, 1], ["Control", "Treated"], [0.0, 6.0, 12.0], [50 32 18; 50 44 35])

    miami!(
        axs2[1, 2],
        ["1", "1", "2"],
        [100.0, 400.0, 200.0],
        [1e-9, 1e-3, 1e-6],
        ["1", "1", "2"],
        [100.0, 400.0, 200.0],
        [1e-2, 1e-8, 1e-4];
        top_label = "Trait A",
        bottom_label = "Trait B",
    )

    scrna_dotplot!(
        axs2[1, 3],
        ["T cells", "B cells"],
        ["CD3D", "MS4A1"],
        [85.0 5.0; 8.0 92.0],
        [2.4 0.2; 0.3 3.1],
    )

    upset!(
        axs2[2, 1],
        axs2[2, 2],
        axs2[2, 3],
        ["Set A", "Set B", "Set C"],
        [["g1", "g2", "g3", "g4"], ["g2", "g3", "g5"], ["g3", "g4", "g6"]],
    )

    gene_track!(
        axs2[3, 1],
        "TP53",
        [(100.0, 220.0, "utr"), (220.0, 420.0, "cds"), (650.0, 880.0, "cds")];
        strand = "+",
        coverage = (positions = [100.0, 300.0, 500.0, 750.0], depth = [4.0, 28.0, 2.0, 35.0]),
        junctions = [(start = 420.0, var"end" = 650.0, count = 48)],
    )

    waterfall!(axs2[3, 2], ["P1", "P2", "P3", "P4"], [35.0, 5.0, -45.0, -100.0])

    swimmer!(
        axs2[3, 3],
        [
            (patient_id = "P01", duration = 14.0, cohort = "Arm A", ongoing = true, events = [(time = 3.0, kind = "PR"), (time = 8.0, kind = "CR")]),
            (patient_id = "P02", duration = 9.5, cohort = "Arm B", ongoing = false, events = [(time = 7.0, kind = "PD")]),
        ],
    )

    oncoprint!(
        axs2[4, 1],
        ["TP53", "KRAS"],
        ["S1", "S2", "S3"],
        [
            [["missense"], ["truncating", "amp"], String[]],
            [String[], ["missense"], ["del"]],
        ],
    )

    ramachandran!(axs2[4, 2], [-60.0, -120.0, 55.0, 90.0], [-45.0, 130.0, 45.0, -140.0]; labels=["ALA12", "GLY34", "VAL56", "PRO78"])

    circos_ideogram!(
        axs2[4, 3],
        [("chr1", 100.0), ("chr2", 80.0)];
        tracks = [(kind = "scatter", r_inner = 0.72, r_outer = 0.85, points = [(chrom_idx = 0, pos = 25.0, value = 0.8), (chrom_idx = 1, pos = 40.0, value = 0.4)])],
        ribbons = [(src_chrom = "chr1", src_start = 10.0, src_end = 30.0, dst_chrom = "chr2", dst_start = 20.0, dst_end = 45.0)],
    )

    svg2 = to_svg(fig2)
    @test occursin("<svg", svg2)
    @test occursin("TP53", svg2)
    @test occursin("chr1", svg2)
    free!(fig2)

    # 3. Cytometry gate + headless to_png fallback sanity
    fig3, ax3 = subplots(1, 1; figsize=(5.0, 4.0), dpi=96.0)
    cytometry_gate!(
        ax3,
        [1.0, 2.0, 3.0, 4.0, 5.0, 8.0],
        [1.0, 2.5, 3.0, 3.5, 2.0, 8.0],
        [(1.5, 1.5), (5.5, 1.5), (5.5, 4.5), (1.5, 4.5)];
        gate_name = "CD4+ T",
        show_counts = true,
    )
    svg3 = to_svg(fig3)
    @test occursin("CD4+ T", svg3)
    png3 = to_png(fig3; dpi=96.0)
    @test length(png3) > 500
    @test png3[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    @test isempty(Test.detect_ambiguities(Plotato))

    free!(fig3)

    # 4. Smart label placement (`adjust_text!`) & publication journal presets (`journal_preset!`)
    @testset "Journal Presets & Smart Label Placement" begin
        for j in ("nature", "science", "pnas", "ieee", "aps", "cell", "lancet", "nejm")
            fj, aj = subplots(1, 1)
            journal_preset!(fj, j; columns = 2.0, aspect = 1.6)
            plot!(aj, [0.0, 1.0, 2.0], [0.2, 1.4, 0.9]; label = j)
            svg_j = to_svg(fj)
            @test occursin("<svg", svg_j)
            free!(fj)
        end

        f_lbl, a_lbl = subplots(1, 1)
        journal_preset!(f_lbl, "nature"; columns = 1.5)
        xs = [0.45 + 0.015 * (i % 5) for i in 0:14]
        ys = [0.45 + 0.015 * div(i, 5) for i in 0:14]
        lbls = ["G$(i)" for i in 1:15]
        scatter!(a_lbl, xs, ys; size = 18.0)
        xlim!(a_lbl, 0.0, 1.0)
        ylim!(a_lbl, 0.0, 1.0)
        adjust_text!(a_lbl, xs, ys, lbls; pad_pt = 2.5, draw_arrows = true, bold = false)
        svg_lbl = to_svg(f_lbl)
        @test occursin("<svg", svg_lbl)
        @test occursin("G1", svg_lbl)
        @test occursin("G15", svg_lbl)
        pdf_lbl = to_pdf(f_lbl)
        @test length(pdf_lbl) > 400
        @test String(pdf_lbl[1:5]) == "%PDF-"

        @test_throws ErrorException journal_preset!(f_lbl, "not_a_real_journal")
        @test_throws ErrorException journal_preset!(f_lbl, "nature"; columns = 0.0)
        @test_throws ErrorException journal_preset!(f_lbl, "nature"; columns = -1.0)
        @test_throws ErrorException journal_preset!(f_lbl, "nature"; columns = NaN)
        @test_throws ErrorException journal_preset!(f_lbl, "nature"; columns = 1e308)
        @test_throws ErrorException journal_preset!(f_lbl, "nature"; columns = 1.0, aspect = 1e308)
        @test_throws ErrorException journal_preset!(f_lbl, "nature"; columns = 1.0, aspect = -1.0)
        json_after = to_json(f_lbl)
        @test !occursin("null", match(r"\"size_in\"\s*:\s*\[[^\]]*\]", json_after).match)
        free!(f_lbl)
    end
end

@testset "Plotato.jl geospatial raster reprojection (geo_raster!)" begin
    fig, axs = subplots(1, 2; figsize=(10.0, 4.5), dpi=96.0)
    geo!(axs[1], "robinson")
    geo!(axs[2], "orthographic"; center_lon=10.0, center_lat=25.0)

    nrows, ncols = 36, 72
    grid = Matrix{Float64}(undef, nrows, ncols)
    for r in 1:nrows
        lat = 90.0 - (r - 0.5) * (180.0 / nrows)
        for c in 1:ncols
            lon = -180.0 + (c - 0.5) * (360.0 / ncols)
            grid[r, c] = cosd(lat) * cosd(lon)
        end
    end
    grid[10, 10] = -9999.0

    geo_raster!(
        axs[1],
        grid;
        extent=(-180.0, 180.0, -90.0, 90.0),
        colormap="Viridis",
        interp="bilinear",
        nodata=-9999.0,
        out_shape=(64, 128),
    )
    series_colorbar!(axs[1]; label="Field")
    format!(axs[1]; title="Robinson Raster")

    geo_raster!(
        axs[2],
        grid;
        extent=(0.0, 360.0, -90.0, 90.0),
        colormap="Plasma",
        interp="nearest",
        nodata=-9999.0,
        out_shape=(64, 64),
    )
    format!(axs[2]; title="Orthographic Raster")

    svg = to_svg(fig)
    @test occursin("<image href=\"data:image/png;base64,", svg)
    @test occursin("Robinson Raster", svg)
    @test occursin("Orthographic Raster", svg)
    pdf = to_pdf(fig)
    @test length(pdf) > 1000
    png = to_png_cpu(fig; dpi=96.0)
    @test length(png) > 1000
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]
    free!(fig)
end

@testset "Plotato.jl patchwork composition (compose, |, /, spacer)" begin
    fa, axa = subplots(1, 1)
    plot!(axa, [0.0, 1.0, 2.0], [1.0, 2.0, 1.5]; label="Model", color="#1f77b4")
    format!(axa; title="Panel A")
    legend!(axa; loc="upper right")

    fb, axb = subplots(1, 1)
    plot!(axb, [0.0, 1.0, 2.0], [2.0, 1.0, 2.5]; label="Model", color="#1f77b4")
    plot!(axb, [0.0, 1.0, 2.0], [0.5, 1.2, 1.8]; label="Control", color="#d62728")
    format!(axb; title="Panel B")
    legend!(axb; loc="upper left")

    fc, axc = subplots(1, 1)
    bar!(axc, [0.0, 1.0, 2.0], [3.0, 4.5, 2.0])
    format!(axc; title="Panel C")

    fa_before = to_svg(fa)
    plate_ops = (fa | fb) / fc
    @test to_svg(fa) == fa_before
    @test plate_ops.nrows == 2
    @test plate_ops.ncols == 2
    svg_ops = to_svg(plate_ops)
    @test occursin("Panel A", svg_ops)
    @test occursin("Panel B", svg_ops)
    @test occursin("Panel C", svg_ops)
    free!(plate_ops)

    # Spacer indexing resolves the real cell (and rejects empty spacer cell) + all-spacer jagged row
    plate_sp = spacer() | fa
    @test plate_sp.ncols == 2
    @test_throws ErrorException plate_sp[1, 1]
    format!(plate_sp[1, 2]; title="SpacerRight")
    @test occursin("SpacerRight", to_svg(plate_sp))
    free!(plate_sp)

    plate_empty_top = compose(Any[Any[spacer(), spacer()], Any[fa]])
    @test plate_empty_top.nrows == 2
    @test_throws ErrorException plate_empty_top[1, 1]
    format!(plate_empty_top[2, 1]; title="BottomAfterSpacers")
    @test occursin("BottomAfterSpacers", to_svg(plate_empty_top))
    free!(plate_empty_top)

    # Invalid ratios must be rejected BEFORE collapsing all-spacer rows
    @test_throws ArgumentError compose(Any[Any[spacer(), spacer()], Any[fa]]; width_ratios=[0.0, -1.0])
    @test_throws ArgumentError compose(Any[Any[spacer(), spacer()], Any[fa]]; width_ratios=[1.0, NaN])
    @test_throws ArgumentError compose(Any[Any[spacer(), spacer()], Any[fa]]; height_ratios=[1.0, 0.0])

    plate_grid = compose(
        Any[Any[fa, fb], Any[fc]];
        width_ratios=[1.5, 1.0],
        height_ratios=[1.0, 1.2],
        abc="(a)",
        suptitle="Julia Composed Plate",
        collect_legends="bottom",
    )
    svg_grid = to_svg(plate_grid)
    @test occursin("<svg", svg_grid)
    @test occursin("Julia Composed Plate", svg_grid)
    @test occursin("(a)", svg_grid)
    free!(plate_grid)

    # Matrix form (row-major order check)
    mat_grid = Any[fa fb; fc spacer()]
    plate_mat = compose(mat_grid; abc="A")
    svg_mat = to_svg(plate_mat)
    @test occursin("Panel A", svg_mat)
    @test occursin("Panel C", svg_mat)
    free!(plate_mat)

    @test isempty(Test.detect_ambiguities(Plotato))

    free!(fa)
    free!(fb)
    free!(fc)
end

@testset "Plotato.jl CVD simulation and publication linter" begin
    # 1. Single-color CVD simulation
    @test simulate_cvd(220, 30, 30; kind="deuteranopia", severity=0.0) == (0xdc, 0x1e, 0x1e)
    @test simulate_cvd((128, 128, 128); kind="protanopia", severity=1.0) == (0x80, 0x80, 0x80)
    @test simulate_cvd(255, 0, 0; kind="protanopia", severity=0.5) == (0xb4, 0x56, 0x00)
    @test simulate_cvd(255, 0, 0; kind="deuteranopia", severity=0.5) == (0xc3, 0x76, 0x00)
    @test simulate_cvd(255, 0, 0; kind="tritanopia", severity=0.5) == (0xff, 0x00, 0x13)
    sim_red = simulate_cvd(220, 30, 30; kind="deuteranopia", severity=1.0)
    @test sim_red != (0xdc, 0x1e, 0x1e)
    @test_throws ArgumentError simulate_cvd(220, 30, 30; kind="invalid_cvd")
    @test_throws ArgumentError simulate_cvd(220, 30, 30; severity=1.5)
    @test_throws ArgumentError simulate_cvd(220, 30, 30; severity=NaN)

    # 2. Publication linter (check_figure)
    fig, ax = subplots(1, 1; figsize=(12.0, 4.0), dpi=120.0)
    plot!(ax, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]; label="Red", color="#dc1e1e")
    plot!(ax, [0.0, 1.0, 2.0], [0.5, 1.5, 2.5]; label="Green", color="#1ea028")
    report_json = check_figure(fig; journal="nature", cvd=true)
    @test occursin("cvd_palette_conflict", report_json)
    @test occursin("journal_width_mismatch", report_json)
    @test occursin("missing_axis_labels", report_json)
    @test_throws ErrorException check_figure(fig; journal="bogus_journal")

    # 3. CVD PNG rendering & saving
    png = to_cvd_png(fig; kind="deuteranopia", severity=1.0, dpi=96.0)
    @test length(png) > 500
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]
    @test_throws ArgumentError to_cvd_png(fig; kind="bad_kind")
    @test_throws ArgumentError to_cvd_png(fig; severity=-0.1)
    @test_throws ArgumentError to_cvd_png(fig; dpi=0.0)

    tmp_png = joinpath(mktempdir(), "cvd_out.png")
    saved = save_cvd_png(fig, tmp_png; kind="protanopia", severity=0.8, dpi=96.0)
    @test saved == tmp_png
    @test isfile(tmp_png)
    @test filesize(tmp_png) > 500

    @test isempty(Test.detect_ambiguities(Plotato))
    free!(fig)
end

@testset "Datashade points, lines, and categorical" begin
    fig, axs = subplots(1, 3; figsize=(9.0, 3.0))
    xs = collect(range(0.0, 10.0; length=500))
    ys = sin.(xs)
    cats = [i % 2 for i in 1:500]
    labels = [i % 2 == 0 ? "even" : "odd" for i in 1:500]

    datashade!(axs[1], xs, ys; nx=80, ny=60, agg="count", how="eq_hist", cmap="fire")
    datashade_lines!(axs[2], xs, ys; nx=80, ny=60, agg="count", how="log", cmap="viridis")
    datashade!(axs[3], xs, ys; categories=cats, color_key=["red", "blue"], nx=80, ny=60, spread=1)
    datashade_categorical!(
        axs[3],
        xs,
        ys,
        labels;
        color_key=Dict("even" => "#e6194b", "odd" => "#0082c8"),
        nx=80,
        ny=60,
    )

    @test_throws ArgumentError datashade_categorical!(axs[3], [0.0], [0.0], [-1]; color_key=["red"])
    @test_throws ErrorException datashade_categorical!(axs[3], [0.0], [0.0], [2]; color_key=["red"])

    svg = to_svg(fig)
    @test occursin("<image href=\"data:image/png;base64,", svg)
    png = to_png_cpu(fig; dpi=96.0)
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]
    free!(fig)
end

@testset "Plotato.jl atomic JSON Patch (apply_patch!)" begin
    fig, ax = subplots(1, 1; figsize=(5.0, 3.5), dpi=120.0)
    plot!(ax, [0.0, 1.0, 2.0], [1.0, 2.0, 1.5]; label="Wave")
    format!(ax; title="Before Patch")

    patch_ok = """[
        {"op": "test", "path": "/schema_version", "value": 1},
        {"op": "replace", "path": "/suptitle", "value": "Julia Patched"},
        {"op": "replace", "path": "/axes/0/config/title", "value": "After Patch"},
        {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
        {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 2.5}
    ]"""
    ret = apply_patch!(fig, patch_ok)
    @test ret === fig
    svg_ok = to_svg(fig)
    @test occursin("Julia Patched", svg_ok)
    @test occursin("After Patch", svg_ok)

    # Atomic rollback on mid-patch test failure
    patch_fail = """[
        {"op": "replace", "path": "/suptitle", "value": "Must Rollback"},
        {"op": "test", "path": "/axes/0/config/title", "value": "Wrong"}
    ]"""
    @test_throws ErrorException apply_patch!(fig, patch_fail)
    @test to_svg(fig) == svg_ok

    # Atomic rollback on invalid schema_version
    patch_bad_schema = """[
        {"op": "replace", "path": "/schema_version", "value": 99}
    ]"""
    @test_throws ErrorException apply_patch!(fig, patch_bad_schema)
    @test to_svg(fig) == svg_ok

    @test isempty(Test.detect_ambiguities(Plotato))
    free!(fig)
end

@testset "Plotato.jl streaming telemetry ring buffers" begin
    fig, ax = subplots(1, 1; figsize=(5.5, 3.2), dpi=96.0)
    sid = stream_line!(
        ax;
        capacity=256,
        window=10.0,
        label="Signal",
        color="#2b5b84",
        downsample="minmax",
        max_points=128,
    )
    @test sid > 0

    stream_push!(fig, sid, 0.0, 0.5)
    xs = collect(0.25:0.25:5.0)
    ys = sin.(xs)
    stream_push_batch!(fig, sid, xs, ys)

    delta_json = stream_frame_delta_json(fig)
    @test occursin("\"protocol_version\":1", delta_json)
    @test occursin("\"streams\"", delta_json)

    @test stream_sync!(fig) == false
    svg = to_svg(fig)
    @test startswith(svg, "<svg")

    stream_clear!(fig, sid)
    stream_sync!(fig)
    free!(fig)
end

@testset "Declarative Grammar & FacetGrid (shared Rust engine)" begin
    tbl = (
        x = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        y = [1.1, 2.2, 3.0, 4.3, 1.8, 2.7, 3.9, 5.0, 0.9, 1.8, 2.4, 3.5],
        grp = ["Ctrl", "Ctrl", "Drug", "Drug", "Ctrl", "Ctrl", "Drug", "Drug", "Ctrl", "Ctrl", "Drug", "Drug"],
        panel = ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
        weight = [1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2],
    )

    g = Grammar(tbl; x = :x, y = :y, color = :grp, size = :weight) |>
        geom_point(alpha = 0.85) |>
        geom_smooth(method = "ols", se = true) |>
        geom_hline(2.5) |>
        facet_wrap(:panel; ncol = 2, scales = "fixed") |>
        grammar_labs(title = "Julia Grammar Wrap", xlabel = "Time", ylabel = "Response") |>
        grammar_theme(name = "ultraplot", abc = "(a)")

    fig = build_figure(g)
    @test fig.nrows == 2
    @test fig.ncols == 2
    svg = to_svg(fig)
    @test startswith(svg, "<svg")
    @test occursin("Julia Grammar Wrap", svg)
    @test occursin("panel = A", svg)
    @test occursin("panel = C", svg)
    @test occursin("Ctrl", svg)
    free!(fig)

    # Row-table input (Vector of NamedTuples, Tables.jl row table) + facet_grid
    rows_tbl = [
        (x = 1.0, y = 2.0, r = "Low", c = "X"),
        (x = 2.0, y = 3.5, r = "Low", c = "X"),
        (x = 1.0, y = 1.5, r = "High", c = "Y"),
        (x = 2.0, y = 4.0, r = "High", c = "Y"),
    ]
    g2 = Grammar(rows_tbl; x = :x, y = :y) |>
        geom_line() |>
        geom_point() |>
        facet_grid(rows = :r, cols = :c, share_x = true, share_y = true)
    fig2 = build_figure(g2)
    @test fig2.nrows == 2
    @test fig2.ncols == 2
    svg2 = to_svg(fig2)
    @test startswith(svg2, "<svg")
    free!(fig2)

    # Direct render_grammar_spec across SVG and PDF
    spec_json = grammar_spec_json(g)
    pdf_bytes = render_grammar_spec(spec_json, tbl; format = "pdf")
    @test length(pdf_bytes) > 200
    @test String(pdf_bytes[1:4]) == "%PDF"
end

@testset "Plotato.jl cyclic longitude wrapping (add_cyclic & normalize_lon_180)" begin
    @test normalize_lon_180(0.0) == 0.0
    @test normalize_lon_180(180.0) == 180.0
    @test normalize_lon_180(-180.0) == -180.0
    @test normalize_lon_180(190.0) ≈ -170.0
    @test normalize_lon_180(350.0) ≈ -10.0
    @test normalize_lon_180(360.0) ≈ 0.0

    lons = collect(0.0:10.0:350.0)
    vals = sin.(deg2rad.(lons))
    v_cyc, l_cyc = add_cyclic(vals, lons)
    @test length(l_cyc) == 37
    @test l_cyc[end] ≈ 360.0
    @test v_cyc[end] ≈ v_cyc[1]

    # Idempotent on already-closed [0, 360]
    v_cyc2, l_cyc2 = add_cyclic(v_cyc, l_cyc)
    @test length(l_cyc2) == 37

    lats = collect(-60.0:20.0:60.0)
    z = [cos(deg2rad(lo)) * cos(deg2rad(la)) for la in lats, lo in lons]
    z_cyc, lz_cyc = add_cyclic(z, lons)
    @test size(z_cyc) == (length(lats), 37)
    @test lz_cyc[end] ≈ 360.0
    @test z_cyc[:, end] == z_cyc[:, 1]

    # Idempotent 2D
    z_cyc2, lz_cyc2 = add_cyclic(z_cyc, lz_cyc)
    @test size(z_cyc2) == (length(lats), 37)

    # Render [0, 360) contourf directly on Robinson
    fig, ax = subplots(1, 1; figsize=(6.0, 3.6), dpi=100.0)
    geo!(ax, "robinson")
    contourf!(ax, lons, lats, z; cmap="RdBu_r")
    svg = to_svg(fig)
    @test occursin("<svg", svg)
    @test !occursin("NaN", svg)
    @test isempty(Test.detect_ambiguities(Plotato))
    free!(fig)
end

@testset "Plotato.jl zero-copy Float64 vectors" begin
    v = [1.0, 2.5, 4.0]
    vals, is_dt = Plotato._as_f64_axis(v)
    @test vals === v
    @test !is_dt
    @test Plotato._as_f64_vector(v) === v

    vi = [1, 2, 3]
    vals_i, is_dt_i = Plotato._as_f64_axis(vi)
    @test vals_i == [1.0, 2.0, 3.0]
    @test !is_dt_i
end

@testset "Plotato.jl declarative InteractiveSpec" begin
    fig_base, axs_base = subplots(1, 2; figsize=(6.0, 3.2), dpi=96.0)
    plot!(axs_base[1], [0.0, 1.0, 2.0], [1.0, 2.0, 1.5]; label="Wave")
    scatter!(axs_base[2], [0.0, 1.0, 2.0], [0.5, 1.5, 2.5]; label="Pts")
    svg_base = to_svg(fig_base)

    fig, axs = subplots(1, 2; figsize=(6.0, 3.2), dpi=96.0)
    plot!(axs[1], [0.0, 1.0, 2.0], [1.0, 2.0, 1.5]; label="Wave")
    scatter!(axs[2], [0.0, 1.0, 2.0], [0.5, 1.5, 2.5]; label="Pts")

    @test interactive_json(fig) == "null"
    add_slider!(fig, "t", 0.0:0.5:10.0; value=2.0, play=true, fps=30.0)
    add_toggle!(fig, "grid", "Grid"; value=true, bindings_json="[{\"kind\":\"grid_visibility\",\"axes_ids\":[0,1]}]")
    add_dropdown!(fig, "mode", ["fast", "exact"]; selected="fast")
    add_keyframes!(fig, "{\"id\":\"sim\",\"frames\":[{\"at\":0.0,\"series_deltas\":[{\"axes_id\":0,\"series_index\":0,\"y\":[1.0,2.0,1.5]}]},{\"at\":10.0,\"series_deltas\":[{\"axes_id\":0,\"series_index\":0,\"y\":[2.0,3.0,2.5]}]}]}")
    link_axes!(fig, [axs[1], axs[2]]; x=true, y=false)
    enable_brush!(fig; mode=:lasso, linked=true, unselected_alpha=0.25)

    ij = interactive_json(fig)
    @test occursin("\"t\"", ij)
    @test occursin("\"grid\"", ij)
    @test occursin("\"mode\"", ij)
    @test occursin("\"sim\"", ij)
    @test occursin("\"lasso\"", ij)

    # Static SVG export remains byte-for-byte identical with InteractiveSpec attached
    @test to_svg(fig) == svg_base

    # Clearing interactive spec restores "null"
    set_interactive_json!(fig, nothing)
    @test interactive_json(fig) == "null"

    # Error handling: linking cameras on 2D axes fails cleanly
    @test_throws ErrorException link_cameras!(fig, [axs[1], axs[2]])

    @test isempty(Test.detect_ambiguities(Plotato))
    free!(fig)
    free!(fig_base)
end

@testset "Plotato.jl v0.9 3D layers and 4D image cubes" begin
    fig, axs = subplots(1, 5; figsize=(15.0, 3.5), dpi=96.0)
    verts = Float32[0.0 0.0 0.0; 1.0 0.0 0.2; 0.4 1.0 0.8; 0.2 0.3 1.1]
    tris = UInt32[0 1 2; 0 1 3; 1 2 3; 0 2 3]
    mesh!(axs[1], verts, tris; values=verts[:, 3], cmap="Viridis", shading="smooth", label="Mesh")
    points3d!(axs[2], verts; values=verts[:, 3], cmap="Plasma", radius_pt=2.5, label="Pts")

    vol = Float32[z + y + x for z in 1:3, y in 1:4, x in 1:5]
    volume!(axs[3], vol; extent=(0, 5, 0, 4, 0, 3), cmap="Inferno", mode="mip", label="Vol")
    isosurface!(axs[4], vol, [5.0, 8.0]; extent=(0, 5, 0, 4, 0, 3), cmap="RdBu_r", label="Iso")

    cube = Float32[t * 10 + z * 3 + y + x for t in 1:2, z in 1:3, y in 1:4, x in 1:5]
    image_cube!(axs[5], cube; axis="z", index=1, time=1, cmap="Magma", interpolation="nearest", label="Cube")

    js = to_json(fig)
    @test occursin("\"kind\": \"mesh\"", js)
    @test occursin("\"kind\": \"points\"", js)
    @test occursin("\"kind\": \"volume\"", js)
    @test occursin("\"kind\": \"isosurface\"", js)
    @test occursin("\"kind\": \"cube\"", js)
    @test isempty(Test.detect_ambiguities(Plotato))
    free!(fig)
end

@testset "Plotato.jl DisplayList custom recipe JSON" begin
    fig, ax = subplots(1, 1; figsize=(5.5, 3.6), dpi=120.0)
    plot!(ax, [0.0, 5.0], [0.0, 4.0]; label="Baseline")
    dl = """{"commands":[{"Rect":{"rect":{"x":1.0,"y":1.0,"width":3.0,"height":2.0},"fill":{"color":{"r":0.15,"g":0.39,"b":0.92,"a":1.0},"alpha":0.85},"stroke":{"color":{"r":0.1,"g":0.1,"b":0.1,"a":1.0},"width_pt":1.0}}}]}"""
    ret = add_display_list_json!(ax, dl; label="Custom Recipe", legend_color="#2563eb", zorder=5)
    @test ret === ax
    legend!(ax; loc="upper right")

    svg = to_svg(fig)
    @test !isempty(svg)
    @test startswith(svg, "<svg")
    @test occursin("<rect", svg)
    @test occursin("Custom Recipe", svg)

    # Validation error surfaces cleanly on malformed JSON
    @test_throws ErrorException add_display_list_json!(ax, "{not valid json")

    @test isempty(Test.detect_ambiguities(Plotato))
    free!(fig)
end

include("test_core_ffi_figure_axes.jl")
include("test_stats_multivar_geo_compose.jl")
include("test_scientific_chem_bio.jl")
include("test_grammar_interactive_layers3d.jl")
