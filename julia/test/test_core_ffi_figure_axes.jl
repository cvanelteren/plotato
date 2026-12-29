using Dates
using Test
using Plotato

struct _IterColTable
    x::UnitRange{Int}
    y::UnitRange{Int}
end

struct _GetIndexOnlyTable
    cols::Dict{String, Vector{Float64}}
end
Base.getindex(t::_GetIndexOnlyTable, key::AbstractString) = t.cols[String(key)]
Base.getindex(t::_GetIndexOnlyTable, key::Symbol) = t.cols[String(key)]

struct _FailingIndexTable
    fallback::Vector{Float64}
end
Base.getindex(::_FailingIndexTable, ::Colon, key) = error("boom")
Base.getindex(::_FailingIndexTable, key) = error("boom")
Base.propertynames(::_FailingIndexTable) = (:x,)
Base.getproperty(t::_FailingIndexTable, s::Symbol) = s === :x ? (v for v in t.fallback) : getfield(t, s)

@testset "Plotato.jl FFI helpers, column extraction, and library errors" begin
    # _default_lib_candidates honors PLOTATO_LIB and CARGO_TARGET_DIR
    withenv("PLOTATO_LIB" => "/tmp/custom_plotato_lib.so", "CARGO_TARGET_DIR" => "/tmp/custom_cargo_target") do
        cands = Plotato._default_lib_candidates()
        @test first(cands) == "/tmp/custom_plotato_lib.so"
        @test any(c -> startswith(c, "/tmp/custom_cargo_target"), cands)
    end

    # Missing optional symbol raises clear error
    @test_throws ErrorException Plotato._req_opt_sym(:plotato_nonexistent_symbol_for_test, "MissingFeature")

    # Missing library path surfaces load error cleanly in an isolated child Julia process
    # without retiring or mutating the parent process's loaded library handles.
    retired_before = length(Plotato._RETIRED_LIB_HANDLES)
    active_proj = Base.active_project()
    child_flags = String["--startup-file=no", "--project=$(active_proj)"]
    if Base.JLOptions().code_coverage != 0
        push!(child_flags, "--code-coverage=@$(pkgdir(Plotato))")
    end
    probe_code = """
    using Plotato
    set_library!("/nonexistent/path/libplotato_ffi_missing.so")
    @assert library_path() == "/nonexistent/path/libplotato_ffi_missing.so"
    try
        Figure(1, 1)
        exit(2)
    catch err
        msg = sprint(showerror, err)
        @assert occursin("Failed to load Plotato C ABI library", msg)
        println("MISSING_LIB_ERROR_OK")
    end
    """
    child_out = read(`$(Base.julia_cmd()) $child_flags -e $probe_code`, String)
    @test occursin("MISSING_LIB_ERROR_OK", child_out)
    @test length(Plotato._RETIRED_LIB_HANDLES) == retired_before

    # _as_f64_axis across Missing Dates, Vector{Any} Dates, and Vector{Any} numbers
    dt_miss = Union{Missing, Date}[Date(2024, 1, 1), missing, Date(2024, 1, 3)]
    v_dt, is_dt = Plotato._as_f64_axis(dt_miss)
    @test is_dt
    @test length(v_dt) == 3 && isfinite(v_dt[1]) && isnan(v_dt[2]) && v_dt[3] > v_dt[1]

    any_dt = Any[missing, nothing, DateTime(2024, 5, 1, 12, 0), Date(2024, 5, 2)]
    v_any_dt, is_any_dt = Plotato._as_f64_axis(any_dt)
    @test is_any_dt
    @test isnan(v_any_dt[1]) && isnan(v_any_dt[2]) && v_any_dt[4] > v_any_dt[3]

    any_num = Any[nothing, 1.5, missing, 4]
    v_any_num, is_any_num = Plotato._as_f64_axis(any_num)
    @test !is_any_num
    @test isnan(v_any_num[1]) && v_any_num[2] == 1.5 && isnan(v_any_num[3]) && v_any_num[4] == 4.0

    # _extract_column across Dict, NamedTuple, row tables, getindex, iterable, and error paths
    sym_dict = Dict(:x => [1.0, 2.0])
    @test Plotato._extract_column(sym_dict, "x") == [1.0, 2.0]
    @test_throws KeyError Plotato._extract_column(sym_dict, :missing_col)
    @test_throws ArgumentError Plotato._extract_column((a = [1.0],), :b)

    row_dicts_sym = [Dict(:a => 1.0), Dict(:a => 2.0)]
    @test Plotato._extract_column(row_dicts_sym, :a) == [1.0, 2.0]
    @test Plotato._extract_column(row_dicts_sym, "a") == [1.0, 2.0]
    @test_throws KeyError Plotato._extract_column(row_dicts_sym, :nope)

    row_dicts_str = [Dict("a" => 3.0), Dict("a" => 4.0)]
    @test Plotato._extract_column(row_dicts_str, :a) == [3.0, 4.0]
    @test_throws ArgumentError Plotato._extract_column([(x = 1.0,)], :missing_field)
    @test isempty(Plotato._extract_column(Any[], :x))

    gi_tbl = _GetIndexOnlyTable(Dict("x" => [5.0, 6.0]))
    @test Plotato._extract_column(gi_tbl, :x) == [5.0, 6.0]

    iter_tbl = _IterColTable(1:3, 4:6)
    @test Plotato._extract_column(iter_tbl, :x) == 1:3

    fail_tbl = _FailingIndexTable([7.0, 8.0])
    @test Plotato._extract_column(fail_tbl, :x) == [7.0, 8.0]
    @test_throws ArgumentError Plotato._extract_column(42, :x)
end

@testset "Plotato.jl Figure lifecycle, show, serialization, TIFF, and savefig" begin
    # Constructor validation and indexing bounds
    @test_throws ArgumentError Figure(0, 1)
    @test_throws ArgumentError Figure(1, 0)
    @test_throws ArgumentError subplots(1, 1; figsize=(5.0,))

    fig, axs = subplots(2, 1; width=5.0, height=4.0, dpi=120.0)
    @test length(axs) == 2
    @test axs[1] isa Axes
    @test Axes(fig, UInt32(0)) === axs[1]
    @test axs[1].fig === fig && axs[1].index == UInt32(0)
    @test_throws BoundsError fig[0]
    @test_throws BoundsError fig[3]
    @test_throws BoundsError fig[3, 1]

    # Direct Spacer type construction and composition behavior
    sp = Spacer()
    @test sp isa Spacer
    @test sp === spacer()
    f_sp, a_sp = subplots(1, 1; figsize=(3.2, 2.4), dpi=100.0)
    plot!(a_sp, [0.0, 1.0, 2.0], [1.0, 2.0, 1.5]; color="#1b6ca8")
    format!(a_sp; title="SpacerCheck")
    plate_sp = sp | f_sp
    @test plate_sp.ncols == 2 && plate_sp[1, 2] isa Axes
    svg_sp = to_svg(plate_sp)
    @test occursin("SpacerCheck", svg_sp) && occursin("#1b6ca8", svg_sp) && occursin("<path", svg_sp)
    free!(plate_sp)
    free!(f_sp)

    # Axes-level set_theme!, journal_preset!, and 3-arg spacing!
    @test set_theme!(axs[1], :light) === axs[1]
    @test journal_preset!(axs[1], "nature"; columns=1.0, aspect=0.75) === axs[1]
    @test spacing!(fig, 12.0, 16.0) === fig

    plot!(axs[1], [0.0, 1.0, 2.0], [1.0, 3.0, 2.0]; label="Signal")
    format!(axs[1]; title="Top Panel", xlabel="x", ylabel="y")
    bar!(axs[2], [0.0, 1.0, 2.0], [2.0, 4.0, 3.0]; label="Bars")
    format!(axs[2]; title="Bottom Panel")

    # Base.show methods (plain text & MIME"image/svg+xml")
    fig_str = sprint(show, fig)
    @test occursin("Plotato.Figure(2", fig_str)
    ax_str = sprint(show, axs[1])
    @test ax_str == "Plotato.Axes(index=1)"
    svg_mime = sprint(show, MIME("image/svg+xml"), fig)
    @test startswith(strip(svg_mime), "<svg")

    # JSON roundtrip via to_json / from_json
    spec_json = to_json(fig)
    restored = from_json(spec_json; nrows=2, ncols=1, dpi=120.0)
    @test occursin("Top Panel", to_svg(restored))
    @test_throws ErrorException from_json("{invalid json")

    # TIFF exports (default + CPU, compression variants, alpha=true/false)
    tiff_lzw = to_tiff(fig; dpi=96.0, compression="lzw", alpha=false)
    @test length(tiff_lzw) > 200
    @test tiff_lzw[1:2] == UInt8[0x49, 0x49] || tiff_lzw[1:2] == UInt8[0x4d, 0x4d]

    tiff_cpu = to_tiff_cpu(fig; dpi=96.0, compression="deflate", alpha=true)
    @test length(tiff_cpu) > 200
    @test tiff_cpu[1:2] == UInt8[0x49, 0x49] || tiff_cpu[1:2] == UInt8[0x4d, 0x4d]

    tiff_none = to_tiff_cpu(fig; dpi=96.0, compression=nothing, alpha=false)
    @test length(tiff_none) > 200

    # savefig across all supported extensions + invalid extension error
    mktempdir() do dir
        for ext in (".svg", ".png", ".tif", ".tiff", ".pdf", ".html", ".htm", ".json")
            out_path = joinpath(dir, "out" * ext)
            @test savefig(fig, out_path; dpi=96.0) == out_path
            @test isfile(out_path) && filesize(out_path) > 100
        end
        @test_throws ArgumentError savefig(fig, joinpath(dir, "out.bmp"))
    end

    # Internal JSON serializer edge cases (all escapes, types, non-finite rejection)
    escaped_payload = Plotato._to_json(
        Dict(
            "str" => "a\"b\\c\bd\fe\nf\rg\th\x01",
            "nil" => nothing,
            "miss" => missing,
            "flag" => true,
            "sym" => :alpha,
            "tup" => (1, 2.5),
            "nt" => (k = "v",),
        ),
    )
    @test occursin("\\\"", escaped_payload)
    @test occursin("\\\\", escaped_payload)
    @test occursin("\\b", escaped_payload)
    @test occursin("\\f", escaped_payload)
    @test occursin("\\n", escaped_payload)
    @test occursin("\\r", escaped_payload)
    @test occursin("\\t", escaped_payload)
    @test occursin("\\u0001", escaped_payload)
    @test occursin("\"nil\":null", escaped_payload)
    @test occursin("\"miss\":null", escaped_payload)
    @test_throws ArgumentError Plotato._to_json(NaN)

    free!(restored)
    free!(fig)
    @test occursin("freed", sprint(show, fig))
end

@testset "Plotato.jl Axes helpers, broken_axes!, colorbar!, and adjust_text! obstacles" begin
    fig, axs = subplots(1, 2; figsize=(8.0, 3.6), dpi=100.0)
    t1 = collect(range(0.0, 2.0; length=20))
    t2 = collect(range(48.0, 52.0; length=20))
    for ax in axs
        plot!(ax, vcat(t1, t2), vcat(exp.(-t1), 0.15 .+ 0.05 .* sin.(t2)); color="#1b6ca8")
    end
    broken_axes!(fig, axs, [(0.0, 2.0), (48.0, 52.0)]; axis=:x, diagonal_slash_size=7.0, apply_ratios=true)
    @test_throws DimensionMismatch broken_axes!(fig, axs, [(0.0, 2.0)])
    json_broken = to_json(fig)
    @test occursin("48.0", json_broken) && occursin("52.0", json_broken) && occursin("width_ratios", json_broken)
    svg_broken = to_svg(fig)
    @test startswith(strip(svg_broken), "<svg") && occursin("</svg>", svg_broken)
    @test length(svg_broken) > 1000
    @test occursin("#1b6ca8", svg_broken)
    @test occursin("<path", svg_broken) && occursin("<line", svg_broken)
    @test occursin(">48<", svg_broken) || occursin(">50<", svg_broken) || occursin(">52<", svg_broken)
    free!(fig)

    # Standalone colorbar!, tuple limits/bounds, positional legend!, integer axis ids, adjust_text! obstacles
    fig2, ax2 = subplots(1, 1; figsize=(5.8, 4.0), dpi=100.0)
    z = [Float64(i + j) for i in 1:4, j in 1:4]
    heatmap!(ax2, z; cmap="Viridis")
    colorbar!(ax2; side="right", cmap="Viridis", vmin=2.0, vmax=8.0, label="Manual Scale")
    xlim!(ax2, nothing, 4.0)
    xlim!(ax2, (0.0, 4.0))
    ylim!(ax2, (0.0, 4.0))
    xbounds!(ax2, (0.5, 3.5))
    ybounds!(ax2, 0.5, 3.5)
    date_format!(ax2; axis=0, fmt="%Y")
    date_format!(ax2; axis=1, fmt="%m")
    @test_throws ArgumentError date_format!(ax2; axis=2)
    @test_throws ArgumentError date_format!(ax2; axis="z")

    plot!(ax2, [0.5, 2.0, 3.5], [1.0, 2.5, 3.0]; label="Curve")
    legend!(ax2, "upper left")

    adjust_text!(
        ax2,
        [1.0, 2.0, 3.0],
        [1.5, 2.0, 2.5],
        ["P1", "P2", "P3"];
        obstacle_x=[1.2, 2.2],
        obstacle_y=[1.6, 2.1],
        fontsize=8.5,
        color="#111827",
    )
    @test_throws ArgumentError adjust_text!(ax2, [1.0], [1.0], ["A"]; obstacle_x=[1.5])
    @test_throws DimensionMismatch adjust_text!(ax2, [1.0], [1.0], ["A"]; obstacle_x=[1.0, 2.0], obstacle_y=[1.0])
    @test_throws DimensionMismatch adjust_text!(ax2, [1.0, 2.0], [1.0], ["A", "B"])
    @test_throws DimensionMismatch adjust_text!(ax2, [1.0], [1.0], ["A", "B"])

    svg2 = to_svg(fig2)
    @test occursin("Manual Scale", svg2)
    @test occursin("P1", svg2)
    free!(fig2)
end

@testset "Plotato.jl 1D and 2D series edge cases and validations" begin
    fig, axs = subplots(2, 3; figsize=(12.0, 7.0), dpi=96.0)

    # 1D series branches: scalar bottoms, yerr=nothing, fill_between y2=nothing & scalar y2
    bar!(axs[1, 1], [1.0, 2.0, 3.0], [2.0, 3.0, 1.5]; bottoms=0.5, label="ScalarBot")
    errorbar!(axs[1, 2], [1.0, 2.0, 3.0], [2.0, 2.5, 3.0]; yerr=nothing, label="NoErr")
    fill_between!(axs[1, 3], [0.0, 1.0, 2.0], [1.0, 2.0, 1.5]; label="ToZero")
    fill_between!(axs[1, 3], [0.0, 1.0, 2.0], [2.0, 3.0, 2.5], 0.5; label="ToScalar")

    # Table convenience overloads not exercised in base suite
    tbl = (x = [1.0, 2.0, 3.0], y = [2.0, 3.0, 4.0], y2 = [1.0, 1.5, 2.0], e = [0.2, 0.2, 0.2])
    errorbar!(axs[1, 2], :x, :y; data=tbl, yerr=:e)
    fill_between!(axs[1, 3], :x, :y; data=tbl)
    fill_between!(axs[1, 3], :x, :y, 0.2; data=tbl)

    # 1D dimension & argument errors
    @test_throws DimensionMismatch plot!(axs[1, 1], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch scatter!(axs[1, 1], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch scatter!(axs[1, 1], [1.0, 2.0], [1.0, 2.0]; c=[1.0])
    @test_throws DimensionMismatch bar!(axs[1, 1], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch bar!(axs[1, 1], [1.0, 2.0], [1.0, 2.0]; bottoms=[0.0])
    @test_throws DimensionMismatch bar!(axs[1, 1], [1.0, 2.0], [1.0, 2.0]; category_labels=["A"])
    @test_throws ArgumentError hist!(axs[1, 1], [1.0, 2.0]; bins=-1)
    @test_throws DimensionMismatch errorbar!(axs[1, 2], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch errorbar!(axs[1, 2], [1.0, 2.0], [1.0, 2.0]; yerr=[0.1])
    @test_throws DimensionMismatch fill_between!(axs[1, 3], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch fill_between!(axs[1, 3], [1.0, 2.0], [1.0, 2.0], [0.0])

    # 2D series branches: styled heatmap without extent, contour levels=nothing, datashade with values & vector color_key
    z = [0.0 1.0; 2.0 3.0]
    heatmap!(axs[2, 1], z; cmap="Viridis", vmin=0.0, vmax=3.0)
    @test_throws ArgumentError heatmap!(axs[2, 1], zeros(0, 2))
    @test_throws ArgumentError heatmap!(axs[2, 1], z; extent=(0.0, 1.0))

    cx = collect(range(-1.0, 1.0; length=6))
    cy = collect(range(-1.0, 1.0; length=5))
    cz = [xv^2 + yv^2 for yv in cy, xv in cx]
    contour!(axs[2, 2], cx, cy, cz; levels=nothing, cmap="Plasma")
    @test_throws DimensionMismatch contour!(axs[2, 2], cx, cy, zeros(2, 2))
    @test_throws ArgumentError contour!(axs[2, 2], cx, cy, cz; levels=-1)
    @test_throws DimensionMismatch curved_quiver!(axs[2, 2], cx, cy, cz, zeros(2, 2))
    @test_throws DimensionMismatch curved_quiver!(axs[2, 2], cx, cy, zeros(2, 2), zeros(2, 2))

    xs = collect(range(0.0, 6.0; length=120))
    ys = sin.(xs)
    vals = cos.(xs)
    datashade!(axs[2, 3], xs, ys; values=vals, nx=60, ny=40, agg="mean", how="linear", cmap="viridis")
    datashade_lines!(axs[2, 3], xs, ys; values=vals, nx=60, ny=40, agg="mean", how="linear", cmap="magma")
    str_cats = [i % 2 == 0 ? "A" : "B" for i in 1:length(xs)]
    datashade_categorical!(axs[2, 3], xs, ys, str_cats; color_key=["#e6194b", "#0082c8"], nx=60, ny=40)
    datashade_categorical!(axs[2, 3], xs, ys, str_cats; nx=60, ny=40)

    # Datashade validation errors
    @test_throws ArgumentError datashade!(axs[2, 3], xs, ys; values=vals, categories=str_cats)
    @test_throws ArgumentError datashade!(axs[2, 3], [0.0, 1.0], [0.0])
    @test_throws ArgumentError datashade!(axs[2, 3], [0.0, 1.0], [0.0, 1.0]; values=[1.0])
    @test_throws ArgumentError datashade!(axs[2, 3], [0.0], [0.0]; nx=-1)
    @test_throws ArgumentError datashade!(axs[2, 3], [0.0], [0.0]; spread=-1)
    @test_throws ArgumentError datashade_categorical!(axs[2, 3], [0.0], [0.0], ["A", "B"])
    @test_throws ArgumentError datashade_categorical!(axs[2, 3], [0.0], [0.0], ["Z"]; color_key=Dict("A" => "#ff0000"))
    @test_throws ArgumentError datashade_categorical!(axs[2, 3], [0.0, 1.0], [0.0, 1.0], ["A", "B"]; color_key=["#ff0000"])
    @test_throws ArgumentError datashade_lines!(axs[2, 3], [0.0, 1.0], [0.0])
    @test_throws ArgumentError datashade_lines!(axs[2, 3], [0.0, 1.0], [0.0, 1.0]; values=[1.0])

    spec_1d2d = to_json(fig)
    @test !occursin("\"series\": []", spec_1d2d)
    @test occursin("\"Bar\"", spec_1d2d) && occursin("\"ErrorBar\"", spec_1d2d) &&
          occursin("\"FillBetween\"", spec_1d2d) && occursin("\"Image\"", spec_1d2d) &&
          occursin("\"Contour\"", spec_1d2d)
    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg") && occursin("</svg>", svg) && length(svg) > 2000
    @test occursin("<rect", svg) && occursin("<path", svg)
    @test occursin("<image href=\"data:image/png;base64,", svg)
    free!(fig)
end
