using Test
using Plotato

struct _PropTable
    x::Vector{Float64}
    y::Vector{Float64}
    flag::Vector{Bool}
    tag::Vector{Any}
end

@testset "Plotato.jl Grammar all geoms, table sources, missing/bool columns, and smoothers" begin
    # 1. Dict table with missing values, Bool column, all-missing column, and fallback object column
    dict_data = Dict{String, Any}(
        "x" => Union{Missing, Float64}[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y" => Union{Missing, Float64}[1.2, 2.4, missing, 4.1, 4.9, 6.2],
        "ymin" => [0.8, 1.9, 2.5, 3.6, 4.4, 5.7],
        "ymax" => [1.6, 2.9, 3.5, 4.6, 5.4, 6.7],
        "cat" => ["A", "A", missing, "B", "B", "B"],
        "flag" => [true, false, true, false, true, false],
        "all_miss" => Any[missing, nothing, missing, nothing, missing, nothing],
        "ch" => Any['a', 'b', 'c', 'a', 'b', 'c'],
    )

    g_rib = Grammar(dict_data; x=:x, y=:y, ymin=:ymin, ymax=:ymax, hue=:cat, shape=:ch, group=:cat, label=:cat) |>
        geom_ribbon(; alpha=0.25, color="#1b6ca8") |>
        geom_line(; sort_x=true) |>
        geom_point(; size=28.0) |>
        geom_smooth(; method="loess", span=0.75, se=true) |>
        geom_smooth(; method="rolling", window=3, se=false) |>
        geom_vline(3.5; color="#c0392b", linestyle="dashed") |>
        grammar_labs(; title="Ribbon & Smoothers", xlabel="X", ylabel="Y", color="Cat", shape="Ch") |>
        grammar_theme(; name="publication", grid=true, dpi=120.0, legend_loc="upper left", show_legend=true)

    fig_rib = build_figure(g_rib)
    svg_rib = to_svg(fig_rib)
    @test occursin("Ribbon &amp; Smoothers", svg_rib) || occursin("Ribbon", svg_rib)
    free!(fig_rib)

    # 2. geom_bar, geom_area, geom_hist, geom_box, geom_violin
    bar_tbl = (cat = ["X", "Y", "Z"], val = [3.0, 5.0, 4.0])
    fig_bar = build_figure(Grammar(bar_tbl; x=:cat, y=:val) |> geom_bar(; width=0.6, position="identity", horizontal=false))
    @test occursin("<svg", to_svg(fig_bar))
    free!(fig_bar)

    area_tbl = (t = [1.0, 2.0, 3.0, 4.0], v = [1.0, 2.5, 2.0, 3.2])
    fig_area = build_figure(Grammar(area_tbl; x=:t, y=:v) |> geom_area(; alpha=0.4, outline=true))
    @test occursin("<svg", to_svg(fig_area))
    free!(fig_area)

    hist_tbl = (v = [1.0, 1.2, 1.5, 2.0, 2.3, 2.5, 3.0, 3.1, 3.8],)
    fig_hist = build_figure(Grammar(hist_tbl; x=:v) |> geom_hist(; bins=5, density=true, cumulative=false))
    @test occursin("<svg", to_svg(fig_hist))
    free!(fig_hist)

    dist_tbl = (
        g = vcat(fill("G1", 6), fill("G2", 6)),
        v = [1.0, 1.3, 1.7, 2.0, 2.2, 2.6, 3.0, 3.3, 3.6, 3.9, 4.2, 4.6],
    )
    fig_box = build_figure(Grammar(dist_tbl; x=:g, y=:v) |> geom_box(; show_fliers=true, show_means=true))
    @test occursin("<svg", to_svg(fig_box))
    free!(fig_box)

    fig_vio = build_figure(Grammar(dist_tbl; x=:g, y=:v) |> geom_violin(; show_box=true, show_median=true))
    @test occursin("<svg", to_svg(fig_vio))
    free!(fig_vio)

    # 3. Propertynames-based custom struct table + facet_grid row_order/col_order + facet_wrap order
    pt = _PropTable([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [true, true, false, false], Any["A", "B", "A", "B"])
    g_pt = Grammar(pt; x=:x, y=:y) |>
        geom_point() |>
        facet_grid(; rows=:flag, cols=:tag, row_order=["true", "false"], col_order=["B", "A"], margin_titles=true)
    fig_pt = build_figure(g_pt)
    @test occursin("<svg", to_svg(fig_pt))
    free!(fig_pt)

    g_wrap_ord = Grammar(pt; x=:x, y=:y) |> geom_point() |> facet_wrap(:tag; ncol=2, order=["B", "A"])
    fig_wo = build_figure(g_wrap_ord)
    @test occursin("<svg", to_svg(fig_wo))
    free!(fig_wo)

    # 4. _extract_table_columns nothing and unsupported type + render_grammar_spec formats & error
    @test isempty(Plotato._extract_table_columns(nothing))
    @test_throws ArgumentError Plotato._extract_table_columns(12345)

    spec_str = grammar_spec_json(g_pt)
    svg_bytes = render_grammar_spec(spec_str, pt; format="svg")
    @test startswith(String(svg_bytes), "<svg")
    png_bytes = render_grammar_spec(spec_str, pt; format="png", dpi=96.0)
    @test png_bytes[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]
    @test_throws ErrorException render_grammar_spec("{invalid", pt; format="svg")

    # 5. Grammar JSON encoder escape/edge coverage (verifies nothing-omission & NaN -> null)
    io = IOBuffer()
    Plotato._json_escape(io, "a\"b\\c\nd\re\tf\x02")
    esc = String(take!(io))
    @test occursin("\\\"", esc) && occursin("\\\\", esc) && occursin("\\n", esc) &&
          occursin("\\r", esc) && occursin("\\t", esc) && occursin("\\u0002", esc)
    enc = Plotato._to_json_str(Dict("a" => NaN, "b" => missing, "c" => nothing, "d" => true, "e" => (1, :s), "f" => 'z'))
    @test occursin("\"a\":null", enc)
    @test occursin("\"b\":null", enc)
    @test !occursin("\"c\":", enc)
    @test occursin("\"d\":true", enc)
    @test occursin("\"f\":\"z\"", enc)
end

@testset "Plotato.jl InteractiveSpec full branches and 3D camera linking" begin
    fig, axs = subplots(1, 2; figsize=(7.0, 3.6), dpi=96.0)
    cam = "{\"ThreeD\":{\"elev_deg\":28.0,\"azim_deg\":-55.0,\"distance\":2.6,\"fov_deg\":38.0,\"orthographic\":false}}"
    apply_patch!(
        fig,
        "[{\"op\":\"replace\",\"path\":\"/axes/0/projection\",\"value\":$cam},{\"op\":\"replace\",\"path\":\"/axes/1/projection\",\"value\":$cam}]",
    )
    verts = Float32[0.0 0.0 0.0; 1.0 0.0 0.2; 0.4 1.0 0.8]
    points3d!(axs[1], verts; values=verts[:, 3], cmap="Viridis", label="P1")
    points3d!(axs[2], verts; values=verts[:, 1], cmap="Plasma", label="P2")

    # 4-arg add_slider! (play=false) + escaped label characters
    add_slider!(fig, "s1", 0.0, 10.0; step=0.5, value=2.5, label="Gain \"A\"\\\n\r\t", play=false)
    # Dropdown with Pair options (including escaped chars), Tuple options, non-string options, and pre-encoded JSON string
    add_dropdown!(fig, "d_pair", ["a" => "Alpha \"1\"\\\n\r\t", "b" => "Beta"]; label="Pairs", selected="a")
    add_dropdown!(fig, "d_tup", [("x", "X-axis"), ("y", "Y-axis")]; label="Tuples")
    add_dropdown!(fig, "d_num", Any[1, 2, 3]; label="Nums")
    add_dropdown!(fig, "d_raw", "[\"raw1\",\"raw2\"]"; label="Raw")

    # Integer axes indices in link_axes! and link_cameras! on 3D panels
    link_axes!(fig, [0, 1]; x=true, y=true, id="sync_xy")
    @test link_cameras!(fig, [0, 1]; sync_distance=true, sync_fov=true, id="sync_cam") === fig
    enable_brush!(fig; axes=[0, 1], mode="box", linked=true, unselected_alpha=0.25, id="b1")

    saved_ij = interactive_json(fig)
    @test occursin("sync_cam", saved_ij)
    @test occursin("d_pair", saved_ij)
    @test occursin("d_tup", saved_ij)
    @test occursin("d_raw", saved_ij)

    # Non-null set_interactive_json! roundtrip
    @test set_interactive_json!(fig, saved_ij) === fig
    @test occursin("sync_cam", interactive_json(fig))

    # Validation errors on _interactive_axes_u32
    @test_throws ArgumentError link_axes!(fig, [-1, 0])
    @test_throws ArgumentError link_axes!(fig, Any["bad_axis"])

    free!(fig)
end

@testset "Plotato.jl 3D layers full options, add_layer!, 3D image_cube!, and validations" begin
    fig, axs = subplots(2, 3; figsize=(13.0, 7.5), dpi=96.0)
    verts = Float32[0.0 0.0 0.0; 1.0 0.0 0.2; 0.4 1.0 0.8; 0.2 0.3 1.1]
    norms = Float32[0.0 0.0 1.0; 0.0 0.0 1.0; 0.0 0.0 1.0; 0.0 0.0 1.0]
    tris = UInt32[0 1 2; 0 1 3; 1 2 3; 0 2 3]

    # 1. Direct add_layer! with raw byte buffers
    add_layer!(
        axs[1, 1],
        "{\"kind\":\"mesh\",\"shading\":\"flat\"}",
        Dict(
            "positions" => copy(reinterpret(UInt8, vec(permutedims(verts)))),
            "indices" => copy(reinterpret(UInt8, vec(permutedims(tris)))),
        ),
    )

    # 2. mesh! with normals, vmin/vmax, norm="log", and uniform color without values
    mesh!(axs[1, 2], verts, tris; normals=norms, values=[1.0, 2.0, 3.0, 4.0], norm="log", vmin=1.0, vmax=5.0, cmap="Viridis")
    mesh!(axs[1, 2], verts, tris; color="#3b82f6", shading="flat")

    # 3. points3d! with radii_pt, norm=nothing, and uniform color
    points3d!(axs[1, 3], verts; radii_pt=[2.0, 3.0, 4.0, 5.0], values=[1.0, 2.0, 3.0, 4.0], norm=nothing)
    points3d!(axs[1, 3], verts; color="#ef4444", radius_pt=3.0)

    # 4. volume! with default extent=nothing, custom opacity, and Dict norm
    vol = Float32[z + y + x for z in 1:3, y in 1:4, x in 1:5]
    volume!(
        axs[2, 1],
        vol;
        extent=nothing,
        norm=Dict("Power" => Dict("gamma" => 0.5)),
        opacity=[[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]],
        mode="alpha",
    )

    # 5. isosurface! with scalar level and uniform color
    isosurface!(axs[2, 2], vol, 6.0; color="#10b981", shading="flat")

    # 6. image_cube! with 3D array (nz, ny, nx) and bilinear interpolation
    image_cube!(axs[2, 3], vol; axis="z", index=1, interpolation="bilinear", label="Cube3D")

    js = to_json(fig)
    @test occursin("\"kind\": \"mesh\"", js)
    @test occursin("\"kind\": \"cube\"", js)

    # Internal JSON helper coverage for all value types (nothing, Bool, String, Int, Dict, Symbol, non-finite)
    @test Plotato._layer_json_val(nothing) == "null"
    @test Plotato._layer_json_val(true) == "true"
    @test Plotato._layer_json_val(false) == "false"
    @test Plotato._layer_json_val("hi") == "\"hi\""
    @test Plotato._layer_json_val(7) == "7"
    @test Plotato._layer_json_val(NaN) == "null"
    @test Plotato._layer_json_val(:sym) == "\"sym\""
    @test Plotato._layer_json_val(Dict("k" => 1)) == "{\"k\":1}"

    # Validation errors across 3D layers
    @test_throws ArgumentError mesh!(axs[1, 2], verts, tris; values=[1.0, 2.0, 3.0, 4.0], norm="bogus")
    @test_throws ArgumentError mesh!(axs[1, 2], verts, tris; values=[1.0, 2.0, 3.0, 4.0], norm=123)
    @test_throws DimensionMismatch mesh!(axs[1, 2], zeros(Float32, 2, 2), tris)
    @test_throws DimensionMismatch mesh!(axs[1, 2], verts, zeros(UInt32, 1, 2))
    @test_throws ArgumentError mesh!(axs[1, 2], verts, UInt32[0 1 99])
    @test_throws DimensionMismatch mesh!(axs[1, 2], verts, tris; normals=zeros(Float32, 2, 3))
    @test_throws DimensionMismatch mesh!(axs[1, 2], verts, tris; values=[1.0])
    @test_throws DimensionMismatch points3d!(axs[1, 3], verts; radii_pt=[1.0])
    @test_throws DimensionMismatch points3d!(axs[1, 3], verts; values=[1.0])
    @test_throws ArgumentError volume!(axs[2, 1], vol; extent=(0, 1, 0, 1))
    @test_throws ArgumentError volume!(axs[2, 1], vol; extent=(5, 1, 0, 1, 0, 1))
    @test_throws DimensionMismatch volume!(axs[2, 1], zeros(Float32, 0, 2, 2))
    @test_throws ArgumentError isosurface!(axs[2, 2], vol, Float64[])
    @test_throws ArgumentError isosurface!(axs[2, 2], vol, [NaN])
    @test_throws DimensionMismatch image_cube!(axs[2, 3], zeros(Float32, 4, 4))

    # add_display_list_json! default kwargs (no label, no legend_color, no zorder)
    dl = "{\"commands\":[]}"
    @test add_display_list_json!(axs[1, 1], dl) === axs[1, 1]

    free!(fig)
end
