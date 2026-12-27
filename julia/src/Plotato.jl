"""
    Plotato

Idiomatic Julia bindings for Plotato via the `libplotato_ffi` C ABI.

# Example
```julia
include("julia/Plotato.jl")
using .Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 3.5), dpi=150.0)
x = range(0, 2π, length=100)
plot!(ax, x, sin.(x); label="sin(x)", color="#2b5b84", linewidth=1.6)
scatter!(ax, x[1:10:end], cos.(x[1:10:end]); size=24.0, label="cos(x)")
format!(ax; title="Trigonometric Signals", xlabel="x (rad)", ylabel="Amplitude")
legend!(ax; loc="upper right")
savefig(fig, "signals.svg")
```
"""
module Plotato

using Dates
using Libdl
using plotato_ffi_jll

export Figure,
    Axes,
    subplots,
    from_json,
    to_json,
    free!,
    set_theme!,
    suptitle!,
    spacing!,
    xlim!,
    ylim!,
    xbounds!,
    ybounds!,
    inbounds!,
    xscale!,
    yscale!,
    grid!,
    date_format!,
    register_font_file!,
    register_font_dir!,
    plot!,
    scatter!,
    bar!,
    heatmap!,
    hist!,
    errorbar!,
    fill_between!,
    contour!,
    contourf!,
    annotate!,
    format!,
    legend!,
    colorbar!,
    series_colorbar!,
    ternary!,
    ternary_scatter!,
    card!,
    beeswarm!,
    grouped_boxplot!,
    grouped_violin!,
    raincloud!,
    ridgeline!,
    treemap!,
    sankey!,
    curved_quiver!,
    volcano!,
    forest!,
    qqplot!,
    bland_altman!,
    chord!,
    parallel_coords!,
    radar!,
    fixed_points!,
    bifurcation!,
    trajectory!,
    basemap!,
    choropleth!,
    choropleth_geojson!,
    geo_raster!,
    datashade!,
    datashade_lines!,
    datashade_categorical!,
    great_circle!,
    tissot!,
    north_arrow!,
    geo_scalebar!,
    geo_projection_names,
    geo!,
    add_cyclic,
    normalize_lon_180,
    stereonet_grid!,
    stereonet_planes!,
    stereonet_poles!,
    stereonet_small_circle!,
    ipf_triangle!,
    smith_grid!,
    smith_impedance!,
    skewt_grid!,
    skewt_sounding!,
    poincare_grid!,
    poincare_geodesics!,
    poincare_nodes!,
    quaternary_frame!,
    quaternary_scatter!,
    quaternary_line!,
    broken_axes!,
    format_chem_formula,
    energy_diagram!,
    nmr_spectrum!,
    ir_spectrum!,
    ms_mirror!,
    cyclic_voltammetry!,
    nyquist!,
    bode_magnitude!,
    bode_phase!,
    bode!,
    arrhenius!,
    tie_line!,
    molecule2d!,
    welch_ttest_pvalue,
    mann_whitney_u_pvalue,
    stat_bracket!,
    hierarchical_cluster,
    dendrogram!,
    clustermap,
    kaplan_meier!,
    risk_table!,
    dose_response!,
    manhattan!,
    miami!,
    scrna_dotplot!,
    upset_bars!,
    upset_matrix!,
    upset_set_sizes!,
    upset!,
    gene_track!,
    phylo_tree!,
    seqlogo!,
    waterfall!,
    swimmer!,
    oncoprint!,
    ramachandran!,
    circos!,
    circos_ideogram!,
    cytometry_gate!,
    journal_preset!,
    adjust_text!,
    Spacer,
    spacer,
    compose,
    compose_h,
    compose_v,
    to_svg,
    to_png,
    to_png_cpu,
    to_tiff,
    to_tiff_cpu,
    to_cvd_png,
    save_cvd_png,
    check_figure,
    simulate_cvd,
    apply_patch!,
    stream_line!,
    stream_push!,
    stream_push_batch!,
    stream_clear!,
    stream_sync!,
    stream_frame_delta_json,
    to_pdf,
    to_html,
    to_embed_html,
    savefig,
    set_library!,
    library_path,
    Grammar,
    geom_point,
    geom_line,
    geom_bar,
    geom_area,
    geom_ribbon,
    geom_hist,
    geom_box,
    geom_violin,
    geom_smooth,
    geom_hline,
    geom_vline,
    facet_grid,
    facet_wrap,
    grammar_labs,
    grammar_theme,
    grammar_spec_json,
    build_figure,
    render_grammar_spec

include("ffi.jl")
include("figure.jl")
include("axes.jl")
include("series_1d.jl")
include("series_2d.jl")
include("statistics.jl")
include("multivariate.jl")
include("geo.jl")
include("scientific.jl")
include("chemistry.jl")
include("biology.jl")
include("compose_cvd.jl")
include("streaming.jl")
include("grammar.jl")

end # module Plotato
