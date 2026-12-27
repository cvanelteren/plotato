"""
    ternary!(ax::Axes; scale=1.0, nticks=5, tlabel=nothing, llabel=nothing, rlabel=nothing) -> Axes

Configure `ax` as a native equilateral ternary simplex diagram with interior
gridlines, axis ticks, and optional vertex component labels.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `scale::Real = 1.0`: Simplex component sum scale (typically `1.0` for mole fractions or `100.0` for weight percent).
- `nticks::Integer = 5`: Number of tick intervals along each simplex edge.
- `tlabel::Union{Nothing, AbstractString} = nothing`: Label for the top vertex component.
- `llabel::Union{Nothing, AbstractString} = nothing`: Label for the bottom-left vertex component.
- `rlabel::Union{Nothing, AbstractString} = nothing`: Label for the bottom-right vertex component.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.6))
ternary!(ax; scale=100.0, nticks=5, tlabel="SiO2 (%)", llabel="Al2O3 (%)", rlabel="CaO (%)")
ternary_scatter!(ax, [55.0, 42.0, 65.0, 35.0], [20.0, 33.0, 15.0, 25.0], [25.0, 25.0, 20.0, 40.0]; color="#1b6ca8", size=44.0)
format!(ax; title="Silicate Slag Composition")
```
"""
function ternary!(
    ax::Axes;
    scale::Real = 1.0,
    nticks::Integer = 5,
    tlabel::Union{Nothing, AbstractString} = nothing,
    llabel::Union{Nothing, AbstractString} = nothing,
    rlabel::Union{Nothing, AbstractString} = nothing,
)::Axes
    nticks >= 0 || throw(ArgumentError("nticks must be >= 0, got $nticks"))
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_ternary),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, UInt32, Cstring, Cstring, Cstring),
        fig,
        ax.index,
        Float64(scale),
        UInt32(nticks),
        _opt_cstr(tlabel),
        _opt_cstr(llabel),
        _opt_cstr(rlabel),
    )
    _check_rc(rc)
    return ax
end

"""
    ternary_scatter!(ax::Axes, t, l, r; color=nothing, size=0.0) -> Axes

Project barycentric `(t, l, r)` composition points onto the equilateral ternary
simplex configured by [`ternary!`](@ref) and plot them as a scatter series.

# Arguments
- `ax::Axes`: Target subplot axes configured with [`ternary!`](@ref).
- `t::AbstractVector{<:Real}`: Top vertex component values.
- `l::AbstractVector{<:Real}`: Bottom-left vertex component values matching `length(t)`.
- `r::AbstractVector{<:Real}`: Bottom-right vertex component values matching `length(t)`.

# Keywords
- `color::Union{Nothing, AbstractString} = nothing`: Marker fill color override.
- `size::Real = 0.0`: Marker area in `pt^2` (`0.0` uses theme default).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.6))
ternary!(ax; scale=1.0, nticks=5, tlabel="Sand", llabel="Silt", rlabel="Clay")
sand = [0.65, 0.45, 0.30, 0.20, 0.52]
silt = [0.20, 0.35, 0.45, 0.30, 0.28]
clay = [0.15, 0.20, 0.25, 0.50, 0.20]
ternary_scatter!(ax, sand, silt, clay; color="#d95f02", size=48.0)
format!(ax; title="USDA Soil Texture Samples")
```
"""
function ternary_scatter!(
    ax::Axes,
    t::AbstractVector{<:Real},
    l::AbstractVector{<:Real},
    r::AbstractVector{<:Real};
    color::Union{Nothing, AbstractString} = nothing,
    size::Real = 0.0,
)::Axes
    (length(t) == length(l) && length(t) == length(r)) ||
        throw(DimensionMismatch("t, l, and r must have equal lengths"))
    tv = collect(Float64, t)
    lv = collect(Float64, l)
    rv = collect(Float64, r)
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_ternary_scatter),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cstring, Cdouble),
        fig,
        ax.index,
        tv,
        lv,
        rv,
        Csize_t(length(tv)),
        _opt_cstr(color),
        Float64(size),
    )
    _check_rc(rc)
    return ax
end

"""
    treemap!(ax::Axes, labels, values; pad=0.015, show_values=false) -> Axes
    treemap!(ax::Axes, values; labels=nothing, pad=0.015, show_values=false) -> Axes

Add a squarified hierarchical area treemap to `ax` partitioning a unit rectangle
proportionally to positive `values`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `labels::AbstractVector{<:AbstractString}`: Tile labels matching `length(values)`.
- `values::AbstractVector{<:Real}`: Positive numeric tile weights.

# Keywords
- `pad::Real = 0.015`: Fractional gutter padding between neighboring tiles.
- `show_values::Bool = false`: Print numeric values beneath tile labels when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 4.0))
phyla = ["Firmicutes", "Bacteroidota", "Actinobacteriota", "Proteobacteria", "Verrucomicrobia"]
abund = [46.2, 31.8, 10.4, 7.9, 3.7]
treemap!(ax, phyla, abund; pad=0.018, show_values=true)
format!(ax; title="Gut Microbiome Phylum Composition (%)")
```
"""
function treemap!(
    ax::Axes,
    labels::AbstractVector{<:AbstractString},
    values::AbstractVector{<:Real};
    pad::Real = 0.015,
    show_values::Bool = false,
)::Axes
    length(labels) == length(values) ||
        throw(DimensionMismatch("labels length ($(length(labels))) != values length ($(length(values)))"))
    lbls = String[String(s) for s in labels]
    vals = collect(Float64, values)
    fig = ax.fig
    rc = GC.@preserve fig lbls vals begin
        ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbls]
        GC.@preserve ptrs ccall(
            _sym(:plotato_add_treemap),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Ptr{Cdouble}, Csize_t, Cdouble, Int32),
            fig,
            ax.index,
            ptrs,
            vals,
            Csize_t(length(vals)),
            Float64(pad),
            Int32(show_values ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

function treemap!(
    ax::Axes,
    values::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    pad::Real = 0.015,
    show_values::Bool = false,
)::Axes
    if labels !== nothing
        return treemap!(ax, labels, values; pad = pad, show_values = show_values)
    end
    vals = collect(Float64, values)
    fig = ax.fig
    rc = GC.@preserve fig vals ccall(
        _sym(:plotato_add_treemap),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Ptr{Cdouble}, Csize_t, Cdouble, Int32),
        fig,
        ax.index,
        C_NULL,
        vals,
        Csize_t(length(vals)),
        Float64(pad),
        Int32(show_values ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    sankey!(ax::Axes, sources, targets, values; node_width=0.035, node_pad=0.04, flow_alpha=0.72, show_values=false) -> Axes
    sankey!(ax::Axes, flows; ...) -> Axes

Add a layered Sankey flow diagram to `ax`. Flows may be specified either as
parallel `(sources, targets, values)` vectors or as a vector of
`(source, target, value)` 3-tuples.

# Arguments
- `ax::Axes`: Target subplot axes.
- `sources::AbstractVector{<:AbstractString}`: Source node names for each directed flow.
- `targets::AbstractVector{<:AbstractString}`: Target node names matching `length(sources)`.
- `values::AbstractVector{<:Real}`: Positive flow magnitudes matching `length(sources)`.

# Keywords
- `node_width::Real = 0.035`: Node rectangle width in normalized axes coordinates.
- `node_pad::Real = 0.04`: Vertical gap between stacked nodes within a layer.
- `flow_alpha::Real = 0.72`: Opacity of curved flow ribbons in `[0.0, 1.0]`.
- `show_values::Bool = false`: Annotate node totals alongside node labels when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.8, 3.8))
src = ["Solar", "Wind", "Gas", "Grid", "Grid", "Grid"]
dst = ["Grid", "Grid", "Grid", "Industry", "Buildings", "Transport"]
vals = [42.0, 58.0, 65.0, 72.0, 61.0, 32.0]
sankey!(ax, src, dst, vals; flow_alpha=0.68, show_values=true)
format!(ax; title="Regional Energy Balance (TWh)")
```
"""
function sankey!(
    ax::Axes,
    sources::AbstractVector{<:AbstractString},
    targets::AbstractVector{<:AbstractString},
    values::AbstractVector{<:Real};
    node_width::Real = 0.035,
    node_pad::Real = 0.04,
    flow_alpha::Real = 0.72,
    show_values::Bool = false,
)::Axes
    (length(sources) == length(targets) && length(sources) == length(values)) ||
        throw(DimensionMismatch("sources, targets, and values must have equal lengths"))
    srcs = String[String(s) for s in sources]
    dsts = String[String(t) for t in targets]
    vals = collect(Float64, values)
    fig = ax.fig
    rc = GC.@preserve fig srcs dsts vals begin
        src_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in srcs]
        dst_ptrs = Cstring[Base.unsafe_convert(Cstring, t) for t in dsts]
        GC.@preserve src_ptrs dst_ptrs ccall(
            _sym(:plotato_add_sankey),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cstring},
                Ptr{Cdouble},
                Csize_t,
                Cdouble,
                Cdouble,
                Cdouble,
                Int32,
            ),
            fig,
            ax.index,
            src_ptrs,
            dst_ptrs,
            vals,
            Csize_t(length(vals)),
            Float64(node_width),
            Float64(node_pad),
            Float64(flow_alpha),
            Int32(show_values ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

function sankey!(
    ax::Axes,
    flows::AbstractVector{<:Tuple{AbstractString, AbstractString, Real}};
    node_width::Real = 0.035,
    node_pad::Real = 0.04,
    flow_alpha::Real = 0.72,
    show_values::Bool = false,
)::Axes
    srcs = String[String(f[1]) for f in flows]
    dsts = String[String(f[2]) for f in flows]
    vals = Float64[Float64(f[3]) for f in flows]
    return sankey!(
        ax,
        srcs,
        dsts,
        vals;
        node_width = node_width,
        node_pad = node_pad,
        flow_alpha = flow_alpha,
        show_values = show_values,
    )
end

"""
    chord!(ax::Axes, matrix::AbstractMatrix{<:Real}; labels=nothing, gap_deg=1.2, alpha=0.52) -> Axes

Add a native circular chord diagram visualizing pairwise flow magnitudes from a
square `matrix` on `ax`. Julia's column-major matrix is converted to row-major
order for the C ABI.

# Arguments
- `ax::Axes`: Target subplot axes.
- `matrix::AbstractMatrix{<:Real}`: Square `(N, N)` non-negative interaction or migration matrix.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional sector labels matching `size(matrix, 1)`.
- `gap_deg::Real = 1.2`: Angular spacing between outer sectors in degrees.
- `alpha::Real = 0.52`: Opacity of connecting chord ribbons in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 5.0))
regions = ["North America", "Europe", "Asia", "South America"]
flows = [0.0 18.0 24.0 9.0; 15.0 0.0 21.0 7.0; 28.0 19.0 0.0 11.0; 8.0 6.0 10.0 0.0]
chord!(ax, flows; labels=regions, gap_deg=2.0, alpha=0.58)
format!(ax; title="Inter-Regional Trade Flows (B USD)")
```
"""
function chord!(
    ax::Axes,
    matrix::AbstractMatrix{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    gap_deg::Real = 1.2,
    alpha::Real = 0.52,
)::Axes
    nr, nc = size(matrix)
    nr == nc || throw(DimensionMismatch("chord matrix must be square, got $(nr)×$(nc)"))
    if labels !== nothing && length(labels) != nr
        throw(DimensionMismatch("labels length ($(length(labels))) != matrix size ($nr)"))
    end
    row_major = vec(permutedims(Float64.(matrix)))
    fig = ax.fig
    rc = if labels === nothing
        GC.@preserve fig row_major ccall(
            _sym(:plotato_add_chord),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Ptr{Cstring}, Cdouble, Cdouble),
            fig,
            ax.index,
            isempty(row_major) ? C_NULL : row_major,
            Csize_t(nr),
            Ptr{Cstring}(C_NULL),
            Float64(gap_deg),
            Float64(alpha),
        )
    else
        lbls = String[String(s) for s in labels]
        GC.@preserve fig row_major lbls begin
            ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbls]
            GC.@preserve ptrs ccall(
                _sym(:plotato_add_chord),
                Int32,
                (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Ptr{Cstring}, Cdouble, Cdouble),
                fig,
                ax.index,
                isempty(row_major) ? C_NULL : row_major,
                Csize_t(nr),
                isempty(ptrs) ? Ptr{Cstring}(C_NULL) : ptrs,
                Float64(gap_deg),
                Float64(alpha),
            )
        end
    end
    _check_rc(rc)
    return ax
end

"""
    parallel_coords!(ax::Axes, columns, rows::AbstractMatrix{<:Real}; group_ids=nothing, group_labels=nothing, normalize=true, curved=false) -> Axes

Add a native parallel-coordinates multivariate plot to `ax`. Each row of `rows`
represents one observation across the axes named in `columns`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `columns::AbstractVector{<:AbstractString}`: Axis names matching `size(rows, 2)`.
- `rows::AbstractMatrix{<:Real}`: Observation matrix of shape `(n_rows, length(columns))`.

# Keywords
- `group_ids::Union{Nothing, AbstractVector{<:Integer}} = nothing`: Optional class index per row (1-based Julia indices or 0-based indices).
- `group_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional legend labels corresponding to `group_ids`.
- `normalize::Bool = true`: Min-max normalize each column independently to `[0, 1]` when `true`.
- `curved::Bool = false`: Draw smooth cubic spline polylines between axes when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.4, 3.8))
cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"]
obs = [5.1 3.5 1.4 0.2; 4.9 3.0 1.4 0.2; 6.4 3.2 4.5 1.5; 6.0 2.9 4.5 1.5; 6.9 3.1 5.4 2.1; 6.5 3.0 5.8 2.2]
parallel_coords!(ax, cols, obs; group_ids=[1, 1, 2, 2, 3, 3], group_labels=["Setosa", "Versicolor", "Virginica"], curved=true)
format!(ax; title="Iris Morphological Profiles", ylabel="Normalized feature value")
```
"""
function parallel_coords!(
    ax::Axes,
    columns::AbstractVector{<:AbstractString},
    rows::AbstractMatrix{<:Real};
    group_ids::Union{Nothing, AbstractVector{<:Integer}} = nothing,
    group_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    normalize::Bool = true,
    curved::Bool = false,
)::Axes
    n_rows, n_cols = size(rows)
    length(columns) == n_cols ||
        throw(DimensionMismatch("columns length ($(length(columns))) != size(rows, 2) ($n_cols)"))
    if group_ids !== nothing && length(group_ids) != n_rows
        throw(DimensionMismatch("group_ids length ($(length(group_ids))) != size(rows, 1) ($n_rows)"))
    end

    col_vec = String[String(c) for c in columns]
    row_major = vec(permutedims(Float64.(rows)))
    gids_vec = if group_ids === nothing
        Csize_t[]
    else
        raw = Int[Int(g) for g in group_ids]
        any(<(0), raw) && throw(ArgumentError("group_ids must be non-negative"))
        shift = (!isempty(raw) && minimum(raw) >= 1) ? 1 : 0
        Csize_t[Csize_t(g - shift) for g in raw]
    end
    glbl_vec = group_labels === nothing ? String[] : String[String(s) for s in group_labels]

    fig = ax.fig
    rc = GC.@preserve fig col_vec row_major gids_vec glbl_vec begin
        col_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in col_vec]
        glbl_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in glbl_vec]
        GC.@preserve col_ptrs glbl_ptrs ccall(
            _sym(:plotato_add_parallel_coords),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Csize_t,
                Ptr{Cdouble},
                Csize_t,
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(col_ptrs) ? Ptr{Cstring}(C_NULL) : col_ptrs,
            Csize_t(n_cols),
            isempty(row_major) ? C_NULL : row_major,
            Csize_t(n_rows),
            isempty(gids_vec) ? Ptr{Csize_t}(C_NULL) : gids_vec,
            isempty(glbl_ptrs) ? Ptr{Cstring}(C_NULL) : glbl_ptrs,
            Csize_t(length(glbl_ptrs)),
            Int32(normalize ? 1 : 0),
            Int32(curved ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    radar!(ax::Axes, axes_labels, series::AbstractMatrix{<:Real}; series_labels=nothing, n_rings=4, circular=false, fill_alpha=0.24) -> Axes
    radar!(ax::Axes, axes_labels, series::AbstractVector{<:Real}; label=nothing, ...) -> Axes

Add a native multi-axis radar (spider) chart to `ax`. Each row of `series`
defines one closed polygon across `axes_labels`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `axes_labels::AbstractVector{<:AbstractString}`: Spoke axis labels matching `size(series, 2)`.
- `series::AbstractMatrix{<:Real}`: Matrix of shape `(n_series, n_axes)` (or a single `AbstractVector` of length `n_axes`).

# Keywords
- `series_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional legend labels matching `size(series, 1)`.
- `n_rings::Integer = 4`: Number of concentric radial reference rings.
- `circular::Bool = false`: Use circular rings (`true`) instead of polygonal grid rings (`false`).
- `fill_alpha::Real = 0.24`: Polygon fill opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.6))
metrics = ["Accuracy", "Recall", "Calibration", "Throughput", "Memory"]
scores = [0.92 0.88 0.85 0.78 0.82; 0.86 0.91 0.90 0.94 0.89]
radar!(ax, metrics, scores; series_labels=["Model A", "Model B"], n_rings=4, circular=true, fill_alpha=0.22)
format!(ax; title="Benchmark Profile Comparison")
legend!(ax; loc="upper right")
```
"""
function radar!(
    ax::Axes,
    axes_labels::AbstractVector{<:AbstractString},
    series::AbstractMatrix{<:Real};
    series_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    n_rings::Integer = 4,
    circular::Bool = false,
    fill_alpha::Real = 0.24,
)::Axes
    n_series, n_axes = size(series)
    if !isempty(axes_labels) && length(axes_labels) != n_axes
        throw(DimensionMismatch("axes_labels length ($(length(axes_labels))) != size(series, 2) ($n_axes)"))
    end
    if series_labels !== nothing && length(series_labels) != n_series
        throw(DimensionMismatch("series_labels length ($(length(series_labels))) != size(series, 1) ($n_series)"))
    end
    n_rings >= 0 || throw(ArgumentError("n_rings must be >= 0, got $n_rings"))

    ax_vec = String[String(s) for s in axes_labels]
    ser_vec = series_labels === nothing ? String[] : String[String(s) for s in series_labels]
    row_major = vec(permutedims(Float64.(series)))
    fig = ax.fig
    rc = GC.@preserve fig ax_vec ser_vec row_major begin
        ax_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in ax_vec]
        ser_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in ser_vec]
        GC.@preserve ax_ptrs ser_ptrs ccall(
            _sym(:plotato_add_radar),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Csize_t,
                Ptr{Cstring},
                Ptr{Cdouble},
                Csize_t,
                UInt32,
                Int32,
                Cdouble,
            ),
            fig,
            ax.index,
            isempty(ax_ptrs) ? Ptr{Cstring}(C_NULL) : ax_ptrs,
            Csize_t(n_axes),
            isempty(ser_ptrs) ? Ptr{Cstring}(C_NULL) : ser_ptrs,
            isempty(row_major) ? C_NULL : row_major,
            Csize_t(n_series),
            UInt32(n_rings),
            Int32(circular ? 1 : 0),
            Float64(fill_alpha),
        )
    end
    _check_rc(rc)
    return ax
end

function radar!(
    ax::Axes,
    axes_labels::AbstractVector{<:AbstractString},
    values::AbstractVector{<:Real};
    label::Union{Nothing, AbstractString} = nothing,
    n_rings::Integer = 4,
    circular::Bool = false,
    fill_alpha::Real = 0.24,
)::Axes
    mat = reshape(Float64.(values), 1, length(values))
    s_labels = label === nothing ? nothing : String[String(label)]
    return radar!(
        ax,
        axes_labels,
        mat;
        series_labels = s_labels,
        n_rings = n_rings,
        circular = circular,
        fill_alpha = fill_alpha,
    )
end
