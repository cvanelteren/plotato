"""
    ternary!(ax::Axes; scale=1.0, nticks=5, tlabel=nothing, llabel=nothing, rlabel=nothing) -> Axes

Configure `ax` as a native ternary simplex diagram with interior gridlines, ticks,
and optional vertex labels.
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

Project barycentric `(t, l, r)` points onto the equilateral ternary simplex and add
them as a scatter series on `ax`.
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

Add a squarified treemap to `ax`.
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

Add a layered Sankey flow diagram to `ax`. `flows` may be passed as parallel vectors
`(sources, targets, values)` or a vector of `(source, target, value)` 3-tuples.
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

Add a native circular chord diagram for a square flow `matrix` to `ax`.
Julia's column-major matrix is converted to row-major order for the C ABI.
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

Add a native parallel coordinates plot to `ax`.
`rows` has shape `(n_rows, length(columns))`. If `group_ids` is provided with
1-based Julia class indices (all `>= 1`), they are automatically shifted to 0-based
indices matching `group_labels`; 0-based indices (containing `0`) are passed as-is.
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

Add a native radar / spider chart to `ax`. For a matrix `series`, each row is one
series of length `length(axes_labels)`.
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
