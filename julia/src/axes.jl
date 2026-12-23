"""
    xlim!(ax::Axes, xmin, xmax) -> Axes
    xlim!(ax::Axes, lims::Tuple{Any, Any}) -> Axes

Set x-axis limits on `ax`. Accepts `Real`, `Dates.Date`/`Dates.DateTime`
(converted automatically to Unix seconds), or `nothing`/`NaN` to leave a bound unchanged.
"""
function xlim!(
    ax::Axes,
    xmin::Union{Nothing, Real, Dates.TimeType},
    xmax::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_limits),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        _limit_to_f64(xmin),
        _limit_to_f64(xmax),
        NaN,
        NaN,
    )
    _check_rc(rc)
    return ax
end

xlim!(ax::Axes, lims::Tuple{Any, Any})::Axes = xlim!(ax, lims[1], lims[2])

"""
    ylim!(ax::Axes, ymin, ymax) -> Axes
    ylim!(ax::Axes, lims::Tuple{Any, Any}) -> Axes

Set y-axis limits on `ax`. Accepts `Real`, `Dates.Date`/`Dates.DateTime`, or
`nothing`/`NaN` to leave a bound unchanged.
"""
function ylim!(
    ax::Axes,
    ymin::Union{Nothing, Real, Dates.TimeType},
    ymax::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_limits),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        NaN,
        NaN,
        _limit_to_f64(ymin),
        _limit_to_f64(ymax),
    )
    _check_rc(rc)
    return ax
end

ylim!(ax::Axes, lims::Tuple{Any, Any})::Axes = ylim!(ax, lims[1], lims[2])

"""
    xbounds!(ax::Axes, lo, hi) -> Axes
    xbounds!(ax::Axes, bounds::Tuple{Any, Any}) -> Axes

Set Tufte-style X spine clipping bounds on `ax` without altering data `xlim`.
Accepts `Real`, `Dates.Date`/`Dates.DateTime`, or `nothing`/`NaN` to leave a bound unchanged.
"""
function xbounds!(
    ax::Axes,
    lo::Union{Nothing, Real, Dates.TimeType},
    hi::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_spine_bounds),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        _limit_to_f64(lo),
        _limit_to_f64(hi),
        NaN,
        NaN,
    )
    _check_rc(rc)
    return ax
end

xbounds!(ax::Axes, bounds::Tuple{Any, Any})::Axes = xbounds!(ax, bounds[1], bounds[2])

"""
    ybounds!(ax::Axes, lo, hi) -> Axes
    ybounds!(ax::Axes, bounds::Tuple{Any, Any}) -> Axes

Set Tufte-style Y spine clipping bounds on `ax` without altering data `ylim`.
Accepts `Real`, `Dates.Date`/`Dates.DateTime`, or `nothing`/`NaN` to leave a bound unchanged.
"""
function ybounds!(
    ax::Axes,
    lo::Union{Nothing, Real, Dates.TimeType},
    hi::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_spine_bounds),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        NaN,
        NaN,
        _limit_to_f64(lo),
        _limit_to_f64(hi),
    )
    _check_rc(rc)
    return ax
end

ybounds!(ax::Axes, bounds::Tuple{Any, Any})::Axes = ybounds!(ax, bounds[1], bounds[2])

"""
    inbounds!(ax::Axes, enabled::Bool=true) -> Axes

Enable or disable 1D in-bounds auto-scaling on `ax` when one axis has explicit limits.
"""
function inbounds!(ax::Axes, enabled::Bool = true)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_inbounds),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32),
        fig,
        ax.index,
        enabled ? Int32(1) : Int32(0),
    )
    _check_rc(rc)
    return ax
end

"""
    xscale!(ax::Axes, scale) -> Axes

Set the x-axis scale on `ax` (e.g. `"linear"`, `"log"`, `"symlog"`, `"datetime"`).
"""
function xscale!(ax::Axes, scale::Union{AbstractString, Symbol})::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_scale),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring),
        fig,
        ax.index,
        String(scale),
        C_NULL,
    )
    _check_rc(rc)
    return ax
end

"""
    yscale!(ax::Axes, scale) -> Axes

Set the y-axis scale on `ax` (e.g. `"linear"`, `"log"`, `"symlog"`, `"datetime"`).
"""
function yscale!(ax::Axes, scale::Union{AbstractString, Symbol})::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_scale),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring),
        fig,
        ax.index,
        C_NULL,
        String(scale),
    )
    _check_rc(rc)
    return ax
end

"""
    grid!(ax::Axes, visible::Bool = true) -> Axes

Show or hide major gridlines on `ax`.
"""
function grid!(ax::Axes, visible::Bool = true)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_grid),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32),
        fig,
        ax.index,
        Int32(visible ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

function _parse_axis_id(axis::Union{Integer, Symbol, AbstractString})::Int32
    if axis isa Integer
        (axis == 0 || axis == 1) || throw(ArgumentError("axis must be 0 (:x) or 1 (:y), got $axis"))
        return Int32(axis)
    end
    s = lowercase(strip(String(axis)))
    if s == "x"
        return Int32(0)
    elseif s == "y"
        return Int32(1)
    else
        throw(ArgumentError("axis must be :x/\"x\"/0 or :y/\"y\"/1, got $(repr(axis))"))
    end
end

"""
    date_format!(ax::Axes; axis=:x, fmt=nothing, tz_offset_secs=0) -> Axes
    date_format!(ax::Axes, fmt; axis=:x, tz_offset_secs=0) -> Axes

Configure a `DateTime` tick formatter on `ax` (`axis` = `:x`/`"x"`/`0` or `:y`/`"y"`/`1`).
`fmt` is an optional strftime format string (e.g. `"%Y-%m-%d"`, `"%b %Y"`); `nothing`
selects adaptive concise formatting.
"""
function date_format!(
    ax::Axes;
    axis::Union{Integer, Symbol, AbstractString} = :x,
    fmt::Union{Nothing, AbstractString} = nothing,
    tz_offset_secs::Integer = 0,
)::Axes
    fig = ax.fig
    ax_id = _parse_axis_id(axis)
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_date_format),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32, Cstring, Int32),
        fig,
        ax.index,
        ax_id,
        _opt_cstr(fmt),
        Int32(tz_offset_secs),
    )
    _check_rc(rc)
    return ax
end

function date_format!(
    ax::Axes,
    fmt::Union{Nothing, AbstractString};
    axis::Union{Integer, Symbol, AbstractString} = :x,
    tz_offset_secs::Integer = 0,
)::Axes
    return date_format!(ax; axis = axis, fmt = fmt, tz_offset_secs = tz_offset_secs)
end

"""
    broken_axes!(fig::Figure, axes_list, segments; axis=:x, diagonal_slash_size=8.0, apply_ratios=true) -> Figure

Configure `axes_list` as a broken/split-scale X (`axis=:x`) or Y (`axis=:y`) axis
over `(lo, hi)` `segments`.
"""
function broken_axes!(
    fig::Figure,
    axes_list::AbstractVector{Axes},
    segments::AbstractVector{<:Tuple{Real, Real}};
    axis::Union{AbstractString, Symbol} = :x,
    diagonal_slash_size::Real = 8.0,
    apply_ratios::Bool = true,
)::Figure
    n = length(axes_list)
    length(segments) == n ||
        throw(DimensionMismatch("axes_list length ($n) != segments length ($(length(segments)))"))
    ax_mode = _parse_axis_id(axis)
    ids = UInt32[a.index for a in axes_list]
    los = Float64[Float64(s[1]) for s in segments]
    his = Float64[Float64(s[2]) for s in segments]
    rc = GC.@preserve fig ids los his ccall(
        _sym(:plotato_configure_broken_axes),
        Int32,
        (Ptr{Cvoid}, Ptr{UInt32}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Cdouble, Int32),
        fig,
        isempty(ids) ? C_NULL : ids,
        isempty(los) ? C_NULL : los,
        isempty(his) ? C_NULL : his,
        Csize_t(n),
        ax_mode,
        Float64(diagonal_slash_size),
        Int32(apply_ratios ? 1 : 0),
    )
    _check_rc(rc)
    return fig
end

"""
    annotate!(ax::Axes, text, x, y; fontsize=0.0, color=nothing) -> Axes

Add a text annotation at data coordinates `(x, y)` on `ax`.
Accepts `Real` or `Dates.Date`/`Dates.DateTime` coordinates.
"""
function annotate!(
    ax::Axes,
    text::AbstractString,
    x::Union{Real, Dates.TimeType},
    y::Union{Real, Dates.TimeType};
    fontsize::Real = 0.0,
    color::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_annotation),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cdouble, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        String(text),
        _limit_to_f64(x),
        _limit_to_f64(y),
        Float64(fontsize),
        _opt_cstr(color),
    )
    _check_rc(rc)
    return ax
end

"""
    format!(ax::Axes; title=nothing, xlabel=nothing, ylabel=nothing) -> Axes

Configure labels and title on `ax`. Keyword arguments left as `nothing` remain unchanged.
"""
function format!(
    ax::Axes;
    title::Union{Nothing, AbstractString} = nothing,
    xlabel::Union{Nothing, AbstractString} = nothing,
    ylabel::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_format_axes),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Cstring),
        fig,
        ax.index,
        _opt_cstr(title),
        _opt_cstr(xlabel),
        _opt_cstr(ylabel),
    )
    _check_rc(rc)
    return ax
end

"""
    legend!(ax::Axes; loc=nothing) -> Axes
    legend!(ax::Axes, loc::AbstractString) -> Axes

Add an automatic legend to `ax` (e.g. `loc="upper right"`, `"ul"`, `"outer bottom"`).
"""
function legend!(
    ax::Axes;
    loc::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_legend),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        _opt_cstr(loc),
    )
    _check_rc(rc)
    return ax
end

legend!(ax::Axes, loc::AbstractString)::Axes = legend!(ax; loc = loc)

"""
    colorbar!(ax::Axes; side="right", cmap=nothing, vmin=0.0, vmax=1.0, label=nothing) -> Axes

Attach a colorbar to `ax`.
"""
function colorbar!(
    ax::Axes;
    side::Union{Nothing, AbstractString} = "right",
    cmap::Union{Nothing, AbstractString} = nothing,
    vmin::Real = 0.0,
    vmax::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_colorbar),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        _opt_cstr(side),
        _opt_cstr(cmap),
        Float64(vmin),
        Float64(vmax),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    series_colorbar!(ax::Axes; series_idx=-1, side="right", label=nothing) -> Axes

Attach a mappable-synced colorbar to `ax`, automatically deriving `colormap`,
`vmin`, `vmax` (and contour `extend`) from the targeted series.
Pass `series_idx < 0` (default `-1`) to use the most recent colormapped series on `ax`,
or a 0-based series index.
"""
function series_colorbar!(
    ax::Axes;
    series_idx::Integer = -1,
    side::Union{Nothing, AbstractString} = "right",
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_series_colorbar),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32, Cstring, Cstring),
        fig,
        ax.index,
        Int32(series_idx),
        _opt_cstr(side),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    card!(ax::Axes, x, y, w, h; title=nothing, body=nothing, accent=nothing) -> Axes

Add a rounded callout card at `(x, y)` with dimensions `(w, h)` on `ax`.
"""
function card!(
    ax::Axes,
    x::Real,
    y::Real,
    w::Real,
    h::Real;
    title::Union{Nothing, AbstractString} = nothing,
    body::Union{Nothing, AbstractString} = nothing,
    accent::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_card),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble, Cstring, Cstring, Cstring),
        fig,
        ax.index,
        Float64(x),
        Float64(y),
        Float64(w),
        Float64(h),
        _opt_cstr(title),
        _opt_cstr(body),
        _opt_cstr(accent),
    )
    _check_rc(rc)
    return ax
end

"""
    adjust_text!(ax::Axes, x, y, labels; obstacles=nothing, pad_pt=2.5, point_pad_pt=4.0, max_iter=150, draw_arrows=true, arrow_color=nothing, arrow_lw=0.7, min_arrow_len_pt=6.0, fontsize=nothing, color=nothing, bold=false, clamp_to_box=true) -> Axes

Place non-overlapping point labels `(x, y, labels)` on `ax` using Plotato's
deterministic pure-Rust bounding-box collision-avoidance solver, emitting
positioned annotations and optional leader/callout arrows.
"""
function adjust_text!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    labels::AbstractVector{<:AbstractString};
    obstacle_x::Union{Nothing, AbstractVector{<:Real}} = nothing,
    obstacle_y::Union{Nothing, AbstractVector{<:Real}} = nothing,
    pad_pt::Real = 2.5,
    point_pad_pt::Real = 4.0,
    max_iter::Integer = 150,
    draw_arrows::Bool = true,
    arrow_color::Union{Nothing, AbstractString} = nothing,
    arrow_lw::Real = 0.7,
    min_arrow_len_pt::Real = 6.0,
    fontsize::Union{Nothing, Real} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    bold::Bool = false,
    clamp_to_box::Bool = true,
)::Axes
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    length(labels) == n ||
        throw(DimensionMismatch("x length ($n) != labels length ($(length(labels)))"))
    vx = Float64.(x)
    vy = Float64.(y)
    lbl_strs = String[String(s) for s in labels]
    lbl_ptrs = Ptr{Cchar}[Base.unsafe_convert(Ptr{Cchar}, Base.cconvert(Cstring, s)) for s in lbl_strs]

    if !isnothing(obstacle_x) || !isnothing(obstacle_y)
        (!isnothing(obstacle_x) && !isnothing(obstacle_y)) ||
            throw(ArgumentError("obstacle_x and obstacle_y must both be provided"))
        length(obstacle_x) == length(obstacle_y) || throw(
            DimensionMismatch(
                "obstacle_x length ($(length(obstacle_x))) != obstacle_y length ($(length(obstacle_y)))",
            ),
        )
        ox = Float64.(obstacle_x)
        oy = Float64.(obstacle_y)
    else
        ox = Float64[]
        oy = Float64[]
    end
    n_obs = length(ox)
    fs_val = isnothing(fontsize) ? NaN : Float64(fontsize)
    fig = ax.fig
    rc = GC.@preserve fig vx vy lbl_strs lbl_ptrs ox oy ccall(
        _sym(:plotato_add_adjusted_labels),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Ptr{Cchar}},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cdouble,
            Cdouble,
            Csize_t,
            Int32,
            Cstring,
            Cdouble,
            Cdouble,
            Cdouble,
            Cstring,
            Int32,
            Int32,
        ),
        fig,
        ax.index,
        isempty(vx) ? C_NULL : vx,
        isempty(vy) ? C_NULL : vy,
        isempty(lbl_ptrs) ? C_NULL : lbl_ptrs,
        Csize_t(n),
        isempty(ox) ? C_NULL : ox,
        isempty(oy) ? C_NULL : oy,
        Csize_t(n_obs),
        Float64(pad_pt),
        Float64(point_pad_pt),
        Csize_t(max_iter),
        Int32(draw_arrows ? 1 : 0),
        _opt_cstr(arrow_color),
        Float64(arrow_lw),
        Float64(min_arrow_len_pt),
        fs_val,
        _opt_cstr(color),
        Int32(bold ? 1 : 0),
        Int32(clamp_to_box ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end
