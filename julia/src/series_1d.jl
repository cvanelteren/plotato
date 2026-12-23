"""
    plot!(ax::Axes, x, y; label=nothing, color=nothing, linewidth=0.0, linestyle=nothing, marker=nothing, alpha=nothing, step=nothing) -> Axes
    plot!(ax::Axes, table, xcol, ycol; kwargs...) -> Axes
    plot!(ax::Axes, xcol, ycol; data, kwargs...) -> Axes

Add a 2D line series to `ax`. Accepts numeric or `Dates.Date`/`DateTime` vectors
(including `Missing` values) and duck-typed tables (`NamedTuple`, `Dict`, row tables,
`DataFrame`, `Tables.jl`). Automatically switches the axis scale to `"datetime"`
when given `Dates.TimeType` vectors.
"""
function plot!(
    ax::Axes,
    x::AbstractVector,
    y::AbstractVector;
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 0.0,
    linestyle::Union{Nothing, AbstractString} = nothing,
    marker::Union{Nothing, AbstractString} = nothing,
    alpha::Union{Nothing, Real} = nothing,
    step::Union{Nothing, AbstractString} = nothing,
)::Axes
    length(x) == length(y) ||
        throw(DimensionMismatch("x length ($(length(x))) != y length ($(length(y)))"))
    xv, x_is_dt = _as_f64_axis(x)
    yv, y_is_dt = _as_f64_axis(y)
    x_is_dt && xscale!(ax, "datetime")
    y_is_dt && yscale!(ax, "datetime")
    fig = ax.fig
    styled = (linestyle !== nothing || marker !== nothing || alpha !== nothing || step !== nothing)
    rc = if styled
        ls_s = _opt_string(linestyle)
        mk_s = _opt_string(marker)
        st_s = _opt_string(step)
        a_val = alpha === nothing ? NaN : Float64(alpha)
        GC.@preserve fig xv yv ls_s mk_s st_s begin
            opts = Ref(
                PlotatoLineOpts(
                    _cchar_ptr(ls_s),
                    _cchar_ptr(mk_s),
                    a_val,
                    _cchar_ptr(st_s),
                ),
            )
            ccall(
                _sym(:plotato_add_line_styled),
                Int32,
                (
                    Ptr{Cvoid},
                    UInt32,
                    Ptr{Cdouble},
                    Ptr{Cdouble},
                    Csize_t,
                    Cstring,
                    Cstring,
                    Cdouble,
                    Ptr{PlotatoLineOpts},
                ),
                fig,
                ax.index,
                xv,
                yv,
                Csize_t(length(xv)),
                _opt_cstr(label),
                _opt_cstr(color),
                Float64(linewidth),
                opts,
            )
        end
    else
        GC.@preserve fig xv yv ccall(
            _sym(:plotato_add_line),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cstring, Cstring, Cdouble),
            fig,
            ax.index,
            xv,
            yv,
            Csize_t(length(xv)),
            _opt_cstr(label),
            _opt_cstr(color),
            Float64(linewidth),
        )
    end
    _check_rc(rc)
    return ax
end

function plot!(ax::Axes, table, xcol::_ColKey, ycol::_ColKey; kwargs...)::Axes
    return plot!(ax, _extract_column(table, xcol), _extract_column(table, ycol); kwargs...)
end

function plot!(ax::Axes, xcol::_ColKey, ycol::_ColKey; data, kwargs...)::Axes
    return plot!(ax, data, xcol, ycol; kwargs...)
end

"""
    scatter!(ax::Axes, x, y; size=0.0, label=nothing, color=nothing, marker=nothing, alpha=nothing, c=nothing, cmap=nothing) -> Axes
    scatter!(ax::Axes, table, xcol, ycol; kwargs...) -> Axes
    scatter!(ax::Axes, xcol, ycol; data, kwargs...) -> Axes

Add a 2D scatter series to `ax`. `size` is marker area in `pt²` (`0.0` uses theme default).
Supports `Dates.Date`/`DateTime` axes, `Missing` values, color mapping (`c`, `cmap`),
and duck-typed tables.
"""
function scatter!(
    ax::Axes,
    x::AbstractVector,
    y::AbstractVector;
    size::Real = 0.0,
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    marker::Union{Nothing, AbstractString} = nothing,
    alpha::Union{Nothing, Real} = nothing,
    c::Union{Nothing, AbstractVector} = nothing,
    cmap::Union{Nothing, AbstractString} = nothing,
)::Axes
    length(x) == length(y) ||
        throw(DimensionMismatch("x length ($(length(x))) != y length ($(length(y)))"))
    xv, x_is_dt = _as_f64_axis(x)
    yv, y_is_dt = _as_f64_axis(y)
    x_is_dt && xscale!(ax, "datetime")
    y_is_dt && yscale!(ax, "datetime")
    cv = if c === nothing
        nothing
    else
        length(c) == length(xv) ||
            throw(DimensionMismatch("c length ($(length(c))) != x length ($(length(xv)))"))
        _as_f64_vector(c)
    end
    fig = ax.fig
    styled = (marker !== nothing || alpha !== nothing || cv !== nothing || cmap !== nothing)
    rc = if styled
        mk_s = _opt_string(marker)
        cm_s = _opt_string(cmap)
        a_val = alpha === nothing ? NaN : Float64(alpha)
        GC.@preserve fig xv yv cv mk_s cm_s begin
            c_ptr = (cv === nothing || isempty(cv)) ? Ptr{Cdouble}(C_NULL) : pointer(cv)
            opts = Ref(PlotatoScatterOpts(_cchar_ptr(mk_s), a_val, c_ptr, _cchar_ptr(cm_s)))
            ccall(
                _sym(:plotato_add_scatter_styled),
                Int32,
                (
                    Ptr{Cvoid},
                    UInt32,
                    Ptr{Cdouble},
                    Ptr{Cdouble},
                    Csize_t,
                    Cdouble,
                    Cstring,
                    Cstring,
                    Ptr{PlotatoScatterOpts},
                ),
                fig,
                ax.index,
                xv,
                yv,
                Csize_t(length(xv)),
                Float64(size),
                _opt_cstr(label),
                _opt_cstr(color),
                opts,
            )
        end
    else
        GC.@preserve fig xv yv ccall(
            _sym(:plotato_add_scatter),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Cstring, Cstring),
            fig,
            ax.index,
            xv,
            yv,
            Csize_t(length(xv)),
            Float64(size),
            _opt_cstr(label),
            _opt_cstr(color),
        )
    end
    _check_rc(rc)
    return ax
end

function scatter!(ax::Axes, table, xcol::_ColKey, ycol::_ColKey; c = nothing, kwargs...)::Axes
    c_val = c isa _ColKey ? _extract_column(table, c) : c
    return scatter!(ax, _extract_column(table, xcol), _extract_column(table, ycol); c = c_val, kwargs...)
end

function scatter!(ax::Axes, xcol::_ColKey, ycol::_ColKey; data, kwargs...)::Axes
    return scatter!(ax, data, xcol, ycol; kwargs...)
end

"""
    bar!(ax::Axes, x, h; width=0.0, label=nothing, color=nothing, horizontal=false, bottoms=nothing, hatch=nothing, category_labels=nothing) -> Axes
    bar!(ax::Axes, table, xcol, hcol; kwargs...) -> Axes
    bar!(ax::Axes, xcol, hcol; data, kwargs...) -> Axes

Add a vertical or horizontal bar series to `ax`.
"""
function bar!(
    ax::Axes,
    x::AbstractVector,
    h::AbstractVector;
    width::Real = 0.0,
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    horizontal::Bool = false,
    bottoms::Union{Nothing, Real, AbstractVector} = nothing,
    hatch::Union{Nothing, AbstractString} = nothing,
    category_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    length(x) == length(h) ||
        throw(DimensionMismatch("x length ($(length(x))) != h length ($(length(h)))"))
    xv, x_is_dt = _as_f64_axis(x)
    hv, h_is_dt = _as_f64_axis(h)
    if horizontal
        h_is_dt && xscale!(ax, "datetime")
        x_is_dt && yscale!(ax, "datetime")
    else
        x_is_dt && xscale!(ax, "datetime")
        h_is_dt && yscale!(ax, "datetime")
    end
    bot_v = if bottoms === nothing
        nothing
    elseif bottoms isa Real
        fill(Float64(bottoms), length(xv))
    else
        length(bottoms) == length(xv) ||
            throw(DimensionMismatch("bottoms length ($(length(bottoms))) != x length ($(length(xv)))"))
        _as_f64_vector(bottoms)
    end
    cat_v = if category_labels === nothing
        nothing
    else
        length(category_labels) == length(xv) || throw(
            DimensionMismatch(
                "category_labels length ($(length(category_labels))) != x length ($(length(xv)))",
            ),
        )
        String[String(s) for s in category_labels]
    end
    fig = ax.fig
    styled = (horizontal || bot_v !== nothing || hatch !== nothing || cat_v !== nothing)
    rc = if styled
        ht_s = _opt_string(hatch)
        GC.@preserve fig xv hv bot_v ht_s cat_v begin
            bot_ptr = (bot_v === nothing || isempty(bot_v)) ? Ptr{Cdouble}(C_NULL) : pointer(bot_v)
            cat_ptrs = cat_v === nothing ? Cstring[] : Cstring[Base.unsafe_convert(Cstring, s) for s in cat_v]
            GC.@preserve cat_ptrs begin
                cat_ptr = isempty(cat_ptrs) ? Ptr{Cstring}(C_NULL) : pointer(cat_ptrs)
                opts = Ref(
                    PlotatoBarOpts(
                        Int32(horizontal ? 1 : 0),
                        bot_ptr,
                        _cchar_ptr(ht_s),
                        cat_ptr,
                    ),
                )
                ccall(
                    _sym(:plotato_add_bar_styled),
                    Int32,
                    (
                        Ptr{Cvoid},
                        UInt32,
                        Ptr{Cdouble},
                        Ptr{Cdouble},
                        Csize_t,
                        Cdouble,
                        Cstring,
                        Cstring,
                        Ptr{PlotatoBarOpts},
                    ),
                    fig,
                    ax.index,
                    xv,
                    hv,
                    Csize_t(length(xv)),
                    Float64(width),
                    _opt_cstr(label),
                    _opt_cstr(color),
                    opts,
                )
            end
        end
    else
        GC.@preserve fig xv hv ccall(
            _sym(:plotato_add_bar),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Cstring, Cstring),
            fig,
            ax.index,
            xv,
            hv,
            Csize_t(length(xv)),
            Float64(width),
            _opt_cstr(label),
            _opt_cstr(color),
        )
    end
    _check_rc(rc)
    return ax
end

function bar!(
    ax::Axes,
    table,
    xcol::_ColKey,
    hcol::_ColKey;
    bottoms = nothing,
    category_labels = nothing,
    kwargs...,
)::Axes
    bot_val = bottoms isa _ColKey ? _extract_column(table, bottoms) : bottoms
    cat_val = category_labels isa _ColKey ? _extract_column(table, category_labels) : category_labels
    return bar!(
        ax,
        _extract_column(table, xcol),
        _extract_column(table, hcol);
        bottoms = bot_val,
        category_labels = cat_val,
        kwargs...,
    )
end

function bar!(ax::Axes, xcol::_ColKey, hcol::_ColKey; data, kwargs...)::Axes
    return bar!(ax, data, xcol, hcol; kwargs...)
end

"""
    hist!(ax::Axes, values; bins=0, density=false, label=nothing, color=nothing) -> Axes
    hist!(ax::Axes, table, col; kwargs...) -> Axes
    hist!(ax::Axes, col; data, kwargs...) -> Axes

Add a 1D histogram series to `ax`. Pass `bins=0` for automatic bin selection.
"""
function hist!(
    ax::Axes,
    values::AbstractVector;
    bins::Integer = 0,
    density::Bool = false,
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
)::Axes
    bins >= 0 || throw(ArgumentError("bins must be >= 0, got $bins"))
    vals, _ = _as_f64_axis(values)
    fig = ax.fig
    rc = GC.@preserve fig vals ccall(
        _sym(:plotato_add_hist),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Csize_t, Int32, Cstring, Cstring),
        fig,
        ax.index,
        isempty(vals) ? C_NULL : vals,
        Csize_t(length(vals)),
        Csize_t(bins),
        Int32(density ? 1 : 0),
        _opt_cstr(label),
        _opt_cstr(color),
    )
    _check_rc(rc)
    return ax
end

function hist!(ax::Axes, table, col::_ColKey; kwargs...)::Axes
    return hist!(ax, _extract_column(table, col); kwargs...)
end

function hist!(ax::Axes, col::_ColKey; data, kwargs...)::Axes
    return hist!(ax, data, col; kwargs...)
end

"""
    errorbar!(ax::Axes, x, y; yerr=nothing, label=nothing, color=nothing, linewidth=0.0) -> Axes
    errorbar!(ax::Axes, x, y, yerr; label=nothing, color=nothing, linewidth=0.0) -> Axes
    errorbar!(ax::Axes, table, xcol, ycol; yerr=nothing, kwargs...) -> Axes
    errorbar!(ax::Axes, xcol, ycol; data, yerr=nothing, kwargs...) -> Axes

Add a 2D error-bar series to `ax`. Supports `Dates.Date`/`DateTime` axes, `Missing`
values, and duck-typed tables.
"""
function errorbar!(
    ax::Axes,
    x::AbstractVector,
    y::AbstractVector;
    yerr::Union{Nothing, AbstractVector} = nothing,
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 0.0,
)::Axes
    length(x) == length(y) ||
        throw(DimensionMismatch("x length ($(length(x))) != y length ($(length(y)))"))
    xv, x_is_dt = _as_f64_axis(x)
    yv, y_is_dt = _as_f64_axis(y)
    x_is_dt && xscale!(ax, "datetime")
    y_is_dt && yscale!(ax, "datetime")
    ev = if yerr === nothing
        nothing
    else
        length(yerr) == length(xv) ||
            throw(DimensionMismatch("yerr length ($(length(yerr))) != x length ($(length(xv)))"))
        _as_f64_vector(yerr)
    end
    fig = ax.fig
    rc = GC.@preserve fig xv yv ev ccall(
        _sym(:plotato_add_errorbar),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cstring,
            Cstring,
            Cdouble,
        ),
        fig,
        ax.index,
        isempty(xv) ? C_NULL : xv,
        isempty(yv) ? C_NULL : yv,
        (ev === nothing || isempty(ev)) ? C_NULL : ev,
        Csize_t(length(xv)),
        _opt_cstr(label),
        _opt_cstr(color),
        Float64(linewidth),
    )
    _check_rc(rc)
    return ax
end

function errorbar!(
    ax::Axes,
    x::AbstractVector,
    y::AbstractVector,
    yerr::AbstractVector;
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 0.0,
)::Axes
    return errorbar!(ax, x, y; yerr = yerr, label = label, color = color, linewidth = linewidth)
end

function errorbar!(
    ax::Axes,
    table,
    xcol::_ColKey,
    ycol::_ColKey;
    yerr = nothing,
    kwargs...,
)::Axes
    yerr_val = yerr isa _ColKey ? _extract_column(table, yerr) : yerr
    return errorbar!(
        ax,
        _extract_column(table, xcol),
        _extract_column(table, ycol);
        yerr = yerr_val,
        kwargs...,
    )
end

function errorbar!(
    ax::Axes,
    table,
    xcol::_ColKey,
    ycol::_ColKey,
    yerrcol::_ColKey;
    kwargs...,
)::Axes
    return errorbar!(ax, table, xcol, ycol; yerr = yerrcol, kwargs...)
end

function errorbar!(ax::Axes, xcol::_ColKey, ycol::_ColKey; data, kwargs...)::Axes
    return errorbar!(ax, data, xcol, ycol; kwargs...)
end

function errorbar!(ax::Axes, xcol::_ColKey, ycol::_ColKey, yerrcol::_ColKey; data, kwargs...)::Axes
    return errorbar!(ax, data, xcol, ycol, yerrcol; kwargs...)
end

"""
    fill_between!(ax::Axes, x, y1, y2=nothing; label=nothing, color=nothing, alpha=0.35) -> Axes
    fill_between!(ax::Axes, table, xcol, y1col, y2col=nothing; kwargs...) -> Axes
    fill_between!(ax::Axes, xcol, y1col, y2col=nothing; data, kwargs...) -> Axes

Add a shaded fill-between band between `y1` and `y2` along `x` (`y2=nothing` fills to `0.0`).
"""
function fill_between!(
    ax::Axes,
    x::AbstractVector,
    y1::AbstractVector,
    y2::Union{Nothing, Real, AbstractVector} = nothing;
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    alpha::Real = 0.35,
)::Axes
    length(x) == length(y1) ||
        throw(DimensionMismatch("x length ($(length(x))) != y1 length ($(length(y1)))"))
    xv, x_is_dt = _as_f64_axis(x)
    y1v, y1_is_dt = _as_f64_axis(y1)
    y2v, y2_is_dt = if y2 === nothing
        (nothing, false)
    elseif y2 isa Real
        (fill(Float64(y2), length(xv)), false)
    else
        length(y2) == length(xv) ||
            throw(DimensionMismatch("y2 length ($(length(y2))) != x length ($(length(xv)))"))
        _as_f64_axis(y2)
    end
    x_is_dt && xscale!(ax, "datetime")
    (y1_is_dt || y2_is_dt) && yscale!(ax, "datetime")
    fig = ax.fig
    rc = GC.@preserve fig xv y1v y2v ccall(
        _sym(:plotato_add_fill_between),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cstring,
            Cstring,
            Cdouble,
        ),
        fig,
        ax.index,
        isempty(xv) ? C_NULL : xv,
        isempty(y1v) ? C_NULL : y1v,
        (y2v === nothing || isempty(y2v)) ? C_NULL : y2v,
        Csize_t(length(xv)),
        _opt_cstr(label),
        _opt_cstr(color),
        Float64(alpha),
    )
    _check_rc(rc)
    return ax
end

function fill_between!(
    ax::Axes,
    table,
    xcol::_ColKey,
    y1col::_ColKey,
    y2col::Union{Nothing, Real, _ColKey} = nothing;
    kwargs...,
)::Axes
    y2_val = y2col isa _ColKey ? _extract_column(table, y2col) : y2col
    return fill_between!(
        ax,
        _extract_column(table, xcol),
        _extract_column(table, y1col),
        y2_val;
        kwargs...,
    )
end

function fill_between!(ax::Axes, xcol::_ColKey, y1col::_ColKey; data, kwargs...)::Axes
    return fill_between!(ax, data, xcol, y1col; kwargs...)
end

function fill_between!(
    ax::Axes,
    xcol::_ColKey,
    y1col::_ColKey,
    y2col::_ColKey;
    data,
    kwargs...,
)::Axes
    return fill_between!(ax, data, xcol, y1col, y2col; kwargs...)
end

function fill_between!(
    ax::Axes,
    xcol::_ColKey,
    y1col::_ColKey,
    y2::Union{Nothing, Real};
    data,
    kwargs...,
)::Axes
    return fill_between!(ax, data, xcol, y1col, y2; kwargs...)
end
