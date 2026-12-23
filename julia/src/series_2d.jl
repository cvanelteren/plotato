"""
    heatmap!(ax::Axes, z::AbstractMatrix{<:Real}; cmap=nothing, vmin=nothing, vmax=nothing, extent=nothing, origin_lower=false, interpolation=nothing) -> Axes

Add a 2D heatmap to `ax`. Julia's column-major matrix `z` is converted to the
row-major layout expected by `plotato_add_heatmap` / `plotato_add_heatmap_styled`.
"""
function heatmap!(
    ax::Axes,
    z::AbstractMatrix{<:Real};
    cmap::Union{Nothing, AbstractString} = nothing,
    vmin::Union{Nothing, Real} = nothing,
    vmax::Union{Nothing, Real} = nothing,
    extent = nothing,
    origin_lower::Bool = false,
    interpolation::Union{Nothing, AbstractString} = nothing,
)::Axes
    nrows, ncols = size(z)
    (nrows >= 1 && ncols >= 1) ||
        throw(ArgumentError("heatmap matrix must be non-empty, got $(nrows)×$(ncols)"))
    row_major = vec(permutedims(Float64.(z)))
    fig = ax.fig
    styled = (
        vmin !== nothing ||
        vmax !== nothing ||
        extent !== nothing ||
        origin_lower ||
        interpolation !== nothing
    )
    rc = if styled
        vmin_v = vmin === nothing ? NaN : Float64(vmin)
        vmax_v = vmax === nothing ? NaN : Float64(vmax)
        has_ext = Int32(extent === nothing ? 0 : 1)
        ext_t = if extent === nothing
            (0.0, 0.0, 0.0, 0.0)
        else
            length(extent) == 4 ||
                throw(ArgumentError("extent must have 4 elements (xmin, xmax, ymin, ymax)"))
            (Float64(extent[1]), Float64(extent[2]), Float64(extent[3]), Float64(extent[4]))
        end
        interp_s = _opt_string(interpolation)
        GC.@preserve fig row_major interp_s begin
            opts = Ref(
                PlotatoHeatmapOpts(
                    vmin_v,
                    vmax_v,
                    has_ext,
                    ext_t,
                    Int32(origin_lower ? 1 : 0),
                    _cchar_ptr(interp_s),
                ),
            )
            ccall(
                _sym(:plotato_add_heatmap_styled),
                Int32,
                (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Csize_t, Cstring, Ptr{PlotatoHeatmapOpts}),
                fig,
                ax.index,
                row_major,
                Csize_t(nrows),
                Csize_t(ncols),
                _opt_cstr(cmap),
                opts,
            )
        end
    else
        GC.@preserve fig row_major ccall(
            _sym(:plotato_add_heatmap),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Csize_t, Cstring),
            fig,
            ax.index,
            row_major,
            Csize_t(nrows),
            Csize_t(ncols),
            _opt_cstr(cmap),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    contour!(ax::Axes, x, y, z::AbstractMatrix{<:Real}; levels=nothing, filled=false, extend=nothing, cmap=nothing, alpha=1.0) -> Axes

Add line (`filled=false`) or filled (`filled=true`) contours to `ax`.
`size(z)` must equal `(length(y), length(x))`. `levels` may be `nothing` (auto 8),
an `Integer` count, or a vector of explicit level values.
"""
function contour!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    z::AbstractMatrix{<:Real};
    levels::Union{Nothing, Integer, AbstractVector{<:Real}} = nothing,
    filled::Bool = false,
    extend::Union{Nothing, AbstractString} = nothing,
    cmap::Union{Nothing, AbstractString} = nothing,
    alpha::Real = 1.0,
)::Axes
    nrows, ncols = size(z)
    (nrows == length(y) && ncols == length(x)) || throw(
        DimensionMismatch(
            "z shape ($(nrows)×$(ncols)) does not match (length(y)=$(length(y)), length(x)=$(length(x)))",
        ),
    )
    xv = collect(Float64, x)
    yv = collect(Float64, y)
    row_major = vec(permutedims(Float64.(z)))
    lvl_vec, n_lvls = if levels === nothing
        (nothing, Csize_t(0))
    elseif levels isa Integer
        levels >= 0 || throw(ArgumentError("levels count must be >= 0, got $levels"))
        (nothing, Csize_t(levels))
    else
        (collect(Float64, levels), Csize_t(length(levels)))
    end
    fig = ax.fig
    rc = GC.@preserve fig xv yv row_major lvl_vec ccall(
        _sym(:plotato_add_contour),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Csize_t,
            Ptr{Cdouble},
            Csize_t,
            Int32,
            Cstring,
            Cstring,
            Cdouble,
        ),
        fig,
        ax.index,
        xv,
        yv,
        row_major,
        Csize_t(nrows),
        Csize_t(ncols),
        (lvl_vec === nothing || isempty(lvl_vec)) ? C_NULL : lvl_vec,
        n_lvls,
        Int32(filled ? 1 : 0),
        _opt_cstr(extend),
        _opt_cstr(cmap),
        Float64(alpha),
    )
    _check_rc(rc)
    return ax
end

"""
    contourf!(ax::Axes, x, y, z::AbstractMatrix{<:Real}; levels=nothing, extend=nothing, cmap=nothing, alpha=1.0) -> Axes

Add filled contours to `ax` (shorthand for `contour!(...; filled=true)`).
"""
function contourf!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    z::AbstractMatrix{<:Real};
    levels::Union{Nothing, Integer, AbstractVector{<:Real}} = nothing,
    extend::Union{Nothing, AbstractString} = nothing,
    cmap::Union{Nothing, AbstractString} = nothing,
    alpha::Real = 1.0,
)::Axes
    return contour!(
        ax,
        x,
        y,
        z;
        levels = levels,
        filled = true,
        extend = extend,
        cmap = cmap,
        alpha = alpha,
    )
end

"""
    curved_quiver!(ax::Axes, x, y, u, v; density=1.2, cmap=nothing) -> Axes

Add curved streamline vector arrows (RK4 integration) to `ax`. Column-major Julia
matrices `u` and `v` of size `(length(y), length(x))` are converted to row-major order.
"""
function curved_quiver!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    u::AbstractMatrix{<:Real},
    v::AbstractMatrix{<:Real};
    density::Real = 1.2,
    cmap::Union{Nothing, AbstractString} = nothing,
)::Axes
    ny, nx = size(u)
    size(v) == (ny, nx) ||
        throw(DimensionMismatch("u size $(size(u)) != v size $(size(v))"))
    (length(x) == nx && length(y) == ny) ||
        throw(DimensionMismatch("expected u, v of size (length(y)=$(length(y)), length(x)=$(length(x))), got $(size(u))"))
    xv = collect(Float64, x)
    yv = collect(Float64, y)
    u_rm = vec(permutedims(Float64.(u)))
    v_rm = vec(permutedims(Float64.(v)))
    fig = ax.fig
    rc = GC.@preserve fig xv yv u_rm v_rm ccall(
        _sym(:plotato_add_curved_quiver),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Csize_t,
            Ptr{Cdouble},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Cdouble,
            Cstring,
        ),
        fig,
        ax.index,
        xv,
        Csize_t(nx),
        yv,
        Csize_t(ny),
        u_rm,
        v_rm,
        Float64(density),
        _opt_cstr(cmap),
    )
    _check_rc(rc)
    return ax
end

"""
    datashade!(
        ax::Axes,
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        values=nothing,
        categories=nothing,
        color_key=nothing,
        nx=600,
        ny=400,
        agg="count",
        how="eq_hist",
        cmap="viridis",
        spread=0,
        dynspread=false,
        alpha=1.0,
    ) -> Axes

Aggregate and shade a large 2D point cloud `(x, y)` (with optional `values` or
categorical `categories` + `color_key`) onto a transparent-background RGBA raster layer
using Plotato's pure-Rust Datashader engine.
"""
function datashade!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    values::Union{Nothing, AbstractVector{<:Real}} = nothing,
    categories::Union{Nothing, AbstractVector} = nothing,
    color_key = nothing,
    nx::Integer = 600,
    ny::Integer = 400,
    agg::AbstractString = "count",
    how::AbstractString = "eq_hist",
    cmap::AbstractString = "viridis",
    spread::Integer = 0,
    dynspread::Bool = false,
    alpha::Real = 1.0,
)::Axes
    if categories !== nothing
        values === nothing || throw(ArgumentError("cannot specify both values and categories"))
        return datashade_categorical!(
            ax,
            x,
            y,
            categories;
            color_key = color_key,
            nx = nx,
            ny = ny,
            how = how,
            spread = spread,
            dynspread = dynspread,
            alpha = alpha,
        )
    end
    length(x) == length(y) || throw(ArgumentError("x and y must have equal length"))
    nx >= 0 && ny >= 0 || throw(ArgumentError("nx and ny must be >= 0"))
    spread >= 0 || throw(ArgumentError("spread must be >= 0"))
    xv = x isa Vector{Float64} ? x : Float64.(x)
    yv = y isa Vector{Float64} ? y : Float64.(y)
    vv = if values === nothing
        nothing
    else
        length(values) == length(xv) ||
            throw(ArgumentError("values must have the same length as x"))
        values isa Vector{Float64} ? values : Float64.(values)
    end
    vptr = vv === nothing ? Ptr{Cdouble}(C_NULL) : pointer(vv)
    fig = ax.fig
    rc = GC.@preserve fig xv yv vv ccall(
        _sym(:plotato_add_datashade_points),
        Int32,
        (
            Ptr{Cvoid},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Csize_t,
            Csize_t,
            Cstring,
            Cstring,
            Cstring,
            Csize_t,
            Bool,
            Cdouble,
        ),
        fig,
        Csize_t(ax.index),
        xv,
        yv,
        vptr,
        Csize_t(length(xv)),
        Csize_t(nx),
        Csize_t(ny),
        String(agg),
        String(how),
        String(cmap),
        Csize_t(spread),
        Bool(dynspread),
        Float64(alpha),
    )
    _check_rc(rc)
    return ax
end

"""
    datashade_categorical!(
        ax::Axes,
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real},
        categories::AbstractVector;
        color_key=nothing,
        nx=600,
        ny=400,
        how="eq_hist",
        spread=0,
        dynspread=false,
        alpha=1.0,
    ) -> Axes

Aggregate and shade a categorical 2D point cloud `(x, y, categories)` with per-category
colors (`color_key` as a vector of color strings or `Dict{label, color_str}`) onto a
transparent-background RGBA raster layer.
"""
function datashade_categorical!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    categories::AbstractVector;
    color_key = nothing,
    nx::Integer = 600,
    ny::Integer = 400,
    how::AbstractString = "eq_hist",
    spread::Integer = 0,
    dynspread::Bool = false,
    alpha::Real = 1.0,
)::Axes
    length(x) == length(y) || throw(ArgumentError("x and y must have equal length"))
    length(categories) == length(x) ||
        throw(ArgumentError("categories must have the same length as x"))
    nx >= 0 && ny >= 0 || throw(ArgumentError("nx and ny must be >= 0"))
    spread >= 0 || throw(ArgumentError("spread must be >= 0"))

    xv = x isa Vector{Float64} ? x : Float64.(x)
    yv = y isa Vector{Float64} ? y : Float64.(y)

    codes = Vector{UInt32}(undef, length(categories))
    palette = String[]

    if color_key isa AbstractDict
        keys_vec = collect(keys(color_key))
        key_to_idx = Dict{Any, UInt32}()
        for (i, k) in enumerate(keys_vec)
            key_to_idx[k] = UInt32(i - 1)
            push!(palette, String(color_key[k]))
        end
        for (i, c) in enumerate(categories)
            haskey(key_to_idx, c) ||
                throw(ArgumentError("category $(repr(c)) missing from color_key"))
            codes[i] = key_to_idx[c]
        end
    elseif eltype(categories) <: Integer
        for (i, c) in enumerate(categories)
            (c >= 0 && c <= typemax(UInt32)) ||
                throw(ArgumentError("integer category index $c out of UInt32 range"))
            codes[i] = UInt32(c)
        end
        if color_key !== nothing
            palette = [String(s) for s in color_key]
        end
    else
        uniq = unique(categories)
        label_to_idx = Dict{Any, UInt32}(u => UInt32(i - 1) for (i, u) in enumerate(uniq))
        for (i, c) in enumerate(categories)
            codes[i] = label_to_idx[c]
        end
        if color_key !== nothing
            palette = [String(s) for s in color_key]
            length(palette) >= length(uniq) ||
                throw(ArgumentError("color_key has fewer entries than unique categories"))
        end
    end

    c_ptrs = isempty(palette) ? Ptr{Cchar}[] : [Base.unsafe_convert(Cstring, s) for s in palette]
    pal_ptr = isempty(c_ptrs) ? Ptr{Cstring}(C_NULL) : pointer(c_ptrs)
    fig = ax.fig
    rc = GC.@preserve fig xv yv codes palette c_ptrs ccall(
        _sym(:plotato_add_datashade_categorical),
        Int32,
        (
            Ptr{Cvoid},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{UInt32},
            Csize_t,
            Ptr{Cstring},
            Csize_t,
            Csize_t,
            Csize_t,
            Cstring,
            Csize_t,
            Bool,
            Cdouble,
        ),
        fig,
        Csize_t(ax.index),
        xv,
        yv,
        codes,
        Csize_t(length(xv)),
        pal_ptr,
        Csize_t(length(palette)),
        Csize_t(nx),
        Csize_t(ny),
        String(how),
        Csize_t(spread),
        Bool(dynspread),
        Float64(alpha),
    )
    _check_rc(rc)
    return ax
end

"""
    datashade_lines!(
        ax::Axes,
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        values=nothing,
        nx=600,
        ny=400,
        agg="count",
        how="eq_hist",
        cmap="viridis",
        spread=0,
        dynspread=false,
        alpha=1.0,
    ) -> Axes

Rasterize and shade large 2D polylines `(x, y)` (splitting cleanly on `NaN`/`Inf`)
onto a transparent-background RGBA raster layer using Plotato's pure-Rust Datashader engine.
"""
function datashade_lines!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    values::Union{Nothing, AbstractVector{<:Real}} = nothing,
    nx::Integer = 600,
    ny::Integer = 400,
    agg::AbstractString = "count",
    how::AbstractString = "eq_hist",
    cmap::AbstractString = "viridis",
    spread::Integer = 0,
    dynspread::Bool = false,
    alpha::Real = 1.0,
)::Axes
    length(x) == length(y) || throw(ArgumentError("x and y must have equal length"))
    nx >= 0 && ny >= 0 || throw(ArgumentError("nx and ny must be >= 0"))
    spread >= 0 || throw(ArgumentError("spread must be >= 0"))
    xv = x isa Vector{Float64} ? x : Float64.(x)
    yv = y isa Vector{Float64} ? y : Float64.(y)
    vv = if values === nothing
        nothing
    else
        length(values) == length(xv) ||
            throw(ArgumentError("values must have the same length as x"))
        values isa Vector{Float64} ? values : Float64.(values)
    end
    vptr = vv === nothing ? Ptr{Cdouble}(C_NULL) : pointer(vv)
    fig = ax.fig
    rc = GC.@preserve fig xv yv vv ccall(
        _sym(:plotato_add_datashade_lines),
        Int32,
        (
            Ptr{Cvoid},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Csize_t,
            Csize_t,
            Cstring,
            Cstring,
            Cstring,
            Csize_t,
            Bool,
            Cdouble,
        ),
        fig,
        Csize_t(ax.index),
        xv,
        yv,
        vptr,
        Csize_t(length(xv)),
        Csize_t(nx),
        Csize_t(ny),
        String(agg),
        String(how),
        String(cmap),
        Csize_t(spread),
        Bool(dynspread),
        Float64(alpha),
    )
    _check_rc(rc)
    return ax
end
