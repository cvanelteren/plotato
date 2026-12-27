"""
    heatmap!(ax::Axes, z::AbstractMatrix{<:Real}; cmap=nothing, vmin=nothing, vmax=nothing, extent=nothing, origin_lower=false, interpolation=nothing) -> Axes

Render a 2D scalar matrix `z` as a colormapped heatmap on `ax`. Julia's
column-major matrix is converted automatically to row-major layout for the C ABI.

# Arguments
- `ax::Axes`: Target subplot axes.
- `z::AbstractMatrix{<:Real}`: Non-empty 2D scalar matrix of shape `(nrows, ncols)`.

# Keywords
- `cmap::Union{Nothing, AbstractString} = nothing`: Colormap name (e.g. `"viridis"`, `"inferno"`, `"RdBu_r"`).
- `vmin::Union{Nothing, Real} = nothing`: Lower scalar normalization bound (`nothing` auto-scales to `minimum(z)`).
- `vmax::Union{Nothing, Real} = nothing`: Upper scalar normalization bound (`nothing` auto-scales to `maximum(z)`).
- `extent = nothing`: Optional 4-element `(xmin, xmax, ymin, ymax)` physical coordinate extent.
- `origin_lower::Bool = false`: Place row 1 at the bottom (`true`) instead of top (`false`).
- `interpolation::Union{Nothing, AbstractString} = nothing`: Resampling mode (`"nearest"` or `"bilinear"`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 4.2))
xs = range(-3.0, 3.0, length=48)
ys = range(-2.5, 2.5, length=40)
field = [exp(-(x^2 + y^2)) * cos(2.0 * x) for y in ys, x in xs]
heatmap!(ax, field; cmap="RdBu_r", vmin=-1.0, vmax=1.0, extent=(-3.0, 3.0, -2.5, 2.5), origin_lower=true)
series_colorbar!(ax; label="Amplitude (AU)")
format!(ax; title="Gabor Wave Packet", xlabel="x (mm)", ylabel="y (mm)")
```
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

Add iso-value contour lines (`filled=false`) or filled contour bands
(`filled=true`) to `ax` for a 2D scalar field `z` defined on `(x, y)`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Monotonic X coordinate vector of length `size(z, 2)`.
- `y::AbstractVector{<:Real}`: Monotonic Y coordinate vector of length `size(z, 1)`.
- `z::AbstractMatrix{<:Real}`: 2D scalar field of size `(length(y), length(x))`.

# Keywords
- `levels::Union{Nothing, Integer, AbstractVector{<:Real}} = nothing`: Contour level specification: `nothing` (auto 8 levels), an integer count, or explicit threshold vector.
- `filled::Bool = false`: Render filled contour polygons when `true`, or isolines when `false`.
- `extend::Union{Nothing, AbstractString} = nothing`: Out-of-range coloring behavior (`"neither"`, `"min"`, `"max"`, `"both"`).
- `cmap::Union{Nothing, AbstractString} = nothing`: Colormap name for contour levels.
- `alpha::Real = 1.0`: Opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 4.2))
xs = range(-2.0, 2.0, length=50)
ys = range(-2.0, 2.0, length=50)
psi = [x^2 - y^2 + 0.3 * sin(3.0 * x) for y in ys, x in xs]
contour!(ax, xs, ys, psi; levels=10, cmap="viridis", alpha=0.95)
format!(ax; title="Streamfunction Isolines", xlabel="x (m)", ylabel="y (m)")
```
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

Add filled contour bands to `ax` (shorthand for `contour!(...; filled=true)`).

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Monotonic X coordinate vector of length `size(z, 2)`.
- `y::AbstractVector{<:Real}`: Monotonic Y coordinate vector of length `size(z, 1)`.
- `z::AbstractMatrix{<:Real}`: 2D scalar field of size `(length(y), length(x))`.

# Keywords
- `levels::Union{Nothing, Integer, AbstractVector{<:Real}} = nothing`: Level count, explicit sorted thresholds, or `nothing` for automatic levels.
- `extend::Union{Nothing, AbstractString} = nothing`: Out-of-range extension mode (`"neither"`, `"min"`, `"max"`, `"both"`).
- `cmap::Union{Nothing, AbstractString} = nothing`: Colormap name (e.g. `"magma"`, `"cividis"`, `"coolwarm"`).
- `alpha::Real = 1.0`: Band opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 4.2))
xs = range(-3.0, 3.0, length=60)
ys = range(-2.5, 2.5, length=50)
potential = [exp(-0.5 * ((x - 0.8)^2 + y^2)) - 0.8 * exp(-0.6 * ((x + 0.9)^2 + y^2)) for y in ys, x in xs]
contourf!(ax, xs, ys, potential; levels=14, extend="both", cmap="RdBu_r")
series_colorbar!(ax; label="Dipole potential (V)")
format!(ax; title="Electric Dipole Field", xlabel="x (cm)", ylabel="y (cm)")
```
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

Add curved streamline vector arrows integrated via 4th-order Runge-Kutta (RK4)
over the 2D velocity field `(u, v)` on grid `(x, y)`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: X grid coordinate vector of length `size(u, 2)`.
- `y::AbstractVector{<:Real}`: Y grid coordinate vector of length `size(u, 1)`.
- `u::AbstractMatrix{<:Real}`: Horizontal velocity component matrix of size `(length(y), length(x))`.
- `v::AbstractMatrix{<:Real}`: Vertical velocity component matrix of size `(length(y), length(x))`.

# Keywords
- `density::Real = 1.2`: Streamline seeding density factor (`> 0.0`).
- `cmap::Union{Nothing, AbstractString} = nothing`: Optional colormap for coloring arrows by vector speed.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 4.4))
xs = range(-2.0, 2.0, length=24)
ys = range(-2.0, 2.0, length=24)
u = [-y - 0.25 * x for y in ys, x in xs]
v = [x - 0.25 * y for y in ys, x in xs]
curved_quiver!(ax, xs, ys, u, v; density=1.3, cmap="viridis")
format!(ax; title="Damped Vortex Flow", xlabel="x (m)", ylabel="y (m)")
```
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
    datashade!(ax::Axes, x, y; values=nothing, categories=nothing, color_key=nothing, nx=600, ny=400, agg="count", how="eq_hist", cmap="viridis", spread=0, dynspread=false, alpha=1.0) -> Axes

Aggregate and shade a high-density 2D point cloud `(x, y)` (optionally weighted
by `values` or split by `categories` + `color_key`) onto a transparent-background
RGBA raster layer via Plotato's pure-Rust Datashader engine.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal point coordinates.
- `y::AbstractVector{<:Real}`: Vertical point coordinates matching `length(x)`.

# Keywords
- `values::Union{Nothing, AbstractVector{<:Real}} = nothing`: Optional per-point scalar values for `"mean"`, `"sum"`, `"min"`, or `"max"` reductions.
- `categories::Union{Nothing, AbstractVector} = nothing`: Optional per-point category labels (dispatches to [`datashade_categorical!`](@ref)).
- `color_key = nothing`: Optional palette vector or `Dict{label, color}` used with `categories`.
- `nx::Integer = 600`: Raster grid width in pixels.
- `ny::Integer = 400`: Raster grid height in pixels.
- `agg::AbstractString = "count"`: Aggregation kernel (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`, `"any"`).
- `how::AbstractString = "eq_hist"`: Tone-mapping transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
- `cmap::AbstractString = "viridis"`: Colormap applied to the aggregated raster.
- `spread::Integer = 0`: Fixed pixel dilation radius for sparse regions (`0` disables spreading).
- `dynspread::Bool = false`: Enable adaptive pixel spreading when `true`.
- `alpha::Real = 1.0`: Global raster layer opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 4.2))
n = 25_000
theta = range(0.0, 24pi, length=n)
r = sqrt.(range(0.05, 1.0, length=n))
xs = r .* cos.(theta) .+ 0.04 .* sin.(13.0 .* theta)
ys = r .* sin.(theta) .+ 0.04 .* cos.(17.0 .* theta)
datashade!(ax, xs, ys; nx=420, ny=320, how="eq_hist", cmap="inferno")
format!(ax; title="Phase-Space Density (25k Samples)", xlabel="q (rad)", ylabel="p (rad/s)")
```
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
    datashade_categorical!(ax::Axes, x, y, categories; color_key=nothing, nx=600, ny=400, how="eq_hist", spread=0, dynspread=false, alpha=1.0) -> Axes

Aggregate and shade a multi-class 2D point cloud `(x, y, categories)` by blending
per-category density channels onto a transparent-background RGBA raster layer.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal point coordinates.
- `y::AbstractVector{<:Real}`: Vertical point coordinates matching `length(x)`.
- `categories::AbstractVector`: Per-point class labels (strings, symbols, or 0-based integers).

# Keywords
- `color_key = nothing`: Vector of hex/CSS color strings or `Dict{label, color_str}` mapping each category to its display color.
- `nx::Integer = 600`: Raster grid width in pixels.
- `ny::Integer = 400`: Raster grid height in pixels.
- `how::AbstractString = "eq_hist"`: Density stretch transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
- `spread::Integer = 0`: Fixed pixel dilation radius (`0` disables spreading).
- `dynspread::Bool = false`: Enable adaptive sparse-pixel dilation when `true`.
- `alpha::Real = 1.0`: Global raster layer opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 4.2))
n = 6000
t = range(0.0, 20pi, length=n)
xs = vcat(cos.(t) .- 1.2, 0.8 .* cos.(t) .+ 1.2)
ys = vcat(sin.(t) .+ 0.3, 0.9 .* sin.(t) .- 0.3)
cats = vcat(fill("T-cell", n), fill("B-cell", n))
cmap = Dict("T-cell" => "#1b6ca8", "B-cell" => "#d95f02")
datashade_categorical!(ax, xs, ys, cats; color_key=cmap, nx=360, ny=280, how="log")
format!(ax; title="Single-Cell UMAP Density", xlabel="UMAP 1", ylabel="UMAP 2")
```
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
    datashade_lines!(ax::Axes, x, y; values=nothing, nx=600, ny=400, agg="count", how="eq_hist", cmap="viridis", spread=0, dynspread=false, alpha=1.0) -> Axes

Rasterize and density-shade large 2D polylines `(x, y)` (splitting trajectories
cleanly at `NaN`/`Inf` separators) onto a transparent-background RGBA raster layer.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal polyline vertex coordinates (`NaN` breaks segments).
- `y::AbstractVector{<:Real}`: Vertical polyline vertex coordinates matching `length(x)`.

# Keywords
- `values::Union{Nothing, AbstractVector{<:Real}} = nothing`: Optional per-vertex scalar values for weighted aggregations.
- `nx::Integer = 600`: Raster grid width in pixels.
- `ny::Integer = 400`: Raster grid height in pixels.
- `agg::AbstractString = "count"`: Line raster reduction (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`, `"any"`).
- `how::AbstractString = "eq_hist"`: Density tone-mapping curve (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
- `cmap::AbstractString = "viridis"`: Colormap applied to line-density pixels.
- `spread::Integer = 0`: Pixel dilation radius (`0` disables spreading).
- `dynspread::Bool = false`: Enable adaptive pixel dilation when `true`.
- `alpha::Real = 1.0`: Global raster layer opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.8))
xs = Float64[]
ys = Float64[]
ts = range(0.0, 10.0, length=120)
for k in 1:40
    append!(xs, ts)
    append!(ys, sin.(ts .+ 0.08 * k) .* exp.(-0.08 .* ts) .+ 0.03 * k)
    push!(xs, NaN); push!(ys, NaN)
end
datashade_lines!(ax, xs, ys; nx=420, ny=280, how="log", cmap="magma")
format!(ax; title="Ensemble Trajectory Bundle", xlabel="Time (s)", ylabel="State x(t)")
```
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
