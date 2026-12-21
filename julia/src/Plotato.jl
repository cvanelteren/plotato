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

using Artifacts
using Dates
using Libdl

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
    great_circle!,
    tissot!,
    north_arrow!,
    geo_scalebar!,
    to_svg,
    to_png,
    to_png_cpu,
    to_pdf,
    to_html,
    to_embed_html,
    savefig,
    set_library!,
    library_path

# ---------------------------------------------------------------------------
# Dynamic library loading
# ---------------------------------------------------------------------------

const _LIB_LOCK = ReentrantLock()
const _LIB_PATH = Ref{String}("")
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _RETIRED_LIB_HANDLES = Ptr{Cvoid}[]
const _HANDLES_CREATED = Ref{Bool}(false)
const _SYM_CACHE = Dict{Symbol, Ptr{Cvoid}}()

function _artifact_lib_path(libname::String)::Union{String, Nothing}
    toml = normpath(joinpath(@__DIR__, "..", "Artifacts.toml"))
    isfile(toml) || return nothing
    try
        hash = artifact_hash("plotato_ffi", toml)
        hash === nothing && return nothing
        dir = artifact_path(hash)
        cand = joinpath(dir, "lib", libname)
        return isfile(cand) ? cand : nothing
    catch
        return nothing
    end
end

function _default_lib_candidates()::Vector{String}
    ext = Libdl.dlext
    libname = Sys.iswindows() ? "plotato_ffi.$ext" : "libplotato_ffi.$ext"
    repo_root = normpath(joinpath(@__DIR__, "..", ".."))
    candidates = String[]
    env_path = get(ENV, "PLOTATO_LIB", "")
    if !isempty(env_path)
        push!(candidates, env_path)
    end
    cargo_target = get(ENV, "CARGO_TARGET_DIR", "")
    if !isempty(cargo_target)
        push!(candidates, joinpath(cargo_target, "release", libname))
        push!(candidates, joinpath(cargo_target, "debug", libname))
    end
    push!(candidates, joinpath(repo_root, "target", "release", libname))
    push!(candidates, joinpath(repo_root, "target", "debug", libname))
    art = _artifact_lib_path(libname)
    if art !== nothing
        push!(candidates, art)
    end
    push!(candidates, libname)
    return candidates
end

"""
    library_path() -> String

Return the resolved path to `libplotato_ffi`.
"""
function library_path()::String
    lock(_LIB_LOCK) do
        if !isempty(_LIB_PATH[])
            return _LIB_PATH[]
        end
        for cand in _default_lib_candidates()
            if isfile(cand)
                _LIB_PATH[] = cand
                return cand
            end
        end
        return last(_default_lib_candidates())
    end
end

"""
    set_library!(path::AbstractString)

Override the shared library path used by `Plotato` before making FFI calls.
"""
function set_library!(path::AbstractString)
    lock(_LIB_LOCK) do
        if _LIB_HANDLE[] != C_NULL
            if _HANDLES_CREATED[]
                # Keep previously loaded handles mapped so Figure finalizers can never
                # jump into unmapped memory.
                push!(_RETIRED_LIB_HANDLES, _LIB_HANDLE[])
            else
                Libdl.dlclose(_LIB_HANDLE[])
            end
            _LIB_HANDLE[] = C_NULL
        end
        empty!(_SYM_CACHE)
        _LIB_PATH[] = String(path)
    end
    return path
end

function _ensure_loaded()::Ptr{Cvoid}
    lock(_LIB_LOCK) do
        if _LIB_HANDLE[] != C_NULL
            return _LIB_HANDLE[]
        end
        path = library_path()
        handle = Libdl.dlopen_e(path)
        if handle == C_NULL
            error(
                "Failed to load Plotato C ABI library (`$path`). " *
                "Build it with `cargo build --release -p plotato-ffi` or set `ENV[\"PLOTATO_LIB\"]`.",
            )
        end
        _LIB_HANDLE[] = handle
        return handle
    end
end

function _sym(name::Symbol)::Ptr{Cvoid}
    lock(_LIB_LOCK) do
        return get!(_SYM_CACHE, name) do
            Libdl.dlsym(_ensure_loaded(), name)
        end
    end
end

# ---------------------------------------------------------------------------
# Low-level C ABI types & helpers
# ---------------------------------------------------------------------------

struct PlotatoBuffer
    ptr::Ptr{UInt8}
    len::Csize_t
    cap::Csize_t
end

struct PlotatoLineOpts
    linestyle::Ptr{Cchar}
    marker::Ptr{Cchar}
    alpha::Cdouble
    step::Ptr{Cchar}
end

struct PlotatoScatterOpts
    marker::Ptr{Cchar}
    alpha::Cdouble
    c_values::Ptr{Cdouble}
    cmap::Ptr{Cchar}
end

struct PlotatoBarOpts
    horizontal::Int32
    bottoms::Ptr{Cdouble}
    hatch::Ptr{Cchar}
    category_labels::Ptr{Cstring}
end

struct PlotatoHeatmapOpts
    vmin::Cdouble
    vmax::Cdouble
    has_extent::Int32
    extent::NTuple{4, Cdouble}
    origin_lower::Int32
    interpolation::Ptr{Cchar}
end

@inline _opt_cstr(::Nothing) = C_NULL
@inline _opt_cstr(s::AbstractString) = String(s)
@inline _opt_string(::Nothing) = nothing
@inline _opt_string(s::AbstractString) = String(s)
@inline _opt_string(s::Symbol) = String(s)
@inline _cchar_ptr(::Nothing) = Ptr{Cchar}(C_NULL)
@inline _cchar_ptr(s::String) = Ptr{Cchar}(pointer(s))

const _ColKey = Union{Symbol, AbstractString}

@inline _time_to_unix(x::Dates.DateTime)::Float64 = Float64(Dates.datetime2unix(x))
@inline _time_to_unix(x::Dates.Date)::Float64 = Float64(Dates.datetime2unix(Dates.DateTime(x)))
@inline _time_to_unix(x::Dates.TimeType)::Float64 = Float64(Dates.datetime2unix(Dates.DateTime(x)))

@inline _limit_to_f64(::Nothing)::Float64 = NaN
@inline _limit_to_f64(x::Real)::Float64 = Float64(x)
@inline _limit_to_f64(x::Dates.TimeType)::Float64 = _time_to_unix(x)

"""
    _as_f64_axis(v) -> (Vector{Float64}, Bool)

Coerce a numeric or `Dates.Date`/`Dates.DateTime` vector (including `Missing`
entries, which map to `NaN`) to `(values::Vector{Float64}, is_datetime::Bool)`.
"""
function _as_f64_axis(v::AbstractVector{<:Dates.TimeType})::Tuple{Vector{Float64}, Bool}
    out = Vector{Float64}(undef, length(v))
    @inbounds for (i, x) in enumerate(v)
        out[i] = _time_to_unix(x)
    end
    return out, true
end

function _as_f64_axis(v::AbstractVector{<:Real})::Tuple{Vector{Float64}, Bool}
    return collect(Float64, v), false
end

function _as_f64_axis(v::AbstractVector)::Tuple{Vector{Float64}, Bool}
    T = Base.nonmissingtype(eltype(v))
    if T <: Dates.TimeType && T !== Union{}
        out = Vector{Float64}(undef, length(v))
        @inbounds for (i, x) in enumerate(v)
            out[i] = ismissing(x) ? NaN : _time_to_unix(x)
        end
        return out, true
    elseif T <: Real && T !== Union{}
        out = Vector{Float64}(undef, length(v))
        @inbounds for (i, x) in enumerate(v)
            out[i] = ismissing(x) ? NaN : Float64(x)
        end
        return out, false
    end

    # Generic / Vector{Any} fallback (e.g. Dict or row-table extraction)
    has_dt = false
    for x in v
        if !ismissing(x) && x !== nothing
            if x isa Dates.TimeType
                has_dt = true
            end
            break
        end
    end
    out = Vector{Float64}(undef, length(v))
    if has_dt
        @inbounds for (i, x) in enumerate(v)
            out[i] = (ismissing(x) || x === nothing) ? NaN : _time_to_unix(x)
        end
        return out, true
    else
        @inbounds for (i, x) in enumerate(v)
            out[i] = (ismissing(x) || x === nothing) ? NaN : Float64(x)
        end
        return out, false
    end
end

function _as_f64_vector(v::AbstractVector)::Vector{Float64}
    vals, _ = _as_f64_axis(v)
    return vals
end

function _extract_row_field(row, key::_ColKey, sym::Symbol, str::String)
    if row isa AbstractDict
        if haskey(row, key)
            return row[key]
        elseif haskey(row, sym)
            return row[sym]
        elseif haskey(row, str)
            return row[str]
        else
            throw(KeyError(key))
        end
    elseif hasproperty(row, sym)
        return getproperty(row, sym)
    else
        throw(ArgumentError("Row of type $(typeof(row)) has no field/column $(repr(key))"))
    end
end

"""
    _extract_column(data, key::Union{Symbol, AbstractString})

Zero-dependency duck-typed column extractor supporting:
1. `AbstractDict` (with `Symbol` / `String` key fallback)
2. `NamedTuple` column tables (e.g. `(time = ..., val = ...)`)
3. Row tables (`AbstractVector` of `NamedTuple`, `AbstractDict`, or structs)
4. Column tables (`DataFrames.DataFrame`, `CSV.File`, `TypedTables.Table`, and
   generic `Tables.jl` objects via `hasproperty`/`getproperty` or `data[:, key]`)
"""
function _extract_column(data::AbstractDict, key::_ColKey)
    if haskey(data, key)
        return data[key]
    end
    sym = Symbol(key)
    if haskey(data, sym)
        return data[sym]
    end
    str = String(key)
    if haskey(data, str)
        return data[str]
    end
    throw(KeyError(key))
end

function _extract_column(data::NamedTuple, key::_ColKey)
    sym = Symbol(key)
    if hasproperty(data, sym)
        return getproperty(data, sym)
    end
    throw(ArgumentError("Column :$sym not found in NamedTuple with keys $(keys(data))"))
end

function _extract_column(data::AbstractVector, key::_ColKey)
    isempty(data) && return Float64[]
    sym = Symbol(key)
    str = String(key)
    return [_extract_row_field(row, key, sym, str) for row in data]
end

function _extract_column(data, key::_ColKey)
    sym = Symbol(key)
    str = String(key)
    # 1. Prefer `hasproperty`/`getproperty` when it yields an AbstractVector column
    if hasproperty(data, sym)
        col = getproperty(data, sym)
        if col isa AbstractVector
            return col
        end
    end
    # 2. Try `data[:, key]` (DataFrames.DataFrame and custom column-table indexing)
    for k in (key, sym, str)
        if applicable(getindex, data, :, k)
            try
                return data[:, k]
            catch
            end
        end
    end
    # 3. Try `data[key]` (Tables.AbstractColumns-like objects)
    for k in (key, sym, str)
        if applicable(getindex, data, k)
            try
                col = data[k]
                if col isa AbstractVector
                    return col
                end
            catch
            end
        end
    end
    # 4. Fallback to `getproperty` if it exists (e.g. iterable column)
    if hasproperty(data, sym)
        return collect(getproperty(data, sym))
    end
    throw(
        ArgumentError(
            "Could not extract column $(repr(key)) from object of type $(typeof(data))",
        ),
    )
end

function _last_error()::String
    p = ccall(_sym(:plotato_last_error), Cstring, ())
    return p == C_NULL ? "unknown Plotato error" : unsafe_string(p)
end

function _check_rc(rc::Int32)
    if rc != 0
        error("Plotato error: $(_last_error())")
    end
    return nothing
end

function _free_buffer(buf::PlotatoBuffer)
    ccall(_sym(:plotato_free_buffer), Cvoid, (PlotatoBuffer,), buf)
    return nothing
end

function _take_string(buf::PlotatoBuffer)::String
    try
        if buf.ptr == C_NULL
            error("Plotato error: $(_last_error())")
        end
        return unsafe_string(buf.ptr, buf.len)
    finally
        _free_buffer(buf)
    end
end

function _take_bytes(buf::PlotatoBuffer)::Vector{UInt8}
    try
        if buf.ptr == C_NULL
            error("Plotato error: $(_last_error())")
        end
        out = Vector{UInt8}(undef, Int(buf.len))
        if buf.len > 0
            GC.@preserve out unsafe_copyto!(pointer(out), buf.ptr, Int(buf.len))
        end
        return out
    finally
        _free_buffer(buf)
    end
end

# ---------------------------------------------------------------------------
# Figure & Axes handles
# ---------------------------------------------------------------------------

"""
    Figure

Owned handle to a Plotato figure backed by `PlotatoFigure *`.
Automatically freed by Julia's garbage collector via a finalizer, or eagerly
via [`free!`](@ref).
"""
mutable struct Figure
    ptr::Ptr{Cvoid}
    nrows::Int
    ncols::Int
    dpi::Float64
    free_fn::Ptr{Cvoid}

    function Figure(ptr::Ptr{Cvoid}, nrows::Int, ncols::Int, dpi::Float64)
        if ptr == C_NULL
            error("Plotato error: $(_last_error())")
        end
        free_fn = _sym(:plotato_figure_free)
        lock(_LIB_LOCK) do
            _HANDLES_CREATED[] = true
        end
        fig = new(ptr, nrows, ncols, dpi, free_fn)
        finalizer(free!, fig)
        return fig
    end
end

function Figure(
    nrows::Integer = 1,
    ncols::Integer = 1;
    width::Real = 0.0,
    height::Real = 0.0,
    dpi::Real = 150.0,
)
    nrows >= 1 || throw(ArgumentError("nrows must be >= 1, got $nrows"))
    ncols >= 1 || throw(ArgumentError("ncols must be >= 1, got $ncols"))
    ptr = ccall(
        _sym(:plotato_figure_new),
        Ptr{Cvoid},
        (UInt32, UInt32, Cdouble, Cdouble, Cdouble),
        UInt32(nrows),
        UInt32(ncols),
        Float64(width),
        Float64(height),
        Float64(dpi),
    )
    eff_dpi = dpi > 0 ? Float64(dpi) : 150.0
    return Figure(ptr, Int(nrows), Int(ncols), eff_dpi)
end

"""
    free!(fig::Figure)

Eagerly release the native Plotato figure handle. Safe to call multiple times.
"""
function free!(fig::Figure)
    p = fig.ptr
    if p != C_NULL
        fig.ptr = C_NULL
        GC.@preserve fig ccall(fig.free_fn, Cvoid, (Ptr{Cvoid},), p)
    end
    return nothing
end

@inline function _check_handle(fig::Figure)::Ptr{Cvoid}
    p = fig.ptr
    p == C_NULL && error("Plotato Figure has already been freed")
    return p
end

Base.unsafe_convert(::Type{Ptr{Cvoid}}, fig::Figure) = _check_handle(fig)

"""
    Axes

Lightweight view into a subplot of a [`Figure`](@ref). Holds a reference to
its parent `Figure` so the native handle stays alive while `Axes` is in use.
"""
struct Axes
    fig::Figure
    index::UInt32
end

function Base.getindex(fig::Figure, idx::Integer)::Axes
    total = fig.nrows * fig.ncols
    (1 <= idx <= total) || throw(BoundsError(fig, idx))
    return Axes(fig, UInt32(idx - 1))
end

function Base.getindex(fig::Figure, row::Integer, col::Integer)::Axes
    (1 <= row <= fig.nrows && 1 <= col <= fig.ncols) ||
        throw(BoundsError(fig, (row, col)))
    linear = (row - 1) * fig.ncols + (col - 1)
    return Axes(fig, UInt32(linear))
end

function Base.show(io::IO, fig::Figure)
    state = fig.ptr == C_NULL ? "freed" : "$(fig.nrows)×$(fig.ncols), dpi=$(fig.dpi)"
    print(io, "Plotato.Figure($state)")
end

function Base.show(io::IO, ax::Axes)
    print(io, "Plotato.Axes(index=$(Int(ax.index) + 1))")
end

Base.show(io::IO, ::MIME"image/svg+xml", fig::Figure) = write(io, to_svg(fig))
Base.show(io::IO, ::MIME"text/html", fig::Figure) = write(io, to_embed_html(fig))

# ---------------------------------------------------------------------------
# High-level construction & JSON serialization
# ---------------------------------------------------------------------------

"""
    subplots(nrows=1, ncols=1; figsize=nothing, width=0.0, height=0.0, dpi=150.0)

Create a new Plotato `Figure` and return `(fig, axes)`:
- For `1×1`: returns `(fig, ax::Axes)`
- For `1×N` or `N×1`: returns `(fig, axs::Vector{Axes})`
- For `M×N`: returns `(fig, axs::Matrix{Axes})` indexed as `axs[row, col]`
"""
function subplots(
    nrows::Integer = 1,
    ncols::Integer = 1;
    figsize = nothing,
    width::Real = 0.0,
    height::Real = 0.0,
    dpi::Real = 150.0,
)
    w, h = if figsize !== nothing
        length(figsize) == 2 || throw(ArgumentError("figsize must be a 2-tuple (width_in, height_in)"))
        (Float64(figsize[1]), Float64(figsize[2]))
    else
        (Float64(width), Float64(height))
    end
    fig = Figure(nrows, ncols; width = w, height = h, dpi = dpi)
    if nrows == 1 && ncols == 1
        return fig, fig[1]
    elseif nrows == 1 || ncols == 1
        return fig, [fig[i] for i in 1:(nrows * ncols)]
    else
        return fig, [fig[r, c] for r in 1:nrows, c in 1:ncols]
    end
end

"""
    from_json(json::AbstractString; nrows=1, ncols=1, dpi=150.0) -> Figure

Deserialize a `Figure` from a `FigureSpec` JSON string.
"""
function from_json(
    json::AbstractString;
    nrows::Integer = 1,
    ncols::Integer = 1,
    dpi::Real = 150.0,
)::Figure
    s = String(json)
    ptr = ccall(_sym(:plotato_figure_from_json), Ptr{Cvoid}, (Cstring,), s)
    return Figure(ptr, Int(nrows), Int(ncols), Float64(dpi))
end

"""
    to_json(fig::Figure) -> String

Serialize `fig` to a pretty-printed `FigureSpec` JSON string.
"""
function to_json(fig::Figure)::String
    buf = GC.@preserve fig ccall(
        _sym(:plotato_figure_to_json),
        PlotatoBuffer,
        (Ptr{Cvoid},),
        fig,
    )
    return _take_string(buf)
end

# ---------------------------------------------------------------------------
# Figure & axes configuration
# ---------------------------------------------------------------------------

"""
    set_theme!(fig::Figure, theme_name) -> Figure
    set_theme!(ax::Axes, theme_name) -> Axes

Set the active figure theme (`"light"`, `"dark"`, `"paper"`, `"presentation"`,
`"ultraplot"`, `"publication"`, `"nature"`, `"nature_minimal"`, etc.).
"""
function set_theme!(fig::Figure, theme_name::Union{AbstractString, Symbol})::Figure
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_theme),
        Int32,
        (Ptr{Cvoid}, Cstring),
        fig,
        String(theme_name),
    )
    _check_rc(rc)
    return fig
end

function set_theme!(ax::Axes, theme_name::Union{AbstractString, Symbol})::Axes
    set_theme!(ax.fig, theme_name)
    return ax
end

"""
    suptitle!(fig::Figure, title) -> Figure

Set or clear (`nothing` / `""`) the figure-level super-title.
"""
function suptitle!(fig::Figure, title::Union{Nothing, AbstractString})::Figure
    rc = GC.@preserve fig ccall(
        _sym(:plotato_figure_set_suptitle),
        Int32,
        (Ptr{Cvoid}, Cstring),
        fig,
        _opt_cstr(title),
    )
    _check_rc(rc)
    return fig
end

"""
    spacing!(fig::Figure; wspace=NaN, hspace=NaN) -> Figure
    spacing!(fig::Figure, wspace, hspace) -> Figure

Set subplot horizontal (`wspace`) and vertical (`hspace`) spacing in points.
Negative or `NaN` values leave the corresponding spacing unchanged.
"""
function spacing!(fig::Figure; wspace::Real = NaN, hspace::Real = NaN)::Figure
    rc = GC.@preserve fig ccall(
        _sym(:plotato_figure_set_spacing),
        Int32,
        (Ptr{Cvoid}, Cdouble, Cdouble),
        fig,
        Float64(wspace),
        Float64(hspace),
    )
    _check_rc(rc)
    return fig
end

spacing!(fig::Figure, wspace::Real, hspace::Real)::Figure =
    spacing!(fig; wspace = wspace, hspace = hspace)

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
    register_font_file!(path::AbstractString) -> Int

Register a single font file (`.ttf`, `.otf`, `.ttc`) at runtime for all rendering backends.
Returns the number of newly registered fonts (`1` if added, `0` if already registered).
"""
function register_font_file!(path::AbstractString)::Int
    rc = ccall(
        _sym(:plotato_register_font_file),
        Int32,
        (Cstring,),
        String(path),
    )
    if rc < 0
        error("Plotato error: $(_last_error())")
    end
    return Int(rc)
end

"""
    register_font_dir!(dir::AbstractString) -> Int

Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font files at runtime
for all rendering backends. Returns the number of newly registered font files.
"""
function register_font_dir!(dir::AbstractString)::Int
    rc = ccall(
        _sym(:plotato_register_font_dir),
        Int32,
        (Cstring,),
        String(dir),
    )
    if rc < 0
        error("Plotato error: $(_last_error())")
    end
    return Int(rc)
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

# ---------------------------------------------------------------------------
# Plotting & formatting operations
# ---------------------------------------------------------------------------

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
    beeswarm!(ax::Axes, groups; labels=nothing, max_width=0.72, marker_size=22.0, horizontal=false) -> Axes

Add a deterministic collision-avoiding beeswarm plot on `ax` for `groups` (a vector of numeric vectors).
"""
function beeswarm!(
    ax::Axes,
    groups::AbstractVector{<:AbstractVector{<:Real}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    max_width::Real = 0.72,
    marker_size::Real = 22.0,
    horizontal::Bool = false,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[Csize_t(length(g)) for g in groups]
    flat = Float64[]
    sizehint!(flat, sum(length, groups; init = 0))
    for g in groups
        append!(flat, Float64.(g))
    end
    fig = ax.fig
    horiz_flag = Int32(horizontal ? 1 : 0)
    rc = if labels === nothing
        GC.@preserve fig flat lens ccall(
            _sym(:plotato_add_beeswarm),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Csize_t}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Int32),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Ptr{Cstring}(C_NULL),
            Csize_t(n_groups),
            Float64(max_width),
            Float64(marker_size),
            horiz_flag,
        )
    else
        lbl_vec = String[String(s) for s in labels]
        GC.@preserve fig flat lens lbl_vec ccall(
            _sym(:plotato_add_beeswarm),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Csize_t}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Int32),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            lbl_vec,
            Csize_t(n_groups),
            Float64(max_width),
            Float64(marker_size),
            horiz_flag,
        )
    end
    _check_rc(rc)
    return ax
end

function _call_grouped_dist!(
    sym_name::Symbol,
    ax::Axes,
    categories::AbstractVector{<:AbstractString},
    hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}},
    hue_labels::Union{Nothing, AbstractVector{<:AbstractString}},
    group_width::Real,
    horizontal::Bool,
)::Axes
    n_cats = length(categories)
    n_hues = length(hue_groups)
    if hue_labels !== nothing && length(hue_labels) != n_hues
        throw(DimensionMismatch("hue_labels length ($(length(hue_labels))) != number of hues ($n_hues)"))
    end
    for (h_idx, row) in enumerate(hue_groups)
        length(row) == n_cats ||
            throw(DimensionMismatch("hue_groups[$h_idx] length ($(length(row))) != number of categories ($n_cats)"))
    end

    lens = Csize_t[]
    sizehint!(lens, n_hues * n_cats)
    flat = Float64[]
    for row in hue_groups
        for cell in row
            push!(lens, Csize_t(length(cell)))
            append!(flat, Float64.(cell))
        end
    end
    cat_vec = String[String(s) for s in categories]
    fig = ax.fig
    horiz_flag = Int32(horizontal ? 1 : 0)
    rc = if hue_labels === nothing
        GC.@preserve fig cat_vec flat lens ccall(
            _sym(sym_name),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{Cstring}, Csize_t, Ptr{Cdouble}, Ptr{Csize_t}, Cdouble, Int32),
            fig,
            ax.index,
            isempty(cat_vec) ? Ptr{Cstring}(C_NULL) : cat_vec,
            Csize_t(n_cats),
            Ptr{Cstring}(C_NULL),
            Csize_t(n_hues),
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Float64(group_width),
            horiz_flag,
        )
    else
        hue_vec = String[String(s) for s in hue_labels]
        GC.@preserve fig cat_vec hue_vec flat lens ccall(
            _sym(sym_name),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{Cstring}, Csize_t, Ptr{Cdouble}, Ptr{Csize_t}, Cdouble, Int32),
            fig,
            ax.index,
            isempty(cat_vec) ? Ptr{Cstring}(C_NULL) : cat_vec,
            Csize_t(n_cats),
            isempty(hue_vec) ? Ptr{Cstring}(C_NULL) : hue_vec,
            Csize_t(n_hues),
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Float64(group_width),
            horiz_flag,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    grouped_boxplot!(ax::Axes, categories, hue_groups; hue_labels=nothing, group_width=0.78, horizontal=false) -> Axes

Add a dodged grouped boxplot on `ax`. `hue_groups[h][c]` contains the samples for hue `h` and category `c`.
"""
function grouped_boxplot!(
    ax::Axes,
    categories::AbstractVector{<:AbstractString},
    hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}};
    hue_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    group_width::Real = 0.78,
    horizontal::Bool = false,
)::Axes
    return _call_grouped_dist!(
        :plotato_add_grouped_boxplot,
        ax,
        categories,
        hue_groups,
        hue_labels,
        group_width,
        horizontal,
    )
end

"""
    grouped_violin!(ax::Axes, categories, hue_groups; hue_labels=nothing, group_width=0.80, horizontal=false) -> Axes

Add a dodged grouped violin plot on `ax`. `hue_groups[h][c]` contains the samples for hue `h` and category `c`.
"""
function grouped_violin!(
    ax::Axes,
    categories::AbstractVector{<:AbstractString},
    hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}};
    hue_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    group_width::Real = 0.80,
    horizontal::Bool = false,
)::Axes
    return _call_grouped_dist!(
        :plotato_add_grouped_violin,
        ax,
        categories,
        hue_groups,
        hue_labels,
        group_width,
        horizontal,
    )
end

"""
    raincloud!(ax::Axes, groups; labels=nothing, horizontal=true, width=0.38, show_box=true, show_means=false, show_rain=true) -> Axes

Add a publication-grade raincloud plot (half-KDE cloud + compact quartile box + deterministic beeswarm rain) to `ax`.
"""
function raincloud!(
    ax::Axes,
    groups::AbstractVector{<:AbstractVector{<:Real}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    horizontal::Bool = true,
    width::Real = 0.38,
    show_box::Bool = true,
    show_means::Bool = false,
    show_rain::Bool = true,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[Csize_t(length(g)) for g in groups]
    flat = Float64[]
    sizehint!(flat, sum(length, groups; init = 0))
    for g in groups
        append!(flat, Float64.(g))
    end
    fig = ax.fig
    horiz_flag = Int32(horizontal ? 1 : 0)
    box_flag = Int32(show_box ? 1 : 0)
    means_flag = Int32(show_means ? 1 : 0)
    rain_flag = Int32(show_rain ? 1 : 0)
    rc = if labels === nothing
        GC.@preserve fig flat lens ccall(
            _sym(:plotato_add_raincloud),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Cdouble,
                Int32,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Ptr{Cstring}(C_NULL),
            Csize_t(n_groups),
            horiz_flag,
            Float64(width),
            box_flag,
            means_flag,
            rain_flag,
        )
    else
        lbl_vec = String[String(s) for s in labels]
        GC.@preserve fig flat lens lbl_vec ccall(
            _sym(:plotato_add_raincloud),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Cdouble,
                Int32,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            lbl_vec,
            Csize_t(n_groups),
            horiz_flag,
            Float64(width),
            box_flag,
            means_flag,
            rain_flag,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    ridgeline!(ax::Axes, groups; labels=nothing, overlap=1.5, bandwidth=nothing, show_medians=false, cmap=nothing) -> Axes

Add a stacked overlapping KDE ridgeline (joy) plot to `ax`.
"""
function ridgeline!(
    ax::Axes,
    groups::AbstractVector{<:AbstractVector{<:Real}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    overlap::Real = 1.5,
    bandwidth::Union{Nothing, Real} = nothing,
    show_medians::Bool = false,
    cmap::Union{Nothing, AbstractString} = nothing,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[Csize_t(length(g)) for g in groups]
    flat = Float64[]
    sizehint!(flat, sum(length, groups; init = 0))
    for g in groups
        append!(flat, Float64.(g))
    end
    bw_val = bandwidth === nothing ? 0.0 : Float64(bandwidth)
    med_flag = Int32(show_medians ? 1 : 0)
    fig = ax.fig
    rc = if labels === nothing
        GC.@preserve fig flat lens ccall(
            _sym(:plotato_add_ridgeline),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Cdouble,
                Cdouble,
                Int32,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Ptr{Cstring}(C_NULL),
            Csize_t(n_groups),
            Float64(overlap),
            bw_val,
            med_flag,
            _opt_cstr(cmap),
        )
    else
        lbl_vec = String[String(s) for s in labels]
        GC.@preserve fig flat lens lbl_vec ccall(
            _sym(:plotato_add_ridgeline),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Cdouble,
                Cdouble,
                Int32,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            lbl_vec,
            Csize_t(n_groups),
            Float64(overlap),
            bw_val,
            med_flag,
            _opt_cstr(cmap),
        )
    end
    _check_rc(rc)
    return ax
end

# ---------------------------------------------------------------------------
# Rendering & file export
# ---------------------------------------------------------------------------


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
    volcano!(ax::Axes, log2fc, pvalues; labels=nothing, fc_thresh=1.0, p_thresh=0.05, top_n_labels=10) -> Axes

Add a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`) to `ax`.
"""
function volcano!(
    ax::Axes,
    log2fc::AbstractVector{<:Real},
    pvalues::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    fc_thresh::Real = 1.0,
    p_thresh::Real = 0.05,
    top_n_labels::Integer = 10,
)::Axes
    length(log2fc) == length(pvalues) ||
        throw(DimensionMismatch("log2fc length ($(length(log2fc))) != pvalues length ($(length(pvalues)))"))
    if labels !== nothing && length(labels) != length(log2fc)
        throw(DimensionMismatch("labels length ($(length(labels))) != log2fc length ($(length(log2fc)))"))
    end
    top_n_labels >= 0 || throw(ArgumentError("top_n_labels must be >= 0, got $top_n_labels"))
    fcv = collect(Float64, log2fc)
    pv = collect(Float64, pvalues)
    fig = ax.fig
    rc = if labels === nothing
        GC.@preserve fig fcv pv ccall(
            _sym(:plotato_add_volcano),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Csize_t),
            fig,
            ax.index,
            isempty(fcv) ? C_NULL : fcv,
            isempty(pv) ? C_NULL : pv,
            Ptr{Cstring}(C_NULL),
            Csize_t(length(fcv)),
            Float64(fc_thresh),
            Float64(p_thresh),
            Csize_t(top_n_labels),
        )
    else
        lbls = String[String(s) for s in labels]
        GC.@preserve fig fcv pv lbls begin
            ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbls]
            GC.@preserve ptrs ccall(
                _sym(:plotato_add_volcano),
                Int32,
                (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Csize_t),
                fig,
                ax.index,
                isempty(fcv) ? C_NULL : fcv,
                isempty(pv) ? C_NULL : pv,
                isempty(ptrs) ? Ptr{Cstring}(C_NULL) : ptrs,
                Csize_t(length(fcv)),
                Float64(fc_thresh),
                Float64(p_thresh),
                Csize_t(top_n_labels),
            )
        end
    end
    _check_rc(rc)
    return ax
end

"""
    forest!(ax::Axes, labels, estimates, ci_low, ci_high; weights=nothing, null_value=0.0, show_pooled=false) -> Axes

Add a meta-analysis / effect-size forest plot to `ax`.
"""
function forest!(
    ax::Axes,
    labels::AbstractVector{<:AbstractString},
    estimates::AbstractVector{<:Real},
    ci_low::AbstractVector{<:Real},
    ci_high::AbstractVector{<:Real};
    weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
    null_value::Real = 0.0,
    show_pooled::Bool = false,
)::Axes
    n = length(estimates)
    (length(labels) == n && length(ci_low) == n && length(ci_high) == n) ||
        throw(DimensionMismatch("labels, estimates, ci_low, and ci_high must have equal lengths"))
    if weights !== nothing && length(weights) != n
        throw(DimensionMismatch("weights length ($(length(weights))) != estimates length ($n)"))
    end
    lbls = String[String(s) for s in labels]
    estv = collect(Float64, estimates)
    lov = collect(Float64, ci_low)
    hiv = collect(Float64, ci_high)
    wtv = weights === nothing ? Float64[] : collect(Float64, weights)
    fig = ax.fig
    rc = GC.@preserve fig lbls estv lov hiv wtv begin
        ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbls]
        GC.@preserve ptrs ccall(
            _sym(:plotato_add_forest),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Csize_t,
                Cdouble,
                Int32,
            ),
            fig,
            ax.index,
            isempty(ptrs) ? Ptr{Cstring}(C_NULL) : ptrs,
            isempty(estv) ? C_NULL : estv,
            isempty(lov) ? C_NULL : lov,
            isempty(hiv) ? C_NULL : hiv,
            weights === nothing ? C_NULL : wtv,
            Csize_t(n),
            Float64(null_value),
            Int32(show_pooled ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    qqplot!(ax::Axes, samples; show_ci=true, ci_level=0.95) -> Axes

Add a Normal Q-Q plot with reference line and optional pointwise confidence band to `ax`.
"""
function qqplot!(
    ax::Axes,
    samples::AbstractVector{<:Real};
    show_ci::Bool = true,
    ci_level::Real = 0.95,
)::Axes
    sv = collect(Float64, samples)
    fig = ax.fig
    rc = GC.@preserve fig sv ccall(
        _sym(:plotato_add_qqplot),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Int32, Cdouble),
        fig,
        ax.index,
        isempty(sv) ? C_NULL : sv,
        Csize_t(length(sv)),
        Int32(show_ci ? 1 : 0),
        Float64(ci_level),
    )
    _check_rc(rc)
    return ax
end

"""
    bland_altman!(ax::Axes, m1, m2; loa_sd=1.96, show_band=true) -> Axes

Add a Bland-Altman method-comparison plot (`(m1 + m2) / 2` vs `m1 - m2`) to `ax`.
"""
function bland_altman!(
    ax::Axes,
    m1::AbstractVector{<:Real},
    m2::AbstractVector{<:Real};
    loa_sd::Real = 1.96,
    show_band::Bool = true,
)::Axes
    length(m1) == length(m2) ||
        throw(DimensionMismatch("m1 length ($(length(m1))) != m2 length ($(length(m2)))"))
    v1 = collect(Float64, m1)
    v2 = collect(Float64, m2)
    fig = ax.fig
    rc = GC.@preserve fig v1 v2 ccall(
        _sym(:plotato_add_bland_altman),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Int32),
        fig,
        ax.index,
        isempty(v1) ? C_NULL : v1,
        isempty(v2) ? C_NULL : v2,
        Csize_t(length(v1)),
        Float64(loa_sd),
        Int32(show_band ? 1 : 0),
    )
    _check_rc(rc)
    return ax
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

function _stability_to_code(v)::Int32
    if v isa Bool
        return v ? Int32(1) : Int32(-1)
    elseif v isa Integer
        c = Int32(v)
        (c == 1 || c == -1 || c == 0 || c == 2) || throw(
            ArgumentError(
                "invalid stability code $v; expected 1 (stable), -1 (unstable), 0 (saddle), or 2 (bifurcation)",
            ),
        )
        return c
    elseif v isa AbstractString || v isa Symbol
        s = lowercase(strip(String(v)))
        if s in ("stable", "sink", "attractor", "node", "1", "true")
            return Int32(1)
        elseif s in ("unstable", "source", "repeller", "-1", "false")
            return Int32(-1)
        elseif s in ("saddle", "half", "half-stable", "half_stable", "semi-stable", "semistable", "0")
            return Int32(0)
        elseif s in (
            "bifurcation",
            "fold",
            "saddle-node",
            "saddle_node",
            "sn",
            "pitchfork",
            "pf",
            "hopf",
            "transcritical",
            "tc",
            "2",
        )
            return Int32(2)
        else
            throw(
                ArgumentError(
                    "invalid stability kind $(repr(v)); expected :stable, :unstable, :saddle, or :bifurcation",
                ),
            )
        end
    else
        throw(
            ArgumentError(
                "unsupported stability element $(repr(v)); expected String, Symbol, Bool, or Integer",
            ),
        )
    end
end

"""
    fixed_points!(ax::Axes, x, y, stability; labels=nothing, color=nothing, marker_size=48.0) -> Axes

Plot Strogatz-style equilibrium and bifurcation markers on `ax`.
Each element of `stability` may be a `String`/`Symbol` (`"stable"`, `"unstable"`,
`"saddle"`, `"bifurcation"` and common aliases), a `Bool` (`true` = stable,
`false` = unstable), or an `Integer` code (`1`, `-1`, `0`, `2`).
"""
function fixed_points!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    stability::AbstractVector;
    labels::Union{Nothing, AbstractVector} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 48.0,
)::Axes
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    length(stability) == n ||
        throw(DimensionMismatch("x length ($n) != stability length ($(length(stability)))"))
    if labels !== nothing && length(labels) != n
        throw(DimensionMismatch("x length ($n) != labels length ($(length(labels)))"))
    end

    xv = Float64.(x)
    yv = Float64.(y)
    codes = Int32[_stability_to_code(s) for s in stability]
    lbl_vec = if labels === nothing
        String[]
    else
        String[lbl === nothing ? "" : String(lbl) for lbl in labels]
    end

    fig = ax.fig
    rc = GC.@preserve fig xv yv codes lbl_vec begin
        lbl_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_vec]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_fixed_points),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Int32},
                Ptr{Cstring},
                Csize_t,
                Cstring,
                Cdouble,
            ),
            fig,
            ax.index,
            isempty(xv) ? C_NULL : xv,
            isempty(yv) ? C_NULL : yv,
            isempty(codes) ? C_NULL : codes,
            isempty(lbl_ptrs) ? Ptr{Cstring}(C_NULL) : lbl_ptrs,
            Csize_t(n),
            _opt_cstr(color),
            Float64(marker_size),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    bifurcation!(ax::Axes, x, y, stable; color=nothing, linewidth=2.0, mark_bifurcations=true) -> Axes

Plot a bifurcation branch `(x, y)` split into solid (stable) and dashed (unstable)
segments according to boolean/integer `stable` flags, with shared transition midpoints
and optional bifurcation diamond markers.
"""
function bifurcation!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    stable::AbstractVector;
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 2.0,
    mark_bifurcations::Bool = true,
)::Axes
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    length(stable) == n ||
        throw(DimensionMismatch("x length ($n) != stable length ($(length(stable)))"))

    xv = Float64.(x)
    yv = Float64.(y)
    flags = Int32[Bool(s) ? Int32(1) : Int32(0) for s in stable]

    fig = ax.fig
    rc = GC.@preserve fig xv yv flags ccall(
        _sym(:plotato_add_bifurcation),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Int32},
            Csize_t,
            Cstring,
            Cdouble,
            Int32,
        ),
        fig,
        ax.index,
        isempty(xv) ? C_NULL : xv,
        isempty(yv) ? C_NULL : yv,
        isempty(flags) ? C_NULL : flags,
        Csize_t(n),
        _opt_cstr(color),
        Float64(linewidth),
        Int32(mark_bifurcations ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    trajectory!(ax::Axes, x, y; color=nothing, linewidth=1.6, n_arrows=3, label=nothing) -> Axes

Plot a NaN-safe phase-space trajectory `(x, y)` with `n_arrows` normalized arc-length
directional arrowheads on `ax`.
"""
function trajectory!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.6,
    n_arrows::Integer = 3,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    n_arrows >= 0 || throw(ArgumentError("n_arrows must be >= 0, got $n_arrows"))

    xv = Float64.(x)
    yv = Float64.(y)

    fig = ax.fig
    rc = GC.@preserve fig xv yv ccall(
        _sym(:plotato_add_trajectory),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cstring,
            Cdouble,
            Csize_t,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(xv) ? C_NULL : xv,
        isempty(yv) ? C_NULL : yv,
        Csize_t(n),
        _opt_cstr(color),
        Float64(linewidth),
        Csize_t(n_arrows),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    basemap!(ax::Axes, preset) -> Axes

Apply a curated cartographic basemap preset (`"physical"`, `"dark"`, `"minimal"`,
`"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) to `ax`.
"""
function basemap!(ax::Axes, preset::Union{AbstractString, Symbol})::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_basemap),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        String(preset),
    )
    _check_rc(rc)
    return ax
end

"""
    choropleth!(ax::Axes, codes, values; colormap="Viridis", vmin=NaN, vmax=NaN, missing_color=nothing) -> Axes
    choropleth!(ax::Axes, country_dict::AbstractDict; colormap="Viridis", vmin=NaN, vmax=NaN, missing_color=nothing) -> Axes

Draw a global country-level choropleth over the bundled Natural Earth 110m countries.
Accepts either parallel `(codes, values)` vectors or a dictionary mapping country
codes/names (ISO-A3, ISO-A2, canonical names, or aliases) to numeric values.
Pass `NaN` (default) for `vmin`/`vmax` to auto-scale from finite values.
"""
function choropleth!(
    ax::Axes,
    codes::AbstractVector{<:AbstractString},
    values::AbstractVector{<:Real};
    colormap::Union{Nothing, AbstractString} = "Viridis",
    vmin::Real = NaN,
    vmax::Real = NaN,
    missing_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(codes)
    length(values) == n ||
        throw(DimensionMismatch("codes length ($n) != values length ($(length(values)))"))

    code_strs = String[String(c) for c in codes]
    vals = Float64.(values)
    fig = ax.fig
    rc = GC.@preserve fig code_strs vals begin
        code_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in code_strs]
        GC.@preserve code_ptrs ccall(
            _sym(:plotato_add_country_choropleth),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Csize_t,
                Cstring,
                Cdouble,
                Cdouble,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(code_ptrs) ? Ptr{Cstring}(C_NULL) : code_ptrs,
            isempty(vals) ? C_NULL : vals,
            Csize_t(n),
            _opt_cstr(colormap),
            Float64(vmin),
            Float64(vmax),
            _opt_cstr(missing_color),
        )
    end
    _check_rc(rc)
    return ax
end

function choropleth!(
    ax::Axes,
    country_dict::AbstractDict;
    colormap::Union{Nothing, AbstractString} = "Viridis",
    vmin::Real = NaN,
    vmax::Real = NaN,
    missing_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    codes = String[String(k) for k in keys(country_dict)]
    vals = Float64[Float64(v) for v in values(country_dict)]
    return choropleth!(
        ax,
        codes,
        vals;
        colormap = colormap,
        vmin = vmin,
        vmax = vmax,
        missing_color = missing_color,
    )
end

"""
    choropleth_geojson!(ax::Axes, geojson, value_property; colormap="Viridis", vmin=NaN, vmax=NaN, missing_color=nothing) -> Axes

Parse a GeoJSON document (`FeatureCollection`, `Feature`, `Polygon`, `MultiPolygon`,
or `GeometryCollection`) and draw a choropleth keyed by `value_property`.
"""
function choropleth_geojson!(
    ax::Axes,
    geojson::AbstractString,
    value_property::Union{AbstractString, Symbol};
    colormap::Union{Nothing, AbstractString} = "Viridis",
    vmin::Real = NaN,
    vmax::Real = NaN,
    missing_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_geojson_choropleth),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Cstring, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        String(geojson),
        String(value_property),
        _opt_cstr(colormap),
        Float64(vmin),
        Float64(vmax),
        _opt_cstr(missing_color),
    )
    _check_rc(rc)
    return ax
end

"""
    great_circle!(ax::Axes, lon0, lat0, lon1, lat1; color=nothing, linewidth=1.8, n_arrows=1, label=nothing) -> Axes

Draw an antimeridian-safe spherical great-circle geodesic between `(lon0, lat0)`
and `(lon1, lat1)` on `ax`.
"""
function great_circle!(
    ax::Axes,
    lon0::Real,
    lat0::Real,
    lon1::Real,
    lat1::Real;
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.8,
    n_arrows::Integer = 1,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n_arrows >= 0 || throw(ArgumentError("n_arrows must be >= 0, got $n_arrows"))
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_great_circle),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Cdouble,
            Cdouble,
            Cdouble,
            Cdouble,
            Cstring,
            Cdouble,
            Csize_t,
            Cstring,
        ),
        fig,
        ax.index,
        Float64(lon0),
        Float64(lat0),
        Float64(lon1),
        Float64(lat1),
        _opt_cstr(color),
        Float64(linewidth),
        Csize_t(n_arrows),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    tissot!(ax::Axes, lons, lats; radius_km=500.0, color=nothing, alpha=0.35) -> Axes

Draw Tissot's indicatrix spherical circles of radius `radius_km` centered at each
`(lons[i], lats[i])` on `ax`.
"""
function tissot!(
    ax::Axes,
    lons::AbstractVector{<:Real},
    lats::AbstractVector{<:Real};
    radius_km::Real = 500.0,
    color::Union{Nothing, AbstractString} = nothing,
    alpha::Real = 0.35,
)::Axes
    n = length(lons)
    length(lats) == n ||
        throw(DimensionMismatch("lons length ($n) != lats length ($(length(lats)))"))
    lon_v = Float64.(lons)
    lat_v = Float64.(lats)
    fig = ax.fig
    rc = GC.@preserve fig lon_v lat_v ccall(
        _sym(:plotato_add_tissot),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cdouble,
            Cstring,
            Cdouble,
        ),
        fig,
        ax.index,
        isempty(lon_v) ? C_NULL : lon_v,
        isempty(lat_v) ? C_NULL : lat_v,
        Csize_t(n),
        Float64(radius_km),
        _opt_cstr(color),
        Float64(alpha),
    )
    _check_rc(rc)
    return ax
end

"""
    north_arrow!(ax::Axes; x=0.92, y=0.86, size=0.10, label="N") -> Axes

Add a crisp two-tone cartographic North arrow overlay at axes-fraction coordinates
`(x, y)` on `ax`.
"""
function north_arrow!(
    ax::Axes;
    x::Real = 0.92,
    y::Real = 0.86,
    size::Real = 0.10,
    label::Union{Nothing, AbstractString} = "N",
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_north_arrow),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        Float64(x),
        Float64(y),
        Float64(size),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    geo_scalebar!(ax::Axes; x=0.08, y=0.08, length_km=0.0, units="km") -> Axes

Add a latitude-aware alternating cartographic geodesic scalebar overlay anchored
at axes-fraction coordinates `(x, y)` on `ax`. Pass `length_km <= 0.0` (default)
to automatically choose a clean cartographic distance step.
"""
function geo_scalebar!(
    ax::Axes;
    x::Real = 0.08,
    y::Real = 0.08,
    length_km::Real = 0.0,
    units::Union{AbstractString, Symbol} = "km",
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_geo_scalebar),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        Float64(x),
        Float64(y),
        Float64(length_km),
        String(units),
    )
    _check_rc(rc)
    return ax
end

"""
    to_svg(fig::Figure) -> String

Render `fig` to publication vector SVG.
"""
function to_svg(fig::Figure)::String
    buf = GC.@preserve fig ccall(
        _sym(:plotato_render_svg),
        PlotatoBuffer,
        (Ptr{Cvoid},),
        fig,
    )
    return _take_string(buf)
end

"""
    to_png(fig::Figure; dpi=0.0) -> Vector{UInt8}

Render `fig` to RGBA8 PNG bytes at `dpi` (`0.0` uses the figure's configured DPI).
"""
function to_png(fig::Figure; dpi::Real = 0.0)::Vector{UInt8}
    buf = GC.@preserve fig ccall(
        _sym(:plotato_render_png),
        PlotatoBuffer,
        (Ptr{Cvoid}, Cdouble),
        fig,
        Float64(dpi),
    )
    return _take_bytes(buf)
end

"""
    to_png_cpu(fig::Figure; dpi=0.0) -> Vector{UInt8}

Render `fig` to RGBA8 PNG bytes via the pure-Rust CPU rasterizer at `dpi`
(`0.0` uses the figure's configured DPI), without initializing a GPU context.
"""
function to_png_cpu(fig::Figure; dpi::Real = 0.0)::Vector{UInt8}
    buf = GC.@preserve fig ccall(
        _sym(:plotato_render_png_cpu),
        PlotatoBuffer,
        (Ptr{Cvoid}, Cdouble),
        fig,
        Float64(dpi),
    )
    return _take_bytes(buf)
end

"""
    to_pdf(fig::Figure) -> Vector{UInt8}

Render `fig` to publication vector PDF bytes.
"""
function to_pdf(fig::Figure)::Vector{UInt8}
    buf = GC.@preserve fig ccall(
        _sym(:plotato_render_pdf),
        PlotatoBuffer,
        (Ptr{Cvoid},),
        fig,
    )
    return _take_bytes(buf)
end

"""
    to_html(fig::Figure) -> String

Render `fig` to a standalone interactive HTML5 document.
"""
function to_html(fig::Figure)::String
    buf = GC.@preserve fig ccall(
        _sym(:plotato_render_html),
        PlotatoBuffer,
        (Ptr{Cvoid},),
        fig,
    )
    return _take_string(buf)
end

"""
    to_embed_html(fig::Figure) -> String

Render `fig` to a self-contained, collision-free embeddable HTML fragment
(no `<!doctype html>`/`<html>`/`<body>` wrapper), ideal for Pluto.jl, IJulia,
Quarto, and multi-figure HTML reports.
"""
function to_embed_html(fig::Figure)::String
    buf = GC.@preserve fig ccall(
        _sym(:plotato_render_embed_html),
        PlotatoBuffer,
        (Ptr{Cvoid},),
        fig,
    )
    return _take_string(buf)
end

"""
    savefig(fig::Figure, path::AbstractString; dpi=0.0) -> String

Render and write `fig` to `path`, dispatching automatically on extension
(`.svg`, `.png`, `.pdf`, `.html`/`.htm`, `.json`). Returns `path`.
"""
function savefig(fig::Figure, path::AbstractString; dpi::Real = 0.0)::String
    ext = lowercase(splitext(path)[2])
    if ext == ".svg"
        write(path, to_svg(fig))
    elseif ext == ".png"
        write(path, to_png(fig; dpi = dpi))
    elseif ext == ".pdf"
        write(path, to_pdf(fig))
    elseif ext == ".html" || ext == ".htm"
        write(path, to_html(fig))
    elseif ext == ".json"
        write(path, to_json(fig))
    else
        throw(
            ArgumentError(
                "Unsupported Plotato export extension `$ext` for `$path` " *
                "(expected .svg, .png, .pdf, .html, or .json)",
            ),
        )
    end
    return String(path)
end

end # module Plotato
