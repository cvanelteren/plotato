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
    to_cvd_png,
    save_cvd_png,
    check_figure,
    simulate_cvd,
    apply_patch!,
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
const _OPT_SYM_CACHE = Dict{Symbol, Ptr{Cvoid}}()

function _jll_lib_path()::Union{String, Nothing}
    try
        if plotato_ffi_jll.is_available()
            cand = plotato_ffi_jll.get_libplotato_ffi_path()
            return (!isempty(cand) && isfile(cand)) ? cand : nothing
        end
    catch
        return nothing
    end
    return nothing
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
    jll = _jll_lib_path()
    if jll !== nothing
        push!(candidates, jll)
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
        empty!(_OPT_SYM_CACHE)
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

function _opt_sym(name::Symbol)::Ptr{Cvoid}
    lock(_LIB_LOCK) do
        return get!(_OPT_SYM_CACHE, name) do
            Libdl.dlsym_e(_ensure_loaded(), name)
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
    row = div(Int(idx) - 1, fig.ncols) + 1
    col = mod(Int(idx) - 1, fig.ncols) + 1
    return fig[row, col]
end

function Base.getindex(fig::Figure, row::Integer, col::Integer)::Axes
    (1 <= row <= fig.nrows && 1 <= col <= fig.ncols) ||
        throw(BoundsError(fig, (row, col)))
    fn = _opt_sym(:plotato_figure_axes_at_cell)
    if fn != C_NULL
        ax_id = GC.@preserve fig ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, UInt32, UInt32),
            fig,
            UInt32(row - 1),
            UInt32(col - 1),
        )
        if ax_id < 0
            error("Plotato error: $(_last_error())")
        end
        return Axes(fig, UInt32(ax_id))
    end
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
    geo_raster!(
        ax::Axes,
        data::AbstractMatrix{<:Real};
        extent=(-180.0, 180.0, -90.0, 90.0),
        colormap="Viridis",
        vmin=NaN,
        vmax=NaN,
        interp="bilinear",
        nodata=NaN,
        out_shape=(256, 512),
        alpha=1.0,
    ) -> Axes

Reproject a 2D geographic scalar raster (`nrows × ncols`, row 1 = `lat_max` north-up)
onto `ax`'s map projection (all 51 built-in projections) via native pure-Rust
inverse-projection scanlines with transparent outside-limb and nodata masking.
"""
function geo_raster!(
    ax::Axes,
    data::AbstractMatrix{<:Real};
    extent::NTuple{4, Real} = (-180.0, 180.0, -90.0, 90.0),
    colormap::Union{Nothing, AbstractString} = "Viridis",
    vmin::Real = NaN,
    vmax::Real = NaN,
    interp::AbstractString = "bilinear",
    nodata::Real = NaN,
    out_shape::NTuple{2, Integer} = (256, 512),
    alpha::Real = 1.0,
)::Axes
    nrows, ncols = size(data)
    nrows > 0 && ncols > 0 || throw(ArgumentError("geo_raster! data must be non-empty"))
    out_rows, out_cols = Int(out_shape[1]), Int(out_shape[2])
    out_rows >= 0 && out_cols >= 0 ||
        throw(ArgumentError("out_shape entries must be >= 0, got $out_shape"))

    # Convert Julia column-major matrix to row-major Vector{Float64} expected by Rust.
    row_major = Vector{Float64}(undef, nrows * ncols)
    k = 1
    @inbounds for r in 1:nrows
        for c in 1:ncols
            row_major[k] = Float64(data[r, c])
            k += 1
        end
    end

    lon_min, lon_max, lat_min, lat_max = Float64.(extent)
    fig = ax.fig
    rc = GC.@preserve fig row_major ccall(
        _sym(:plotato_add_geo_raster),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Csize_t,
            Csize_t,
            Cdouble,
            Cdouble,
            Cdouble,
            Cdouble,
            Cstring,
            Cdouble,
            Cdouble,
            Cstring,
            Cdouble,
            Csize_t,
            Csize_t,
            Cdouble,
        ),
        fig,
        ax.index,
        row_major,
        Csize_t(nrows),
        Csize_t(ncols),
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        _opt_cstr(colormap),
        Float64(vmin),
        Float64(vmax),
        String(interp),
        Float64(nodata),
        Csize_t(out_rows),
        Csize_t(out_cols),
        Float64(alpha),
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

# ---------------------------------------------------------------------------
# Geographic projections, scientific projections, chemistry & biosciences
# ---------------------------------------------------------------------------

"""
    geo_projection_names() -> Vector{String}

Return all 51 canonical built-in geographic projection names supported by [`geo!`](@ref).
"""
function geo_projection_names()::Vector{String}
    buf = ccall(_sym(:plotato_geo_projection_names), PlotatoBuffer, ())
    raw = _take_string(buf)
    return isempty(raw) ? String[] : split(raw, '\n'; keepempty = false)
end

"""
    geo!(ax::Axes, projection; center_lon=NaN, center_lat=NaN) -> Axes

Switch `ax` to one of Plotato's 51 built-in geographic projections (e.g. `"robinson"`,
`"spilhaus"`, `"healpix"`, `"natural_earth"`, `"wagner4"`, `"bonne"`, etc.).
Pass `NaN` (default) for `center_lon`/`center_lat` to use projection defaults.
"""
function geo!(
    ax::Axes,
    projection::Union{AbstractString, Symbol};
    center_lon::Real = NaN,
    center_lat::Real = NaN,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_geo),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cdouble, Cdouble),
        fig,
        ax.index,
        String(projection),
        Float64(center_lon),
        Float64(center_lat),
    )
    _check_rc(rc)
    return ax
end

"""
    stereonet_grid!(ax::Axes; kind="schmidt", grid_spacing_deg=10.0, show_cardinals=true) -> Axes

Configure an equal-area (`"schmidt"`) or equal-angle (`"wulff"`) stereonet grid on `ax`.
"""
function stereonet_grid!(
    ax::Axes;
    kind::Union{AbstractString, Symbol} = "schmidt",
    grid_spacing_deg::Real = 10.0,
    show_cardinals::Bool = true,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_stereonet_grid),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cdouble, Int32),
        fig,
        ax.index,
        String(kind),
        Float64(grid_spacing_deg),
        Int32(show_cardinals ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    stereonet_planes!(ax::Axes, strikes_deg, dips_deg; kind="schmidt", color=nothing, linewidth=1.35) -> Axes

Project geological planes `(strikes_deg, dips_deg)` onto a stereonet on `ax`.
"""
function stereonet_planes!(
    ax::Axes,
    strikes_deg::AbstractVector{<:Real},
    dips_deg::AbstractVector{<:Real};
    kind::Union{AbstractString, Symbol} = "schmidt",
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.35,
)::Axes
    n = length(strikes_deg)
    length(dips_deg) == n ||
        throw(DimensionMismatch("strikes_deg length ($n) != dips_deg length ($(length(dips_deg)))"))
    sv = Float64.(strikes_deg)
    dv = Float64.(dips_deg)
    fig = ax.fig
    rc = GC.@preserve fig sv dv ccall(
        _sym(:plotato_add_stereonet_planes),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cstring, Cstring, Cdouble),
        fig,
        ax.index,
        isempty(sv) ? C_NULL : sv,
        isempty(dv) ? C_NULL : dv,
        Csize_t(n),
        String(kind),
        _opt_cstr(color),
        Float64(linewidth),
    )
    _check_rc(rc)
    return ax
end

"""
    stereonet_poles!(ax::Axes, trends_deg, plunges_deg; kind="schmidt", color=nothing, marker_size=36.0) -> Axes

Project linear poles `(trends_deg, plunges_deg)` onto a stereonet on `ax`.
"""
function stereonet_poles!(
    ax::Axes,
    trends_deg::AbstractVector{<:Real},
    plunges_deg::AbstractVector{<:Real};
    kind::Union{AbstractString, Symbol} = "schmidt",
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 36.0,
)::Axes
    n = length(trends_deg)
    length(plunges_deg) == n ||
        throw(DimensionMismatch("trends_deg length ($n) != plunges_deg length ($(length(plunges_deg)))"))
    tv = Float64.(trends_deg)
    pv = Float64.(plunges_deg)
    fig = ax.fig
    rc = GC.@preserve fig tv pv ccall(
        _sym(:plotato_add_stereonet_poles),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cstring, Cstring, Cdouble),
        fig,
        ax.index,
        isempty(tv) ? C_NULL : tv,
        isempty(pv) ? C_NULL : pv,
        Csize_t(n),
        String(kind),
        _opt_cstr(color),
        Float64(marker_size),
    )
    _check_rc(rc)
    return ax
end

"""
    smith_grid!(ax::Axes; show_admittance=false, show_vswr_circles=false) -> Axes

Configure an RF/microwave Smith Chart grid on `ax`.
"""
function smith_grid!(
    ax::Axes;
    show_admittance::Bool = false,
    show_vswr_circles::Bool = false,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_smith_grid),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32, Int32),
        fig,
        ax.index,
        Int32(show_admittance ? 1 : 0),
        Int32(show_vswr_circles ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    smith_impedance!(ax::Axes, z_real, z_imag; z0=50.0, color=nothing, linewidth=1.8, label=nothing) -> Axes

Plot complex impedance `(z_real, z_imag)` normalized by `z0` onto a Smith Chart on `ax`.
"""
function smith_impedance!(
    ax::Axes,
    z_real::AbstractVector{<:Real},
    z_imag::AbstractVector{<:Real};
    z0::Real = 50.0,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.8,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(z_real)
    length(z_imag) == n ||
        throw(DimensionMismatch("z_real length ($n) != z_imag length ($(length(z_imag)))"))
    zr = Float64.(z_real)
    zi = Float64.(z_imag)
    fig = ax.fig
    rc = GC.@preserve fig zr zi ccall(
        _sym(:plotato_add_smith_impedance),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Cstring, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(zr) ? C_NULL : zr,
        isempty(zi) ? C_NULL : zi,
        Csize_t(n),
        Float64(z0),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    skewt_grid!(ax::Axes; p_top=100.0, p_bottom=1050.0, tmin=-40.0, tmax=50.0) -> Axes

Configure a Skew-T Log-P atmospheric sounding grid on `ax`.
"""
function skewt_grid!(
    ax::Axes;
    p_top::Real = 100.0,
    p_bottom::Real = 1050.0,
    tmin::Real = -40.0,
    tmax::Real = 50.0,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_skewt_grid),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        Float64(p_top),
        Float64(p_bottom),
        Float64(tmin),
        Float64(tmax),
    )
    _check_rc(rc)
    return ax
end

"""
    skewt_sounding!(ax::Axes, pressure_hpa, temp_c; dewpoint_c=nothing, show_parcel=false, shade_cape_cin=false) -> Axes

Plot an atmospheric Skew-T Log-P sounding `(pressure_hpa, temp_c)` (with optional `dewpoint_c`) on `ax`.
"""
function skewt_sounding!(
    ax::Axes,
    pressure_hpa::AbstractVector{<:Real},
    temp_c::AbstractVector{<:Real};
    dewpoint_c::Union{Nothing, AbstractVector{<:Real}} = nothing,
    show_parcel::Bool = false,
    shade_cape_cin::Bool = false,
)::Axes
    n = length(pressure_hpa)
    length(temp_c) == n ||
        throw(DimensionMismatch("pressure_hpa length ($n) != temp_c length ($(length(temp_c)))"))
    if dewpoint_c !== nothing && length(dewpoint_c) != n
        throw(DimensionMismatch("pressure_hpa length ($n) != dewpoint_c length ($(length(dewpoint_c)))"))
    end
    pv = Float64.(pressure_hpa)
    tv = Float64.(temp_c)
    tdv = dewpoint_c === nothing ? Float64[] : Float64.(dewpoint_c)
    fig = ax.fig
    rc = GC.@preserve fig pv tv tdv ccall(
        _sym(:plotato_add_skewt_sounding),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Int32),
        fig,
        ax.index,
        isempty(pv) ? C_NULL : pv,
        isempty(tv) ? C_NULL : tv,
        dewpoint_c === nothing ? C_NULL : (isempty(tdv) ? C_NULL : tdv),
        Csize_t(n),
        Int32(show_parcel ? 1 : 0),
        Int32(shade_cape_cin ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    poincare_grid!(ax::Axes; show_rings=true, tiling_p=0, tiling_q=0) -> Axes

Configure a Poincare hyperbolic disk grid (and optional `{p, q}` tessellation) on `ax`.
"""
function poincare_grid!(
    ax::Axes;
    show_rings::Bool = true,
    tiling_p::Integer = 0,
    tiling_q::Integer = 0,
)::Axes
    (tiling_p >= 0 && tiling_q >= 0) || throw(ArgumentError("tiling_p and tiling_q must be >= 0"))
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_poincare_grid),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32, UInt32, UInt32),
        fig,
        ax.index,
        Int32(show_rings ? 1 : 0),
        UInt32(tiling_p),
        UInt32(tiling_q),
    )
    _check_rc(rc)
    return ax
end

"""
    quaternary_frame!(ax::Axes; azim_deg=-45.0, elev_deg=20.0, labels=("A", "B", "C", "D")) -> Axes

Configure a 3D projected quaternary tetrahedron composition frame on `ax`.
"""
function quaternary_frame!(
    ax::Axes;
    azim_deg::Real = -45.0,
    elev_deg::Real = 20.0,
    labels::NTuple{4, AbstractString} = ("A", "B", "C", "D"),
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_quaternary_frame),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cstring, Cstring, Cstring, Cstring),
        fig,
        ax.index,
        Float64(azim_deg),
        Float64(elev_deg),
        String(labels[1]),
        String(labels[2]),
        String(labels[3]),
        String(labels[4]),
    )
    _check_rc(rc)
    return ax
end

"""
    quaternary_scatter!(ax::Axes, a, b, c, d; azim_deg=-45.0, elev_deg=20.0, color=nothing, marker_size=36.0, label=nothing) -> Axes

Plot depth-sorted 3D scatter points `(a, b, c, d)` inside a quaternary tetrahedron on `ax`.
"""
function quaternary_scatter!(
    ax::Axes,
    a::AbstractVector{<:Real},
    b::AbstractVector{<:Real},
    c::AbstractVector{<:Real},
    d::AbstractVector{<:Real};
    azim_deg::Real = -45.0,
    elev_deg::Real = 20.0,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 36.0,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(a)
    (length(b) == n && length(c) == n && length(d) == n) ||
        throw(DimensionMismatch("a, b, c, and d must have equal lengths"))
    va = Float64.(a)
    vb = Float64.(b)
    vc = Float64.(c)
    vd = Float64.(d)
    fig = ax.fig
    rc = GC.@preserve fig va vb vc vd ccall(
        _sym(:plotato_add_quaternary_scatter),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cdouble,
            Cdouble,
            Cstring,
            Cdouble,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(va) ? C_NULL : va,
        isempty(vb) ? C_NULL : vb,
        isempty(vc) ? C_NULL : vc,
        isempty(vd) ? C_NULL : vd,
        Csize_t(n),
        Float64(azim_deg),
        Float64(elev_deg),
        _opt_cstr(color),
        Float64(marker_size),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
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
    format_chem_formula(expr::AbstractString) -> String

Format an mhchem-like chemical formula or equation string (e.g. `"H2SO4"`,
`"Fe^3+"`, `"2 H2 + O2 -> 2 H2O"`) into Unicode typography.
"""
function format_chem_formula(expr::AbstractString)::String
    buf = ccall(
        _sym(:plotato_format_chem_formula),
        PlotatoBuffer,
        (Cstring,),
        String(expr),
    )
    return _take_string(buf)
end

"""
    nmr_spectrum!(ax::Axes, ppm, intensity; invert_x=true, auto_pick_peaks=true, color=nothing, linewidth=1.1, label=nothing) -> Axes

Plot a 1D NMR spectrum `(ppm, intensity)` on `ax`.
"""
function nmr_spectrum!(
    ax::Axes,
    ppm::AbstractVector{<:Real},
    intensity::AbstractVector{<:Real};
    invert_x::Bool = true,
    auto_pick_peaks::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.1,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(ppm)
    length(intensity) == n ||
        throw(DimensionMismatch("ppm length ($n) != intensity length ($(length(intensity)))"))
    pv = Float64.(ppm)
    yv = Float64.(intensity)
    fig = ax.fig
    rc = GC.@preserve fig pv yv ccall(
        _sym(:plotato_add_nmr_spectrum),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Int32, Cstring, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(pv) ? C_NULL : pv,
        isempty(yv) ? C_NULL : yv,
        Csize_t(n),
        Int32(invert_x ? 1 : 0),
        Int32(auto_pick_peaks ? 1 : 0),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    ir_spectrum!(ax::Axes, wavenumber_cm1, response; transmittance=true, show_bands=true, color=nothing, linewidth=1.2, label=nothing) -> Axes

Plot an infrared spectrum `(wavenumber_cm1, response)` on `ax`.
"""
function ir_spectrum!(
    ax::Axes,
    wavenumber_cm1::AbstractVector{<:Real},
    response::AbstractVector{<:Real};
    transmittance::Bool = true,
    show_bands::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.2,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(wavenumber_cm1)
    length(response) == n ||
        throw(DimensionMismatch("wavenumber_cm1 length ($n) != response length ($(length(response)))"))
    wv = Float64.(wavenumber_cm1)
    rv = Float64.(response)
    fig = ax.fig
    rc = GC.@preserve fig wv rv ccall(
        _sym(:plotato_add_ir_spectrum),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Int32, Cstring, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(wv) ? C_NULL : wv,
        isempty(rv) ? C_NULL : rv,
        Csize_t(n),
        Int32(transmittance ? 1 : 0),
        Int32(show_bands ? 1 : 0),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    cyclic_voltammetry!(ax::Axes, potential, current; iupac=true, detect_peaks=true, color=nothing, linewidth=1.8, label=nothing) -> Axes

Plot a cyclic voltammogram `(potential, current)` on `ax`.
"""
function cyclic_voltammetry!(
    ax::Axes,
    potential::AbstractVector{<:Real},
    current::AbstractVector{<:Real};
    iupac::Bool = true,
    detect_peaks::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.8,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(potential)
    length(current) == n ||
        throw(DimensionMismatch("potential length ($n) != current length ($(length(current)))"))
    pv = Float64.(potential)
    cv = Float64.(current)
    fig = ax.fig
    rc = GC.@preserve fig pv cv ccall(
        _sym(:plotato_add_cyclic_voltammetry),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Int32, Cstring, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(pv) ? C_NULL : pv,
        isempty(cv) ? C_NULL : cv,
        Csize_t(n),
        Int32(iupac ? 1 : 0),
        Int32(detect_peaks ? 1 : 0),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    nyquist!(ax::Axes, z_real, z_imag; fit_randles=false, color=nothing, marker_size=4.5, label=nothing) -> Axes

Plot an EIS Nyquist impedance curve `(z_real, z_imag)` on `ax`.
"""
function nyquist!(
    ax::Axes,
    z_real::AbstractVector{<:Real},
    z_imag::AbstractVector{<:Real};
    fit_randles::Bool = false,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 4.5,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(z_real)
    length(z_imag) == n ||
        throw(DimensionMismatch("z_real length ($n) != z_imag length ($(length(z_imag)))"))
    zr = Float64.(z_real)
    zi = Float64.(z_imag)
    fig = ax.fig
    rc = GC.@preserve fig zr zi ccall(
        _sym(:plotato_add_nyquist),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Cstring, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(zr) ? C_NULL : zr,
        isempty(zi) ? C_NULL : zi,
        Csize_t(n),
        Int32(fit_randles ? 1 : 0),
        _opt_cstr(color),
        Float64(marker_size),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    arrhenius!(ax::Axes, temperatures_k, rate_constants; log10_mode=false, show_confidence_band=true, show_celsius_top=true, color=nothing, label=nothing) -> Axes

Plot an Arrhenius kinetics regression `(temperatures_k, rate_constants)` on `ax`.
"""
function arrhenius!(
    ax::Axes,
    temperatures_k::AbstractVector{<:Real},
    rate_constants::AbstractVector{<:Real};
    log10_mode::Bool = false,
    show_confidence_band::Bool = true,
    show_celsius_top::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(temperatures_k)
    length(rate_constants) == n ||
        throw(DimensionMismatch("temperatures_k length ($n) != rate_constants length ($(length(rate_constants)))"))
    tk = Float64.(temperatures_k)
    rk = Float64.(rate_constants)
    fig = ax.fig
    rc = GC.@preserve fig tk rk ccall(
        _sym(:plotato_add_arrhenius),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Int32, Int32, Cstring, Cstring),
        fig,
        ax.index,
        isempty(tk) ? C_NULL : tk,
        isempty(rk) ? C_NULL : rk,
        Csize_t(n),
        Int32(log10_mode ? 1 : 0),
        Int32(show_confidence_band ? 1 : 0),
        Int32(show_celsius_top ? 1 : 0),
        _opt_cstr(color),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    tie_line!(ax::Axes, x_alpha, x_beta, temperature, x0; alpha_name="\\alpha", beta_name="\\beta", show_brackets=true) -> Axes

Plot a binary isothermal tie-line with lever-rule phase brackets on `ax`.
"""
function tie_line!(
    ax::Axes,
    x_alpha::Real,
    x_beta::Real,
    temperature::Real,
    x0::Real;
    alpha_name::AbstractString = "\\alpha",
    beta_name::AbstractString = "\\beta",
    show_brackets::Bool = true,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_tie_line),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble, Cstring, Cstring, Int32),
        fig,
        ax.index,
        Float64(x_alpha),
        Float64(x_beta),
        Float64(temperature),
        Float64(x0),
        String(alpha_name),
        String(beta_name),
        Int32(show_brackets ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    molecule2d!(ax::Axes, name; x=NaN, y=NaN, width=NaN, height=NaN) -> Axes

Render a built-in 2D skeletal chemical structure (`"water"`, `"benzene"`, `"caffeine"`,
or `"aspirin"`) onto `ax`. Leave `width`/`height` as `NaN` for full-axes layout.
"""
function molecule2d!(
    ax::Axes,
    name::Union{AbstractString, Symbol};
    x::Real = NaN,
    y::Real = NaN,
    width::Real = NaN,
    height::Real = NaN,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_molecule2d_preset),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        String(name),
        Float64(x),
        Float64(y),
        Float64(width),
        Float64(height),
    )
    _check_rc(rc)
    return ax
end

"""
    welch_ttest_pvalue(a, b) -> Float64

Compute two-sample Welch's t-test two-sided p-value (returns `NaN` if insufficient).
"""
function welch_ttest_pvalue(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})::Float64
    va = Float64.(a)
    vb = Float64.(b)
    p = GC.@preserve va vb ccall(
        _sym(:plotato_welch_ttest_pvalue),
        Cdouble,
        (Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
        isempty(va) ? C_NULL : va,
        Csize_t(length(va)),
        isempty(vb) ? C_NULL : vb,
        Csize_t(length(vb)),
    )
    return Float64(p)
end

"""
    mann_whitney_u_pvalue(a, b) -> Float64

Compute two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value (returns `NaN` if insufficient).
"""
function mann_whitney_u_pvalue(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})::Float64
    va = Float64.(a)
    vb = Float64.(b)
    p = GC.@preserve va vb ccall(
        _sym(:plotato_mann_whitney_u_pvalue),
        Cdouble,
        (Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
        isempty(va) ? C_NULL : va,
        Csize_t(length(va)),
        isempty(vb) ? C_NULL : vb,
        Csize_t(length(vb)),
    )
    return Float64(p)
end

"""
    stat_bracket!(ax::Axes, x1, x2; y=NaN, label=nothing, pvalue=NaN) -> Axes

Add a statistical significance bracket spanning `[x1, x2]` on `ax`.
"""
function stat_bracket!(
    ax::Axes,
    x1::Real,
    x2::Real;
    y::Real = NaN,
    label::Union{Nothing, AbstractString} = nothing,
    pvalue::Real = NaN,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_stat_bracket),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cstring, Cdouble),
        fig,
        ax.index,
        Float64(x1),
        Float64(x2),
        Float64(y),
        _opt_cstr(label),
        Float64(pvalue),
    )
    _check_rc(rc)
    return ax
end

"""
    kaplan_meier!(ax::Axes, groups; labels=nothing, show_ci=true, show_censors=true, show_median=true, show_pvalue=true) -> Axes

Plot Kaplan-Meier survival curves on `ax` for `groups`, a vector of `(times, events)` tuples.
"""
function kaplan_meier!(
    ax::Axes,
    groups::AbstractVector{<:Tuple{AbstractVector{<:Real}, AbstractVector}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    show_ci::Bool = true,
    show_censors::Bool = true,
    show_median::Bool = true,
    show_pvalue::Bool = true,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[]
    flat_t = Float64[]
    flat_e = Int32[]
    for (i, (t, e)) in enumerate(groups)
        length(t) == length(e) ||
            throw(DimensionMismatch("group $i times length ($(length(t))) != events length ($(length(e)))"))
        push!(lens, Csize_t(length(t)))
        append!(flat_t, Float64.(t))
        for ev in e
            push!(flat_e, Int32(Bool(ev) ? 1 : 0))
        end
    end
    fig = ax.fig
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    rc = GC.@preserve fig flat_t flat_e lens lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_kaplan_meier),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Int32},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Int32,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat_t) ? C_NULL : flat_t,
            isempty(flat_e) ? C_NULL : flat_e,
            isempty(lens) ? C_NULL : lens,
            lbl_ptrs,
            Csize_t(n_groups),
            Int32(show_ci ? 1 : 0),
            Int32(show_censors ? 1 : 0),
            Int32(show_median ? 1 : 0),
            Int32(show_pvalue ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    dose_response!(ax::Axes, curves; labels=nothing, show_ic50=true, show_replicates=true) -> Axes

Fit and plot 4-parameter logistic (4PL) Hill dose-response curves on `ax` for `curves`,
a vector of `(doses, responses)` tuples.
"""
function dose_response!(
    ax::Axes,
    curves::AbstractVector{<:Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    show_ic50::Bool = true,
    show_replicates::Bool = true,
)::Axes
    n_groups = length(curves)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of curves ($n_groups)"))
    end
    lens = Csize_t[]
    flat_d = Float64[]
    flat_r = Float64[]
    for (i, (d, r)) in enumerate(curves)
        length(d) == length(r) ||
            throw(DimensionMismatch("curve $i doses length ($(length(d))) != responses length ($(length(r)))"))
        push!(lens, Csize_t(length(d)))
        append!(flat_d, Float64.(d))
        append!(flat_r, Float64.(r))
    end
    fig = ax.fig
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    rc = GC.@preserve fig flat_d flat_r lens lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_dose_response),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat_d) ? C_NULL : flat_d,
            isempty(flat_r) ? C_NULL : flat_r,
            isempty(lens) ? C_NULL : lens,
            lbl_ptrs,
            Csize_t(n_groups),
            Int32(show_ic50 ? 1 : 0),
            Int32(show_replicates ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    manhattan!(ax::Axes, chroms, positions, pvalues; genome_wide_p=5e-8, suggestive_p=1e-5) -> Axes

Plot a GWAS Manhattan plot (`-log10(p)` across chromosomes) on `ax`.
"""
function manhattan!(
    ax::Axes,
    chroms::AbstractVector{<:AbstractString},
    positions::AbstractVector{<:Real},
    pvalues::AbstractVector{<:Real};
    genome_wide_p::Real = 5e-8,
    suggestive_p::Real = 1e-5,
)::Axes
    n = length(chroms)
    (length(positions) == n && length(pvalues) == n) ||
        throw(DimensionMismatch("chroms, positions, and pvalues must have equal lengths"))
    chr_strs = String[String(c) for c in chroms]
    pos_v = Float64.(positions)
    p_v = Float64.(pvalues)
    fig = ax.fig
    rc = GC.@preserve fig chr_strs pos_v p_v begin
        chr_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in chr_strs]
        GC.@preserve chr_ptrs ccall(
            _sym(:plotato_add_manhattan),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Cdouble),
            fig,
            ax.index,
            isempty(chr_ptrs) ? Ptr{Cstring}(C_NULL) : chr_ptrs,
            isempty(pos_v) ? C_NULL : pos_v,
            isempty(p_v) ? C_NULL : p_v,
            Csize_t(n),
            Float64(genome_wide_p),
            Float64(suggestive_p),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    phylo_tree!(ax::Axes, newick; layout="rectangular", use_branch_lengths=true, show_support=true) -> Axes

Parse a Newick string and render a phylogenetic tree (`"rectangular"`, `"slanted"`, or
`"circular"`) on `ax`.
"""
function phylo_tree!(
    ax::Axes,
    newick::AbstractString;
    layout::Union{AbstractString, Symbol} = "rectangular",
    use_branch_lengths::Bool = true,
    show_support::Bool = true,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_phylo_tree),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Int32, Int32),
        fig,
        ax.index,
        String(newick),
        String(layout),
        Int32(use_branch_lengths ? 1 : 0),
        Int32(show_support ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    seqlogo!(ax::Axes, pwm::AbstractMatrix{<:Real}; alphabet="dna", sample_size=0) -> Axes

Plot a Shannon sequence logo on `ax` from an `(n_positions, K)` position weight matrix.
"""
function seqlogo!(
    ax::Axes,
    pwm::AbstractMatrix{<:Real};
    alphabet::Union{AbstractString, Symbol} = "dna",
    sample_size::Integer = 0,
)::Axes
    sample_size >= 0 || throw(ArgumentError("sample_size must be >= 0, got $sample_size"))
    n_pos = size(pwm, 1)
    # Convert Julia column-major (n_pos, K) matrix to row-major flat Vector{Float64}.
    flat = Float64.(vec(permutedims(pwm)))
    fig = ax.fig
    rc = GC.@preserve fig flat ccall(
        _sym(:plotato_add_seqlogo),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Cstring, Csize_t),
        fig,
        ax.index,
        isempty(flat) ? C_NULL : flat,
        Csize_t(n_pos),
        String(alphabet),
        Csize_t(sample_size),
    )
    _check_rc(rc)
    return ax
end

# ---------------------------------------------------------------------------
# Zero-dependency JSON serializer for rich nested scientific plot specs
# ---------------------------------------------------------------------------

function _write_json(io::IO, ::Nothing)
    print(io, "null")
end

function _write_json(io::IO, ::Missing)
    print(io, "null")
end

function _write_json(io::IO, x::Bool)
    print(io, x ? "true" : "false")
end

function _write_json(io::IO, x::Integer)
    print(io, x)
end

function _write_json(io::IO, x::Real)
    f = Float64(x)
    isfinite(f) || throw(ArgumentError("JSON payload requires finite numbers, got $x"))
    print(io, f)
end

function _write_json_string(io::IO, s::AbstractString)
    print(io, '"')
    for ch in s
        if ch == '"'
            print(io, "\\\"")
        elseif ch == '\\'
            print(io, "\\\\")
        elseif ch == '\b'
            print(io, "\\b")
        elseif ch == '\f'
            print(io, "\\f")
        elseif ch == '\n'
            print(io, "\\n")
        elseif ch == '\r'
            print(io, "\\r")
        elseif ch == '\t'
            print(io, "\\t")
        elseif codepoint(ch) < 0x20
            print(io, "\\u", lpad(string(Int(codepoint(ch)); base = 16), 4, '0'))
        else
            print(io, ch)
        end
    end
    print(io, '"')
end

_write_json(io::IO, s::AbstractString) = _write_json_string(io, s)
_write_json(io::IO, s::Symbol) = _write_json_string(io, String(s))

function _write_json(io::IO, arr::Union{AbstractVector, Tuple})
    print(io, '[')
    first = true
    for item in arr
        first || print(io, ',')
        first = false
        _write_json(io, item)
    end
    print(io, ']')
end

function _write_json(io::IO, d::AbstractDict)
    print(io, '{')
    first = true
    for (k, v) in d
        first || print(io, ',')
        first = false
        _write_json_string(io, string(k))
        print(io, ':')
        _write_json(io, v)
    end
    print(io, '}')
end

function _write_json(io::IO, nt::NamedTuple)
    print(io, '{')
    first = true
    for k in keys(nt)
        first || print(io, ',')
        first = false
        _write_json_string(io, String(k))
        print(io, ':')
        _write_json(io, getfield(nt, k))
    end
    print(io, '}')
end

function _to_json(val)::String
    io = IOBuffer()
    _write_json(io, val)
    return String(take!(io))
end

# ---------------------------------------------------------------------------
# Scientific Projections (remaining 5)
# ---------------------------------------------------------------------------

"""
    stereonet_small_circle!(ax::Axes, trend_deg, plunge_deg, half_angle_deg; kind="schmidt", color=nothing, linewidth=1.2) -> Axes

Project a stereonet small circle around `(trend_deg, plunge_deg)` with half-angle `half_angle_deg` on `ax`.
"""
function stereonet_small_circle!(
    ax::Axes,
    trend_deg::Real,
    plunge_deg::Real,
    half_angle_deg::Real;
    kind::Union{AbstractString, Symbol} = "schmidt",
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.2,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_stereonet_small_circle),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cstring, Cstring, Cdouble),
        fig,
        ax.index,
        Float64(trend_deg),
        Float64(plunge_deg),
        Float64(half_angle_deg),
        String(kind),
        _opt_cstr(color),
        Float64(linewidth),
    )
    _check_rc(rc)
    return ax
end

function _ipf_triangle_impl(
    ax::Axes,
    flat::Vector{Float64},
    n::Int;
    kind::Union{AbstractString, Symbol} = "wulff",
    show_grid::Bool = true,
    color_by_ipf::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 38.0,
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    if labels !== nothing && length(labels) != n
        throw(DimensionMismatch("labels length ($(length(labels))) != number of directions ($n)"))
    end
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    fig = ax.fig
    rc = GC.@preserve fig flat lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_ipf_triangle),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Cstring, Int32, Int32, Cstring, Cdouble, Ptr{Cstring}),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            Csize_t(n),
            String(kind),
            Int32(show_grid ? 1 : 0),
            Int32(color_by_ipf ? 1 : 0),
            _opt_cstr(color),
            Float64(marker_size),
            lbl_ptrs,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    ipf_triangle!(ax::Axes, directions; kind="wulff", show_grid=true, color_by_ipf=true, color=nothing, marker_size=38.0, labels=nothing) -> Axes

Draw a cubic EBSD Inverse Pole Figure (IPF) standard triangle `[001]-[101]-[111]` on `ax`.
`directions` may be an `n × 3` matrix or a vector of 3-element `(h, k, l)` tuples/vectors.
"""
function ipf_triangle!(
    ax::Axes,
    directions::AbstractMatrix{<:Real};
    kind::Union{AbstractString, Symbol} = "wulff",
    show_grid::Bool = true,
    color_by_ipf::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 38.0,
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    size(directions, 2) == 3 ||
        throw(DimensionMismatch("directions matrix must have 3 columns, got $(size(directions))"))
    n = size(directions, 1)
    flat = Float64.(vec(permutedims(directions)))
    return _ipf_triangle_impl(
        ax,
        flat,
        n;
        kind = kind,
        show_grid = show_grid,
        color_by_ipf = color_by_ipf,
        color = color,
        marker_size = marker_size,
        labels = labels,
    )
end

function ipf_triangle!(
    ax::Axes,
    directions::AbstractVector;
    kind::Union{AbstractString, Symbol} = "wulff",
    show_grid::Bool = true,
    color_by_ipf::Bool = true,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 38.0,
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    n = length(directions)
    flat = Vector{Float64}(undef, 3 * n)
    for (i, d) in enumerate(directions)
        length(d) == 3 || throw(DimensionMismatch("direction $i must have 3 components, got $(length(d))"))
        base = 3 * (i - 1)
        flat[base + 1] = Float64(d[1])
        flat[base + 2] = Float64(d[2])
        flat[base + 3] = Float64(d[3])
    end
    return _ipf_triangle_impl(
        ax,
        flat,
        n;
        kind = kind,
        show_grid = show_grid,
        color_by_ipf = color_by_ipf,
        color = color,
        marker_size = marker_size,
        labels = labels,
    )
end

function _poincare_geodesics_impl(
    ax::Axes,
    flat::Vector{Float64},
    n_edges::Int;
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.2,
    alpha::Real = 0.82,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig flat ccall(
        _sym(:plotato_add_poincare_geodesics),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Cstring, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(flat) ? C_NULL : flat,
        Csize_t(n_edges),
        _opt_cstr(color),
        Float64(linewidth),
        Float64(alpha),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    poincare_geodesics!(ax::Axes, edges; color=nothing, linewidth=1.2, alpha=0.82, label=nothing) -> Axes

Plot hyperbolic geodesic arcs in the Poincare unit disk on `ax`.
`edges` may be a vector of `((x0, y0), (x1, y1))` endpoint pairs, 4-element tuples/vectors,
or an `n × 4` matrix `[x0 y0 x1 y1]`.
"""
function poincare_geodesics!(
    ax::Axes,
    edges::AbstractMatrix{<:Real};
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.2,
    alpha::Real = 0.82,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    size(edges, 2) == 4 ||
        throw(DimensionMismatch("edges matrix must have 4 columns [x0, y0, x1, y1], got $(size(edges))"))
    flat = Float64.(vec(permutedims(edges)))
    return _poincare_geodesics_impl(
        ax,
        flat,
        size(edges, 1);
        color = color,
        linewidth = linewidth,
        alpha = alpha,
        label = label,
    )
end

function poincare_geodesics!(
    ax::Axes,
    edges::AbstractVector;
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.2,
    alpha::Real = 0.82,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(edges)
    flat = Vector{Float64}(undef, 4 * n)
    for (i, e) in enumerate(edges)
        base = 4 * (i - 1)
        if length(e) == 2 && !(e[1] isa Real)
            p1, p2 = e[1], e[2]
            (length(p1) == 2 && length(p2) == 2) ||
                throw(DimensionMismatch("edge $i endpoints must be 2D points"))
            flat[base + 1] = Float64(p1[1])
            flat[base + 2] = Float64(p1[2])
            flat[base + 3] = Float64(p2[1])
            flat[base + 4] = Float64(p2[2])
        elseif length(e) == 4
            flat[base + 1] = Float64(e[1])
            flat[base + 2] = Float64(e[2])
            flat[base + 3] = Float64(e[3])
            flat[base + 4] = Float64(e[4])
        else
            throw(DimensionMismatch("edge $i must be ((x0,y0),(x1,y1)) or 4-element (x0,y0,x1,y1)"))
        end
    end
    return _poincare_geodesics_impl(
        ax,
        flat,
        n;
        color = color,
        linewidth = linewidth,
        alpha = alpha,
        label = label,
    )
end

"""
    poincare_nodes!(ax::Axes, x, y; labels=nothing, color=nothing, marker_size=42.0, scale_by_conformal=false, label=nothing) -> Axes
    poincare_nodes!(ax::Axes, nodes::AbstractMatrix; ...) -> Axes

Plot nodes and optional labels in the Poincare unit disk on `ax`.
"""
function poincare_nodes!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 42.0,
    scale_by_conformal::Bool = false,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    if labels !== nothing && length(labels) != n
        throw(DimensionMismatch("labels length ($(length(labels))) != node count ($n)"))
    end
    vx = Float64.(x)
    vy = Float64.(y)
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    fig = ax.fig
    rc = GC.@preserve fig vx vy lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_poincare_nodes),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Ptr{Cstring}, Cstring, Cdouble, Int32, Cstring),
            fig,
            ax.index,
            isempty(vx) ? C_NULL : vx,
            isempty(vy) ? C_NULL : vy,
            Csize_t(n),
            lbl_ptrs,
            _opt_cstr(color),
            Float64(marker_size),
            Int32(scale_by_conformal ? 1 : 0),
            _opt_cstr(label),
        )
    end
    _check_rc(rc)
    return ax
end

function poincare_nodes!(
    ax::Axes,
    nodes::AbstractMatrix{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    marker_size::Real = 42.0,
    scale_by_conformal::Bool = false,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    size(nodes, 2) == 2 ||
        throw(DimensionMismatch("nodes matrix must have 2 columns, got $(size(nodes))"))
    return poincare_nodes!(
        ax,
        view(nodes, :, 1),
        view(nodes, :, 2);
        labels = labels,
        color = color,
        marker_size = marker_size,
        scale_by_conformal = scale_by_conformal,
        label = label,
    )
end

"""
    quaternary_line!(ax::Axes, a, b, c, d; azim_deg=-45.0, elev_deg=20.0, color=nothing, linewidth=1.5, label=nothing) -> Axes

Plot a projected 3D path `(a, b, c, d)` inside a quaternary composition tetrahedron on `ax`.
"""
function quaternary_line!(
    ax::Axes,
    a::AbstractVector{<:Real},
    b::AbstractVector{<:Real},
    c::AbstractVector{<:Real},
    d::AbstractVector{<:Real};
    azim_deg::Real = -45.0,
    elev_deg::Real = 20.0,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.5,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(a)
    (length(b) == n && length(c) == n && length(d) == n) ||
        throw(DimensionMismatch("a, b, c, and d must have equal lengths"))
    va = Float64.(a)
    vb = Float64.(b)
    vc = Float64.(c)
    vd = Float64.(d)
    fig = ax.fig
    rc = GC.@preserve fig va vb vc vd ccall(
        _sym(:plotato_add_quaternary_line),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cdouble,
            Cdouble,
            Cstring,
            Cdouble,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(va) ? C_NULL : va,
        isempty(vb) ? C_NULL : vb,
        isempty(vc) ? C_NULL : vc,
        isempty(vd) ? C_NULL : vd,
        Csize_t(n),
        Float64(azim_deg),
        Float64(elev_deg),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

# ---------------------------------------------------------------------------
# Chemistry & Spectroscopy (remaining 4)
# ---------------------------------------------------------------------------

function _normalize_energy_state(s)
    if s isa Tuple && length(s) == 2 && s[1] isa AbstractString && s[2] isa Real
        return Dict{String, Any}("label" => String(s[1]), "energy" => Float64(s[2]))
    end
    return s
end

"""
    energy_diagram!(ax::Axes, pathways; brackets=nothing, connector_style="dashed", level_width=0.42, show_values=true, show_labels=true, show_zero_line=false, show_legend=true, units="kcal/mol", energy_label=nothing, energy_symbol=nothing) -> Axes

Plot a reaction coordinate / Jablonski energy-level diagram on `ax`.

`pathways` may be either:
- a vector of pathway NamedTuples/Dicts with `:states` (and optional `:name`, `:color`, `:linestyle`), or
- a single pathway's vector of states (NamedTuples/Dicts with `:label` & `:energy`, or `(label, energy)` tuples).
"""
function energy_diagram!(
    ax::Axes,
    pathways::AbstractVector;
    brackets::Union{Nothing, AbstractVector} = nothing,
    connector_style::Union{AbstractString, Symbol} = "dashed",
    level_width::Real = 0.42,
    show_values::Bool = true,
    show_labels::Bool = true,
    show_zero_line::Bool = false,
    show_legend::Bool = true,
    units::Union{Nothing, AbstractString} = "kcal/mol",
    energy_label::Union{Nothing, AbstractString} = nothing,
    energy_symbol::Union{Nothing, AbstractString} = nothing,
)::Axes
    spec = Dict{String, Any}(
        "connector_style" => String(connector_style),
        "level_width" => Float64(level_width),
        "show_values" => show_values,
        "show_labels" => show_labels,
        "show_zero_line" => show_zero_line,
        "show_legend" => show_legend,
        "units" => units === nothing ? nothing : String(units),
    )
    if energy_label !== nothing
        spec["energy_label"] = String(energy_label)
    end
    if energy_symbol !== nothing
        spec["energy_symbol"] = String(energy_symbol)
    end
    if brackets !== nothing
        spec["brackets"] = brackets
    end
    is_pathway_list = !isempty(pathways) && (
        (pathways[1] isa AbstractDict && (haskey(pathways[1], "states") || haskey(pathways[1], :states))) ||
        (pathways[1] isa NamedTuple && haskey(pathways[1], :states))
    )
    if is_pathway_list
        spec["pathways"] = pathways
    else
        spec["states"] = [_normalize_energy_state(s) for s in pathways]
    end
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_energy_diagram),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    ms_mirror!(ax::Axes, query_mz, query_int, ref_mz, ref_int; mz_tolerance=0.02, show_cosine_badge=true, show_peak_labels=true, query_label=nothing, ref_label=nothing) -> Axes

Plot a head-to-tail mass-spectrometry mirror plot with cosine similarity on `ax`.
"""
function ms_mirror!(
    ax::Axes,
    query_mz::AbstractVector{<:Real},
    query_int::AbstractVector{<:Real},
    ref_mz::AbstractVector{<:Real},
    ref_int::AbstractVector{<:Real};
    mz_tolerance::Real = 0.02,
    show_cosine_badge::Bool = true,
    show_peak_labels::Bool = true,
    query_label::Union{Nothing, AbstractString} = nothing,
    ref_label::Union{Nothing, AbstractString} = nothing,
)::Axes
    nq = length(query_mz)
    nr = length(ref_mz)
    length(query_int) == nq ||
        throw(DimensionMismatch("query_mz length ($nq) != query_int length ($(length(query_int)))"))
    length(ref_int) == nr ||
        throw(DimensionMismatch("ref_mz length ($nr) != ref_int length ($(length(ref_int)))"))
    qmz = Float64.(query_mz)
    qi = Float64.(query_int)
    rmz = Float64.(ref_mz)
    ri = Float64.(ref_int)
    fig = ax.fig
    rc = GC.@preserve fig qmz qi rmz ri ccall(
        _sym(:plotato_add_ms_mirror),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cdouble,
            Int32,
            Int32,
            Cstring,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(qmz) ? C_NULL : qmz,
        isempty(qi) ? C_NULL : qi,
        Csize_t(nq),
        isempty(rmz) ? C_NULL : rmz,
        isempty(ri) ? C_NULL : ri,
        Csize_t(nr),
        Float64(mz_tolerance),
        Int32(show_cosine_badge ? 1 : 0),
        Int32(show_peak_labels ? 1 : 0),
        _opt_cstr(query_label),
        _opt_cstr(ref_label),
    )
    _check_rc(rc)
    return ax
end

"""
    bode_magnitude!(ax::Axes, frequencies, z_real, z_imag; color=nothing, linewidth=1.6, label=nothing) -> Axes

Plot EIS Bode magnitude (`|Z|` vs frequency) on `ax`.
"""
function bode_magnitude!(
    ax::Axes,
    frequencies::AbstractVector{<:Real},
    z_real::AbstractVector{<:Real},
    z_imag::AbstractVector{<:Real};
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.6,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(frequencies)
    (length(z_real) == n && length(z_imag) == n) ||
        throw(DimensionMismatch("frequencies, z_real, and z_imag must have equal lengths"))
    fv = Float64.(frequencies)
    zr = Float64.(z_real)
    zi = Float64.(z_imag)
    fig = ax.fig
    rc = GC.@preserve fig fv zr zi ccall(
        _sym(:plotato_add_bode_magnitude),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cstring, Cdouble, Cstring),
        fig,
        ax.index,
        isempty(fv) ? C_NULL : fv,
        isempty(zr) ? C_NULL : zr,
        isempty(zi) ? C_NULL : zi,
        Csize_t(n),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    bode_phase!(ax::Axes, frequencies, z_real, z_imag; negate_phase=true, show_45deg_line=false, color=nothing, linewidth=1.6, label=nothing) -> Axes

Plot EIS Bode phase angle (`phase` vs frequency) on `ax`.
"""
function bode_phase!(
    ax::Axes,
    frequencies::AbstractVector{<:Real},
    z_real::AbstractVector{<:Real},
    z_imag::AbstractVector{<:Real};
    negate_phase::Bool = true,
    show_45deg_line::Bool = false,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.6,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(frequencies)
    (length(z_real) == n && length(z_imag) == n) ||
        throw(DimensionMismatch("frequencies, z_real, and z_imag must have equal lengths"))
    fv = Float64.(frequencies)
    zr = Float64.(z_real)
    zi = Float64.(z_imag)
    fig = ax.fig
    rc = GC.@preserve fig fv zr zi ccall(
        _sym(:plotato_add_bode_phase),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Int32,
            Int32,
            Cstring,
            Cdouble,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(fv) ? C_NULL : fv,
        isempty(zr) ? C_NULL : zr,
        isempty(zi) ? C_NULL : zi,
        Csize_t(n),
        Int32(negate_phase ? 1 : 0),
        Int32(show_45deg_line ? 1 : 0),
        _opt_cstr(color),
        Float64(linewidth),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    bode!(ax_mag::Axes, ax_phase::Axes, frequencies, z_real, z_imag; negate_phase=true, show_45deg_line=false, color=nothing, linewidth=1.6, label=nothing) -> Tuple{Axes, Axes}

Convenience helper plotting both Bode magnitude (on `ax_mag`) and Bode phase (on `ax_phase`).
"""
function bode!(
    ax_mag::Axes,
    ax_phase::Axes,
    frequencies::AbstractVector{<:Real},
    z_real::AbstractVector{<:Real},
    z_imag::AbstractVector{<:Real};
    negate_phase::Bool = true,
    show_45deg_line::Bool = false,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.6,
    label::Union{Nothing, AbstractString} = nothing,
)::Tuple{Axes, Axes}
    bode_magnitude!(ax_mag, frequencies, z_real, z_imag; color = color, linewidth = linewidth, label = label)
    bode_phase!(
        ax_phase,
        frequencies,
        z_real,
        z_imag;
        negate_phase = negate_phase,
        show_45deg_line = show_45deg_line,
        color = color,
        linewidth = linewidth,
        label = label,
    )
    return (ax_mag, ax_phase)
end

# ---------------------------------------------------------------------------
# Biosciences & Clinical (remaining 12+)
# ---------------------------------------------------------------------------

"""
    hierarchical_cluster(data::AbstractMatrix{<:Real}; metric="euclidean", method="ward") -> Vector{Int}

Cluster the rows of `data` and return the 1-based leaf permutation order.
"""
function hierarchical_cluster(
    data::AbstractMatrix{<:Real};
    metric::Union{AbstractString, Symbol} = "euclidean",
    method::Union{AbstractString, Symbol} = "ward",
)::Vector{Int}
    nrows, ncols = size(data)
    flat = Float64.(vec(permutedims(data)))
    order_raw = Vector{Csize_t}(undef, nrows)
    rc = GC.@preserve flat order_raw ccall(
        _sym(:plotato_hierarchical_cluster_order),
        Int32,
        (Ptr{Cdouble}, Csize_t, Csize_t, Cstring, Cstring, Ptr{Csize_t}),
        isempty(flat) ? C_NULL : flat,
        Csize_t(nrows),
        Csize_t(ncols),
        String(metric),
        String(method),
        order_raw,
    )
    _check_rc(rc)
    return Int[Int(i) + 1 for i in order_raw]
end

"""
    dendrogram!(ax::Axes, data::AbstractMatrix{<:Real}; metric="euclidean", method="ward", orientation="top", color=nothing, linewidth=1.0) -> Axes

Cluster the rows of `data` and render a hierarchical clustering dendrogram on `ax`.
"""
function dendrogram!(
    ax::Axes,
    data::AbstractMatrix{<:Real};
    metric::Union{AbstractString, Symbol} = "euclidean",
    method::Union{AbstractString, Symbol} = "ward",
    orientation::Union{AbstractString, Symbol} = "top",
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.0,
)::Axes
    nrows, ncols = size(data)
    flat = Float64.(vec(permutedims(data)))
    fig = ax.fig
    rc = GC.@preserve fig flat ccall(
        _sym(:plotato_add_dendrogram),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Csize_t,
            Csize_t,
            Cstring,
            Cstring,
            Cstring,
            Cstring,
            Cdouble,
            Ptr{Csize_t},
        ),
        fig,
        ax.index,
        isempty(flat) ? C_NULL : flat,
        Csize_t(nrows),
        Csize_t(ncols),
        String(metric),
        String(method),
        String(orientation),
        _opt_cstr(color),
        Float64(linewidth),
        Ptr{Csize_t}(C_NULL),
    )
    _check_rc(rc)
    return ax
end

"""
    clustermap(data::AbstractMatrix{<:Real}; metric="euclidean", method="ward", cmap="Viridis", figsize=(7.0, 6.5), dpi=150.0, title=nothing, colorbar_label=nothing) -> Tuple{Figure, Matrix{Axes}, Vector{Int}, Vector{Int}}

Build a hierarchically clustered heatmap figure with top column dendrogram, left row
dendrogram, reordered heatmap, and colorbar. Returns `(fig, axs, row_order, col_order)`.
"""
function clustermap(
    data::AbstractMatrix{<:Real};
    metric::Union{AbstractString, Symbol} = "euclidean",
    method::Union{AbstractString, Symbol} = "ward",
    cmap::AbstractString = "Viridis",
    figsize = (7.0, 6.5),
    dpi::Real = 150.0,
    title::Union{Nothing, AbstractString} = nothing,
    colorbar_label::Union{Nothing, AbstractString} = nothing,
)
    row_order = hierarchical_cluster(data; metric = metric, method = method)
    col_order = hierarchical_cluster(permutedims(data); metric = metric, method = method)
    fig, axs = subplots(2, 2; figsize = figsize, dpi = dpi)
    dendrogram!(axs[1, 2], permutedims(data); metric = metric, method = method, orientation = "top")
    dendrogram!(axs[2, 1], data; metric = metric, method = method, orientation = "left")
    heatmap!(axs[2, 2], data[row_order, col_order]; cmap = String(cmap))
    series_colorbar!(axs[2, 2]; label = colorbar_label)
    if title !== nothing
        suptitle!(fig, String(title))
    end
    return (fig, axs, row_order, col_order)
end

function _risk_table_impl(
    ax::Axes,
    group_names::AbstractVector{<:AbstractString},
    eval_times::AbstractVector{<:Real},
    flat_counts::Vector{Csize_t},
    colors::Union{Nothing, AbstractVector{<:AbstractString}},
)::Axes
    ng = length(group_names)
    nt = length(eval_times)
    if colors !== nothing && length(colors) != ng
        throw(DimensionMismatch("colors length ($(length(colors))) != number of groups ($ng)"))
    end
    g_strs = String[String(s) for s in group_names]
    t_v = Float64.(eval_times)
    c_strs = colors === nothing ? String[] : String[String(s) for s in colors]
    fig = ax.fig
    rc = GC.@preserve fig g_strs t_v flat_counts c_strs begin
        g_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in g_strs]
        c_ptrs = colors === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in c_strs]
        GC.@preserve g_ptrs c_ptrs ccall(
            _sym(:plotato_add_risk_table),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Csize_t}, Ptr{Cstring}),
            fig,
            ax.index,
            isempty(g_ptrs) ? Ptr{Cstring}(C_NULL) : g_ptrs,
            Csize_t(ng),
            isempty(t_v) ? C_NULL : t_v,
            Csize_t(nt),
            isempty(flat_counts) ? C_NULL : flat_counts,
            c_ptrs,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    risk_table!(ax::Axes, group_names, eval_times, counts; colors=nothing) -> Axes

Populate a number-at-risk table aligned to `eval_times` on `ax`.
`counts` may be an `(n_groups × n_times)` integer matrix or a vector of per-group count vectors.
"""
function risk_table!(
    ax::Axes,
    group_names::AbstractVector{<:AbstractString},
    eval_times::AbstractVector{<:Real},
    counts::AbstractMatrix{<:Integer};
    colors::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    ng, nt = size(counts)
    (ng == length(group_names) && nt == length(eval_times)) ||
        throw(DimensionMismatch("counts size ($(ng), $(nt)) must match ($(length(group_names)), $(length(eval_times)))"))
    flat = Csize_t.(vec(permutedims(counts)))
    return _risk_table_impl(ax, group_names, eval_times, flat, colors)
end

function risk_table!(
    ax::Axes,
    group_names::AbstractVector{<:AbstractString},
    eval_times::AbstractVector{<:Real},
    counts::AbstractVector{<:AbstractVector{<:Integer}};
    colors::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    ng = length(group_names)
    nt = length(eval_times)
    length(counts) == ng ||
        throw(DimensionMismatch("counts length ($(length(counts))) != number of groups ($ng)"))
    flat = Csize_t[]
    sizehint!(flat, ng * nt)
    for (i, row) in enumerate(counts)
        length(row) == nt ||
            throw(DimensionMismatch("counts row $i length ($(length(row))) != eval_times length ($nt)"))
        for v in row
            push!(flat, Csize_t(v))
        end
    end
    return _risk_table_impl(ax, group_names, eval_times, flat, colors)
end

"""
    miami!(ax::Axes, chroms_top, pos_top, p_top, chroms_bottom, pos_bottom, p_bottom; labels_top=nothing, labels_bottom=nothing, genome_wide_p=5e-8, suggestive_p=1e-5, top_label=nothing, bottom_label=nothing) -> Axes

Plot a mirrored two-trait GWAS Miami plot on `ax`.
"""
function miami!(
    ax::Axes,
    chroms_top::AbstractVector{<:AbstractString},
    pos_top::AbstractVector{<:Real},
    p_top::AbstractVector{<:Real},
    chroms_bottom::AbstractVector{<:AbstractString},
    pos_bottom::AbstractVector{<:Real},
    p_bottom::AbstractVector{<:Real};
    labels_top::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    labels_bottom::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    genome_wide_p::Real = 5e-8,
    suggestive_p::Real = 1e-5,
    top_label::Union{Nothing, AbstractString} = nothing,
    bottom_label::Union{Nothing, AbstractString} = nothing,
)::Axes
    nt = length(chroms_top)
    nb = length(chroms_bottom)
    (length(pos_top) == nt && length(p_top) == nt) ||
        throw(DimensionMismatch("top chroms, positions, and pvalues must have equal lengths"))
    (length(pos_bottom) == nb && length(p_bottom) == nb) ||
        throw(DimensionMismatch("bottom chroms, positions, and pvalues must have equal lengths"))
    if labels_top !== nothing && length(labels_top) != nt
        throw(DimensionMismatch("labels_top length must match top length ($nt)"))
    end
    if labels_bottom !== nothing && length(labels_bottom) != nb
        throw(DimensionMismatch("labels_bottom length must match bottom length ($nb)"))
    end
    ct_strs = String[String(c) for c in chroms_top]
    cb_strs = String[String(c) for c in chroms_bottom]
    lt_strs = labels_top === nothing ? String[] : String[String(s) for s in labels_top]
    lb_strs = labels_bottom === nothing ? String[] : String[String(s) for s in labels_bottom]
    pt_v = Float64.(pos_top)
    pvt_v = Float64.(p_top)
    pb_v = Float64.(pos_bottom)
    pvb_v = Float64.(p_bottom)
    fig = ax.fig
    rc = GC.@preserve fig ct_strs cb_strs lt_strs lb_strs pt_v pvt_v pb_v pvb_v begin
        ct_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in ct_strs]
        cb_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in cb_strs]
        lt_ptrs = labels_top === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lt_strs]
        lb_ptrs = labels_bottom === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lb_strs]
        GC.@preserve ct_ptrs cb_ptrs lt_ptrs lb_ptrs ccall(
            _sym(:plotato_add_miami),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cstring},
                Csize_t,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cstring},
                Csize_t,
                Cdouble,
                Cdouble,
                Cstring,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(ct_ptrs) ? Ptr{Cstring}(C_NULL) : ct_ptrs,
            isempty(pt_v) ? C_NULL : pt_v,
            isempty(pvt_v) ? C_NULL : pvt_v,
            lt_ptrs,
            Csize_t(nt),
            isempty(cb_ptrs) ? Ptr{Cstring}(C_NULL) : cb_ptrs,
            isempty(pb_v) ? C_NULL : pb_v,
            isempty(pvb_v) ? C_NULL : pvb_v,
            lb_ptrs,
            Csize_t(nb),
            Float64(genome_wide_p),
            Float64(suggestive_p),
            _opt_cstr(top_label),
            _opt_cstr(bottom_label),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    scrna_dotplot!(ax::Axes, groups, genes, pct_expressed::AbstractMatrix, mean_expr::AbstractMatrix; cmap="Reds", vmin=NaN, vmax=NaN, min_dot_size=8.0, max_dot_size=220.0, show_grid=true, gene_label_rotation=45.0) -> Axes

Plot an scRNA-seq marker dot plot encoding percent expressed (dot size) and mean expression (color) on `ax`.
"""
function scrna_dotplot!(
    ax::Axes,
    groups::AbstractVector{<:AbstractString},
    genes::AbstractVector{<:AbstractString},
    pct_expressed::AbstractMatrix{<:Real},
    mean_expr::AbstractMatrix{<:Real};
    cmap::AbstractString = "Reds",
    vmin::Real = NaN,
    vmax::Real = NaN,
    min_dot_size::Real = 8.0,
    max_dot_size::Real = 220.0,
    show_grid::Bool = true,
    gene_label_rotation::Real = 45.0,
)::Axes
    ng = length(groups)
    nm = length(genes)
    size(pct_expressed) == (ng, nm) ||
        throw(DimensionMismatch("pct_expressed size $(size(pct_expressed)) must match ($ng, $nm)"))
    size(mean_expr) == (ng, nm) ||
        throw(DimensionMismatch("mean_expr size $(size(mean_expr)) must match ($ng, $nm)"))
    g_strs = String[String(s) for s in groups]
    gene_strs = String[String(s) for s in genes]
    pct_flat = Float64.(vec(permutedims(pct_expressed)))
    expr_flat = Float64.(vec(permutedims(mean_expr)))
    fig = ax.fig
    rc = GC.@preserve fig g_strs gene_strs pct_flat expr_flat begin
        g_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in g_strs]
        gene_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in gene_strs]
        GC.@preserve g_ptrs gene_ptrs ccall(
            _sym(:plotato_add_scrna_dotplot),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Csize_t,
                Ptr{Cstring},
                Csize_t,
                Ptr{Cdouble},
                Ptr{Cdouble},
                Cstring,
                Cdouble,
                Cdouble,
                Cdouble,
                Cdouble,
                Int32,
                Cdouble,
            ),
            fig,
            ax.index,
            isempty(g_ptrs) ? Ptr{Cstring}(C_NULL) : g_ptrs,
            Csize_t(ng),
            isempty(gene_ptrs) ? Ptr{Cstring}(C_NULL) : gene_ptrs,
            Csize_t(nm),
            isempty(pct_flat) ? C_NULL : pct_flat,
            isempty(expr_flat) ? C_NULL : expr_flat,
            String(cmap),
            Float64(vmin),
            Float64(vmax),
            Float64(min_dot_size),
            Float64(max_dot_size),
            Int32(show_grid ? 1 : 0),
            Float64(gene_label_rotation),
        )
    end
    _check_rc(rc)
    return ax
end

function _upset_to_masks(n_sets::Int, masks_or_sets::AbstractVector)::Vector{UInt64}
    if isempty(masks_or_sets)
        return UInt64[]
    end
    if eltype(masks_or_sets) <: Integer || all(x -> x isa Integer, masks_or_sets)
        return UInt64[UInt64(m) for m in masks_or_sets]
    end
    length(masks_or_sets) == n_sets ||
        throw(DimensionMismatch("sets length ($(length(masks_or_sets))) != set_names length ($n_sets)"))
    n_sets <= 64 || throw(ArgumentError("upset supports at most 64 sets, got $n_sets"))
    item_masks = Dict{Any, UInt64}()
    for (s_idx, members) in enumerate(masks_or_sets)
        bit = UInt64(1) << (s_idx - 1)
        for item in members
            item_masks[item] = get(item_masks, item, UInt64(0)) | bit
        end
    end
    return collect(values(item_masks))
end

function _upset_panel_impl(
    sym::Symbol,
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes
    min_count >= 0 || throw(ArgumentError("min_count must be >= 0"))
    max_intersections >= 0 || throw(ArgumentError("max_intersections must be >= 0"))
    n_sets = length(set_names)
    masks = _upset_to_masks(n_sets, masks_or_sets)
    name_strs = String[String(s) for s in set_names]
    fig = ax.fig
    rc = GC.@preserve fig name_strs masks begin
        name_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in name_strs]
        GC.@preserve name_ptrs ccall(
            _sym(sym),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{UInt64}, Csize_t, Cstring, Csize_t, Csize_t, Int32),
            fig,
            ax.index,
            isempty(name_ptrs) ? Ptr{Cstring}(C_NULL) : name_ptrs,
            Csize_t(n_sets),
            isempty(masks) ? C_NULL : masks,
            Csize_t(length(masks)),
            String(sort_by),
            Csize_t(min_count),
            Csize_t(max_intersections),
            Int32(show_counts ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    upset_bars!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the intersection-size bar panel of an UpSet diagram on `ax`.
`masks_or_sets` may be a vector of integer bitmasks (one per item) or a vector of per-set member collections.
"""
upset_bars!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes = _upset_panel_impl(
    :plotato_add_upset_bars,
    ax,
    set_names,
    masks_or_sets;
    sort_by = sort_by,
    min_count = min_count,
    max_intersections = max_intersections,
    show_counts = show_counts,
)

"""
    upset_matrix!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the membership dot-matrix panel of an UpSet diagram on `ax`.
"""
upset_matrix!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes = _upset_panel_impl(
    :plotato_add_upset_matrix,
    ax,
    set_names,
    masks_or_sets;
    sort_by = sort_by,
    min_count = min_count,
    max_intersections = max_intersections,
    show_counts = show_counts,
)

"""
    upset_set_sizes!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the horizontal per-set totals panel of an UpSet diagram on `ax`.
"""
upset_set_sizes!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes = _upset_panel_impl(
    :plotato_add_upset_set_sizes,
    ax,
    set_names,
    masks_or_sets;
    sort_by = sort_by,
    min_count = min_count,
    max_intersections = max_intersections,
    show_counts = show_counts,
)

"""
    upset!(ax_bars::Axes, ax_matrix::Axes, ax_set_sizes::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Tuple{Axes, Axes, Axes}

Populate all three UpSet panels (intersection bars, dot matrix, set sizes) across three axes belonging to the same figure.
"""
function upset!(
    ax_bars::Axes,
    ax_matrix::Axes,
    ax_set_sizes::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Tuple{Axes, Axes, Axes}
    (ax_bars.fig === ax_matrix.fig && ax_bars.fig === ax_set_sizes.fig) ||
        throw(ArgumentError("upset! axes must belong to the same Figure"))
    min_count >= 0 || throw(ArgumentError("min_count must be >= 0"))
    max_intersections >= 0 || throw(ArgumentError("max_intersections must be >= 0"))
    n_sets = length(set_names)
    masks = _upset_to_masks(n_sets, masks_or_sets)
    name_strs = String[String(s) for s in set_names]
    fig = ax_bars.fig
    rc = GC.@preserve fig name_strs masks begin
        name_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in name_strs]
        GC.@preserve name_ptrs ccall(
            _sym(:plotato_add_upset),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                UInt32,
                UInt32,
                Ptr{Cstring},
                Csize_t,
                Ptr{UInt64},
                Csize_t,
                Cstring,
                Csize_t,
                Csize_t,
                Int32,
            ),
            fig,
            ax_bars.index,
            ax_matrix.index,
            ax_set_sizes.index,
            isempty(name_ptrs) ? Ptr{Cstring}(C_NULL) : name_ptrs,
            Csize_t(n_sets),
            isempty(masks) ? C_NULL : masks,
            Csize_t(length(masks)),
            String(sort_by),
            Csize_t(min_count),
            Csize_t(max_intersections),
            Int32(show_counts ? 1 : 0),
        )
    end
    _check_rc(rc)
    return (ax_bars, ax_matrix, ax_set_sizes)
end

"""
    gene_track!(ax::Axes, name, exons; strand="+", coverage=nothing, junctions=nothing, exon_color=nothing, utr_color=nothing, intron_color=nothing, coverage_color=nothing, junction_color=nothing, min_junction_reads=1, show_junction_labels=true, show_gene_name=true) -> Axes

Plot a gene structure / Sashimi exon-intron track with optional RNA-seq coverage and splice junctions on `ax`.
`exons` is a vector of NamedTuples/Dicts `(start=..., end=..., kind="cds"|"utr")` or `(start, end)` tuples.
"""
function gene_track!(
    ax::Axes,
    name::AbstractString,
    exons::AbstractVector;
    strand::Union{AbstractString, Symbol} = "+",
    coverage = nothing,
    junctions::Union{Nothing, AbstractVector} = nothing,
    exon_color::Union{Nothing, AbstractString} = nothing,
    utr_color::Union{Nothing, AbstractString} = nothing,
    intron_color::Union{Nothing, AbstractString} = nothing,
    coverage_color::Union{Nothing, AbstractString} = nothing,
    junction_color::Union{Nothing, AbstractString} = nothing,
    min_junction_reads::Integer = 1,
    show_junction_labels::Bool = true,
    show_gene_name::Bool = true,
)::Axes
    norm_exons = map(exons) do e
        if e isa Tuple && length(e) == 2 && e[1] isa Real && e[2] isa Real
            Dict{String, Any}("start" => Float64(e[1]), "end" => Float64(e[2]), "kind" => "cds")
        elseif e isa Tuple && length(e) == 3 && e[1] isa Real && e[2] isa Real
            Dict{String, Any}("start" => Float64(e[1]), "end" => Float64(e[2]), "kind" => string(e[3]))
        else
            e
        end
    end
    spec = Dict{String, Any}(
        "name" => String(name),
        "strand" => String(strand),
        "exons" => norm_exons,
        "min_junction_reads" => Int(min_junction_reads),
        "show_junction_labels" => show_junction_labels,
        "show_gene_name" => show_gene_name,
    )
    if coverage !== nothing
        spec["coverage"] = coverage
    end
    if junctions !== nothing
        spec["junctions"] = junctions
    end
    exon_color !== nothing && (spec["exon_color"] = String(exon_color))
    utr_color !== nothing && (spec["utr_color"] = String(utr_color))
    intron_color !== nothing && (spec["intron_color"] = String(intron_color))
    coverage_color !== nothing && (spec["coverage_color"] = String(coverage_color))
    junction_color !== nothing && (spec["junction_color"] = String(junction_color))
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_gene_track),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    waterfall!(ax::Axes, patient_ids, change_pct; responses=nothing, sort_descending=true, pd_threshold=20.0, pr_threshold=-30.0, show_thresholds=true, show_legend=true) -> Axes

Plot an oncology RECIST waterfall chart of best tumor-size change on `ax`.
"""
function waterfall!(
    ax::Axes,
    patient_ids::AbstractVector{<:AbstractString},
    change_pct::AbstractVector{<:Real};
    responses::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    sort_descending::Bool = true,
    pd_threshold::Real = 20.0,
    pr_threshold::Real = -30.0,
    show_thresholds::Bool = true,
    show_legend::Bool = true,
)::Axes
    n = length(patient_ids)
    length(change_pct) == n ||
        throw(DimensionMismatch("patient_ids length ($n) != change_pct length ($(length(change_pct)))"))
    if responses !== nothing && length(responses) != n
        throw(DimensionMismatch("responses length ($(length(responses))) != patient count ($n)"))
    end
    id_strs = String[String(s) for s in patient_ids]
    pct_v = Float64.(change_pct)
    resp_strs = responses === nothing ? String[] : String[String(s) for s in responses]
    fig = ax.fig
    rc = GC.@preserve fig id_strs pct_v resp_strs begin
        id_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in id_strs]
        resp_ptrs = responses === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in resp_strs]
        GC.@preserve id_ptrs resp_ptrs ccall(
            _sym(:plotato_add_waterfall),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Cdouble,
                Cdouble,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(id_ptrs) ? Ptr{Cstring}(C_NULL) : id_ptrs,
            isempty(pct_v) ? C_NULL : pct_v,
            resp_ptrs,
            Csize_t(n),
            Int32(sort_descending ? 1 : 0),
            Float64(pd_threshold),
            Float64(pr_threshold),
            Int32(show_thresholds ? 1 : 0),
            Int32(show_legend ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    swimmer!(ax::Axes, patients; sort_by_duration=true, bar_height=0.68, show_patient_labels=true, show_legend=true, time_unit="months") -> Axes

Plot a clinical swimmer lane timeline on `ax`.
`patients` is a vector of NamedTuples/Dicts with `:patient_id`, `:duration`, and optional
`:start_time`, `:cohort`, `:ongoing`, `:events` (`[(time=..., kind=..., label=...), ...]`).
"""
function swimmer!(
    ax::Axes,
    patients::AbstractVector;
    sort_by_duration::Bool = true,
    bar_height::Real = 0.68,
    show_patient_labels::Bool = true,
    show_legend::Bool = true,
    time_unit::AbstractString = "months",
)::Axes
    spec = Dict{String, Any}(
        "patients" => patients,
        "sort_by_duration" => sort_by_duration,
        "bar_height" => Float64(bar_height),
        "show_patient_labels" => show_patient_labels,
        "show_legend" => show_legend,
        "time_unit" => String(time_unit),
    )
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_swimmer),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    oncoprint!(ax::Axes, gene_names, sample_names, alterations; sort_genes_by_freq=true, sort_samples_memo=true, show_frequency_labels=true, show_sample_labels=false, show_legend=true) -> Axes

Plot a genomic OncoPrint alteration matrix on `ax`.
`alterations` may be a 2D `(n_genes × n_samples)` matrix or nested vector-of-vectors where each
cell is a string (e.g. `"missense"`, `""`) or vector of alteration strings (e.g. `["truncating", "amp"]`).
"""
function oncoprint!(
    ax::Axes,
    gene_names::AbstractVector{<:AbstractString},
    sample_names::AbstractVector{<:AbstractString},
    alterations::AbstractArray;
    sort_genes_by_freq::Bool = true,
    sort_samples_memo::Bool = true,
    show_frequency_labels::Bool = true,
    show_sample_labels::Bool = false,
    show_legend::Bool = true,
)::Axes
    alt_rows = if alterations isa AbstractMatrix
        nrows, ncols = size(alterations)
        (nrows == length(gene_names) && ncols == length(sample_names)) ||
            throw(DimensionMismatch("alterations matrix size ($(nrows), $(ncols)) must match ($(length(gene_names)), $(length(sample_names)))"))
        [[alterations[i, j] for j in 1:ncols] for i in 1:nrows]
    else
        alterations
    end
    spec = Dict{String, Any}(
        "gene_names" => String[String(g) for g in gene_names],
        "sample_names" => String[String(s) for s in sample_names],
        "alterations" => alt_rows,
        "sort_genes_by_freq" => sort_genes_by_freq,
        "sort_samples_memo" => sort_samples_memo,
        "show_frequency_labels" => show_frequency_labels,
        "show_sample_labels" => show_sample_labels,
        "show_legend" => show_legend,
    )
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_oncoprint),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    ramachandran!(ax::Axes, phi, psi; labels=nothing, show_crosshairs=true, show_region_labels=true, label_outliers=true, show_legend=true) -> Axes

Plot a protein backbone Ramachandran `(phi, psi)` torsion-angle diagram on `ax`.
"""
function ramachandran!(
    ax::Axes,
    phi::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    show_crosshairs::Bool = true,
    show_region_labels::Bool = true,
    label_outliers::Bool = true,
    show_legend::Bool = true,
)::Axes
    n = length(phi)
    length(psi) == n || throw(DimensionMismatch("phi length ($n) != psi length ($(length(psi)))"))
    if labels !== nothing && length(labels) != n
        throw(DimensionMismatch("labels length ($(length(labels))) != residue count ($n)"))
    end
    vphi = Float64.(phi)
    vpsi = Float64.(psi)
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    fig = ax.fig
    rc = GC.@preserve fig vphi vpsi lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_ramachandran),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cstring}, Csize_t, Int32, Int32, Int32, Int32),
            fig,
            ax.index,
            isempty(vphi) ? C_NULL : vphi,
            isempty(vpsi) ? C_NULL : vpsi,
            lbl_ptrs,
            Csize_t(n),
            Int32(show_crosshairs ? 1 : 0),
            Int32(show_region_labels ? 1 : 0),
            Int32(label_outliers ? 1 : 0),
            Int32(show_legend ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    circos!(ax::Axes, chromosomes; tracks=nothing, ribbons=nothing, gap_deg=2.5, start_angle_deg=90.0, show_ticks=true, show_labels=true, ribbon_alpha=0.45) -> Axes

Plot a circular Circos chromosome ideogram with optional radial tracks and synteny ribbons on `ax`.
`chromosomes` is a vector of NamedTuples/Dicts `(name=..., length=..., color=..., bands=...)`
or `(name, length)` tuples. Track `chrom_idx` and ribbon `src_chrom`/`dst_chrom` may be either
chromosome name strings or 0-based integer indices.
"""
function circos!(
    ax::Axes,
    chromosomes::AbstractVector;
    tracks::Union{Nothing, AbstractVector} = nothing,
    ribbons::Union{Nothing, AbstractVector} = nothing,
    gap_deg::Real = 2.5,
    start_angle_deg::Real = 90.0,
    show_ticks::Bool = true,
    show_labels::Bool = true,
    ribbon_alpha::Real = 0.45,
)::Axes
    norm_chroms = map(chromosomes) do c
        if c isa Tuple && length(c) == 2 && c[1] isa AbstractString && c[2] isa Real
            Dict{String, Any}("name" => String(c[1]), "length" => Float64(c[2]))
        else
            c
        end
    end
    spec = Dict{String, Any}(
        "chromosomes" => norm_chroms,
        "gap_deg" => Float64(gap_deg),
        "start_angle_deg" => Float64(start_angle_deg),
        "show_ticks" => show_ticks,
        "show_labels" => show_labels,
        "ribbon_alpha" => Float64(ribbon_alpha),
    )
    if tracks !== nothing
        spec["tracks"] = tracks
    end
    if ribbons !== nothing
        spec["ribbons"] = ribbons
    end
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_circos_ideogram),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

const circos_ideogram! = circos!

"""
    cytometry_gate!(ax::Axes, x, y, gate_x, gate_y; gate_name=nothing, plot_mode="scatter", x_logicle=false, y_logicle=false, transform_gate_vertices=false, show_counts=false, show_legend=true, gate_color=nothing) -> Axes
    cytometry_gate!(ax::Axes, x, y, gate_polygon; ...) -> Axes

Plot flow cytometry events `(x, y)` with a polygon gate and gated percentage badge on `ax`.
"""
function cytometry_gate!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    gate_x::AbstractVector{<:Real},
    gate_y::AbstractVector{<:Real};
    gate_name::Union{Nothing, AbstractString} = nothing,
    plot_mode::Union{AbstractString, Symbol} = "scatter",
    x_logicle::Bool = false,
    y_logicle::Bool = false,
    transform_gate_vertices::Bool = false,
    show_counts::Bool = false,
    show_legend::Bool = true,
    gate_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(x)
    ng = length(gate_x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    length(gate_y) == ng ||
        throw(DimensionMismatch("gate_x length ($ng) != gate_y length ($(length(gate_y)))"))
    vx = Float64.(x)
    vy = Float64.(y)
    gx = Float64.(gate_x)
    gy = Float64.(gate_y)
    fig = ax.fig
    rc = GC.@preserve fig vx vy gx gy ccall(
        _sym(:plotato_add_cytometry_gate),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cstring,
            Cstring,
            Int32,
            Int32,
            Int32,
            Int32,
            Int32,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(vx) ? C_NULL : vx,
        isempty(vy) ? C_NULL : vy,
        Csize_t(n),
        isempty(gx) ? C_NULL : gx,
        isempty(gy) ? C_NULL : gy,
        Csize_t(ng),
        _opt_cstr(gate_name),
        String(plot_mode),
        Int32(x_logicle ? 1 : 0),
        Int32(y_logicle ? 1 : 0),
        Int32(transform_gate_vertices ? 1 : 0),
        Int32(show_counts ? 1 : 0),
        Int32(show_legend ? 1 : 0),
        _opt_cstr(gate_color),
    )
    _check_rc(rc)
    return ax
end

function cytometry_gate!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    gate_polygon::AbstractMatrix{<:Real};
    gate_name::Union{Nothing, AbstractString} = nothing,
    plot_mode::Union{AbstractString, Symbol} = "scatter",
    x_logicle::Bool = false,
    y_logicle::Bool = false,
    transform_gate_vertices::Bool = false,
    show_counts::Bool = false,
    show_legend::Bool = true,
    gate_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    size(gate_polygon, 2) == 2 ||
        throw(DimensionMismatch("gate_polygon matrix must have 2 columns, got $(size(gate_polygon))"))
    return cytometry_gate!(
        ax,
        x,
        y,
        view(gate_polygon, :, 1),
        view(gate_polygon, :, 2);
        gate_name = gate_name,
        plot_mode = plot_mode,
        x_logicle = x_logicle,
        y_logicle = y_logicle,
        transform_gate_vertices = transform_gate_vertices,
        show_counts = show_counts,
        show_legend = show_legend,
        gate_color = gate_color,
    )
end

function cytometry_gate!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    gate_polygon::AbstractVector;
    gate_name::Union{Nothing, AbstractString} = nothing,
    plot_mode::Union{AbstractString, Symbol} = "scatter",
    x_logicle::Bool = false,
    y_logicle::Bool = false,
    transform_gate_vertices::Bool = false,
    show_counts::Bool = false,
    show_legend::Bool = true,
    gate_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    gx = Float64[Float64(p[1]) for p in gate_polygon]
    gy = Float64[Float64(p[2]) for p in gate_polygon]
    return cytometry_gate!(
        ax,
        x,
        y,
        gx,
        gy;
        gate_name = gate_name,
        plot_mode = plot_mode,
        x_logicle = x_logicle,
        y_logicle = y_logicle,
        transform_gate_vertices = transform_gate_vertices,
        show_counts = show_counts,
        show_legend = show_legend,
        gate_color = gate_color,
    )
end

"""
    journal_preset!(fig::Figure, name; columns=1.0, aspect=nothing) -> Figure
    journal_preset!(ax::Axes, name; columns=1.0, aspect=nothing) -> Axes

Apply a curated publication journal layout preset (`"nature"`, `"science"`,
`"pnas"`, `"ieee"`, `"aps"`, `"cell"`, `"lancet"`, `"nejm"`) setting exact
physical width (from `columns`), height, print DPI (`300.0`), and journal
typography/stroke theme.
"""
function journal_preset!(
    fig::Figure,
    name::Union{AbstractString, Symbol};
    columns::Real = 1.0,
    aspect::Union{Nothing, Real} = nothing,
)::Figure
    asp = isnothing(aspect) ? NaN : Float64(aspect)
    rc = GC.@preserve fig ccall(
        _sym(:plotato_apply_journal_preset),
        Int32,
        (Ptr{Cvoid}, Cstring, Cdouble, Cdouble),
        fig,
        String(name),
        Float64(columns),
        asp,
    )
    _check_rc(rc)
    return fig
end

function journal_preset!(
    ax::Axes,
    name::Union{AbstractString, Symbol};
    columns::Real = 1.0,
    aspect::Union{Nothing, Real} = nothing,
)::Axes
    journal_preset!(ax.fig, name; columns = columns, aspect = aspect)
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

# ---------------------------------------------------------------------------
# Patchwork figure composition (`compose`, `compose_h`, `compose_v`, `|`, `/`)
# ---------------------------------------------------------------------------

"""
    Spacer

Empty placeholder cell for patchwork figure composition. Construct with [`spacer()`](@ref).
"""
struct Spacer end

"""
    spacer() -> Spacer

Create an empty spacer cell for patchwork figure composition (`spacer() | fig`,
`fig / spacer()`, or inside `compose(...)`).
"""
spacer() = Spacer()

function _compose_item_ptr(item)::Ptr{Cvoid}
    if item isa Figure
        return _check_handle(item)
    elseif item isa Spacer || item === nothing
        return C_NULL
    else
        throw(
            ArgumentError(
                "compose elements must be Figure, Spacer, or nothing, got $(typeof(item))",
            ),
        )
    end
end

function _wrap_composed_figure(ptr::Ptr{Cvoid}, default_dpi::Float64)::Figure
    fig = Figure(ptr, 1, 1, default_dpi)
    spec_json = to_json(fig)
    m_grid = match(r"\"grid\"\s*:\s*\{[^}]*\"nrows\"\s*:\s*(\d+)\s*,\s*\"ncols\"\s*:\s*(\d+)", spec_json)
    if m_grid !== nothing
        fig.nrows = parse(Int, m_grid.captures[1])
        fig.ncols = parse(Int, m_grid.captures[2])
    end
    m_dpi = match(r"\"dpi\"\s*:\s*([0-9]+(?:\.[0-9]+)?)", spec_json)
    if m_dpi !== nothing
        fig.dpi = parse(Float64, m_dpi.captures[1])
    end
    return fig
end

function _first_dpi(items)::Float64
    for item in items
        if item isa Figure
            return item.dpi
        end
    end
    return 150.0
end

function _validate_ratios(ratios, name::AbstractString)::Vector{Float64}
    vec = collect(Float64, ratios)
    for (i, r) in enumerate(vec)
        if !isfinite(r) || r <= 0.0
            throw(ArgumentError("$name[$i] must be finite and > 0, got $r"))
        end
    end
    return vec
end

"""
    compose_h(figs; width_ratios=nothing) -> Figure

Compose figures horizontally (`figs[1] | figs[2] | ...`), non-destructively.
Elements may be [`Figure`](@ref), [`Spacer`](@ref), or `nothing`.
"""
function compose_h(figs::AbstractVector; width_ratios = nothing)::Figure
    isempty(figs) && throw(ArgumentError("compose_h requires at least one figure"))
    kept = Any[f for f in figs]
    ptrs = Ptr{Cvoid}[_compose_item_ptr(f) for f in kept]
    wr_vec = width_ratios === nothing ? Float64[] : _validate_ratios(width_ratios, "width_ratios")
    if width_ratios !== nothing && length(wr_vec) != length(ptrs)
        throw(
            ArgumentError(
                "width_ratios length ($(length(wr_vec))) must match figs length ($(length(ptrs)))",
            ),
        )
    end
    wr_ptr = width_ratios === nothing ? Ptr{Cdouble}(C_NULL) : pointer(wr_vec)
    out_ptr = GC.@preserve kept ptrs wr_vec ccall(
        _sym(:plotato_compose_h),
        Ptr{Cvoid},
        (Ptr{Ptr{Cvoid}}, Csize_t, Ptr{Cdouble}),
        ptrs,
        Csize_t(length(ptrs)),
        wr_ptr,
    )
    return _wrap_composed_figure(out_ptr, _first_dpi(kept))
end

"""
    compose_v(figs; height_ratios=nothing) -> Figure

Compose figures vertically (`figs[1] / figs[2] / ...`), non-destructively.
Elements may be [`Figure`](@ref), [`Spacer`](@ref), or `nothing`.
"""
function compose_v(figs::AbstractVector; height_ratios = nothing)::Figure
    isempty(figs) && throw(ArgumentError("compose_v requires at least one figure"))
    kept = Any[f for f in figs]
    ptrs = Ptr{Cvoid}[_compose_item_ptr(f) for f in kept]
    hr_vec = height_ratios === nothing ? Float64[] : _validate_ratios(height_ratios, "height_ratios")
    if height_ratios !== nothing && length(hr_vec) != length(ptrs)
        throw(
            ArgumentError(
                "height_ratios length ($(length(hr_vec))) must match figs length ($(length(ptrs)))",
            ),
        )
    end
    hr_ptr = height_ratios === nothing ? Ptr{Cdouble}(C_NULL) : pointer(hr_vec)
    out_ptr = GC.@preserve kept ptrs hr_vec ccall(
        _sym(:plotato_compose_v),
        Ptr{Cvoid},
        (Ptr{Ptr{Cvoid}}, Csize_t, Ptr{Cdouble}),
        ptrs,
        Csize_t(length(ptrs)),
        hr_ptr,
    )
    return _wrap_composed_figure(out_ptr, _first_dpi(kept))
end

function _compose_grid_flat(
    kept::Vector{Any},
    nrows::Int,
    ncols::Int;
    width_ratios = nothing,
    height_ratios = nothing,
    abc = nothing,
    suptitle = nothing,
    collect_legends = nothing,
)::Figure
    ptrs = Ptr{Cvoid}[_compose_item_ptr(f) for f in kept]
    wr_vec = width_ratios === nothing ? Float64[] : _validate_ratios(width_ratios, "width_ratios")
    if width_ratios !== nothing && length(wr_vec) != ncols
        throw(
            ArgumentError(
                "width_ratios length ($(length(wr_vec))) must match ncols ($ncols)",
            ),
        )
    end
    hr_vec = height_ratios === nothing ? Float64[] : _validate_ratios(height_ratios, "height_ratios")
    if height_ratios !== nothing && length(hr_vec) != nrows
        throw(
            ArgumentError(
                "height_ratios length ($(length(hr_vec))) must match nrows ($nrows)",
            ),
        )
    end
    abc_str = if abc === nothing || abc === false
        nothing
    elseif abc === true
        "a"
    else
        String(abc)
    end
    sup_str = suptitle === nothing ? nothing : String(suptitle)
    leg_str = if collect_legends === nothing || collect_legends === false
        nothing
    elseif collect_legends === true
        "bottom"
    else
        String(collect_legends)
    end

    wr_ptr = width_ratios === nothing ? Ptr{Cdouble}(C_NULL) : pointer(wr_vec)
    hr_ptr = height_ratios === nothing ? Ptr{Cdouble}(C_NULL) : pointer(hr_vec)
    out_ptr = GC.@preserve kept ptrs wr_vec hr_vec abc_str sup_str leg_str ccall(
        _sym(:plotato_compose_grid),
        Ptr{Cvoid},
        (
            Ptr{Ptr{Cvoid}},
            Csize_t,
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cchar},
            Ptr{Cchar},
            Ptr{Cchar},
        ),
        ptrs,
        Csize_t(nrows),
        Csize_t(ncols),
        wr_ptr,
        hr_ptr,
        _cchar_ptr(abc_str),
        _cchar_ptr(sup_str),
        _cchar_ptr(leg_str),
    )
    return _wrap_composed_figure(out_ptr, _first_dpi(kept))
end

"""
    compose(grid; width_ratios=nothing, height_ratios=nothing, abc=nothing, suptitle=nothing, collect_legends=nothing) -> Figure

Compose a 2D `Matrix` of figures/spacers, a `Vector` of row vectors (including jagged rows),
or a 1D `Vector` of figures into a unified publication plate.
"""
function compose(
    grid::AbstractMatrix;
    width_ratios = nothing,
    height_ratios = nothing,
    abc = nothing,
    suptitle = nothing,
    collect_legends = nothing,
)::Figure
    nrows, ncols = size(grid)
    (nrows >= 1 && ncols >= 1) || throw(ArgumentError("compose grid must be non-empty"))
    # Flatten column-major Julia matrix into row-major C ABI order.
    flat = Vector{Any}(undef, nrows * ncols)
    idx = 1
    for r in 1:nrows
        for c in 1:ncols
            flat[idx] = grid[r, c]
            idx += 1
        end
    end
    return _compose_grid_flat(
        flat,
        nrows,
        ncols;
        width_ratios = width_ratios,
        height_ratios = height_ratios,
        abc = abc,
        suptitle = suptitle,
        collect_legends = collect_legends,
    )
end

function compose(
    grid::AbstractVector;
    width_ratios = nothing,
    height_ratios = nothing,
    abc = nothing,
    suptitle = nothing,
    collect_legends = nothing,
)::Figure
    isempty(grid) && throw(ArgumentError("compose layout must be non-empty"))
    if width_ratios !== nothing
        _validate_ratios(width_ratios, "width_ratios")
    end
    if height_ratios !== nothing
        _validate_ratios(height_ratios, "height_ratios")
    end
    if all(x -> x isa AbstractVector, grid)
        nrows = length(grid)
        row_lens = [length(row) for row in grid]
        any(==(0), row_lens) && throw(ArgumentError("compose grid rows must be non-empty"))
        if all(==(row_lens[1]), row_lens)
            ncols = row_lens[1]
            flat = Vector{Any}(undef, nrows * ncols)
            idx = 1
            for r in 1:nrows
                row = grid[r]
                for c in 1:ncols
                    flat[idx] = row[c]
                    idx += 1
                end
            end
            return _compose_grid_flat(
                flat,
                nrows,
                ncols;
                width_ratios = width_ratios,
                height_ratios = height_ratios,
                abc = abc,
                suptitle = suptitle,
                collect_legends = collect_legends,
            )
        else
            # Jagged rows: compose each non-empty multi-element row horizontally,
            # collapse all-spacer rows cleanly to a single Spacer, then stack vertically.
            row_figs = Vector{Any}(undef, nrows)
            temps = Figure[]
            try
                for (r_idx, row) in enumerate(grid)
                    if length(row) == 1
                        row_figs[r_idx] = row[1]
                    elseif all(x -> x isa Spacer || x === nothing, row)
                        if width_ratios !== nothing && length(width_ratios) != length(row)
                            throw(
                                ArgumentError(
                                    "width_ratios length ($(length(width_ratios))) does not match row $r_idx length ($(length(row)))",
                                ),
                            )
                        end
                        row_figs[r_idx] = Spacer()
                    else
                        row_wr = if width_ratios === nothing
                            nothing
                        elseif length(width_ratios) == length(row)
                            width_ratios
                        else
                            throw(
                                ArgumentError(
                                    "width_ratios length ($(length(width_ratios))) does not match row $r_idx length ($(length(row)))",
                                ),
                            )
                        end
                        rf = compose_h(row; width_ratios = row_wr)
                        push!(temps, rf)
                        row_figs[r_idx] = rf
                    end
                end
                return _compose_grid_flat(
                    row_figs,
                    nrows,
                    1;
                    width_ratios = nothing,
                    height_ratios = height_ratios,
                    abc = abc,
                    suptitle = suptitle,
                    collect_legends = collect_legends,
                )
            finally
                for tf in temps
                    free!(tf)
                end
            end
        end
    else
        # 1D horizontal row
        flat = Any[x for x in grid]
        return _compose_grid_flat(
            flat,
            1,
            length(flat);
            width_ratios = width_ratios,
            height_ratios = height_ratios,
            abc = abc,
            suptitle = suptitle,
            collect_legends = collect_legends,
        )
    end
end

Base.:|(a::Union{Figure, Spacer}, b::Union{Figure, Spacer})::Figure = compose_h(Any[a, b])
Base.:/(a::Union{Figure, Spacer}, b::Union{Figure, Spacer})::Figure = compose_v(Any[a, b])

# ---------------------------------------------------------------------------
# Color Vision Deficiency (CVD) simulation & Publication Linter
# ---------------------------------------------------------------------------

function _req_opt_sym(name::Symbol, feature::AbstractString)::Ptr{Cvoid}
    ptr = _opt_sym(name)
    if ptr == C_NULL
        error(
            "$feature requires symbol `$name`, which is not available in the loaded " *
            "libplotato_ffi ($(library_path())). Build a newer libplotato_ffi or upgrade plotato_ffi_jll.",
        )
    end
    return ptr
end

function _cvd_type_code(kind::Union{AbstractString, Symbol})::Int32
    key = lowercase(strip(String(kind)))
    if key in ("protanopia", "protan", "protanomaly")
        return Int32(0)
    elseif key in ("deuteranopia", "deutan", "deuteranomaly")
        return Int32(1)
    elseif key in ("tritanopia", "tritan", "tritanomaly")
        return Int32(2)
    elseif key in ("achromatopsia", "achromat", "grayscale", "greyscale", "monochromacy")
        return Int32(3)
    else
        throw(
            ArgumentError(
                "unknown CVD type $(repr(kind)); expected \"protanopia\", \"deuteranopia\", \"tritanopia\", or \"achromatopsia\"",
            ),
        )
    end
end

"""
    simulate_cvd(r, g, b; kind="deuteranopia", severity=1.0) -> NTuple{3, UInt8}
    simulate_cvd((r, g, b); kind="deuteranopia", severity=1.0) -> NTuple{3, UInt8}

Simulate how an sRGB `(r, g, b)` color (`0..255`) appears under Color Vision Deficiency
(`"protanopia"`, `"deuteranopia"`, `"tritanopia"`, or `"achromatopsia"`) at `severity in [0, 1]`.
"""
function simulate_cvd(
    r::Integer,
    g::Integer,
    b::Integer;
    kind::Union{AbstractString, Symbol} = "deuteranopia",
    severity::Real = 1.0,
)::NTuple{3, UInt8}
    (0 <= r <= 255 && 0 <= g <= 255 && 0 <= b <= 255) ||
        throw(ArgumentError("RGB channels must be in 0..255, got ($r, $g, $b)"))
    sev = Float64(severity)
    (isfinite(sev) && 0.0 <= sev <= 1.0) ||
        throw(ArgumentError("severity must be finite and in [0.0, 1.0], got $severity"))
    code = _cvd_type_code(kind)
    fn = _req_opt_sym(:plotato_simulate_cvd_rgb, "simulate_cvd")
    out_r = Ref{UInt8}(0)
    out_g = Ref{UInt8}(0)
    out_b = Ref{UInt8}(0)
    rc = ccall(
        fn,
        Int32,
        (UInt8, UInt8, UInt8, Int32, Cdouble, Ptr{UInt8}, Ptr{UInt8}, Ptr{UInt8}),
        UInt8(r),
        UInt8(g),
        UInt8(b),
        code,
        sev,
        out_r,
        out_g,
        out_b,
    )
    _check_rc(rc)
    return (out_r[], out_g[], out_b[])
end

function simulate_cvd(
    rgb::NTuple{3, Integer};
    kind::Union{AbstractString, Symbol} = "deuteranopia",
    severity::Real = 1.0,
)::NTuple{3, UInt8}
    return simulate_cvd(rgb[1], rgb[2], rgb[3]; kind = kind, severity = severity)
end

"""
    check_figure(fig::Figure; journal=nothing, cvd=true, min_font_pt=nothing) -> String

Run Plotato's pure-Rust publication & accessibility linter on `fig` and return the
structured JSON `CheckReport`.
"""
function check_figure(
    fig::Figure;
    journal::Union{Nothing, AbstractString, Symbol} = nothing,
    cvd::Bool = true,
    min_font_pt::Union{Nothing, Real} = nothing,
)::String
    fn_check = _req_opt_sym(:plotato_figure_check_json, "check_figure")
    fn_free = _req_opt_sym(:plotato_string_free, "check_figure")
    j_str = isnothing(journal) ? nothing : String(journal)
    mf = isnothing(min_font_pt) ? 0.0 : Float64(min_font_pt)
    if !isnothing(min_font_pt) && (!isfinite(mf) || mf <= 0.0)
        throw(ArgumentError("min_font_pt must be finite and > 0.0, got $min_font_pt"))
    end
    ptr = GC.@preserve fig j_str ccall(
        fn_check,
        Ptr{Cchar},
        (Ptr{Cvoid}, Cstring, Bool, Cdouble),
        fig,
        _opt_cstr(j_str),
        cvd,
        mf,
    )
    if ptr == C_NULL
        error("Plotato check_figure failed: $(_last_error())")
    end
    try
        return unsafe_string(ptr)
    finally
        ccall(fn_free, Cvoid, (Ptr{Cchar},), ptr)
    end
end

"""
    to_cvd_png(fig::Figure; kind="deuteranopia", severity=1.0, dpi=nothing) -> Vector{UInt8}

Render `fig` to PNG bytes with physiologically accurate Color Vision Deficiency simulation
applied directly to the rasterized RGBA pixels.
"""
function to_cvd_png(
    fig::Figure;
    kind::Union{AbstractString, Symbol} = "deuteranopia",
    severity::Real = 1.0,
    dpi::Union{Nothing, Real} = nothing,
)::Vector{UInt8}
    sev = Float64(severity)
    (isfinite(sev) && 0.0 <= sev <= 1.0) ||
        throw(ArgumentError("severity must be finite and in [0.0, 1.0], got $severity"))
    eff_dpi = if isnothing(dpi)
        0.0
    else
        d = Float64(dpi)
        (isfinite(d) && d > 0.0) || throw(ArgumentError("dpi must be finite and > 0.0, got $dpi"))
        d
    end
    code = _cvd_type_code(kind)
    fn_png = _req_opt_sym(:plotato_figure_to_cvd_png, "to_cvd_png")
    fn_free = _req_opt_sym(:plotato_bytes_free, "to_cvd_png")
    out_len = Ref{Csize_t}(0)
    ptr = GC.@preserve fig ccall(
        fn_png,
        Ptr{UInt8},
        (Ptr{Cvoid}, Int32, Cdouble, Cdouble, Ptr{Csize_t}),
        fig,
        code,
        sev,
        eff_dpi,
        out_len,
    )
    if ptr == C_NULL
        error("Plotato to_cvd_png failed: $(_last_error())")
    end
    n = Int(out_len[])
    try
        out = Vector{UInt8}(undef, n)
        if n > 0
            unsafe_copyto!(pointer(out), ptr, n)
        end
        return out
    finally
        ccall(fn_free, Cvoid, (Ptr{UInt8}, Csize_t), ptr, out_len[])
    end
end

"""
    save_cvd_png(fig::Figure, path::AbstractString; kind="deuteranopia", severity=1.0, dpi=nothing) -> String

Render `fig` under CVD simulation and write the PNG bytes to `path`.
"""
function save_cvd_png(
    fig::Figure,
    path::AbstractString;
    kind::Union{AbstractString, Symbol} = "deuteranopia",
    severity::Real = 1.0,
    dpi::Union{Nothing, Real} = nothing,
)::String
    bytes = to_cvd_png(fig; kind = kind, severity = severity, dpi = dpi)
    open(path, "w") do io
        write(io, bytes)
    end
    return String(path)
end

"""
    apply_patch!(fig::Figure, patch_json::AbstractString) -> Figure

Atomically apply an RFC 6902 JSON Patch string to `fig` in place.
If any operation or post-patch validation fails, `fig` is left completely untouched
and an error is thrown.
"""
function apply_patch!(fig::Figure, patch_json::AbstractString)::Figure
    fn = _req_opt_sym(:plotato_figure_apply_patch, "apply_patch!")
    patch_str = String(patch_json)
    rc = GC.@preserve fig patch_str ccall(
        fn,
        Int32,
        (Ptr{Cvoid}, Cstring),
        fig,
        patch_str,
    )
    _check_rc(rc)
    return fig
end

end # module Plotato
