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

Return the resolved filesystem path to the `libplotato_ffi` shared library
selected from `PLOTATO_LIB`, local Cargo build targets, or `plotato_ffi_jll`.

# Returns
- `String`: Absolute path or dynamic loader name for `libplotato_ffi`.

# Examples
```julia
using Plotato

lib = library_path()
println("Loaded Plotato FFI library: ", lib)
fig, ax = subplots(1, 1; figsize=(5.0, 3.2))
plot!(ax, range(0.0, 4.0, length=80), exp.(-range(0.0, 4.0, length=80)))
```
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
    set_library!(path::AbstractString) -> AbstractString

Override the `libplotato_ffi` shared library path used by `Plotato` before
creating figures or calling FFI routines. Clears cached symbol pointers and
retires any previously opened handle safely.

# Arguments
- `path::AbstractString`: Path or soname of the compiled `libplotato_ffi` shared library.

# Returns
- `AbstractString`: The `path` argument that was registered.

# Examples
```julia
using Plotato

custom_lib = library_path()
set_library!(custom_lib)
fig, ax = subplots(1, 1; figsize=(5.5, 3.4), dpi=150.0)
t = range(0.0, 10.0, length=120)
plot!(ax, t, exp.(-0.2 .* t) .* cos.(2.0 .* t); label="Damped mode")
format!(ax; title="Oscillator Decay", xlabel="Time (s)", ylabel="Amplitude (mV)")
```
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

function _as_f64_axis(v::Vector{Float64})::Tuple{Vector{Float64}, Bool}
    return v, false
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
