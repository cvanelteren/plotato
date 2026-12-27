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

"""
    Figure(nrows=1, ncols=1; width=0.0, height=0.0, dpi=150.0) -> Figure

Owned handle to a Plotato figure backed by a native `PlotatoFigure *`.
Automatically released by Julia's garbage collector via a finalizer, or
released eagerly with [`free!`](@ref).

# Arguments
- `nrows::Integer = 1`: Number of subplot rows in the figure grid (must be `>= 1`).
- `ncols::Integer = 1`: Number of subplot columns in the figure grid (must be `>= 1`).

# Keywords
- `width::Real = 0.0`: Figure width in inches (`0.0` selects the automatic layout width).
- `height::Real = 0.0`: Figure height in inches (`0.0` selects the automatic layout height).
- `dpi::Real = 150.0`: Default raster export resolution in dots per inch.

# Returns
- `Figure`: Newly allocated Plotato figure handle indexed as `fig[i]` or `fig[row, col]`.

# Examples
```julia
using Plotato

fig = Figure(1, 2; width=7.5, height=3.4, dpi=200.0)
freq = range(0.1, 25.0, length=120)
plot!(fig[1], freq, 1.0 ./ sqrt.(1.0 .+ (freq ./ 5.0).^2); label="Low-pass")
format!(fig[1]; title="Filter Gain", xlabel="Frequency (Hz)", ylabel="Gain")
plot!(fig[2], freq, -atan.(freq ./ 5.0) .* (180.0 / pi); label="Phase")
format!(fig[2]; title="Filter Phase", xlabel="Frequency (Hz)", ylabel="Phase (deg)")
```
"""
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
    free!(fig::Figure) -> Nothing

Eagerly release the native Plotato figure handle associated with `fig`.
Safe to call multiple times; subsequent calls are no-ops.

# Arguments
- `fig::Figure`: Plotato figure handle whose native memory should be freed.

# Returns
- `Nothing`: Always returns `nothing`.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 3.2))
x = range(0.0, 6.0, length=80)
plot!(ax, x, exp.(-0.4 .* x); label="Decay")
svg = to_svg(fig)
free!(fig)
```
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

Lightweight handle referencing a single subplot panel inside a parent [`Figure`](@ref).
Retains a reference to its parent `Figure` so the underlying native handle stays alive
while plotting mutations are applied.

# Notes
Obtain `Axes` objects via [`subplots`](@ref) or by indexing `fig[idx]` / `fig[row, col]`.

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.2, 3.2))
t = range(0.0, 5.0, length=100)
plot!(axs[1], t, sin.(2.0 .* t); color="#1b6ca8", label="Ch 1")
plot!(axs[2], t, cos.(2.0 .* t); color="#c0392b", label="Ch 2")
format!(axs[1]; title="Channel 1", xlabel="Time (s)", ylabel="Voltage (mV)")
format!(axs[2]; title="Channel 2", xlabel="Time (s)", ylabel="Voltage (mV)")
```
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

Create a new Plotato [`Figure`](@ref) with an `nrows` by `ncols` grid of panels
and return `(fig, axes)`:
- For `1x1`: returns `(fig, ax::Axes)`
- For `1xN` or `Nx1`: returns `(fig, axs::Vector{Axes})`
- For `MxN`: returns `(fig, axs::Matrix{Axes})` indexed as `axs[row, col]`

# Arguments
- `nrows::Integer = 1`: Number of subplot rows.
- `ncols::Integer = 1`: Number of subplot columns.

# Keywords
- `figsize`: Optional 2-tuple `(width_in, height_in)` in inches overriding `width` and `height` (default `nothing`).
- `width::Real = 0.0`: Figure width in inches when `figsize` is `nothing` (`0.0` uses auto width).
- `height::Real = 0.0`: Figure height in inches when `figsize` is `nothing` (`0.0` uses auto height).
- `dpi::Real = 150.0`: Default raster resolution in dots per inch.

# Returns
- `Tuple{Figure, Any}`: Pair `(fig, axes)` containing the figure and its subplot handle(s).

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.4, 3.3), dpi=200.0)
wavelength = range(400.0, 700.0, length=150)
abs_a = exp.(-((wavelength .- 480.0) ./ 32.0).^2)
abs_b = 0.85 .* exp.(-((wavelength .- 565.0) ./ 40.0).^2)
plot!(axs[1], wavelength, abs_a; color="#1f77b4", label="Chlorophyll a")
plot!(axs[2], wavelength, abs_b; color="#2ca02c", label="Phycoerythrin")
format!(axs[1]; title="Pigment A", xlabel="Wavelength (nm)", ylabel="Absorbance (AU)")
format!(axs[2]; title="Pigment B", xlabel="Wavelength (nm)", ylabel="Absorbance (AU)")
```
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

Deserialize a [`Figure`](@ref) from a `FigureSpec` JSON string produced by
[`to_json`](@ref) or another Plotato language binding.

# Arguments
- `json::AbstractString`: Valid Plotato `FigureSpec` JSON document.

# Keywords
- `nrows::Integer = 1`: Expected subplot row count stored on the Julia wrapper.
- `ncols::Integer = 1`: Expected subplot column count stored on the Julia wrapper.
- `dpi::Real = 150.0`: Default DPI stored on the Julia wrapper.

# Returns
- `Figure`: Reconstructed Plotato figure handle ready for further edits or export.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
t = range(0.0, 4.0, length=80)
plot!(ax, t, exp.(-0.5 .* t); label="Transient")
spec_json = to_json(fig)
restored = from_json(spec_json; nrows=1, ncols=1, dpi=150.0)
svg = to_svg(restored)
```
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

Serialize `fig` to a pretty-printed `FigureSpec` JSON string for archival,
cross-language exchange, or JSON Patch inspection.

# Arguments
- `fig::Figure`: Plotato figure to serialize.

# Returns
- `String`: Pretty-printed `FigureSpec` JSON payload.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
temp_k = range(280.0, 360.0, length=60)
plot!(ax, temp_k, 1.4e4 .* exp.(-2600.0 ./ temp_k); label="Rate constant")
format!(ax; title="Reaction Kinetics", xlabel="Temperature (K)", ylabel="k (1/s)")
spec_json = to_json(fig)
```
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

Apply a built-in Plotato visual theme to `fig` (or the parent figure of `ax`).
Supported themes include `"light"`, `"dark"`, `"paper"`, `"presentation"`,
`"ultraplot"`, `"publication"`, `"nature"`, and `"nature_minimal"`.

# Arguments
- `fig::Figure`: Target figure (or `ax::Axes` to style its parent figure).
- `theme_name::Union{AbstractString, Symbol}`: Built-in theme identifier.

# Returns
- `Figure` (or `Axes`): The mutated handle for chaining.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.5))
set_theme!(fig, "publication")
t = range(0.0, 12.0, length=120)
plot!(ax, t, sin.(t) .* exp.(-0.15 .* t); color="#1b6ca8", label="Mode 1")
format!(ax; title="Damped Harmonic Response", xlabel="Time (s)", ylabel="Displacement (mm)")
legend!(ax; loc="upper right")
```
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

Set or clear (`nothing` or `""`) the figure-level super-title centered above
all subplot panels in `fig`.

# Arguments
- `fig::Figure`: Target Plotato figure.
- `title::Union{Nothing, AbstractString}`: Super-title text, or `nothing` to remove it.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.4, 3.4))
depth = range(0.0, 500.0, length=80)
plot!(axs[1], 18.0 .* exp.(-depth ./ 180.0) .+ 4.0, depth; color="#d95f02")
plot!(axs[2], 34.2 .+ 0.8 .* (1.0 .- exp.(-depth ./ 140.0)), depth; color="#1b9e77")
format!(axs[1]; xlabel="Temperature (deg C)", ylabel="Depth (m)")
format!(axs[2]; xlabel="Salinity (PSU)", ylabel="Depth (m)")
suptitle!(fig, "North Atlantic CTD Hydrographic Cast")
```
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

Set subplot horizontal (`wspace`) and vertical (`hspace`) spacing in typographic
points. Passing `NaN` or a negative value leaves that spacing dimension unchanged.

# Arguments
- `fig::Figure`: Target Plotato figure.

# Keywords
- `wspace::Real = NaN`: Horizontal gutter between subplot columns in points.
- `hspace::Real = NaN`: Vertical gutter between subplot rows in points.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, axs = subplots(2, 2; figsize=(6.8, 5.2))
x = range(0.0, 2pi, length=90)
for idx in 1:4
    plot!(axs[idx], x, sin.(idx .* x); color="#2b5b84")
    format!(axs[idx]; title="Harmonic k = " * string(idx), xlabel="Phase (rad)", ylabel="Amplitude")
end
spacing!(fig; wspace=18.0, hspace=22.0)
```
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
    register_font_file!(path::AbstractString) -> Int

Register a single TrueType or OpenType font file (`.ttf`, `.otf`, `.ttc`) at
runtime across all Plotato vector and raster backends.

# Arguments
- `path::AbstractString`: Path to the font file to register.

# Returns
- `Int`: Number of newly registered font faces (`1` if newly loaded, `0` if already registered).

# Examples
```julia
using Plotato

font_path = "fonts/Inter-Regular.ttf"
if isfile(font_path)
    added = register_font_file!(font_path)
    println("Registered faces: ", added)
end
fig, ax = subplots(1, 1; figsize=(5.0, 3.2))
plot!(ax, range(0.0, 5.0, length=50), sqrt.(range(0.0, 5.0, length=50)))
```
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

Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font files
at runtime for all Plotato rendering backends.

# Arguments
- `dir::AbstractString`: Directory containing custom font files.

# Returns
- `Int`: Number of newly registered font files discovered in `dir`.

# Examples
```julia
using Plotato

font_dir = "assets/fonts"
if isdir(font_dir)
    n_fonts = register_font_dir!(font_dir)
    println("Loaded custom font files: ", n_fonts)
end
fig, ax = subplots(1, 1; figsize=(5.0, 3.2))
plot!(ax, range(0.0, 8.0, length=80), sin.(range(0.0, 8.0, length=80)))
```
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
    journal_preset!(fig::Figure, name; columns=1.0, aspect=nothing) -> Figure
    journal_preset!(ax::Axes, name; columns=1.0, aspect=nothing) -> Axes

Apply a curated publication journal layout preset (`"nature"`, `"science"`,
`"pnas"`, `"ieee"`, `"aps"`, `"cell"`, `"lancet"`, `"nejm"`) setting exact
physical width (from `columns`), height, print DPI (`300.0`), and journal
typography and stroke styling.

# Arguments
- `fig::Figure`: Target figure (or `ax::Axes` to apply the preset to its parent figure).
- `name::Union{AbstractString, Symbol}`: Journal preset name (e.g. `"nature"`, `"science"`, `"ieee"`).

# Keywords
- `columns::Real = 1.0`: Column span multiplier (`1.0` single-column, `1.5` intermediate, `2.0` double-column).
- `aspect::Union{Nothing, Real} = nothing`: Optional height-to-width aspect ratio override.

# Returns
- `Figure` (or `Axes`): The mutated handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1)
journal_preset!(fig, "nature"; columns=1.0, aspect=0.72)
t_ms = range(0.0, 40.0, length=120)
voltage = -70.0 .+ 95.0 .* exp.(-((t_ms .- 10.0) ./ 2.2).^2) .- 12.0 .* exp.(-((t_ms .- 15.0) ./ 4.0).^2)
plot!(ax, t_ms, voltage; color="#1b6ca8", linewidth=1.2, label="Soma Vm")
format!(ax; title="Action Potential", xlabel="Time (ms)", ylabel="Membrane potential (mV)")
```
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
    apply_patch!(fig::Figure, patch_json::AbstractString) -> Figure

Atomically apply an RFC 6902 JSON Patch document to `fig` in place.
If any patch operation or post-patch spec validation fails, `fig` remains
completely unmodified and an error is thrown.

# Arguments
- `fig::Figure`: Target Plotato figure to update in place.
- `patch_json::AbstractString`: JSON array of RFC 6902 patch operations (`add`, `replace`, `remove`).

# Returns
- `Figure`: The updated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
x = range(0.0, 6.0, length=80)
plot!(ax, x, cos.(x); label="Original")
patch = "[{\"op\":\"replace\",\"path\":\"/axes/0/title\",\"value\":\"Patched Cosmology Fit\"}]"
apply_patch!(fig, patch)
svg = to_svg(fig)
```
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

# ---------------------------------------------------------------------------
# Rendering & file export
# ---------------------------------------------------------------------------

"""
    to_svg(fig::Figure) -> String

Render `fig` to a self-contained publication-grade vector SVG document string.

# Arguments
- `fig::Figure`: Plotato figure to render.

# Returns
- `String`: Complete UTF-8 SVG XML markup.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
freq = range(1.0, 100.0, length=100)
plot!(ax, freq, 1.0 ./ (1.0 .+ (freq ./ 20.0).^2); color="#2b5b84")
format!(ax; title="Lorentzian Line Profile", xlabel="Frequency (MHz)", ylabel="Intensity (AU)")
svg = to_svg(fig)
```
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

Render `fig` to RGBA8 PNG bytes using Plotato's primary rasterizer.

# Arguments
- `fig::Figure`: Plotato figure to rasterize.

# Keywords
- `dpi::Real = 0.0`: Output resolution in dots per inch (`0.0` inherits `fig.dpi`).

# Returns
- `Vector{UInt8}`: Encoded PNG image bytes.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4), dpi=150.0)
x = range(-3.0, 3.0, length=100)
plot!(ax, x, exp.(-0.5 .* x.^2) ./ sqrt(2pi); color="#1b6ca8")
format!(ax; title="Gaussian Kernel", xlabel="z-score", ylabel="Density")
png_bytes = to_png(fig; dpi=300.0)
```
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

Render `fig` to RGBA8 PNG bytes via the deterministic pure-Rust CPU rasterizer
without initializing a GPU context, ideal for headless servers and CI pipelines.

# Arguments
- `fig::Figure`: Plotato figure to rasterize.

# Keywords
- `dpi::Real = 0.0`: Output resolution in dots per inch (`0.0` inherits `fig.dpi`).

# Returns
- `Vector{UInt8}`: Encoded PNG image bytes.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
t = range(0.0, 24.0, length=96)
temp_c = 14.0 .+ 6.5 .* sin.((t .- 9.0) .* (2pi / 24.0))
plot!(ax, t, temp_c; color="#d95f02")
format!(ax; title="Diurnal Air Temperature", xlabel="Hour of day (h)", ylabel="Temperature (deg C)")
png_bytes = to_png_cpu(fig; dpi=200.0)
```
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
    to_tiff(fig::Figure; dpi=0.0, compression="lzw", alpha=false) -> Vector{UInt8}

Render `fig` to publication lossless TIFF bytes suitable for journal submission.

# Arguments
- `fig::Figure`: Plotato figure to rasterize.

# Keywords
- `dpi::Real = 0.0`: Output resolution in dots per inch (`0.0` inherits `fig.dpi`).
- `compression::Union{AbstractString, Nothing} = "lzw"`: Lossless TIFF codec (`"lzw"`, `"deflate"`, or `"none"`).
- `alpha::Bool = false`: If `false`, writes 3-channel RGB8 (preferred by print journals); if `true`, writes RGBA8.

# Returns
- `Vector{UInt8}`: Encoded lossless TIFF bytes.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1)
journal_preset!(fig, "science"; columns=1.0)
x = range(0.0, 10.0, length=100)
plot!(ax, x, 1.0 .- exp.(-0.35 .* x); color="#1b6ca8")
format!(ax; title="Adsorption Kinetics", xlabel="Time (min)", ylabel="Fractional coverage")
tiff_bytes = to_tiff(fig; dpi=300.0, compression="lzw", alpha=false)
```
"""
function to_tiff(
    fig::Figure;
    dpi::Real = 0.0,
    compression::Union{AbstractString, Nothing} = "lzw",
    alpha::Bool = false,
)::Vector{UInt8}
    comp = compression === nothing ? C_NULL : String(compression)
    buf = GC.@preserve fig comp ccall(
        _sym(:plotato_render_tiff),
        PlotatoBuffer,
        (Ptr{Cvoid}, Cdouble, Cstring, Bool),
        fig,
        Float64(dpi),
        comp === C_NULL ? C_NULL : Base.unsafe_convert(Cstring, comp),
        alpha,
    )
    return _take_bytes(buf)
end

"""
    to_tiff_cpu(fig::Figure; dpi=0.0, compression="lzw", alpha=false) -> Vector{UInt8}

Render `fig` to publication lossless TIFF bytes using the pure-Rust CPU rasterizer
without initializing a GPU context.

# Arguments
- `fig::Figure`: Plotato figure to rasterize.

# Keywords
- `dpi::Real = 0.0`: Output resolution in dots per inch (`0.0` inherits `fig.dpi`).
- `compression::Union{AbstractString, Nothing} = "lzw"`: Lossless TIFF codec (`"lzw"`, `"deflate"`, or `"none"`).
- `alpha::Bool = false`: Emit 3-channel RGB8 (`false`) or 4-channel RGBA8 (`true`).

# Returns
- `Vector{UInt8}`: Encoded lossless TIFF bytes.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 3.4), dpi=300.0)
z = [exp(-0.08 * ((i - 12)^2 + (j - 12)^2)) for i in 1:24, j in 1:24]
heatmap!(ax, z; cmap="viridis")
format!(ax; title="Beam Profile", xlabel="Pixel X", ylabel="Pixel Y")
tiff_bytes = to_tiff_cpu(fig; dpi=300.0, compression="deflate")
```
"""
function to_tiff_cpu(
    fig::Figure;
    dpi::Real = 0.0,
    compression::Union{AbstractString, Nothing} = "lzw",
    alpha::Bool = false,
)::Vector{UInt8}
    comp = compression === nothing ? C_NULL : String(compression)
    buf = GC.@preserve fig comp ccall(
        _sym(:plotato_render_tiff_cpu),
        PlotatoBuffer,
        (Ptr{Cvoid}, Cdouble, Cstring, Bool),
        fig,
        Float64(dpi),
        comp === C_NULL ? C_NULL : Base.unsafe_convert(Cstring, comp),
        alpha,
    )
    return _take_bytes(buf)
end

"""
    to_pdf(fig::Figure) -> Vector{UInt8}

Render `fig` to a vector PDF 1.7 document suitable for LaTeX manuscripts and print.

# Arguments
- `fig::Figure`: Plotato figure to render.

# Returns
- `Vector{UInt8}`: Complete PDF file bytes.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 3.2))
k = range(0.0, 4pi, length=160)
plot!(ax, k, sin.(k) ./ (1.0 .+ 0.15 .* k); color="#2b5b84")
format!(ax; title="Spatial Autocorrelation", xlabel="Lag distance (km)", ylabel="Correlation")
pdf_bytes = to_pdf(fig)
```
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

Render `fig` to a standalone interactive HTML5 document with pan/zoom and
hover-tooltip controls.

# Arguments
- `fig::Figure`: Plotato figure to render.

# Returns
- `String`: Complete standalone HTML5 document string.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.6))
t = range(0.0, 20.0, length=150)
plot!(ax, t, sin.(t) .+ 0.35 .* cos.(3.0 .* t); label="Telemetry")
format!(ax; title="Interactive Sensor Trace", xlabel="Time (s)", ylabel="Signal (V)")
html_doc = to_html(fig)
```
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
(without `<!doctype html>`, `<html>`, or `<body>` wrappers), designed for
Pluto.jl, IJulia, Quarto, and multi-figure HTML dashboards.

# Arguments
- `fig::Figure`: Plotato figure to render.

# Returns
- `String`: Scoped HTML fragment ready to embed inline.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.5, 3.4))
x = range(0.0, 10.0, length=100)
plot!(ax, x, log1p.(x); color="#1b9e77", label="Response")
format!(ax; title="Notebook Panel", xlabel="Concentration (uM)", ylabel="log(1 + C)")
fragment = to_embed_html(fig)
```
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
    savefig(fig::Figure, path::AbstractString; dpi=0.0, compression="lzw", alpha=false) -> String

Render and write `fig` to disk at `path`, dispatching automatically on the
file extension (`.svg`, `.png`, `.tif`/`.tiff`, `.pdf`, `.html`/`.htm`, or `.json`).

# Arguments
- `fig::Figure`: Plotato figure to export.
- `path::AbstractString`: Destination file path whose extension selects the output format.

# Keywords
- `dpi::Real = 0.0`: Raster DPI for `.png` and `.tif`/`.tiff` exports (`0.0` inherits `fig.dpi`).
- `compression::Union{AbstractString, Nothing} = "lzw"`: Lossless TIFF compression codec (`"lzw"`, `"deflate"`, or `"none"`).
- `alpha::Bool = false`: Include an alpha channel in TIFF exports (`false` writes RGB8).

# Returns
- `String`: The written destination `path`.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.5, 3.5), dpi=200.0)
x = range(0.0, 2pi, length=120)
plot!(ax, x, sin.(x); color="#1b6ca8", label="Measured")
format!(ax; title="Harmonic Wave", xlabel="Phase (rad)", ylabel="Amplitude")
out_path = savefig(fig, joinpath(tempdir(), "harmonic_wave.svg"))
```
"""
function savefig(
    fig::Figure,
    path::AbstractString;
    dpi::Real = 0.0,
    compression::Union{AbstractString, Nothing} = "lzw",
    alpha::Bool = false,
)::String
    ext = lowercase(splitext(path)[2])
    if ext == ".svg"
        write(path, to_svg(fig))
    elseif ext == ".png"
        write(path, to_png(fig; dpi = dpi))
    elseif ext == ".tif" || ext == ".tiff"
        write(path, to_tiff(fig; dpi = dpi, compression = compression, alpha = alpha))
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
                "(expected .svg, .png, .tif, .tiff, .pdf, .html, or .json)",
            ),
        )
    end
    return String(path)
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
