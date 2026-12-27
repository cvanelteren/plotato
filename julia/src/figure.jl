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

# ---------------------------------------------------------------------------
# Rendering & file export
# ---------------------------------------------------------------------------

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
    to_tiff(fig::Figure; dpi=0.0, compression="lzw", alpha=false) -> Vector{UInt8}

Render `fig` to publication lossless TIFF bytes at `dpi` (`0.0` uses the figure's
configured DPI) with `compression` (`"lzw"`, `"deflate"`, or `"none"`) and optional
alpha channel (`alpha=false` emits 3-channel RGB8 for journal submission).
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

Render `fig` to publication lossless TIFF bytes via the pure-Rust CPU rasterizer
at `dpi` (`0.0` uses the figure's configured DPI), without initializing a GPU context.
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
    savefig(fig::Figure, path::AbstractString; dpi=0.0, compression="lzw", alpha=false) -> String

Render and write `fig` to `path`, dispatching automatically on extension
(`.svg`, `.png`, `.tif`/`.tiff`, `.pdf`, `.html`/`.htm`, `.json`). Returns `path`.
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
