# ---------------------------------------------------------------------------
# Patchwork figure composition (`compose`, `compose_h`, `compose_v`, `|`, `/`)
# ---------------------------------------------------------------------------

"""
    Spacer

Empty placeholder cell for patchwork figure composition. Construct with
[`spacer()`](@ref) and combine with figures via `|`, `/`, [`compose_h`](@ref),
[`compose_v`](@ref), or [`compose`](@ref).

# Examples
```julia
using Plotato

fig1, ax1 = subplots(1, 1; figsize=(3.5, 2.8))
t = range(0.0, 6.0, length=60)
plot!(ax1, t, sin.(t); color="#1b6ca8")
plate = compose([fig1 spacer()]; width_ratios=[2.0, 1.0])
```
"""
struct Spacer end

"""
    spacer() -> Spacer

Create an empty [`Spacer`](@ref) placeholder cell for patchwork figure
composition (`spacer() | fig`, `fig / spacer()`, or inside [`compose`](@ref)).

# Returns
- `Spacer`: Empty layout placeholder cell.

# Examples
```julia
using Plotato

fig_a, ax_a = subplots(1, 1; figsize=(3.6, 2.8))
x = range(0.0, 5.0, length=60)
plot!(ax_a, x, exp.(-0.4 .* x); color="#2b5b84")
plate = fig_a | spacer()
```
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

Compose a sequence of figures horizontally (`figs[1] | figs[2] | ...`) without
mutating the input figures. Elements may be [`Figure`](@ref), [`Spacer`](@ref),
or `nothing`.

# Arguments
- `figs::AbstractVector`: Non-empty vector of figures or spacers arranged left to right.

# Keywords
- `width_ratios`: Optional positive relative column width weights matching `length(figs)` (default `nothing`).

# Returns
- `Figure`: Newly composed multi-panel figure.

# Examples
```julia
using Plotato

f1, a1 = subplots(1, 1; figsize=(3.6, 3.0))
f2, a2 = subplots(1, 1; figsize=(3.6, 3.0))
t = range(0.0, 8.0, length=80)
plot!(a1, t, sin.(t); color="#1b6ca8")
plot!(a2, t, cos.(t); color="#d95f02")
combined = compose_h([f1, f2]; width_ratios=[1.4, 1.0])
```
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

Compose a sequence of figures vertically (`figs[1] / figs[2] / ...`) without
mutating the input figures. Elements may be [`Figure`](@ref), [`Spacer`](@ref),
or `nothing`.

# Arguments
- `figs::AbstractVector`: Non-empty vector of figures or spacers stacked top to bottom.

# Keywords
- `height_ratios`: Optional positive relative row height weights matching `length(figs)` (default `nothing`).

# Returns
- `Figure`: Newly composed vertically stacked figure.

# Examples
```julia
using Plotato

f_top, a_top = subplots(1, 1; figsize=(5.2, 2.6))
f_bot, a_bot = subplots(1, 1; figsize=(5.2, 2.0))
t = range(0.0, 10.0, length=100)
plot!(a_top, t, sin.(t); color="#1b6ca8")
plot!(a_bot, t, 0.2 .* cos.(3.0 .* t); color="#c0392b")
stacked = compose_v([f_top, f_bot]; height_ratios=[2.0, 1.0])
```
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

Compose a 2D `Matrix` of figures/spacers, a `Vector` of row vectors (including
jagged rows), or a 1D `Vector` of figures into a unified publication plate with
optional panel lettering and shared legend collection.

# Arguments
- `grid::AbstractMatrix`: 2D grid (or nested row vector / 1D vector) of [`Figure`](@ref), [`Spacer`](@ref), or `nothing` cells.

# Keywords
- `width_ratios`: Optional positive relative column width weights (default `nothing`).
- `height_ratios`: Optional positive relative row height weights (default `nothing`).
- `abc`: Automatic subplot tag format (`true` / `"a"`, `"A"`, `"(a)"`, or `nothing` to disable).
- `suptitle`: Optional figure-wide super-title string (default `nothing`).
- `collect_legends`: Collect panel legends onto a shared edge (`true` / `"bottom"`, `"right"`, `"top"`, or `nothing`).

# Returns
- `Figure`: Newly composed publication plate figure.

# Examples
```julia
using Plotato

f1, a1 = subplots(1, 1; figsize=(3.4, 2.8))
f2, a2 = subplots(1, 1; figsize=(3.4, 2.8))
x = range(0.0, 6.0, length=80)
plot!(a1, x, exp.(-0.3 .* x); label="Control", color="#1b6ca8")
plot!(a2, x, exp.(-0.6 .* x); label="Treated", color="#d95f02")
plate = compose([f1 f2]; width_ratios=[1.0, 1.0], abc="A", suptitle="Kinetic Plate", collect_legends="bottom")
```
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

Simulate how an 8-bit sRGB color `(r, g, b)` appears under Color Vision
Deficiency using physiologically calibrated Machado/Brettel matrices.

# Arguments
- `r::Integer`: Red channel intensity in `0..255`.
- `g::Integer`: Green channel intensity in `0..255`.
- `b::Integer`: Blue channel intensity in `0..255`.

# Keywords
- `kind::Union{AbstractString, Symbol} = "deuteranopia"`: CVD condition (`"protanopia"`, `"deuteranopia"`, `"tritanopia"`, or `"achromatopsia"`).
- `severity::Real = 1.0`: Deficiency severity in `[0.0, 1.0]` (`1.0` = full dichromacy).

# Returns
- `NTuple{3, UInt8}`: Simulated `(r_out, g_out, b_out)` sRGB triplet.

# Examples
```julia
using Plotato

red_sim = simulate_cvd(214, 39, 40; kind="deuteranopia", severity=1.0)
green_sim = simulate_cvd(44, 160, 44; kind="deuteranopia", severity=1.0)
println("Deuteranopia RGB: red=", red_sim, " green=", green_sim)
```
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

Run Plotato's pure-Rust publication and accessibility QA linter on `fig` and
return a structured JSON `CheckReport` detailing typography, overlap, contrast,
and CVD palette diagnostics.

# Arguments
- `fig::Figure`: Plotato figure to audit.

# Keywords
- `journal::Union{Nothing, AbstractString, Symbol} = nothing`: Optional journal guideline profile (`"nature"`, `"science"`, `"ieee"`, `"pnas"`).
- `cvd::Bool = true`: Audit series palette distinguishability under protanopia, deuteranopia, and tritanopia.
- `min_font_pt::Union{Nothing, Real} = nothing`: Optional minimum allowed font size in points.

# Returns
- `String`: JSON-encoded `CheckReport` containing issue severities and recommendations.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(3.5, 2.6), dpi=300.0)
x = range(0.0, 10.0, length=80)
plot!(ax, x, sin.(x); color="#1b6ca8", label="Series A")
plot!(ax, x, cos.(x); color="#d95f02", label="Series B")
format!(ax; title="QA Checked Panel", xlabel="Time (s)", ylabel="Signal (AU)")
report_json = check_figure(fig; journal="nature", cvd=true, min_font_pt=6.0)
```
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

Render `fig` to RGBA8 PNG bytes with physiologically accurate Color Vision
Deficiency simulation applied directly to the rasterized image.

# Arguments
- `fig::Figure`: Plotato figure to rasterize and simulate.

# Keywords
- `kind::Union{AbstractString, Symbol} = "deuteranopia"`: Deficiency type (`"protanopia"`, `"deuteranopia"`, `"tritanopia"`, or `"achromatopsia"`).
- `severity::Real = 1.0`: Simulation strength in `[0.0, 1.0]`.
- `dpi::Union{Nothing, Real} = nothing`: Optional output resolution in DPI (`nothing` uses `fig.dpi`).

# Returns
- `Vector{UInt8}`: CVD-simulated PNG image bytes.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
x = range(0.0, 6.0, length=80)
plot!(ax, x, sin.(x); color="#0072B2", label="Okabe-Ito Blue")
plot!(ax, x, cos.(x); color="#D55E00", label="Okabe-Ito Vermillion")
format!(ax; title="CVD-Safe Palette Verification", xlabel="x", ylabel="y")
png_bytes = to_cvd_png(fig; kind="deuteranopia", severity=1.0, dpi=150.0)
```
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

Render `fig` under Color Vision Deficiency simulation and write the resulting
PNG bytes to `path`.

# Arguments
- `fig::Figure`: Plotato figure to simulate and export.
- `path::AbstractString`: Output PNG file path.

# Keywords
- `kind::Union{AbstractString, Symbol} = "deuteranopia"`: Deficiency type (`"protanopia"`, `"deuteranopia"`, `"tritanopia"`, or `"achromatopsia"`).
- `severity::Real = 1.0`: Simulation strength in `[0.0, 1.0]`.
- `dpi::Union{Nothing, Real} = nothing`: Optional output resolution in DPI (`nothing` uses `fig.dpi`).

# Returns
- `String`: The written output file path.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
x = range(0.0, 8.0, length=90)
plot!(ax, x, exp.(-0.2 .* x); color="#0072B2", label="Group A")
plot!(ax, x, exp.(-0.5 .* x); color="#E69F00", label="Group B")
out = save_cvd_png(fig, joinpath(tempdir(), "deutan_preview.png"); kind="deuteranopia", dpi=150.0)
```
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
