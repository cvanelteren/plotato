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
