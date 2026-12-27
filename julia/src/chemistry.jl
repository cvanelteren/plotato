"""
    format_chem_formula(expr::AbstractString) -> String

Format an mhchem-like chemical formula or reaction equation (e.g. `"H2SO4"`,
`"Fe^3+"`, `"2 H2 + O2 -> 2 H2O"`) into clean Unicode subscript/superscript
typography.

# Arguments
- `expr::AbstractString`: Plain-text chemical formula or reaction string.

# Returns
- `String`: Unicode-formatted formula suitable for titles, labels, and legends.

# Examples
```julia
using Plotato

rxn = format_chem_formula("2 H2 + O2 -> 2 H2O")
fig, ax = subplots(1, 1; figsize=(5.4, 3.3))
t = range(0.0, 10.0, length=80)
plot!(ax, t, 1.0 .- exp.(-0.35 .* t); color="#1b6ca8", label=format_chem_formula("H2O"))
format!(ax; title=rxn, xlabel="Time (s)", ylabel="Product fraction")
legend!(ax; loc="lower right")
```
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

Plot a 1D nuclear magnetic resonance (NMR) spectrum `(ppm, intensity)` on `ax`
with IUPAC right-to-left chemical shift orientation and optional peak picking.

# Arguments
- `ax::Axes`: Target subplot axes.
- `ppm::AbstractVector{<:Real}`: Chemical shift coordinates in parts per million (ppm).
- `intensity::AbstractVector{<:Real}`: Spectral signal intensity matching `length(ppm)`.

# Keywords
- `invert_x::Bool = true`: Orient chemical shift decreasing left-to-right per IUPAC convention.
- `auto_pick_peaks::Bool = true`: Automatically detect and annotate prominent resonances.
- `color::Union{Nothing, AbstractString} = nothing`: Spectrum trace color override.
- `linewidth::Real = 1.1`: Trace width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the spectrum.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.4))
ppm = range(0.5, 5.0, length=450)
lor(x, x0, g, h) = h ./ (1.0 .+ ((x .- x0) ./ g).^2)
sig = lor(ppm, 1.24, 0.03, 1.0) .+ lor(ppm, 3.68, 0.035, 0.72) .+ lor(ppm, 2.61, 0.04, 0.45)
nmr_spectrum!(ax, ppm, sig; invert_x=true, auto_pick_peaks=true, color="#1b6ca8", label="Ethanol 1H")
format!(ax; title="1H NMR Spectrum (400 MHz, CDCl3)", xlabel="Chemical shift (ppm)", ylabel="Intensity (AU)")
```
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

Plot an FTIR infrared absorption or transmittance spectrum `(wavenumber_cm1, response)`
on `ax` with standard descending wavenumber orientation and optional functional-group
reference bands.

# Arguments
- `ax::Axes`: Target subplot axes.
- `wavenumber_cm1::AbstractVector{<:Real}`: Wavenumber grid in `cm^-1` (typically `4000..400`).
- `response::AbstractVector{<:Real}`: Percent transmittance (`transmittance=true`) or absorbance (`false`).

# Keywords
- `transmittance::Bool = true`: Interpret `response` as percent transmittance (`true`) or absorbance (`false`).
- `show_bands::Bool = true`: Shade characteristic IR functional-group regions (O-H, C=O, C-H).
- `color::Union{Nothing, AbstractString} = nothing`: Spectrum trace color override.
- `linewidth::Real = 1.2`: Trace width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the spectrum.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.4, 3.5))
wn = range(400.0, 4000.0, length=420)
trans = 96.0 .- 48.0 .* exp.(-((wn .- 1715.0) ./ 35.0).^2) .- 36.0 .* exp.(-((wn .- 3350.0) ./ 130.0).^2)
ir_spectrum!(ax, wn, trans; transmittance=true, show_bands=true, color="#2b5b84", label="Carboxylic acid")
format!(ax; title="FTIR Transmittance Spectrum", xlabel="Wavenumber (cm^-1)", ylabel="Transmittance (%)")
```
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

Plot an electrochemical cyclic voltammogram `(potential, current)` on `ax`
following either IUPAC (`iupac=true`) or US polarographic sign conventions with
optional anodic/cathodic peak detection.

# Arguments
- `ax::Axes`: Target subplot axes.
- `potential::AbstractVector{<:Real}`: Applied electrode potential sequence (e.g. V vs Ag/AgCl).
- `current::AbstractVector{<:Real}`: Measured Faradaic current matching `length(potential)`.

# Keywords
- `iupac::Bool = true`: Orient positive potentials right and oxidative current upward (`true`), or classic US convention (`false`).
- `detect_peaks::Bool = true`: Automatically locate and mark anodic (`Epa`) and cathodic (`Epc`) peaks.
- `color::Union{Nothing, AbstractString} = nothing`: Curve color override.
- `linewidth::Real = 1.8`: Curve stroke width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label (e.g. scan rate).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
fwd = collect(range(-0.2, 0.8, length=90))
rev = reverse(fwd)
e_pot = vcat(fwd, rev)
i_fwd = 42.0 .* exp.(-((fwd .- 0.34) ./ 0.11).^2) .+ 3.0 .* fwd
i_rev = -38.0 .* exp.(-((rev .- 0.27) ./ 0.11).^2) .- 2.0
cyclic_voltammetry!(ax, e_pot, vcat(i_fwd, i_rev); iupac=true, detect_peaks=true, label="50 mV/s")
format!(ax; title="Ferrocene/Ferrocenium Redox Couple", xlabel="Potential (V vs Ag/AgCl)", ylabel="Current (uA)")
```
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

Plot an electrochemical impedance spectroscopy (EIS) Nyquist diagram (`Z'` vs
`-Z''`) on `ax` with equal-aspect axes and optional Randles semicircle fitting.

# Arguments
- `ax::Axes`: Target subplot axes.
- `z_real::AbstractVector{<:Real}`: Real impedance component `Z'` in Ohms.
- `z_imag::AbstractVector{<:Real}`: Imaginary impedance component `Z''` in Ohms matching `length(z_real)`.

# Keywords
- `fit_randles::Bool = false`: Overlay a fitted Randles equivalent-circuit semicircle when `true`.
- `color::Union{Nothing, AbstractString} = nothing`: Curve and marker color override.
- `marker_size::Real = 4.5`: Marker radius in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the EIS sweep.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 4.4))
freqs = 10.0 .^ range(-1.0, 5.0, length=45)
w = 2pi .* freqs
rs, rct, cdl = 12.0, 85.0, 2.5e-5
z = rs .+ rct ./ (1.0 .+ im .* w .* rct .* cdl)
nyquist!(ax, real.(z), imag.(z); fit_randles=true, color="#1b6ca8", label="Cell A")
format!(ax; title="EIS Nyquist Spectrum", xlabel="Z' (Ohm)", ylabel="-Z'' (Ohm)")
```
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

Plot an Arrhenius chemical kinetics regression (`ln(k)` or `log10(k)` vs
`1000 / T`) with activation energy `Ea` estimation, optional 95% confidence
envelope, and secondary top Celsius scale.

# Arguments
- `ax::Axes`: Target subplot axes.
- `temperatures_k::AbstractVector{<:Real}`: Absolute reaction temperatures in Kelvin (`> 0`).
- `rate_constants::AbstractVector{<:Real}`: Positive measured reaction rate constants matching `length(temperatures_k)`.

# Keywords
- `log10_mode::Bool = false`: Plot `log10(k)` when `true` instead of natural log `ln(k)`.
- `show_confidence_band::Bool = true`: Shade the 95% linear regression confidence band.
- `show_celsius_top::Bool = true`: Add a secondary top axis displaying temperatures in degrees Celsius.
- `color::Union{Nothing, AbstractString} = nothing`: Regression line and marker color override.
- `label::Union{Nothing, AbstractString} = nothing`: Legend entry label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
temps = [298.0, 313.0, 328.0, 343.0, 358.0, 373.0]
rates = 2.5e9 .* exp.(-62000.0 ./ (8.314 .* temps))
arrhenius!(ax, temps, rates; show_confidence_band=true, show_celsius_top=true, label="Hydrolysis")
format!(ax; title="Arrhenius Activation Energy Fit", xlabel="1000 / T (K^-1)", ylabel="ln(k)")
```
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

Draw a horizontal isothermal phase-equilibrium tie-line between phase
compositions `x_alpha` and `x_beta` at `temperature` with lever-rule phase
fraction brackets around bulk composition `x0`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x_alpha::Real`: Equilibrium composition of the left (`alpha`) phase boundary.
- `x_beta::Real`: Equilibrium composition of the right (`beta`) phase boundary.
- `temperature::Real`: Isotherm vertical coordinate (e.g. temperature in K or deg C).
- `x0::Real`: Overall bulk composition between `x_alpha` and `x_beta`.

# Keywords
- `alpha_name::AbstractString = "\\alpha"`: Label for the left phase boundary.
- `beta_name::AbstractString = "\\beta"`: Label for the right phase boundary.
- `show_brackets::Bool = true`: Annotate lever-rule phase fraction brackets when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.8))
comp = range(0.0, 1.0, length=80)
plot!(ax, comp, 600.0 .+ 320.0 .* comp .- 120.0 .* comp.^2; color="#1b6ca8", label="Liquidus")
plot!(ax, comp, 600.0 .+ 120.0 .* comp .+ 80.0 .* comp.^2; color="#c0392b", label="Solidus")
tie_line!(ax, 0.28, 0.66, 720.0, 0.45; alpha_name="L", beta_name="alpha", show_brackets=true)
format!(ax; title="Binary Alloy Lever Rule", xlabel="Mole fraction B", ylabel="Temperature (K)")
```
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

Render a built-in 2D skeletal chemical structure (`"water"`, `"benzene"`,
`"caffeine"`, or `"aspirin"`) onto `ax`, either filling the full axes panel or
placed as an inset bounding box `(x, y, width, height)`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `name::Union{AbstractString, Symbol}`: Built-in molecule preset name (`"water"`, `"benzene"`, `"caffeine"`, `"aspirin"`).

# Keywords
- `x::Real = NaN`: Optional inset lower-left X coordinate in data units (`NaN` uses full-axes layout).
- `y::Real = NaN`: Optional inset lower-left Y coordinate in data units.
- `width::Real = NaN`: Optional inset width in data units (`NaN` fills the panel).
- `height::Real = NaN`: Optional inset height in data units (`NaN` fills the panel).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(4.6, 4.0))
molecule2d!(ax, "caffeine")
format!(ax; title="Caffeine Skeletal Structure")
```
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

Plot a reaction coordinate or Jablonski free-energy level diagram on `ax` with
horizontal state levels, dashed/curved connectors, and optional barrier brackets.

# Arguments
- `ax::Axes`: Target subplot axes.
- `pathways::AbstractVector`: Either a vector of pathway dicts/NamedTuples containing `:states` (plus optional `:name`, `:color`, `:linestyle`) or a single pathway's vector of `(label, energy)` tuples / state dicts.

# Keywords
- `brackets::Union{Nothing, AbstractVector} = nothing`: Optional vector of energy-difference bracket specs connecting state indices.
- `connector_style::Union{AbstractString, Symbol} = "dashed"`: Connector line style between sequential states (`"dashed"`, `"solid"`, `"curved"`).
- `level_width::Real = 0.42`: Horizontal bar width of each energy level in coordinate step units.
- `show_values::Bool = true`: Print numerical energy values beside each level.
- `show_labels::Bool = true`: Print state name labels under each level.
- `show_zero_line::Bool = false`: Draw a reference horizontal line at energy `0.0`.
- `show_legend::Bool = true`: Display a pathway legend when multiple pathways are plotted.
- `units::Union{Nothing, AbstractString} = "kcal/mol"`: Energy unit suffix displayed on axis and annotations.
- `energy_label::Union{Nothing, AbstractString} = nothing`: Custom Y-axis title override.
- `energy_symbol::Union{Nothing, AbstractString} = nothing`: Custom thermodynamic symbol prefix (e.g. `"Delta G"`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
states = [("Reactants", 0.0), ("TS1", 18.4), ("Int", 6.2), ("TS2", 14.1), ("Products", -9.5)]
energy_diagram!(ax, states; connector_style="dashed", show_zero_line=true, units="kcal/mol")
format!(ax; title="Catalytic Cycle Free Energy Profile", xlabel="Reaction coordinate")
```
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

Plot a head-to-tail tandem mass-spectrometry (MS/MS) mirror plot comparing an
experimental query spectrum (upward) against a library reference spectrum
(downward), highlighting matched fragment ions and spectral cosine similarity.

# Arguments
- `ax::Axes`: Target subplot axes.
- `query_mz::AbstractVector{<:Real}`: Query fragment mass-to-charge (`m/z`) values.
- `query_int::AbstractVector{<:Real}`: Query fragment intensities matching `length(query_mz)`.
- `ref_mz::AbstractVector{<:Real}`: Reference library fragment `m/z` values.
- `ref_int::AbstractVector{<:Real}`: Reference library fragment intensities matching `length(ref_mz)`.

# Keywords
- `mz_tolerance::Real = 0.02`: Matching tolerance in Daltons (`m/z`) for fragment ion alignment.
- `show_cosine_badge::Bool = true`: Display the computed spectral cosine similarity badge.
- `show_peak_labels::Bool = true`: Annotate top matched fragment `m/z` peaks.
- `query_label::Union{Nothing, AbstractString} = nothing`: Label for the top query spectrum.
- `ref_label::Union{Nothing, AbstractString} = nothing`: Label for the inverted reference spectrum.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
qmz = [110.07, 138.06, 152.08, 195.09]
qint = [28.0, 64.0, 42.0, 100.0]
rmz = [110.07, 138.07, 152.08, 195.09]
rint = [30.0, 61.0, 39.0, 100.0]
ms_mirror!(ax, qmz, qint, rmz, rint; mz_tolerance=0.02, query_label="Sample MS2", ref_label="Library")
format!(ax; title="Caffeine MS/MS Spectral Match", xlabel="m/z", ylabel="Relative intensity (%)")
```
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

Plot the electrochemical impedance spectroscopy (EIS) Bode magnitude curve
(`|Z|` vs `frequencies` on log-log axes) on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `frequencies::AbstractVector{<:Real}`: Positive AC excitation frequencies in Hz.
- `z_real::AbstractVector{<:Real}`: Real impedance component `Z'` in Ohms matching `length(frequencies)`.
- `z_imag::AbstractVector{<:Real}`: Imaginary impedance component `Z''` in Ohms matching `length(frequencies)`.

# Keywords
- `color::Union{Nothing, AbstractString} = nothing`: Curve color override.
- `linewidth::Real = 1.6`: Line width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the trace.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.4))
freqs = 10.0 .^ range(-1.0, 5.0, length=50)
z = 10.0 .+ 90.0 ./ (1.0 .+ im .* (2pi .* freqs) .* 90.0 .* 2e-5)
bode_magnitude!(ax, freqs, real.(z), imag.(z); color="#1b6ca8", label="Randles cell")
format!(ax; title="EIS Bode Magnitude", xlabel="Frequency (Hz)", ylabel="|Z| (Ohm)")
```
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

Plot the EIS Bode phase angle (`-phase` or `phase` in degrees vs `frequencies`)
on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `frequencies::AbstractVector{<:Real}`: Positive AC excitation frequencies in Hz.
- `z_real::AbstractVector{<:Real}`: Real impedance component `Z'` in Ohms.
- `z_imag::AbstractVector{<:Real}`: Imaginary impedance component `Z''` in Ohms.

# Keywords
- `negate_phase::Bool = true`: Plot `-phase` positive upward per electrochemistry convention.
- `show_45deg_line::Bool = false`: Draw a dashed reference line at 45 degrees (Warburg diffusion signature).
- `color::Union{Nothing, AbstractString} = nothing`: Curve color override.
- `linewidth::Real = 1.6`: Line width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.4))
freqs = 10.0 .^ range(-1.0, 5.0, length=50)
z = 10.0 .+ 90.0 ./ (1.0 .+ im .* (2pi .* freqs) .* 90.0 .* 2e-5)
bode_phase!(ax, freqs, real.(z), imag.(z); show_45deg_line=true, color="#d95f02", label="Phase")
format!(ax; title="EIS Bode Phase", xlabel="Frequency (Hz)", ylabel="-Phase (deg)")
```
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

Convenience helper plotting synchronized EIS Bode magnitude on `ax_mag` and
Bode phase angle on `ax_phase`.

# Arguments
- `ax_mag::Axes`: Target axes for impedance magnitude `|Z|`.
- `ax_phase::Axes`: Target axes for impedance phase angle.
- `frequencies::AbstractVector{<:Real}`: Positive AC excitation frequencies in Hz.
- `z_real::AbstractVector{<:Real}`: Real impedance component `Z'` in Ohms.
- `z_imag::AbstractVector{<:Real}`: Imaginary impedance component `Z''` in Ohms.

# Keywords
- `negate_phase::Bool = true`: Plot `-phase` upward on `ax_phase`.
- `show_45deg_line::Bool = false`: Draw a 45-degree reference line on `ax_phase`.
- `color::Union{Nothing, AbstractString} = nothing`: Shared trace color override.
- `linewidth::Real = 1.6`: Stroke width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label on both panels.

# Returns
- `Tuple{Axes, Axes}`: Pair `(ax_mag, ax_phase)`.

# Examples
```julia
using Plotato

fig, axs = subplots(2, 1; figsize=(6.0, 5.2))
freqs = 10.0 .^ range(-1.0, 5.0, length=50)
z = 12.0 .+ 110.0 ./ (1.0 .+ im .* (2pi .* freqs) .* 110.0 .* 1.8e-5)
bode!(axs[1], axs[2], freqs, real.(z), imag.(z); show_45deg_line=true, color="#1b6ca8", label="Fresh cell")
format!(axs[1]; title="EIS Bode Analysis", ylabel="|Z| (Ohm)")
format!(axs[2]; xlabel="Frequency (Hz)", ylabel="-Phase (deg)")
```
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
