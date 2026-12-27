"""
    stereonet_grid!(ax::Axes; kind="schmidt", grid_spacing_deg=10.0, show_cardinals=true) -> Axes

Configure an equal-area (`"schmidt"`) or equal-angle (`"wulff"`) lower-hemisphere
stereographic projection grid on `ax` for structural geology and crystallography.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `kind::Union{AbstractString, Symbol} = "schmidt"`: Projection type (`"schmidt"` equal-area or `"wulff"` equal-angle).
- `grid_spacing_deg::Real = 10.0`: Angular spacing between great-circle and small-circle net lines in degrees.
- `show_cardinals::Bool = true`: Draw N/E/S/W compass labels around the primitive circle.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
stereonet_grid!(ax; kind="schmidt", grid_spacing_deg=15.0, show_cardinals=true)
stereonet_planes!(ax, [35.0, 120.0, 215.0], [42.0, 68.0, 30.0]; color="#1b6ca8", linewidth=1.4)
format!(ax; title="Fault Plane Orientations (Schmidt Net)")
```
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

Project geological planar structures specified by right-hand-rule
`(strikes_deg, dips_deg)` as lower-hemisphere great-circle arcs onto a stereonet.

# Arguments
- `ax::Axes`: Target stereonet subplot axes.
- `strikes_deg::AbstractVector{<:Real}`: Plane strike azimuths in degrees clockwise from North (`0..360`).
- `dips_deg::AbstractVector{<:Real}`: Plane dip angles in degrees from horizontal (`0..90`).

# Keywords
- `kind::Union{AbstractString, Symbol} = "schmidt"`: Projection type (`"schmidt"` or `"wulff"`).
- `color::Union{Nothing, AbstractString} = nothing`: Arc stroke color override.
- `linewidth::Real = 1.35`: Arc stroke width in points.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
stereonet_grid!(ax; kind="schmidt")
strikes = [25.0, 32.0, 41.0, 145.0, 152.0]
dips = [48.0, 54.0, 51.0, 62.0, 58.0]
stereonet_planes!(ax, strikes, dips; kind="schmidt", color="#c0392b", linewidth=1.4)
format!(ax; title="Conjugate Joint Sets")
```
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

Project linear orientations or plane-normal poles `(trends_deg, plunges_deg)`
onto a lower-hemisphere stereonet on `ax`.

# Arguments
- `ax::Axes`: Target stereonet subplot axes.
- `trends_deg::AbstractVector{<:Real}`: Lineation trend azimuths in degrees clockwise from North.
- `plunges_deg::AbstractVector{<:Real}`: Lineation plunge angles in degrees below horizontal (`0..90`).

# Keywords
- `kind::Union{AbstractString, Symbol} = "schmidt"`: Projection type (`"schmidt"` or `"wulff"`).
- `color::Union{Nothing, AbstractString} = nothing`: Marker fill color override.
- `marker_size::Real = 36.0`: Pole marker area in `pt^2`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
stereonet_grid!(ax; kind="schmidt")
trends = [118.0, 124.0, 131.0, 295.0, 304.0, 312.0]
plunges = [38.0, 42.0, 35.0, 28.0, 33.0, 30.0]
stereonet_poles!(ax, trends, plunges; color="#1b6ca8", marker_size=42.0)
format!(ax; title="Bedding Poles to Fold Limbs")
```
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

Configure an RF/microwave impedance Smith Chart grid on `ax` displaying
constant-resistance circles and constant-reactance arcs.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `show_admittance::Bool = false`: Overlay constant-conductance and constant-susceptance admittance curves.
- `show_vswr_circles::Bool = false`: Draw concentric constant-VSWR reference circles.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 5.2))
smith_grid!(ax; show_admittance=true, show_vswr_circles=true)
freqs = range(1.0e9, 4.0e9, length=60)
zr = 50.0 .+ 18.0 .* cos.(range(0.0, 2pi, length=60))
zi = 35.0 .* sin.(range(0.0, 2pi, length=60))
smith_impedance!(ax, zr, zi; z0=50.0, color="#c0392b", label="Patch antenna S11")
format!(ax; title="RF Matching Network (50 Ohm)")
```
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

Map complex impedance sweep `(z_real, z_imag)` normalized by characteristic
impedance `z0` into reflection coefficient `Gamma` space and plot it on a
Smith Chart.

# Arguments
- `ax::Axes`: Target Smith Chart subplot axes.
- `z_real::AbstractVector{<:Real}`: Real resistance components `R` in Ohms.
- `z_imag::AbstractVector{<:Real}`: Imaginary reactance components `X` in Ohms matching `length(z_real)`.

# Keywords
- `z0::Real = 50.0`: Reference system characteristic impedance in Ohms.
- `color::Union{Nothing, AbstractString} = nothing`: Trace color override.
- `linewidth::Real = 1.8`: Trace width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the impedance sweep.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 5.2))
smith_grid!(ax; show_vswr_circles=true)
theta = range(-1.2, 1.4, length=70)
r_ohm = 48.0 .+ 12.0 .* cos.(theta)
x_ohm = 45.0 .* theta
smith_impedance!(ax, r_ohm, x_ohm; z0=50.0, color="#1b6ca8", linewidth=2.0, label="L-section match")
format!(ax; title="Impedance Trajectory (1-3 GHz)")
```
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

Configure a thermodynamic Skew-T Log-P atmospheric sounding diagram on `ax`
with skewed isotherms, isobars, dry adiabats, moist adiabats, and mixing-ratio
isopleths.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `p_top::Real = 100.0`: Upper atmospheric pressure limit in hPa.
- `p_bottom::Real = 1050.0`: Surface pressure limit in hPa.
- `tmin::Real = -40.0`: Left temperature boundary at the surface in degrees Celsius.
- `tmax::Real = 50.0`: Right temperature boundary at the surface in degrees Celsius.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 5.8))
skewt_grid!(ax; p_top=150.0, p_bottom=1020.0, tmin=-35.0, tmax=45.0)
p = [1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0]
t = [26.0, 20.5, 15.2, 4.8, -14.5, -40.2, -56.0]
td = [21.0, 16.0, 10.5, -2.0, -25.0, -52.0, -68.0]
skewt_sounding!(ax, p, t; dewpoint_c=td, show_parcel=true, shade_cape_cin=true)
format!(ax; title="Radiosonde Atmospheric Sounding")
```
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

Plot a vertical atmospheric temperature and optional dewpoint profile on a
Skew-T Log-P diagram, with optional surface parcel ascent and CAPE/CIN shading.

# Arguments
- `ax::Axes`: Target Skew-T subplot axes configured by [`skewt_grid!`](@ref).
- `pressure_hpa::AbstractVector{<:Real}`: Pressure levels in hectopascals (hPa).
- `temp_c::AbstractVector{<:Real}`: Environmental air temperature in degrees Celsius matching `length(pressure_hpa)`.

# Keywords
- `dewpoint_c::Union{Nothing, AbstractVector{<:Real}} = nothing`: Optional dewpoint temperature profile in degrees Celsius.
- `show_parcel::Bool = false`: Compute and trace the lifted surface parcel profile when `true`.
- `shade_cape_cin::Bool = false`: Shade positive buoyancy (CAPE) and convective inhibition (CIN) areas when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 5.8))
skewt_grid!(ax; p_top=100.0, p_bottom=1050.0)
p = [1005.0, 925.0, 850.0, 700.0, 500.0, 400.0, 300.0, 200.0]
t = [28.0, 22.0, 16.5, 5.2, -13.0, -26.5, -42.0, -57.5]
td = [22.5, 17.5, 11.8, -1.5, -24.0, -39.0, -54.0, -69.0]
skewt_sounding!(ax, p, t; dewpoint_c=td, show_parcel=true, shade_cape_cin=true)
format!(ax; title="Convective Environment (CAPE/CIN)")
```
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

Configure a Poincare hyperbolic unit-disk coordinate frame on `ax` with optional
concentric hyperbolic distance rings and regular `{p, q}` tessellation overlays.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `show_rings::Bool = true`: Draw concentric hyperbolic-radius reference circles.
- `tiling_p::Integer = 0`: Polygon vertex count `p` for hyperbolic `{p, q}` tiling (`0` disables tiling).
- `tiling_q::Integer = 0`: Vertex degree `q` for hyperbolic `{p, q}` tiling (requires `(p-2)*(q-2) > 4`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
poincare_grid!(ax; show_rings=true, tiling_p=7, tiling_q=3)
poincare_nodes!(ax, [0.0, 0.35, -0.35, 0.0], [0.0, 0.25, 0.25, -0.45]; labels=["Root", "A", "B", "C"])
format!(ax; title="Hyperbolic {7, 3} Tiling & Hierarchy")
```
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

Configure an orthographic 3D-projected quaternary composition tetrahedron frame
on `ax` for four-component mixtures summing to a constant.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `azim_deg::Real = -45.0`: Camera azimuth viewing angle in degrees.
- `elev_deg::Real = 20.0`: Camera elevation viewing angle in degrees.
- `labels::NTuple{4, AbstractString} = ("A", "B", "C", "D")`: Vertex component names for the four tetrahedron corners.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 4.8))
quaternary_frame!(ax; azim_deg=-38.0, elev_deg=22.0, labels=("Fe", "Cr", "Ni", "Mo"))
quaternary_scatter!(ax, [0.60, 0.50, 0.40], [0.20, 0.25, 0.30], [0.15, 0.15, 0.20], [0.05, 0.10, 0.10]; color="#1b6ca8", label="Alloys")
format!(ax; title="Quaternary Superalloy Composition")
```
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

Project and depth-sort four-component barycentric observations `(a, b, c, d)`
inside a quaternary tetrahedron configured by [`quaternary_frame!`](@ref).

# Arguments
- `ax::Axes`: Target quaternary subplot axes.
- `a::AbstractVector{<:Real}`: First component fractions.
- `b::AbstractVector{<:Real}`: Second component fractions matching `length(a)`.
- `c::AbstractVector{<:Real}`: Third component fractions matching `length(a)`.
- `d::AbstractVector{<:Real}`: Fourth component fractions matching `length(a)`.

# Keywords
- `azim_deg::Real = -45.0`: Camera azimuth angle in degrees (should match [`quaternary_frame!`](@ref)).
- `elev_deg::Real = 20.0`: Camera elevation angle in degrees (should match [`quaternary_frame!`](@ref)).
- `color::Union{Nothing, AbstractString} = nothing`: Marker color override.
- `marker_size::Real = 36.0`: Marker area in `pt^2`.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 4.8))
quaternary_frame!(ax; azim_deg=-42.0, elev_deg=20.0, labels=("SiO2", "Al2O3", "CaO", "MgO"))
a = [0.45, 0.52, 0.38, 0.41]
b = [0.22, 0.18, 0.25, 0.20]
c = [0.23, 0.20, 0.27, 0.24]
d = [0.10, 0.10, 0.10, 0.15]
quaternary_scatter!(ax, a, b, c, d; azim_deg=-42.0, elev_deg=20.0, color="#d95f02", marker_size=44.0)
format!(ax; title="Basaltic Melt Compositions")
```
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
    stereonet_small_circle!(ax::Axes, trend_deg, plunge_deg, half_angle_deg; kind="schmidt", color=nothing, linewidth=1.2) -> Axes

Project a small-circle cone of angular radius `half_angle_deg` around axis
`(trend_deg, plunge_deg)` onto a lower-hemisphere stereonet on `ax` (useful for
paleomagnetic confidence cones and fold axis error circles).

# Arguments
- `ax::Axes`: Target stereonet subplot axes.
- `trend_deg::Real`: Cone axis trend azimuth in degrees clockwise from North.
- `plunge_deg::Real`: Cone axis plunge in degrees below horizontal.
- `half_angle_deg::Real`: Angular cone half-angle in degrees.

# Keywords
- `kind::Union{AbstractString, Symbol} = "schmidt"`: Projection type (`"schmidt"` or `"wulff"`).
- `color::Union{Nothing, AbstractString} = nothing`: Small-circle stroke color override.
- `linewidth::Real = 1.2`: Stroke width in points.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
stereonet_grid!(ax; kind="schmidt")
stereonet_poles!(ax, [142.0], [48.0]; color="#1b6ca8", marker_size=50.0)
stereonet_small_circle!(ax, 142.0, 48.0, 12.0; kind="schmidt", color="#c0392b", linewidth=1.5)
format!(ax; title="Paleomagnetic Alpha-95 Cone")
```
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

Render a cubic EBSD Inverse Pole Figure (IPF) standard stereographic triangle
`[001]-[101]-[111]` on `ax`, folding crystal directions into the fundamental
zone and optionally applying standard IPF RGB coloring.

# Arguments
- `ax::Axes`: Target subplot axes.
- `directions::AbstractMatrix{<:Real}`: Either an `(n, 3)` matrix or a vector of 3-element `(h, k, l)` crystal direction vectors.

# Keywords
- `kind::Union{AbstractString, Symbol} = "wulff"`: Projection mode (`"wulff"` equal-angle or `"schmidt"` equal-area).
- `show_grid::Bool = true`: Draw angular reference gridlines inside the IPF triangle.
- `color_by_ipf::Bool = true`: Color each grain direction by its standard cubic IPF RGB key.
- `color::Union{Nothing, AbstractString} = nothing`: Uniform marker color used when `color_by_ipf=false`.
- `marker_size::Real = 38.0`: Marker area in `pt^2`.
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional per-direction annotation labels.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.4))
dirs = [0.0 0.0 1.0; 1.0 0.0 1.0; 1.0 1.0 1.0; 1.0 2.0 3.0; 2.0 1.0 4.0]
ipf_triangle!(ax, dirs; kind="wulff", show_grid=true, color_by_ipf=true, marker_size=52.0)
format!(ax; title="FCC Rolled Texture (Cubic IPF)")
```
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

Plot hyperbolic geodesic circular arcs connecting endpoint pairs inside the
Poincare unit disk on `ax`.

# Arguments
- `ax::Axes`: Target Poincare-disk subplot axes.
- `edges::AbstractMatrix{<:Real}`: Endpoint pairs as an `(n, 4)` matrix `[x0 y0 x1 y1]`, a vector of `((x0, y0), (x1, y1))` tuples, or 4-element vectors.

# Keywords
- `color::Union{Nothing, AbstractString} = nothing`: Geodesic stroke color override.
- `linewidth::Real = 1.2`: Stroke width in points.
- `alpha::Real = 0.82`: Arc opacity in `[0.0, 1.0]`.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the edge set.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
poincare_grid!(ax; show_rings=true)
edges = [0.0 0.0 0.45 0.25; 0.0 0.0 -0.45 0.25; 0.45 0.25 0.72 0.42; -0.45 0.25 -0.72 0.42]
poincare_geodesics!(ax, edges; color="#2b5b84", linewidth=1.5, label="Hierarchy edges")
format!(ax; title="Hyperbolic Tree Embedding")
```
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

Plot embedded nodes and optional text labels inside the Poincare unit disk on
`ax`, optionally scaling marker area by the local hyperbolic conformal factor
`(1 - ||z||^2)`.

# Arguments
- `ax::Axes`: Target Poincare-disk subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal disk coordinates (`x^2 + y^2 < 1`).
- `y::AbstractVector{<:Real}`: Vertical disk coordinates matching `length(x)`.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional node annotation labels.
- `color::Union{Nothing, AbstractString} = nothing`: Node fill color override.
- `marker_size::Real = 42.0`: Base node marker area in `pt^2`.
- `scale_by_conformal::Bool = false`: Shrink markers toward the boundary proportionally to the conformal metric factor when `true`.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the node set.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 5.0))
poincare_grid!(ax; show_rings=true)
xs = [0.0, 0.42, -0.42, 0.68, -0.68]
ys = [0.0, 0.24, 0.24, -0.35, -0.35]
poincare_nodes!(ax, xs, ys; labels=["Root", "Clade 1", "Clade 2", "Leaf A", "Leaf B"], scale_by_conformal=true)
format!(ax; title="Poincare Embedding Nodes")
```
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

Plot a projected 3D composition trajectory `(a, b, c, d)` inside a quaternary
tetrahedron configured by [`quaternary_frame!`](@ref).

# Arguments
- `ax::Axes`: Target quaternary subplot axes.
- `a::AbstractVector{<:Real}`: First component fractions along the trajectory.
- `b::AbstractVector{<:Real}`: Second component fractions matching `length(a)`.
- `c::AbstractVector{<:Real}`: Third component fractions matching `length(a)`.
- `d::AbstractVector{<:Real}`: Fourth component fractions matching `length(a)`.

# Keywords
- `azim_deg::Real = -45.0`: Camera azimuth viewing angle in degrees.
- `elev_deg::Real = 20.0`: Camera elevation viewing angle in degrees.
- `color::Union{Nothing, AbstractString} = nothing`: Path stroke color override.
- `linewidth::Real = 1.5`: Path line width in points.
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the reaction/crystallization path.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 4.8))
quaternary_frame!(ax; labels=("A", "B", "C", "D"))
s = range(0.0, 1.0, length=25)
quaternary_line!(ax, 0.6 .- 0.3 .* s, 0.2 .+ 0.2 .* s, 0.1 .+ 0.1 .* s, fill(0.1, 25); color="#1b9e77", linewidth=2.0, label="Mixing path")
format!(ax; title="Quaternary Reaction Path")
```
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

Plot Strogatz-style dynamical-system equilibrium and bifurcation markers on `ax`
(filled circles for stable attractors, hollow circles for unstable repellers,
half-filled markers for saddles, and diamonds for bifurcation points).

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal coordinates of the equilibria.
- `y::AbstractVector{<:Real}`: Vertical coordinates of the equilibria matching `length(x)`.
- `stability::AbstractVector`: Stability classification per point (`"stable"`, `"unstable"`, `"saddle"`, `"bifurcation"`, booleans, or integer codes `1`, `-1`, `0`, `2`).

# Keywords
- `labels::Union{Nothing, AbstractVector} = nothing`: Optional annotation labels per equilibrium.
- `color::Union{Nothing, AbstractString} = nothing`: Marker stroke/fill color override.
- `marker_size::Real = 48.0`: Marker area in `pt^2`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.8))
x = range(-2.0, 2.0, length=120)
plot!(ax, x, x .- x.^3; color="#2b5b84", label="dx/dt = x - x^3")
fixed_points!(ax, [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [:stable, :unstable, :stable]; labels=["x*=-1", "x*=0", "x*=+1"])
format!(ax; title="Supercritical Pitchfork Equilibria", xlabel="State x", ylabel="dx/dt")
```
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

Plot a dynamical-system bifurcation branch `(x, y)` automatically split into
solid (stable) and dashed (unstable) segments according to `stable` flags, with
optional diamond markers at stability transitions.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Control parameter values along the branch.
- `y::AbstractVector{<:Real}`: Equilibrium state values matching `length(x)`.
- `stable::AbstractVector`: Boolean or `0`/`1` stability indicator at each branch point.

# Keywords
- `color::Union{Nothing, AbstractString} = nothing`: Branch stroke color override.
- `linewidth::Real = 2.0`: Branch stroke width in points.
- `mark_bifurcations::Bool = true`: Place diamond markers at points where stability switches.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
r = range(-1.0, 2.0, length=90)
bifurcation!(ax, r, zeros(length(r)), r .< 0.0; color="#1b6ca8", mark_bifurcations=true)
r_pos = range(0.0, 2.0, length=60)
bifurcation!(ax, r_pos, sqrt.(r_pos), fill(true, length(r_pos)); color="#1b6ca8")
bifurcation!(ax, r_pos, -sqrt.(r_pos), fill(true, length(r_pos)); color="#1b6ca8")
format!(ax; title="Pitchfork Bifurcation Diagram", xlabel="Parameter r", ylabel="Equilibrium x*")
```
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

Plot a NaN-safe phase-space orbit `(x, y)` on `ax` decorated with `n_arrows`
arc-length-spaced directional flow arrowheads.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal state variable coordinates along the orbit.
- `y::AbstractVector{<:Real}`: Vertical state variable coordinates matching `length(x)`.

# Keywords
- `color::Union{Nothing, AbstractString} = nothing`: Orbit stroke color override.
- `linewidth::Real = 1.6`: Stroke width in points.
- `n_arrows::Integer = 3`: Number of directional arrowheads placed along the trajectory (`>= 0`).
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the orbit.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.4))
t = range(0.0, 4pi, length=180)
r = 1.0 .+ 0.7 .* exp.(-0.25 .* t)
trajectory!(ax, r .* cos.(t), r .* sin.(t); color="#d95f02", linewidth=1.8, n_arrows=4, label="Limit cycle approach")
format!(ax; title="Hopf Limit Cycle Phase Portrait", xlabel="x(t)", ylabel="y(t)")
```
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
