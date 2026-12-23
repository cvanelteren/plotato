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
