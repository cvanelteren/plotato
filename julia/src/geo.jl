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
    normalize_lon_180(lon::Real) -> Float64

Wrap a longitude in degrees (e.g. from `[0, 360]`) into `[-180.0, 180.0]`, preserving
`+180.0` for positive odd multiples of `180.0`.
"""
function normalize_lon_180(lon::Real)::Float64
    x = Float64(lon)
    if !isfinite(x) || (-180.0 <= x <= 180.0)
        return x
    end
    wrapped = mod(x + 180.0, 360.0) - 180.0
    if abs(wrapped + 180.0) <= 1e-12 && x > 0.0
        return 180.0
    end
    return wrapped
end

"""
    add_cyclic(values::AbstractVector, lon::AbstractVector; period=360.0) -> (Vector{Float64}, Vector{Float64})
    add_cyclic(z::AbstractMatrix, lon::AbstractVector; period=360.0) -> (Matrix{Float64}, Vector{Float64})

Append a cyclic longitude wrap column/point to close the `0/360` or `+/-180` seam before
plotting global gridded fields. Idempotent when `abs(lon[end] - lon[1]) >= period - 1e-6`.
"""
function add_cyclic(
    values::AbstractVector{<:Real},
    lon::AbstractVector{<:Real};
    period::Real = 360.0,
)::Tuple{Vector{Float64}, Vector{Float64}}
    p = Float64(period)
    isfinite(p) && p > 0.0 || throw(ArgumentError("period must be finite and > 0, got $period"))
    n = length(lon)
    length(values) == n ||
        throw(DimensionMismatch("values length ($(length(values))) != lon length ($n)"))
    v = Float64.(values)
    l = Float64.(lon)
    if n < 2 || abs(l[end] - l[1]) >= p - 1e-6
        return (v, l)
    end
    dir = l[end] >= l[1] ? 1.0 : -1.0
    return (vcat(v, [v[1]]), vcat(l, [l[1] + dir * p]))
end

function add_cyclic(
    z::AbstractMatrix{<:Real},
    lon::AbstractVector{<:Real};
    period::Real = 360.0,
)::Tuple{Matrix{Float64}, Vector{Float64}}
    p = Float64(period)
    isfinite(p) && p > 0.0 || throw(ArgumentError("period must be finite and > 0, got $period"))
    nrows, ncols = size(z)
    length(lon) == ncols ||
        throw(DimensionMismatch("size(z, 2) ($ncols) != length(lon) ($(length(lon)))"))
    zm = Float64.(z)
    l = Float64.(lon)
    if ncols < 2 || abs(l[end] - l[1]) >= p - 1e-6
        return (zm, l)
    end
    dir = l[end] >= l[1] ? 1.0 : -1.0
    return (hcat(zm, zm[:, 1:1]), vcat(l, [l[1] + dir * p]))
end
