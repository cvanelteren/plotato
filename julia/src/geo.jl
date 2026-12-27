"""
    geo_projection_names() -> Vector{String}

Return all 51 canonical built-in geographic projection names accepted by [`geo!`](@ref).

# Returns
- `Vector{String}`: Alphabetical list of canonical projection identifiers (e.g. `"robinson"`, `"spilhaus"`, `"healpix"`).

# Examples
```julia
using Plotato

names = geo_projection_names()
println("Supported projections: ", length(names))
fig, ax = subplots(1, 1; figsize=(6.2, 3.6))
geo!(ax, "robinson")
basemap!(ax, "physical")
```
"""
function geo_projection_names()::Vector{String}
    buf = ccall(_sym(:plotato_geo_projection_names), PlotatoBuffer, ())
    raw = _take_string(buf)
    return isempty(raw) ? String[] : split(raw, '\n'; keepempty = false)
end

"""
    geo!(ax::Axes, projection; center_lon=NaN, center_lat=NaN) -> Axes

Configure `ax` as a geographic map panel using one of Plotato's 51 built-in
projections (such as `"robinson"`, `"spilhaus"`, `"healpix"`, `"natural_earth"`,
`"wagner4"`, `"mollweide"`, or `"orthographic"`).

# Arguments
- `ax::Axes`: Target subplot axes.
- `projection::Union{AbstractString, Symbol}`: Canonical projection name or alias (see [`geo_projection_names`](@ref)).

# Keywords
- `center_lon::Real = NaN`: Central meridian longitude in degrees (`NaN` uses the projection default).
- `center_lat::Real = NaN`: Central parallel latitude in degrees (`NaN` uses the projection default).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.6, 3.8))
geo!(ax, "robinson"; center_lon=10.0)
basemap!(ax, "minimal")
great_circle!(ax, -74.0, 40.7, 139.7, 35.7; color="#c0392b", linewidth=1.8, label="NYC-Tokyo")
format!(ax; title="Trans-Pacific Great Circle Route")
```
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

Apply a curated cartographic basemap style preset (`"physical"`, `"dark"`,
`"minimal"`, `"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) to a
geographic axes panel.

# Arguments
- `ax::Axes`: Target geographic subplot axes.
- `preset::Union{AbstractString, Symbol}`: Basemap preset name.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.4, 3.8))
geo!(ax, "natural_earth"; center_lon=0.0)
basemap!(ax, "ocean")
north_arrow!(ax; x=0.92, y=0.86)
format!(ax; title="Global Ocean Basemap")
```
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

Render a global country-level choropleth over bundled Natural Earth 110m
polygons. Accepts parallel `(codes, values)` vectors or a dictionary mapping
ISO-A3/ISO-A2 codes or country names to scalar values.

# Arguments
- `ax::Axes`: Target geographic subplot axes.
- `codes::AbstractVector{<:AbstractString}`: Country identifiers (ISO-A3, ISO-A2, canonical names, or aliases).
- `values::AbstractVector{<:Real}`: Numeric values matching `length(codes)`.

# Keywords
- `colormap::Union{Nothing, AbstractString} = "Viridis"`: Colormap name for polygon shading.
- `vmin::Real = NaN`: Lower color scale bound (`NaN` auto-scales to finite minimum).
- `vmax::Real = NaN`: Upper color scale bound (`NaN` auto-scales to finite maximum).
- `missing_color::Union{Nothing, AbstractString} = nothing`: Fill color for countries absent from `codes`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.8, 3.8))
geo!(ax, "robinson")
codes = ["USA", "DEU", "JPN", "BRA", "IND", "AUS", "NOR", "CAN"]
renew_pct = [22.4, 46.8, 25.1, 84.2, 31.5, 35.9, 98.4, 67.2]
choropleth!(ax, codes, renew_pct; colormap="viridis", vmin=0.0, vmax=100.0, missing_color="#e5e7eb")
colorbar!(ax; cmap="viridis", vmin=0.0, vmax=100.0, label="Renewable share (%)")
format!(ax; title="Electricity Generation from Renewables")
```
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

Parse a GeoJSON document (`FeatureCollection`, `Feature`, `Polygon`,
`MultiPolygon`, or `GeometryCollection`) and render a thematic choropleth
shaded by the numeric feature property `value_property`.

# Arguments
- `ax::Axes`: Target geographic subplot axes.
- `geojson::AbstractString`: Valid GeoJSON string containing polygonal features.
- `value_property::Union{AbstractString, Symbol}`: Property key in each feature's `properties` object used for color mapping.

# Keywords
- `colormap::Union{Nothing, AbstractString} = "Viridis"`: Colormap name for polygon shading.
- `vmin::Real = NaN`: Lower normalization bound (`NaN` auto-scales).
- `vmax::Real = NaN`: Upper normalization bound (`NaN` auto-scales).
- `missing_color::Union{Nothing, AbstractString} = nothing`: Fallback fill color for features lacking `value_property`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
geo!(ax, "equirectangular")
gj = "{\"type\":\"FeatureCollection\",\"features\":[{\"type\":\"Feature\",\"properties\":{\"aqi\":42.0},\"geometry\":{\"type\":\"Polygon\",\"coordinates\":[[[-10,40],[10,40],[10,55],[-10,55],[-10,40]]]}}]}"
choropleth_geojson!(ax, gj, :aqi; colormap="plasma", vmin=0.0, vmax=100.0)
format!(ax; title="Regional Air Quality Index")
```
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
    geo_raster!(ax::Axes, data::AbstractMatrix{<:Real}; extent=(-180.0, 180.0, -90.0, 90.0), colormap="Viridis", vmin=NaN, vmax=NaN, interp="bilinear", nodata=NaN, out_shape=(256, 512), alpha=1.0) -> Axes

Reproject a 2D geographic scalar raster (`nrows x ncols`, row 1 = `lat_max`
north-up) onto `ax`'s active map projection using native pure-Rust
inverse-projection scanlines with transparent outside-limb and nodata masking.

# Arguments
- `ax::Axes`: Target geographic subplot axes.
- `data::AbstractMatrix{<:Real}`: Non-empty 2D scalar raster matrix indexed as `(lat_row, lon_col)`.

# Keywords
- `extent::NTuple{4, Real} = (-180.0, 180.0, -90.0, 90.0)`: Source geographic bounding box `(lon_min, lon_max, lat_min, lat_max)` in degrees.
- `colormap::Union{Nothing, AbstractString} = "Viridis"`: Colormap name for scalar shading.
- `vmin::Real = NaN`: Lower color scale bound (`NaN` auto-scales).
- `vmax::Real = NaN`: Upper color scale bound (`NaN` auto-scales).
- `interp::AbstractString = "bilinear"`: Raster resampling kernel (`"bilinear"` or `"nearest"`).
- `nodata::Real = NaN`: Sentinel value masked to transparent (`NaN` masks IEEE NaN cells).
- `out_shape::NTuple{2, Integer} = (256, 512)`: Reprojected output raster resolution `(out_rows, out_cols)`.
- `alpha::Real = 1.0`: Global raster layer opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.8, 3.8))
geo!(ax, "mollweide")
lats = range(88.0, -88.0, length=45)
lons = range(-180.0, 180.0, length=90)
sst = [28.0 * cosd(lat)^2 + 2.0 * sind(lon) for lat in lats, lon in lons]
geo_raster!(ax, sst; extent=(-180.0, 180.0, -90.0, 90.0), colormap="inferno", out_shape=(180, 360))
format!(ax; title="Synthetic Sea Surface Temperature (deg C)")
```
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

Draw an antimeridian-safe spherical great-circle geodesic connecting
`(lon0, lat0)` to `(lon1, lat1)` on a geographic map panel.

# Arguments
- `ax::Axes`: Target geographic subplot axes.
- `lon0::Real`: Origin longitude in degrees.
- `lat0::Real`: Origin latitude in degrees.
- `lon1::Real`: Destination longitude in degrees.
- `lat1::Real`: Destination latitude in degrees.

# Keywords
- `color::Union{Nothing, AbstractString} = nothing`: Geodesic line color override.
- `linewidth::Real = 1.8`: Line stroke width in points.
- `n_arrows::Integer = 1`: Number of directional arrowheads placed along the geodesic (`>= 0`).
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the route.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.6, 3.8))
geo!(ax, "robinson")
basemap!(ax, "minimal")
great_circle!(ax, -0.1, 51.5, 151.2, -33.9; color="#1b6ca8", linewidth=1.8, n_arrows=2, label="London-Sydney")
format!(ax; title="Long-Haul Geodesic Corridor")
legend!(ax; loc="lower left")
```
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

Overlay Tissot's indicatrix geodesic circles of equal ground radius `radius_km`
centered at `(lons[i], lats[i])` to visualize map projection area and angular
distortion.

# Arguments
- `ax::Axes`: Target geographic subplot axes.
- `lons::AbstractVector{<:Real}`: Center longitudes in degrees.
- `lats::AbstractVector{<:Real}`: Center latitudes in degrees matching `length(lons)`.

# Keywords
- `radius_km::Real = 500.0`: Ground radius of each indicatrix circle in kilometers.
- `color::Union{Nothing, AbstractString} = nothing`: Circle fill/stroke color override.
- `alpha::Real = 0.35`: Fill opacity in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.6, 3.8))
geo!(ax, "mercator")
basemap!(ax, "minimal")
lons = [-120.0, -60.0, 0.0, 60.0, 120.0, -120.0, -60.0, 0.0, 60.0, 120.0]
lats = [0.0, 0.0, 0.0, 0.0, 0.0, 60.0, 60.0, 60.0, 60.0, 60.0]
tissot!(ax, lons, lats; radius_km=550.0, color="#c0392b", alpha=0.32)
format!(ax; title="Mercator Projection Distortion (Tissot Indicatrices)")
```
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

Add a two-tone cartographic North arrow overlay anchored at axes-fraction
coordinates `(x, y)` on `ax`.

# Arguments
- `ax::Axes`: Target geographic subplot axes.

# Keywords
- `x::Real = 0.92`: Horizontal anchor position in `[0.0, 1.0]` axes fraction coordinates.
- `y::Real = 0.86`: Vertical anchor position in `[0.0, 1.0]` axes fraction coordinates.
- `size::Real = 0.10`: Arrow height in axes fraction units.
- `label::Union{Nothing, AbstractString} = "N"`: Cardinal label text (`nothing` hides text).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
geo!(ax, "natural_earth")
basemap!(ax, "physical")
north_arrow!(ax; x=0.93, y=0.84, size=0.11, label="N")
format!(ax; title="Physical Map with North Arrow")
```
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

Add a latitude-aware alternating cartographic geodesic scalebar anchored at
axes-fraction coordinates `(x, y)` on `ax`.

# Arguments
- `ax::Axes`: Target geographic subplot axes.

# Keywords
- `x::Real = 0.08`: Horizontal anchor in `[0.0, 1.0]` axes fraction coordinates.
- `y::Real = 0.08`: Vertical anchor in `[0.0, 1.0]` axes fraction coordinates.
- `length_km::Real = 0.0`: Explicit bar length in kilometers (`<= 0.0` picks an automatic round step).
- `units::Union{AbstractString, Symbol} = "km"`: Display distance units (`"km"`, `"mi"`, `"nm"`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
geo!(ax, "robinson")
basemap!(ax, "voyager")
geo_scalebar!(ax; x=0.08, y=0.09, length_km=2000.0, units="km")
format!(ax; title="Global Map with Geodesic Scalebar")
```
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

Wrap a longitude value in degrees (such as `[0, 360]`) into `[-180.0, 180.0]`,
preserving `+180.0` for positive odd multiples of `180.0`.

# Arguments
- `lon::Real`: Input longitude in degrees.

# Returns
- `Float64`: Equivalent longitude wrapped into `[-180.0, 180.0]`.

# Examples
```julia
using Plotato

lons_360 = [0.0, 90.0, 180.0, 225.0, 315.0]
lons_180 = normalize_lon_180.(lons_360)
fig, ax = subplots(1, 1; figsize=(5.8, 3.2))
plot!(ax, lons_180, cosd.(lons_180); color="#1b6ca8")
format!(ax; title="Wrapped Zonal Profile", xlabel="Longitude (deg E)", ylabel="cos(lon)")
```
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

Append a cyclic wrap-around longitude point or matrix column to close the
`0/360` or `+/-180` seam before plotting global gridded fields. Idempotent when
the span already covers `period`.

# Arguments
- `values::AbstractVector{<:Real}`: 1D zonal profile vector (or 2D matrix `z` of shape `(nlat, nlon)`) along `lon`.
- `lon::AbstractVector{<:Real}`: Monotonic longitude vector in degrees.

# Keywords
- `period::Real = 360.0`: Full cyclic domain period in degrees (default `360.0`).

# Returns
- `Tuple`: `(wrapped_values, wrapped_lon)` with the closing cyclic column/sample appended.

# Examples
```julia
using Plotato

lons = collect(0.0:15.0:345.0)
zonal_wind = [12.0 * cosd(2.0 * l) + 4.0 * sind(l) for l in lons]
wind_cyc, lons_cyc = add_cyclic(zonal_wind, lons; period=360.0)
fig, ax = subplots(1, 1; figsize=(5.8, 3.2))
plot!(ax, lons_cyc, wind_cyc; color="#2b5b84")
format!(ax; title="Periodic Zonal Jet Profile", xlabel="Longitude (deg)", ylabel="U-wind (m/s)")
```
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
