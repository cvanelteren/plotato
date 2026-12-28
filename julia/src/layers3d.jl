# ---------------------------------------------------------------------------
# Unified v0.8.0 3D Layers (Mesh, Points3D, Volume, Isosurface) & 4D Image Cubes
# ---------------------------------------------------------------------------

function _layer_json_val(v)::String
    if v === nothing
        return "null"
    elseif v isa Bool
        return v ? "true" : "false"
    elseif v isa AbstractString
        return _json_escape_str(v)
    elseif v isa Integer
        return string(v)
    elseif v isa Real
        return isfinite(Float64(v)) ? string(Float64(v)) : "null"
    elseif v isa AbstractVector || v isa Tuple
        return "[" * join((_layer_json_val(x) for x in v), ",") * "]"
    elseif v isa AbstractDict
        parts = String[]
        for (k, val) in v
            push!(parts, _json_escape_str(string(k)) * ":" * _layer_json_val(val))
        end
        return "{" * join(parts, ",") * "}"
    end
    return _json_escape_str(string(v))
end

function _layer_norm_json(norm)::String
    if norm === nothing
        return "\"Linear\""
    elseif norm isa AbstractString
        key = lowercase(strip(String(norm)))
        if key == "linear" || key == "lin"
            return "\"Linear\""
        elseif key == "log"
            return "\"Log\""
        end
        throw(ArgumentError("unsupported norm '$norm'; expected \"linear\" or \"log\""))
    elseif norm isa AbstractDict
        return _layer_json_val(norm)
    end
    throw(ArgumentError("unsupported norm specification of type $(typeof(norm))"))
end

function _layer_scalar_map_json(
    cmap::AbstractString,
    norm,
    vmin::Union{Nothing, Real},
    vmax::Union{Nothing, Real},
)::String
    parts = String[
        "\"colormap\":$(_json_escape_str(cmap))",
        "\"norm\":$(_layer_norm_json(norm))",
    ]
    if vmin !== nothing
        push!(parts, "\"vmin\":$(Float64(vmin))")
    end
    if vmax !== nothing
        push!(parts, "\"vmax\":$(Float64(vmax))")
    end
    return "{" * join(parts, ",") * "}"
end

function _layer_common_json(
    label::Union{Nothing, AbstractString},
    alpha::Real,
    zorder::Integer,
)::String
    parts = String[
        "\"alpha\":$(Float64(alpha))",
        "\"zorder\":$(Int(zorder))",
    ]
    if label !== nothing
        push!(parts, "\"label\":$(_json_escape_str(label))")
    end
    return "{" * join(parts, ",") * "}"
end

function _layer_extent6(extent, nx::Int, ny::Int, nz::Int)::Vector{Float64}
    if extent === nothing
        return Float64[0.0, Float64(nx), 0.0, Float64(ny), 0.0, Float64(nz)]
    end
    length(extent) == 6 ||
        throw(ArgumentError("extent must have 6 finite values [xmin, xmax, ymin, ymax, zmin, zmax], got $(length(extent))"))
    ext = Float64[Float64(v) for v in extent]
    (all(isfinite, ext) && ext[1] < ext[2] && ext[3] < ext[4] && ext[5] < ext[6]) ||
        throw(ArgumentError("extent must be finite with min < max on every axis"))
    return ext
end

"""
    add_layer!(ax::Axes, meta_json::AbstractString, buffers::AbstractDict{<:AbstractString, <:AbstractVector{UInt8}}) -> Axes

Attach a generic v0.8.0 `LayerSpec` decoded from JSON metadata `meta_json` and named little-endian
binary byte buffers via `plotato_add_layer` (zero JSON array serialization).

# Arguments
- `ax`: Target [`Axes`](@ref) handle on the figure.
- `meta_json`: UTF-8 JSON object containing `"kind"` and non-array layer metadata.
- `buffers`: Mapping from buffer names (e.g. `"positions"`, `"indices"`, `"values"`, `"data"`) to raw little-endian byte vectors.

# Returns
- The modified [`Axes`](@ref) handle for call chaining.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 4.0))
pts = Float32[0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.4, 1.0, 0.8]
idx = UInt32[0, 1, 2]
add_layer!(
    ax,
    "{\"kind\":\"mesh\",\"shading\":\"smooth\"}",
    Dict(
        "positions" => reinterpret(UInt8, pts),
        "indices" => reinterpret(UInt8, idx),
    ),
)
```
"""
function add_layer!(
    ax::Axes,
    meta_json::AbstractString,
    buffers::AbstractDict{<:AbstractString, <:AbstractVector{UInt8}},
)::Axes
    names = String[]
    owned = Vector{Vector{UInt8}}()
    for (k, v) in buffers
        push!(names, String(k))
        push!(owned, v isa Vector{UInt8} ? v : Vector{UInt8}(v))
    end
    n = length(names)
    ptrs = Vector{Ptr{UInt8}}(undef, n)
    lens = Vector{Csize_t}(undef, n)
    for i in 1:n
        ptrs[i] = isempty(owned[i]) ? Ptr{UInt8}(C_NULL) : pointer(owned[i])
        lens[i] = Csize_t(length(owned[i]))
    end
    name_ptrs = Vector{Cstring}(undef, n)
    for i in 1:n
        name_ptrs[i] = Base.unsafe_convert(Cstring, names[i])
    end
    fig = ax.fig
    meta_str = String(meta_json)
    rc = GC.@preserve fig meta_str names owned name_ptrs ptrs lens begin
        ccall(
            _sym(:plotato_add_layer),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Cstring,
                Ptr{Cstring},
                Ptr{Ptr{UInt8}},
                Ptr{Csize_t},
                Csize_t,
            ),
            fig,
            ax.index,
            meta_str,
            n == 0 ? Ptr{Cstring}(C_NULL) : pointer(name_ptrs),
            n == 0 ? Ptr{Ptr{UInt8}}(C_NULL) : pointer(ptrs),
            n == 0 ? Ptr{Csize_t}(C_NULL) : pointer(lens),
            Csize_t(n),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    add_display_list_json!(ax::Axes, display_list_json::AbstractString; label=nothing, legend_color=nothing, zorder=nothing) -> Axes

Attach a serialized `DisplayList` custom-recipe JSON payload to `ax` via
`plotato_add_display_list_json`, rendering identically across SVG, PDF, Typst,
CPU/WGPU raster, and HTML backends.

# Arguments
- `ax::Axes`: Target [`Axes`](@ref) handle on the figure.
- `display_list_json::AbstractString`: UTF-8 JSON encoding a `DisplayList` (`{"commands":[...]}`).

# Keywords
- `label::Union{Nothing, AbstractString} = nothing`: Optional legend entry label.
- `legend_color::Union{Nothing, AbstractString} = nothing`: Optional hex or CSS legend swatch color.
- `zorder::Union{Nothing, Integer} = nothing`: Explicit drawing z-order (`nothing` uses automatic insertion order).

# Returns
- `Axes`: The modified [`Axes`](@ref) handle for call chaining.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.5, 3.6), dpi=120.0)
dl = "{\"commands\":[{\"Rect\":{\"rect\":{\"x\":1.0,\"y\":1.0,\"width\":3.0,\"height\":2.0},\"fill\":{\"color\":{\"r\":0.15,\"g\":0.39,\"b\":0.92,\"a\":1.0},\"alpha\":0.85},\"stroke\":{\"color\":{\"r\":0.1,\"g\":0.1,\"b\":0.1,\"a\":1.0},\"width_pt\":1.0}}}]}"
add_display_list_json!(ax, dl; label="Custom Recipe", legend_color="#2563eb")
legend!(ax; loc="upper right")
```
"""
function add_display_list_json!(
    ax::Axes,
    display_list_json::AbstractString;
    label::Union{Nothing, AbstractString} = nothing,
    legend_color::Union{Nothing, AbstractString} = nothing,
    zorder::Union{Nothing, Integer} = nothing,
)::Axes
    fig = ax.fig
    dl_str = String(display_list_json)
    lbl_s = _opt_cstr(label)
    col_s = _opt_cstr(legend_color)
    z_val = zorder === nothing ? typemin(Int32) : Int32(zorder)
    rc = GC.@preserve fig dl_str lbl_s col_s begin
        ccall(
            _sym(:plotato_add_display_list_json),
            Int32,
            (Ptr{Cvoid}, UInt32, Cstring, Cstring, Cstring, Int32),
            fig,
            ax.index,
            dl_str,
            lbl_s,
            col_s,
            z_val,
        )
    end
    _check_rc(rc)
    return ax
end

function _pack_f32_rows(mat::AbstractMatrix{<:Real}, expected_cols::Int, name::AbstractString)::Vector{UInt8}
    nrows, ncols = size(mat)
    (nrows >= 1 && ncols == expected_cols) ||
        throw(DimensionMismatch("$name must have shape (N, $expected_cols), got ($nrows, $ncols)"))
    flat = Vector{Float32}(undef, nrows * expected_cols)
    k = 1
    for i in 1:nrows
        for j in 1:expected_cols
            flat[k] = Float32(mat[i, j])
            k += 1
        end
    end
    return copy(reinterpret(UInt8, flat))
end

function _pack_u32_triangles(mat::AbstractMatrix{<:Integer}, n_verts::Int)::Vector{UInt8}
    nrows, ncols = size(mat)
    (nrows >= 1 && ncols == 3) ||
        throw(DimensionMismatch("indices must have shape (M, 3), got ($nrows, $ncols)"))
    flat = Vector{UInt32}(undef, nrows * 3)
    k = 1
    for i in 1:nrows
        for j in 1:3
            v = Int(mat[i, j])
            (0 <= v < n_verts) ||
                throw(ArgumentError("triangle vertex index $v out of range 0:$(n_verts - 1)"))
            flat[k] = UInt32(v)
            k += 1
        end
    end
    return copy(reinterpret(UInt8, flat))
end

function _pack_f32_rowmajor_3d(data::AbstractArray{<:Real, 3})::Tuple{Vector{UInt8}, Int, Int, Int}
    nz, ny, nx = size(data)
    (nz >= 1 && ny >= 1 && nx >= 1) ||
        throw(DimensionMismatch("3D scalar field must be non-empty, got ($nz, $ny, $nx)"))
    flat = Vector{Float32}(undef, nz * ny * nx)
    k = 1
    for z in 1:nz, y in 1:ny, x in 1:nx
        flat[k] = Float32(data[z, y, x])
        k += 1
    end
    return copy(reinterpret(UInt8, flat)), nz, ny, nx
end

"""
    mesh!(ax::Axes, positions::AbstractMatrix{<:Real}, indices::AbstractMatrix{<:Integer}; normals=nothing, color=nothing, values=nothing, cmap="Viridis", norm="linear", vmin=nothing, vmax=nothing, shading="smooth", alpha=1.0, label=nothing, zorder=0) -> Axes

Attach an indexed 3D triangle mesh layer (`LayerSpec::Mesh`) to `ax` using binary buffers.

# Arguments
- `ax`: Target [`Axes`](@ref) handle.
- `positions`: `(N, 3)` matrix of vertex coordinates `[x, y, z]`.
- `indices`: `(M, 3)` matrix of zero-based triangle vertex indices.

# Keywords
- `normals`: Optional `(N, 3)` matrix of per-vertex normals (`nothing` computes smooth area-weighted normals).
- `color`: Optional uniform color string (for example `"#3b82f6"`).
- `values`: Optional length-`N` per-vertex scalar vector mapped through `cmap` and `norm`.
- `cmap`: Colormap name used when `values` is supplied (default `"Viridis"`).
- `norm`: Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
- `vmin`: Optional lower scalar bound for colormap normalization.
- `vmax`: Optional upper scalar bound for colormap normalization.
- `shading`: Surface shading mode: `"smooth"`, `"flat"`, or `"unlit"` (default `"smooth"`).
- `alpha`: Global opacity in `[0, 1]` (default `1.0`).
- `label`: Optional legend label.
- `zorder`: Drawing z-order integer (default `0`).

# Returns
- The modified [`Axes`](@ref) handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 4.0))
verts = Float32[0.0 0.0 0.0; 1.0 0.0 0.2; 0.4 1.0 0.8; 0.2 0.3 1.1]
tris = UInt32[0 1 2; 0 1 3; 1 2 3; 0 2 3]
mesh!(ax, verts, tris; values=verts[:, 3], cmap="Viridis", shading="smooth", label="Tetrahedron")
```
"""
function mesh!(
    ax::Axes,
    positions::AbstractMatrix{<:Real},
    indices::AbstractMatrix{<:Integer};
    normals::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    values::Union{Nothing, AbstractVector{<:Real}} = nothing,
    cmap::AbstractString = "Viridis",
    norm = "linear",
    vmin::Union{Nothing, Real} = nothing,
    vmax::Union{Nothing, Real} = nothing,
    shading::AbstractString = "smooth",
    alpha::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
    zorder::Integer = 0,
)::Axes
    n_verts = size(positions, 1)
    bufs = Dict{String, Vector{UInt8}}(
        "positions" => _pack_f32_rows(positions, 3, "positions"),
        "indices" => _pack_u32_triangles(indices, n_verts),
    )
    if normals !== nothing
        size(normals) == size(positions) ||
            throw(DimensionMismatch("normals shape $(size(normals)) must match positions $(size(positions))"))
        bufs["normals"] = _pack_f32_rows(normals, 3, "normals")
    end
    parts = String[
        "\"kind\":\"mesh\"",
        "\"shading\":$(_json_escape_str(lowercase(strip(String(shading)))))",
        "\"common\":$(_layer_common_json(label, alpha, zorder))",
    ]
    if values !== nothing
        length(values) == n_verts ||
            throw(DimensionMismatch("values length $(length(values)) must match vertex count $n_verts"))
        bufs["color_values"] = copy(reinterpret(UInt8, Float32[Float32(v) for v in values]))
        push!(parts, "\"map\":$(_layer_scalar_map_json(cmap, norm, vmin, vmax))")
    elseif color !== nothing
        push!(parts, "\"color\":$(_json_escape_str(color))")
    end
    return add_layer!(ax, "{" * join(parts, ",") * "}", bufs)
end

"""
    points3d!(ax::Axes, positions::AbstractMatrix{<:Real}; color=nothing, values=nothing, cmap="Viridis", norm="linear", vmin=nothing, vmax=nothing, radius_pt=3.0, radii_pt=nothing, alpha=1.0, label=nothing, zorder=0) -> Axes

Attach an instanced 3D point cloud layer (`LayerSpec::Points`) to `ax` via binary buffers.

# Arguments
- `ax`: Target [`Axes`](@ref) handle.
- `positions`: `(N, 3)` matrix of point centers `[x, y, z]`.

# Keywords
- `color`: Optional uniform color string.
- `values`: Optional length-`N` per-point scalar vector mapped through `cmap` and `norm`.
- `cmap`: Colormap name used with `values` (default `"Viridis"`).
- `norm`: Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
- `vmin`: Optional lower scalar bound.
- `vmax`: Optional upper scalar bound.
- `radius_pt`: Uniform point disc radius in typographic points (default `3.0`).
- `radii_pt`: Optional length-`N` vector of per-point radii in typographic points.
- `alpha`: Global opacity in `[0, 1]` (default `1.0`).
- `label`: Optional legend label.
- `zorder`: Drawing z-order integer (default `0`).

# Returns
- The modified [`Axes`](@ref) handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 4.0))
t = collect(range(0.0f0, 6.0f0 * Float32(pi); length=120))
pts = hcat(cos.(t), sin.(t), t ./ (6.0f0 * Float32(pi)))
points3d!(ax, pts; values=pts[:, 3], cmap="Plasma", radius_pt=2.5, label="Helix")
```
"""
function points3d!(
    ax::Axes,
    positions::AbstractMatrix{<:Real};
    color::Union{Nothing, AbstractString} = nothing,
    values::Union{Nothing, AbstractVector{<:Real}} = nothing,
    cmap::AbstractString = "Viridis",
    norm = "linear",
    vmin::Union{Nothing, Real} = nothing,
    vmax::Union{Nothing, Real} = nothing,
    radius_pt::Real = 3.0,
    radii_pt::Union{Nothing, AbstractVector{<:Real}} = nothing,
    alpha::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
    zorder::Integer = 0,
)::Axes
    n_pts = size(positions, 1)
    bufs = Dict{String, Vector{UInt8}}(
        "positions" => _pack_f32_rows(positions, 3, "positions"),
    )
    if radii_pt !== nothing
        length(radii_pt) == n_pts ||
            throw(DimensionMismatch("radii_pt length $(length(radii_pt)) must match point count $n_pts"))
        bufs["radii_pt"] = copy(reinterpret(UInt8, Float32[Float32(r) for r in radii_pt]))
    end
    parts = String[
        "\"kind\":\"points\"",
        "\"radius_pt\":$(Float64(radius_pt))",
        "\"common\":$(_layer_common_json(label, alpha, zorder))",
    ]
    if values !== nothing
        length(values) == n_pts ||
            throw(DimensionMismatch("values length $(length(values)) must match point count $n_pts"))
        bufs["color_values"] = copy(reinterpret(UInt8, Float32[Float32(v) for v in values]))
        push!(parts, "\"map\":$(_layer_scalar_map_json(cmap, norm, vmin, vmax))")
    elseif color !== nothing
        push!(parts, "\"color\":$(_json_escape_str(color))")
    end
    return add_layer!(ax, "{" * join(parts, ",") * "}", bufs)
end

"""
    volume!(ax::Axes, data::AbstractArray{<:Real, 3}; extent=nothing, cmap="Viridis", norm="linear", vmin=nothing, vmax=nothing, opacity=nothing, mode="alpha", quality=2.0, alpha=1.0, label=nothing, zorder=0) -> Axes

Attach a 3D volumetric scalar field (`LayerSpec::Volume`) in `[z, y, x]` order via binary buffers.

# Arguments
- `ax`: Target [`Axes`](@ref) handle.
- `data`: 3D array of shape `(nz, ny, nx)` containing scalar voxel intensities.

# Keywords
- `extent`: Optional 6-element `[xmin, xmax, ymin, ymax, zmin, zmax]` spatial extent.
- `cmap`: Colormap name (default `"Viridis"`).
- `norm`: Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
- `vmin`: Optional lower scalar window bound.
- `vmax`: Optional upper scalar window bound.
- `opacity`: Optional vector of `[u, alpha]` transfer control points in `[0, 1]`.
- `mode`: Compositing mode: `"alpha"`, `"mip"`, or `"shaded"` (default `"alpha"`).
- `quality`: Raymarching sampling rate in samples per voxel (default `2.0`).
- `alpha`: Global opacity in `[0, 1]` (default `1.0`).
- `label`: Optional legend label.
- `zorder`: Drawing z-order integer (default `0`).

# Returns
- The modified [`Axes`](@ref) handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 4.0))
g = collect(range(-1.0f0, 1.0f0; length=12))
vol = [exp(-3.0f0 * (x^2 + y^2 + z^2)) for z in g, y in g, x in g]
volume!(ax, vol; extent=(-1, 1, -1, 1, -1, 1), cmap="Inferno", mode="shaded", label="Gaussian cloud")
```
"""
function volume!(
    ax::Axes,
    data::AbstractArray{<:Real, 3};
    extent = nothing,
    cmap::AbstractString = "Viridis",
    norm = "linear",
    vmin::Union{Nothing, Real} = nothing,
    vmax::Union{Nothing, Real} = nothing,
    opacity = nothing,
    mode::AbstractString = "alpha",
    quality::Real = 2.0,
    alpha::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
    zorder::Integer = 0,
)::Axes
    bytes, nz, ny, nx = _pack_f32_rowmajor_3d(data)
    ext = _layer_extent6(extent, nx, ny, nz)
    op = opacity === nothing ? [[0.0, 0.0], [1.0, 1.0]] : [[Float64(p[1]), Float64(p[2])] for p in opacity]
    meta = "{" * join(
        String[
            "\"kind\":\"volume\"",
            "\"dims\":[$nx,$ny,$nz]",
            "\"extent\":$(_layer_json_val(ext))",
            "\"map\":$(_layer_scalar_map_json(cmap, norm, vmin, vmax))",
            "\"opacity\":$(_layer_json_val(op))",
            "\"mode\":$(_json_escape_str(lowercase(strip(String(mode)))))",
            "\"quality\":$(Float64(quality))",
            "\"common\":$(_layer_common_json(label, alpha, zorder))",
        ],
        ",",
    ) * "}"
    return add_layer!(ax, meta, Dict("values" => bytes))
end

"""
    isosurface!(ax::Axes, data::AbstractArray{<:Real, 3}, levels; extent=nothing, color=nothing, cmap="Viridis", norm="linear", vmin=nothing, vmax=nothing, shading="smooth", alpha=1.0, label=nothing, zorder=0) -> Axes

Attach a 3D marching-cubes isosurface layer (`LayerSpec::Isosurface`) to `ax` via binary buffers.

# Arguments
- `ax`: Target [`Axes`](@ref) handle.
- `data`: 3D array of shape `(nz, ny, nx)` containing scalar field values.
- `levels`: Scalar iso-value or vector of finite iso-value thresholds.

# Keywords
- `extent`: Optional 6-element `[xmin, xmax, ymin, ymax, zmin, zmax]` spatial extent.
- `color`: Optional uniform color string; when `nothing`, each level maps through `cmap`.
- `cmap`: Colormap name used when `color` is `nothing` (default `"Viridis"`).
- `norm`: Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
- `vmin`: Optional lower scalar bound for level coloring.
- `vmax`: Optional upper scalar bound for level coloring.
- `shading`: Surface shading mode: `"smooth"`, `"flat"`, or `"unlit"` (default `"smooth"`).
- `alpha`: Global opacity in `[0, 1]` (default `1.0`).
- `label`: Optional legend label.
- `zorder`: Drawing z-order integer (default `0`).

# Returns
- The modified [`Axes`](@ref) handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 4.0))
g = collect(range(-2.0f0, 2.0f0; length=12))
field = [sin(x) * cos(y) + sin(y) * cos(z) + sin(z) * cos(x) for z in g, y in g, x in g]
isosurface!(ax, field, [-0.4, 0.4]; extent=(-2, 2, -2, 2, -2, 2), cmap="RdBu_r", label="Gyroid")
```
"""
function isosurface!(
    ax::Axes,
    data::AbstractArray{<:Real, 3},
    levels;
    extent = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    cmap::AbstractString = "Viridis",
    norm = "linear",
    vmin::Union{Nothing, Real} = nothing,
    vmax::Union{Nothing, Real} = nothing,
    shading::AbstractString = "smooth",
    alpha::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
    zorder::Integer = 0,
)::Axes
    bytes, nz, ny, nx = _pack_f32_rowmajor_3d(data)
    ext = _layer_extent6(extent, nx, ny, nz)
    lvls = levels isa Real ? Float64[Float64(levels)] : Float64[Float64(v) for v in levels]
    (!isempty(lvls) && all(isfinite, lvls)) ||
        throw(ArgumentError("levels must be a non-empty collection of finite numbers"))
    parts = String[
        "\"kind\":\"isosurface\"",
        "\"dims\":[$nx,$ny,$nz]",
        "\"extent\":$(_layer_json_val(ext))",
        "\"levels\":$(_layer_json_val(lvls))",
        "\"shading\":$(_json_escape_str(lowercase(strip(String(shading)))))",
        "\"common\":$(_layer_common_json(label, alpha, zorder))",
    ]
    if color !== nothing
        push!(parts, "\"color\":$(_json_escape_str(color))")
    else
        push!(parts, "\"map\":$(_layer_scalar_map_json(cmap, norm, vmin, vmax))")
    end
    return add_layer!(ax, "{" * join(parts, ",") * "}", Dict("values" => bytes))
end

"""
    image_cube!(ax::Axes, data::AbstractArray{<:Real}; extent=nothing, axis="z", index=0, time=0, cmap="Viridis", norm="linear", vmin=nothing, vmax=nothing, interpolation="bilinear", alpha=1.0, label=nothing, zorder=0) -> Axes

Attach a 3D `(nz, ny, nx)` or 4D `(nt, nz, ny, nx)` scalar image cube (`LayerSpec::Cube`)
viewed through a 2D `SliceView` plane via binary buffers.

# Arguments
- `ax`: Target [`Axes`](@ref) handle.
- `data`: 3D `(nz, ny, nx)` or 4D `(nt, nz, ny, nx)` array of scalar values.

# Keywords
- `extent`: Optional 6-element `[xmin, xmax, ymin, ymax, zmin, zmax]` spatial extent.
- `axis`: Slice normal axis: `"x"`, `"y"`, or `"z"` (default `"z"`).
- `index`: Zero-based slice index along `axis` (default `0`).
- `time`: Zero-based time index `t` (default `0`).
- `cmap`: Colormap name shared across all slices (default `"Viridis"`).
- `norm`: Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
- `vmin`: Optional explicit lower scalar limit (`nothing` computes whole-cube minimum).
- `vmax`: Optional explicit upper scalar limit (`nothing` computes whole-cube maximum).
- `interpolation`: Slice resampling mode: `"bilinear"` or `"nearest"` (default `"bilinear"`).
- `alpha`: Global opacity in `[0, 1]` (default `1.0`).
- `label`: Optional legend label.
- `zorder`: Drawing z-order integer (default `0`).

# Returns
- The modified [`Axes`](@ref) handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(4.8, 4.0))
cube = [Float32(t + 0.2 * z + 0.05 * y + 0.01 * x) for t in 1:3, z in 1:6, y in 1:10, x in 1:10]
image_cube!(ax, cube; extent=(-1, 1, -1, 1, -1, 1), axis="z", index=2, time=1, cmap="Magma", label="Tomogram")
format!(ax; xlabel="X (nm)", ylabel="Y (nm)")
```
"""
function image_cube!(
    ax::Axes,
    data::AbstractArray{<:Real};
    extent = nothing,
    axis::AbstractString = "z",
    index::Integer = 0,
    time::Integer = 0,
    cmap::AbstractString = "Viridis",
    norm = "linear",
    vmin::Union{Nothing, Real} = nothing,
    vmax::Union{Nothing, Real} = nothing,
    interpolation::AbstractString = "bilinear",
    alpha::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
    zorder::Integer = 0,
)::Axes
    nd = ndims(data)
    (nd == 3 || nd == 4) ||
        throw(DimensionMismatch("image_cube! expects a 3D or 4D array, got $(nd)D"))
    if nd == 3
        nt = 1
        nz, ny, nx = size(data)
        flat = Vector{Float32}(undef, nz * ny * nx)
        k = 1
        for z in 1:nz, y in 1:ny, x in 1:nx
            flat[k] = Float32(data[z, y, x])
            k += 1
        end
    else
        nt, nz, ny, nx = size(data)
        flat = Vector{Float32}(undef, nt * nz * ny * nx)
        k = 1
        for t in 1:nt, z in 1:nz, y in 1:ny, x in 1:nx
            flat[k] = Float32(data[t, z, y, x])
            k += 1
        end
    end
    bytes = copy(reinterpret(UInt8, flat))
    ext = _layer_extent6(extent, nx, ny, nz)
    axis_k = lowercase(strip(String(axis)))
    interp_k = lowercase(strip(String(interpolation)))
    interp_serde = (interp_k == "nearest" || interp_k == "none") ? "Nearest" : "Bilinear"
    meta = "{" * join(
        String[
            "\"kind\":\"cube\"",
            "\"dims\":[$nt,$nz,$ny,$nx]",
            "\"extent\":$(_layer_json_val(ext))",
            "\"view\":{\"axis\":$(_json_escape_str(axis_k)),\"index\":$(Int(index)),\"time\":$(Int(time))}",
            "\"map\":$(_layer_scalar_map_json(cmap, norm, vmin, vmax))",
            "\"interpolation\":$(_json_escape_str(interp_serde))",
            "\"common\":$(_layer_common_json(label, alpha, zorder))",
        ],
        ",",
    ) * "}"
    return add_layer!(ax, meta, Dict("data" => bytes))
end
