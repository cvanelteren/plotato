# ---------------------------------------------------------------------------
# Declarative Interactive Controls, Links, Brushes & Keyframe Tracks
# ---------------------------------------------------------------------------

function _interactive_axes_u32(axes)::Vector{UInt32}
    out = UInt32[]
    for ax in axes
        if ax isa Axes
            push!(out, ax.index)
        elseif ax isa Integer
            ax >= 0 || throw(ArgumentError("axes index must be non-negative, got $ax"))
            push!(out, UInt32(ax))
        else
            throw(ArgumentError("expected Axes or Integer axes index, got $(typeof(ax))"))
        end
    end
    return out
end

function _json_escape_str(s::AbstractString)::String
    buf = IOBuffer()
    print(buf, '"')
    for ch in s
        if ch == '"'
            print(buf, "\\\"")
        elseif ch == '\\'
            print(buf, "\\\\")
        elseif ch == '\n'
            print(buf, "\\n")
        elseif ch == '\r'
            print(buf, "\\r")
        elseif ch == '\t'
            print(buf, "\\t")
        else
            print(buf, ch)
        end
    end
    print(buf, '"')
    return String(take!(buf))
end

function _options_to_json(options)::String
    if options isa AbstractString
        return String(options)
    end
    parts = String[]
    for opt in options
        if opt isa AbstractString
            push!(parts, _json_escape_str(opt))
        elseif opt isa Pair
            push!(
                parts,
                "{\"value\":$(_json_escape_str(string(first(opt)))),\"label\":$(_json_escape_str(string(last(opt))))}",
            )
        elseif opt isa Tuple && length(opt) == 2
            push!(
                parts,
                "{\"value\":$(_json_escape_str(string(opt[1]))),\"label\":$(_json_escape_str(string(opt[2])))}",
            )
        else
            push!(parts, _json_escape_str(string(opt)))
        end
    end
    return "[" * join(parts, ",") * "]"
end

"""
    add_slider!(fig::Figure, id::AbstractString, vmin::Real, vmax::Real; step=(vmax-vmin)/100, value=vmin, label=id, play=false, fps=24.0, bindings_json=nothing) -> Figure
    add_slider!(fig::Figure, id::AbstractString, range::AbstractRange; label=id, value=first(range), play=false, fps=24.0, bindings_json=nothing) -> Figure

Attach a declarative numeric slider control (with optional play/pause animation
button) to `fig`'s interactive specification for HTML and widget exports.

# Arguments
- `fig::Figure`: Target Plotato figure.
- `id::AbstractString`: Unique control identifier referenced by bindings or keyframes.
- `vmin::Real`: Minimum slider value (or pass a `range::AbstractRange`).
- `vmax::Real`: Maximum slider value.

# Keywords
- `step::Real = (vmax - vmin) / 100`: Slider increment step size.
- `value::Real = vmin`: Initial slider value.
- `label::AbstractString = id`: Display label shown beside the slider.
- `play::Bool = false`: Include a play/pause animation button when `true`.
- `fps::Real = 24.0`: Playback frame rate in frames per second when `play=true`.
- `bindings_json::Union{Nothing, AbstractString} = nothing`: Optional JSON array of declarative spec-patch bindings driven by this slider.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.6))
t = range(0.0, 2pi, length=100)
plot!(ax, t, sin.(t); color="#1b6ca8", label="Wave")
add_slider!(fig, "phase", 0.0, 2pi; step=0.1, value=0.0, label="Phase (rad)", play=true, fps=20.0)
html = to_html(fig)
```
"""
function add_slider!(
    fig::Figure,
    id::AbstractString,
    vmin::Real,
    vmax::Real;
    step::Real = (Float64(vmax) > Float64(vmin) ? (Float64(vmax) - Float64(vmin)) / 100.0 : 1.0),
    value::Real = vmin,
    label::AbstractString = id,
    play::Bool = false,
    fps::Real = 24.0,
    bindings_json::Union{Nothing, AbstractString} = nothing,
)::Figure
    play_fps = play ? Float64(fps) : 0.0
    fn = _req_opt_sym(:plotato_add_slider, "add_slider!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring, Cstring, Cdouble, Cdouble, Cdouble, Cdouble, Cdouble, Cstring),
            fig,
            String(id),
            String(label),
            Float64(vmin),
            Float64(vmax),
            Float64(step),
            Float64(value),
            play_fps,
            _opt_cstr(bindings_json),
        )
    end
    _check_rc(rc)
    return fig
end

function add_slider!(
    fig::Figure,
    id::AbstractString,
    range::AbstractRange;
    value::Real = first(range),
    label::AbstractString = id,
    play::Bool = false,
    fps::Real = 24.0,
    bindings_json::Union{Nothing, AbstractString} = nothing,
)::Figure
    return add_slider!(
        fig,
        id,
        first(range),
        last(range);
        step = abs(Float64(Base.step(range))),
        value = value,
        label = label,
        play = play,
        fps = fps,
        bindings_json = bindings_json,
    )
end

"""
    add_toggle!(fig::Figure, id::AbstractString, label::AbstractString=id; value=false, bindings_json=nothing) -> Figure

Attach a declarative boolean toggle switch to `fig`'s interactive specification
for toggling layers, guides, or log scales in interactive exports.

# Arguments
- `fig::Figure`: Target Plotato figure.
- `id::AbstractString`: Unique control identifier.
- `label::AbstractString = id`: Display label shown beside the toggle switch.

# Keywords
- `value::Bool = false`: Initial boolean state (`true` = checked/on).
- `bindings_json::Union{Nothing, AbstractString} = nothing`: Optional JSON array of declarative patch bindings driven by the toggle.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
x = range(1.0, 50.0, length=80)
plot!(ax, x, exp.(-0.08 .* x); color="#2b5b84")
add_toggle!(fig, "show_grid", "Show Grid"; value=true)
html = to_html(fig)
```
"""
function add_toggle!(
    fig::Figure,
    id::AbstractString,
    label::AbstractString = id;
    value::Bool = false,
    bindings_json::Union{Nothing, AbstractString} = nothing,
)::Figure
    fn = _req_opt_sym(:plotato_add_toggle, "add_toggle!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring, Cstring, Int32, Cstring),
            fig,
            String(id),
            String(label),
            Int32(value ? 1 : 0),
            _opt_cstr(bindings_json),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    add_dropdown!(fig::Figure, id::AbstractString, options; label=id, selected=nothing, bindings_json=nothing) -> Figure

Attach a declarative dropdown selector control to `fig`'s interactive
specification.

# Arguments
- `fig::Figure`: Target Plotato figure.
- `id::AbstractString`: Unique control identifier.
- `options`: Vector of option strings, `value => label` pairs, `(value, label)` tuples, or pre-encoded JSON array.

# Keywords
- `label::AbstractString = id`: Display label shown beside the dropdown.
- `selected::Union{Nothing, AbstractString} = nothing`: Initially selected option value (`nothing` selects the first option).
- `bindings_json::Union{Nothing, AbstractString} = nothing`: Optional JSON array of declarative bindings driven by selection changes.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
grid = [sin(0.25 * i) * cos(0.25 * j) for i in 1:24, j in 1:24]
heatmap!(ax, grid; cmap="viridis")
add_dropdown!(fig, "cmap", ["viridis" => "Viridis", "inferno" => "Inferno", "magma" => "Magma"]; label="Colormap", selected="viridis")
html = to_html(fig)
```
"""
function add_dropdown!(
    fig::Figure,
    id::AbstractString,
    options;
    label::AbstractString = id,
    selected::Union{Nothing, AbstractString} = nothing,
    bindings_json::Union{Nothing, AbstractString} = nothing,
)::Figure
    opts_json = _options_to_json(options)
    fn = _req_opt_sym(:plotato_add_dropdown, "add_dropdown!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring, Cstring, Cstring, Cstring, Cstring),
            fig,
            String(id),
            String(label),
            opts_json,
            _opt_cstr(selected),
            _opt_cstr(bindings_json),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    add_keyframes!(fig::Figure, track_json::AbstractString) -> Figure

Register a precomputed `KeyframeTrackSpec` JSON animation track on `fig` so
slider playback or timeline scrubbing transitions smoothly across keyframes.

# Arguments
- `fig::Figure`: Target Plotato figure.
- `track_json::AbstractString`: Valid JSON string describing a `KeyframeTrackSpec` object.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
x = range(0.0, 6.0, length=60)
plot!(ax, x, sin.(x); color="#1b6ca8")
add_slider!(fig, "t", 0.0, 1.0; step=0.5, value=0.0, label="Time", play=true)
track = "{\"control_id\":\"t\",\"keyframes\":[{\"value\":0.0,\"patches\":[]},{\"value\":1.0,\"patches\":[]}]}"
add_keyframes!(fig, track)
```
"""
function add_keyframes!(fig::Figure, track_json::AbstractString)::Figure
    fn = _req_opt_sym(:plotato_add_keyframes, "add_keyframes!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring),
            fig,
            String(track_json),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    link_axes!(fig::Figure, axes; x=true, y=true, id=nothing) -> Figure

Synchronize interactive 2D pan and zoom viewports across the subplot panels in
`axes`.

# Arguments
- `fig::Figure`: Parent Plotato figure.
- `axes`: Vector of [`Axes`](@ref) handles or 0-based integer panel indices to link.

# Keywords
- `x::Bool = true`: Link horizontal pan/zoom ranges when `true`.
- `y::Bool = true`: Link vertical pan/zoom ranges when `true`.
- `id::Union{Nothing, AbstractString} = nothing`: Optional explicit link-group identifier.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.4, 3.4))
t = range(0.0, 10.0, length=120)
plot!(axs[1], t, sin.(t); color="#1b6ca8")
plot!(axs[2], t, cos.(t); color="#d95f02")
link_axes!(fig, axs; x=true, y=false, id="time_sync")
```
"""
function link_axes!(
    fig::Figure,
    axes;
    x::Bool = true,
    y::Bool = true,
    id::Union{Nothing, AbstractString} = nothing,
)::Figure
    ids = _interactive_axes_u32(axes)
    fn = _req_opt_sym(:plotato_link_axes, "link_axes!")
    rc = GC.@preserve fig ids begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring, Ptr{UInt32}, Csize_t, Int32, Int32),
            fig,
            _opt_cstr(id),
            ids,
            Csize_t(length(ids)),
            Int32(x ? 1 : 0),
            Int32(y ? 1 : 0),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    link_cameras!(fig::Figure, axes; sync_distance=true, sync_fov=false, id=nothing) -> Figure

Synchronize interactive 3D or Globe3D orbital camera orientations across the
3D subplots in `axes`.

# Arguments
- `fig::Figure`: Parent Plotato figure.
- `axes`: Vector of [`Axes`](@ref) handles or 0-based integer panel indices to synchronize.

# Keywords
- `sync_distance::Bool = true`: Synchronize camera zoom distance in addition to azimuth/elevation.
- `sync_fov::Bool = false`: Synchronize perspective field-of-view angle across linked panels.
- `id::Union{Nothing, AbstractString} = nothing`: Optional explicit camera-link group identifier.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.8, 3.8))
t = collect(range(0.0f0, 4.0f0 * Float32(pi); length=80))
pts = hcat(cos.(t), sin.(t), t ./ 12.0f0)
points3d!(axs[1], pts; values=pts[:, 3], cmap="Viridis")
points3d!(axs[2], pts; values=pts[:, 1], cmap="Plasma")
link_cameras!(fig, axs; sync_distance=true, id="orbit_pair")
```
"""
function link_cameras!(
    fig::Figure,
    axes;
    sync_distance::Bool = true,
    sync_fov::Bool = false,
    id::Union{Nothing, AbstractString} = nothing,
)::Figure
    ids = _interactive_axes_u32(axes)
    fn = _req_opt_sym(:plotato_link_cameras, "link_cameras!")
    rc = GC.@preserve fig ids begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring, Ptr{UInt32}, Csize_t, Int32, Int32),
            fig,
            _opt_cstr(id),
            ids,
            Csize_t(length(ids)),
            Int32(sync_distance ? 1 : 0),
            Int32(sync_fov ? 1 : 0),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    enable_brush!(fig::Figure; axes=Axes[], mode="box", linked=true, unselected_alpha=0.20, id=nothing) -> Figure

Enable interactive box or lasso cross-filtering selection brushing on `fig` so
points selected in one panel stay highlighted across linked panels.

# Arguments
- `fig::Figure`: Parent Plotato figure.

# Keywords
- `axes`: Subset of [`Axes`](@ref) handles or 0-based indices participating in brushing (default `Axes[]` applies to all compatible panels).
- `mode::Union{AbstractString, Symbol} = "box"`: Selection gesture geometry (`"box"` or `"lasso"`).
- `linked::Bool = true`: Propagate brushed item indices across all participating panels when `true`.
- `unselected_alpha::Real = 0.20`: Dimmed opacity in `[0.0, 1.0]` applied to unselected marks.
- `id::Union{Nothing, AbstractString} = nothing`: Optional explicit brush identifier.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.4, 3.4))
x = [0.2 * i for i in 1:40]
y1 = sin.(x) .+ 0.1 .* cos.(3.0 .* x)
y2 = cos.(x) .- 0.1 .* sin.(2.0 .* x)
scatter!(axs[1], x, y1; size=28.0, color="#1b6ca8")
scatter!(axs[2], x, y2; size=28.0, color="#1b9e77")
enable_brush!(fig; axes=axs, mode="box", linked=true, unselected_alpha=0.18)
```
"""
function enable_brush!(
    fig::Figure;
    axes = Axes[],
    mode::Union{AbstractString, Symbol} = "box",
    linked::Bool = true,
    unselected_alpha::Real = 0.20,
    id::Union{Nothing, AbstractString} = nothing,
)::Figure
    ids = _interactive_axes_u32(axes)
    ptr_ids = isempty(ids) ? C_NULL : pointer(ids)
    fn = _req_opt_sym(:plotato_enable_brush, "enable_brush!")
    rc = GC.@preserve fig ids begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring, Ptr{UInt32}, Csize_t, Cstring, Int32, Cdouble),
            fig,
            _opt_cstr(id),
            ptr_ids,
            Csize_t(length(ids)),
            String(mode),
            Int32(linked ? 1 : 0),
            Float64(unselected_alpha),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    set_interactive_json!(fig::Figure, interactive_json::Union{Nothing, AbstractString}) -> Figure

Replace or clear (`nothing`) the entire declarative `InteractiveSpec` attached
to `fig` from a UTF-8 JSON string.

# Arguments
- `fig::Figure`: Target Plotato figure.
- `interactive_json::Union{Nothing, AbstractString}`: JSON-encoded `InteractiveSpec` object, or `nothing` to remove interactive state.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
x = range(0.0, 6.0, length=60)
plot!(ax, x, cos.(x); color="#2b5b84")
add_toggle!(fig, "grid", "Grid"; value=true)
saved = interactive_json(fig)
set_interactive_json!(fig, saved)
```
"""
function set_interactive_json!(
    fig::Figure,
    interactive_json::Union{Nothing, AbstractString},
)::Figure
    fn = _req_opt_sym(:plotato_set_interactive_json, "set_interactive_json!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
            Int32,
            (Ptr{Cvoid}, Cstring),
            fig,
            _opt_cstr(interactive_json),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    interactive_json(fig::Figure) -> String

Serialize `fig`'s declarative `InteractiveSpec` (controls, links, brushes, and
keyframe tracks) to a UTF-8 JSON string, or `"null"` when no interactive state
is attached.

# Arguments
- `fig::Figure`: Target Plotato figure.

# Returns
- `String`: JSON string representing `InteractiveSpec`, or `"null"`.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
x = range(0.0, 8.0, length=80)
plot!(ax, x, sin.(x); color="#1b6ca8")
add_slider!(fig, "freq", 0.5, 4.0; step=0.25, value=1.0, label="Frequency (Hz)")
spec = interactive_json(fig)
```
"""
function interactive_json(fig::Figure)::String
    fn = _req_opt_sym(:plotato_get_interactive_json, "interactive_json")
    buf = GC.@preserve fig begin
        ccall(
            fn,
            PlotatoBuffer,
            (Ptr{Cvoid},),
            fig,
        )
    end
    return _take_string(buf)
end
