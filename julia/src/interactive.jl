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
    add_slider!(fig::Figure, id::AbstractString, range::AbstractRange; label=id, value=first(range), play=false, fps=24.0, bindings_json=nothing) -> Figure
    add_slider!(fig::Figure, id::AbstractString, vmin::Real, vmax::Real; step=(vmax-vmin)/100, value=vmin, label=id, play=false, fps=24.0, bindings_json=nothing) -> Figure

Add a declarative slider control to `fig`.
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

Add a declarative boolean toggle control to `fig`.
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

Add a declarative dropdown selector control to `fig`.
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

Register a precomputed `KeyframeTrackSpec` JSON payload on `fig`.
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

Link interactive 2D pan/zoom across subplots in `axes`.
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

Link interactive 3D / Globe3D camera orbits across 3D subplots in `axes`.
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

Attach a declarative box/lasso selection brush to `fig`.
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

Set or replace `fig`'s full `InteractiveSpec` from JSON (or pass `nothing` to clear).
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

Serialize `fig`'s `InteractiveSpec` to UTF-8 JSON (or `"null"` when unset).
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
