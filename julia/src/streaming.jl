# ---------------------------------------------------------------------------
# Streaming telemetry ring buffers (60-120 FPS)
# ---------------------------------------------------------------------------

"""
    stream_line!(ax::Axes; capacity=4096, window=nothing, label=nothing, color=nothing, linewidth=0.0, downsample="minmax", max_points=2048) -> UInt64

Register a fixed-capacity ring-buffer streaming line on `ax` and return its `stream_id`.
"""
function stream_line!(
    ax::Axes;
    capacity::Integer = 4096,
    window::Union{Nothing, Real} = nothing,
    label::Union{Nothing, AbstractString} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 0.0,
    downsample::Union{Nothing, AbstractString} = "minmax",
    max_points::Integer = 2048,
)::UInt64
    fig = ax.fig
    win_val = window === nothing ? NaN : Float64(window)
    sid = GC.@preserve fig begin
        ccall(
            _sym(:plotato_add_stream_line),
            UInt64,
            (
                Ptr{Cvoid},
                UInt32,
                Csize_t,
                Cdouble,
                Cstring,
                Cstring,
                Cdouble,
                Cstring,
                Csize_t,
            ),
            fig,
            ax.index,
            Csize_t(capacity),
            win_val,
            _opt_cstr(label),
            _opt_cstr(color),
            Float64(linewidth),
            _opt_cstr(downsample),
            Csize_t(max_points),
        )
    end
    sid == 0 && error("Plotato error: $(_last_error())")
    return sid
end

"""
    stream_push!(fig::Figure, stream_id::Integer, x::Real, y::Real) -> Figure

Push a single `(x, y)` sample into `stream_id` with zero heap allocation.
"""
function stream_push!(fig::Figure, stream_id::Integer, x::Real, y::Real)::Figure
    rc = GC.@preserve fig begin
        ccall(
            _sym(:plotato_stream_push),
            Int32,
            (Ptr{Cvoid}, UInt64, Cdouble, Cdouble),
            fig,
            UInt64(stream_id),
            Float64(x),
            Float64(y),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    stream_push_batch!(fig::Figure, stream_id::Integer, xs::AbstractVector, ys::AbstractVector) -> Figure

Push a batch of `(xs, ys)` samples into `stream_id`.
"""
function stream_push_batch!(
    fig::Figure,
    stream_id::Integer,
    xs::AbstractVector,
    ys::AbstractVector,
)::Figure
    length(xs) == length(ys) ||
        throw(DimensionMismatch("xs length ($(length(xs))) != ys length ($(length(ys)))"))
    xv = _as_f64_vector(xs)
    yv = _as_f64_vector(ys)
    rc = GC.@preserve fig xv yv begin
        ccall(
            _sym(:plotato_stream_push_batch),
            Int32,
            (Ptr{Cvoid}, UInt64, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t),
            fig,
            UInt64(stream_id),
            xv,
            yv,
            Csize_t(length(xv)),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    stream_clear!(fig::Figure, stream_id::Integer) -> Figure

Clear buffered telemetry samples for `stream_id` while retaining ring-buffer capacity.
"""
function stream_clear!(fig::Figure, stream_id::Integer)::Figure
    rc = GC.@preserve fig begin
        ccall(
            _sym(:plotato_stream_clear),
            Int32,
            (Ptr{Cvoid}, UInt64),
            fig,
            UInt64(stream_id),
        )
    end
    _check_rc(rc)
    return fig
end

"""
    stream_sync!(fig::Figure; target_points=0) -> Bool

Sync all dirty streams into `fig`. Returns `true` if axis layout bounds changed.
"""
function stream_sync!(fig::Figure; target_points::Integer = 0)::Bool
    rc = GC.@preserve fig begin
        ccall(
            _sym(:plotato_stream_sync),
            Int32,
            (Ptr{Cvoid}, Csize_t),
            fig,
            Csize_t(target_points),
        )
    end
    rc < 0 && error("Plotato error: $(_last_error())")
    return rc != 0
end

"""
    stream_frame_delta_json(fig::Figure; target_points=0) -> String

Sync dirty streams into `fig` and return a JSON `StreamDeltaBatch` payload for live viewers.
"""
function stream_frame_delta_json(fig::Figure; target_points::Integer = 0)::String
    buf = GC.@preserve fig begin
        ccall(
            _sym(:plotato_stream_frame_delta_json),
            PlotatoBuffer,
            (Ptr{Cvoid}, Csize_t),
            fig,
            Csize_t(target_points),
        )
    end
    return _take_string(buf)
end
