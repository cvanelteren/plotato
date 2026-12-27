# ---------------------------------------------------------------------------
# Streaming telemetry ring buffers (60-120 FPS)
# ---------------------------------------------------------------------------

"""
    stream_line!(ax::Axes; capacity=4096, window=nothing, label=nothing, color=nothing, linewidth=0.0, downsample="minmax", max_points=2048) -> UInt64

Register a fixed-capacity ring-buffer streaming line on `ax` for high-frequency
telemetry updates and return its `stream_id`.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `capacity::Integer = 4096`: Maximum number of `(x, y)` samples retained in the ring buffer.
- `window::Union{Nothing, Real} = nothing`: Optional sliding X-axis time/span window width (`nothing` displays all buffered points).
- `label::Union{Nothing, AbstractString} = nothing`: Legend label for the streaming trace.
- `color::Union{Nothing, AbstractString} = nothing`: Line color override (hex or CSS color name).
- `linewidth::Real = 0.0`: Line stroke width in points (`0.0` uses theme default).
- `downsample::Union{Nothing, AbstractString} = "minmax"`: Downsampling strategy when points exceed `max_points` (`"minmax"`, `"lttb"`, or `"none"`).
- `max_points::Integer = 2048`: Target rendered vertex budget after downsampling.

# Returns
- `UInt64`: Unique `stream_id` handle passed to [`stream_push!`](@ref), [`stream_push_batch!`](@ref), and [`stream_clear!`](@ref).

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.4))
sid = stream_line!(ax; capacity=2048, window=10.0, label="ECG Lead II", color="#1b6ca8", linewidth=1.4)
t = collect(range(0.0, 4.0, length=200))
ecg = sin.(2pi .* 1.2 .* t) .+ 0.25 .* sin.(2pi .* 6.0 .* t)
stream_push_batch!(fig, sid, t, ecg)
stream_sync!(fig)
format!(ax; title="Live Telemetry Stream", xlabel="Time (s)", ylabel="Potential (mV)")
```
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
    fn = _req_opt_sym(:plotato_add_stream_line, "stream_line!")
    sid = GC.@preserve fig begin
        ccall(
            fn,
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

Append a single `(x, y)` telemetry sample into the ring buffer identified by
`stream_id` with zero heap allocation.

# Arguments
- `fig::Figure`: Parent Plotato figure owning the stream.
- `stream_id::Integer`: Stream identifier returned by [`stream_line!`](@ref).
- `x::Real`: Horizontal coordinate (typically monotonic timestamp in seconds).
- `y::Real`: Vertical measurement sample.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.2))
sid = stream_line!(ax; capacity=1024, label="Sensor 1", color="#d95f02")
for k in 1:60
    t = 0.05 * k
    stream_push!(fig, sid, t, sin(2.5 * t) * exp(-0.1 * t))
end
stream_sync!(fig)
format!(ax; title="Single-Sample Stream", xlabel="Time (s)", ylabel="Amplitude (V)")
```
"""
function stream_push!(fig::Figure, stream_id::Integer, x::Real, y::Real)::Figure
    fn = _req_opt_sym(:plotato_stream_push, "stream_push!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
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

Append a contiguous batch of `(xs, ys)` samples into the streaming ring buffer
identified by `stream_id`.

# Arguments
- `fig::Figure`: Parent Plotato figure owning the stream.
- `stream_id::Integer`: Stream identifier returned by [`stream_line!`](@ref).
- `xs::AbstractVector`: Vector of X coordinates matching `length(ys)`.
- `ys::AbstractVector`: Vector of Y measurements matching `length(xs)`.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.2))
sid = stream_line!(ax; capacity=4096, window=5.0, label="Accelerometer Z", color="#2b5b84")
ts = collect(range(0.0, 5.0, length=250))
accel = 9.81 .+ 0.35 .* sin.(2pi .* 4.0 .* ts)
stream_push_batch!(fig, sid, ts, accel)
stream_sync!(fig)
format!(ax; title="IMU Batch Telemetry", xlabel="Time (s)", ylabel="Acceleration (m/s^2)")
```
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
    fn = _req_opt_sym(:plotato_stream_push_batch, "stream_push_batch!")
    rc = GC.@preserve fig xv yv begin
        ccall(
            fn,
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

Discard all buffered samples in `stream_id` while preserving its allocated
ring-buffer capacity and series styling.

# Arguments
- `fig::Figure`: Parent Plotato figure owning the stream.
- `stream_id::Integer`: Stream identifier returned by [`stream_line!`](@ref).

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.2))
sid = stream_line!(ax; capacity=1024, label="Pressure", color="#1b9e77")
stream_push_batch!(fig, sid, collect(1.0:50.0), 101.3 .+ 0.2 .* sin.(1.0:50.0))
stream_clear!(fig, sid)
stream_push_batch!(fig, sid, collect(1.0:20.0), 100.8 .+ 0.1 .* cos.(1.0:20.0))
stream_sync!(fig)
```
"""
function stream_clear!(fig::Figure, stream_id::Integer)::Figure
    fn = _req_opt_sym(:plotato_stream_clear, "stream_clear!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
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

Flush all dirty streaming ring buffers into their figure series geometry.

# Arguments
- `fig::Figure`: Parent Plotato figure owning one or more streams.

# Keywords
- `target_points::Integer = 0`: Optional downsampling vertex budget override (`0` uses each stream's `max_points`).

# Returns
- `Bool`: `true` if axis data bounds changed and layout requires recalculation, `false` otherwise.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.2))
sid = stream_line!(ax; capacity=2048, label="Torque", color="#7570b3")
t = collect(range(0.0, 8.0, length=160))
stream_push_batch!(fig, sid, t, 12.0 .+ 2.5 .* sin.(1.5 .* t))
bounds_changed = stream_sync!(fig; target_points=512)
format!(ax; title="Motor Torque", xlabel="Time (s)", ylabel="Torque (N*m)")
```
"""
function stream_sync!(fig::Figure; target_points::Integer = 0)::Bool
    fn = _req_opt_sym(:plotato_stream_sync, "stream_sync!")
    rc = GC.@preserve fig begin
        ccall(
            fn,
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

Sync dirty streaming buffers into `fig` and serialize an incremental JSON
`StreamDeltaBatch` payload suitable for WebSocket or HTML live viewers.

# Arguments
- `fig::Figure`: Parent Plotato figure owning one or more streams.

# Keywords
- `target_points::Integer = 0`: Optional downsampling vertex budget override (`0` uses each stream's `max_points`).

# Returns
- `String`: JSON-encoded `StreamDeltaBatch` frame update.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.2))
sid = stream_line!(ax; capacity=2048, label="Laser Power", color="#c0392b")
t = collect(range(0.0, 2.0, length=80))
stream_push_batch!(fig, sid, t, 4.5 .+ 0.08 .* sin.(8.0 .* t))
delta_json = stream_frame_delta_json(fig; target_points=256)
```
"""
function stream_frame_delta_json(fig::Figure; target_points::Integer = 0)::String
    fn = _req_opt_sym(:plotato_stream_frame_delta_json, "stream_frame_delta_json")
    buf = GC.@preserve fig begin
        ccall(
            fn,
            PlotatoBuffer,
            (Ptr{Cvoid}, Csize_t),
            fig,
            Csize_t(target_points),
        )
    end
    return _take_string(buf)
end
