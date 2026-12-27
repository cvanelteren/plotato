"""
    xlim!(ax::Axes, xmin, xmax) -> Axes
    xlim!(ax::Axes, lims::Tuple{Any, Any}) -> Axes

Set explicit x-axis data limits on `ax`. Accepts `Real`, `Dates.Date` /
`Dates.DateTime` (converted automatically to Unix seconds), or `nothing` / `NaN`
to leave either bound auto-scaled.

# Arguments
- `ax::Axes`: Target subplot axes.
- `xmin::Union{Nothing, Real, Dates.TimeType}`: Lower x-axis limit, or `nothing` to keep auto-scaled.
- `xmax::Union{Nothing, Real, Dates.TimeType}`: Upper x-axis limit, or `nothing` to keep auto-scaled.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
wl = range(350.0, 850.0, length=200)
flux = exp.(-((wl .- 589.0) ./ 18.0).^2) .+ 0.2
plot!(ax, wl, flux; color="#d95f02")
xlim!(ax, 500.0, 680.0)
format!(ax; title="Sodium D-Line Window", xlabel="Wavelength (nm)", ylabel="Flux (norm.)")
```
"""
function xlim!(
    ax::Axes,
    xmin::Union{Nothing, Real, Dates.TimeType},
    xmax::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_limits),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        _limit_to_f64(xmin),
        _limit_to_f64(xmax),
        NaN,
        NaN,
    )
    _check_rc(rc)
    return ax
end

xlim!(ax::Axes, lims::Tuple{Any, Any})::Axes = xlim!(ax, lims[1], lims[2])

"""
    ylim!(ax::Axes, ymin, ymax) -> Axes
    ylim!(ax::Axes, lims::Tuple{Any, Any}) -> Axes

Set explicit y-axis data limits on `ax`. Accepts `Real`, `Dates.Date` /
`Dates.DateTime`, or `nothing` / `NaN` to leave either bound auto-scaled.

# Arguments
- `ax::Axes`: Target subplot axes.
- `ymin::Union{Nothing, Real, Dates.TimeType}`: Lower y-axis limit, or `nothing` to leave auto-scaled.
- `ymax::Union{Nothing, Real, Dates.TimeType}`: Upper y-axis limit, or `nothing` to leave auto-scaled.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
t = range(0.0, 10.0, length=100)
plot!(ax, t, 0.85 .* (1.0 .- exp.(-0.4 .* t)); color="#1b9e77")
ylim!(ax, 0.0, 1.05)
format!(ax; title="Normalized Yield", xlabel="Reaction time (min)", ylabel="Fractional yield")
```
"""
function ylim!(
    ax::Axes,
    ymin::Union{Nothing, Real, Dates.TimeType},
    ymax::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_limits),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        NaN,
        NaN,
        _limit_to_f64(ymin),
        _limit_to_f64(ymax),
    )
    _check_rc(rc)
    return ax
end

ylim!(ax::Axes, lims::Tuple{Any, Any})::Axes = ylim!(ax, lims[1], lims[2])

"""
    xbounds!(ax::Axes, lo, hi) -> Axes
    xbounds!(ax::Axes, bounds::Tuple{Any, Any}) -> Axes

Set Tufte-style range-frame X spine clipping bounds on `ax` without changing
the underlying data `xlim`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `lo::Union{Nothing, Real, Dates.TimeType}`: Lower X spine draw bound, or `nothing` to leave unchanged.
- `hi::Union{Nothing, Real, Dates.TimeType}`: Upper X spine draw bound, or `nothing` to leave unchanged.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.3))
x = range(1.0, 9.0, length=60)
plot!(ax, x, log.(x); color="#2b5b84")
xlim!(ax, 0.0, 10.0)
xbounds!(ax, 1.0, 9.0)
format!(ax; title="Range-Frame X Spine", xlabel="Dose (mg)", ylabel="Log response")
```
"""
function xbounds!(
    ax::Axes,
    lo::Union{Nothing, Real, Dates.TimeType},
    hi::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_spine_bounds),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        _limit_to_f64(lo),
        _limit_to_f64(hi),
        NaN,
        NaN,
    )
    _check_rc(rc)
    return ax
end

xbounds!(ax::Axes, bounds::Tuple{Any, Any})::Axes = xbounds!(ax, bounds[1], bounds[2])

"""
    ybounds!(ax::Axes, lo, hi) -> Axes
    ybounds!(ax::Axes, bounds::Tuple{Any, Any}) -> Axes

Set Tufte-style range-frame Y spine clipping bounds on `ax` without altering
the underlying data `ylim`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `lo::Union{Nothing, Real, Dates.TimeType}`: Lower Y spine draw bound, or `nothing` to leave unchanged.
- `hi::Union{Nothing, Real, Dates.TimeType}`: Upper Y spine draw bound, or `nothing` to leave unchanged.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.3))
x = range(0.0, 8.0, length=70)
y = 2.0 .+ 3.0 .* exp.(-0.35 .* x)
plot!(ax, x, y; color="#7570b3")
ylim!(ax, 1.5, 5.5)
ybounds!(ax, minimum(y), maximum(y))
format!(ax; title="Range-Frame Y Spine", xlabel="Distance (cm)", ylabel="Field (mT)")
```
"""
function ybounds!(
    ax::Axes,
    lo::Union{Nothing, Real, Dates.TimeType},
    hi::Union{Nothing, Real, Dates.TimeType},
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_spine_bounds),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble),
        fig,
        ax.index,
        NaN,
        NaN,
        _limit_to_f64(lo),
        _limit_to_f64(hi),
    )
    _check_rc(rc)
    return ax
end

ybounds!(ax::Axes, bounds::Tuple{Any, Any})::Axes = ybounds!(ax, bounds[1], bounds[2])

"""
    inbounds!(ax::Axes, enabled::Bool=true) -> Axes

Enable or disable 1D in-bounds auto-scaling on `ax` so that when one axis has
explicit limits, the orthogonal axis auto-scales strictly to data points inside
the visible window.

# Arguments
- `ax::Axes`: Target subplot axes.
- `enabled::Bool = true`: Set `true` to restrict auto-scaling to visible in-bounds samples.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
t = range(0.0, 100.0, length=400)
signal = 50.0 .* exp.(-t ./ 2.0) .+ 0.8 .* sin.(t)
plot!(ax, t, signal; color="#1b6ca8")
xlim!(ax, 20.0, 60.0)
inbounds!(ax, true)
format!(ax; title="Steady-State Window", xlabel="Time (s)", ylabel="Signal (mV)")
```
"""
function inbounds!(ax::Axes, enabled::Bool = true)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_inbounds),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32),
        fig,
        ax.index,
        enabled ? Int32(1) : Int32(0),
    )
    _check_rc(rc)
    return ax
end

"""
    xscale!(ax::Axes, scale) -> Axes

Set the horizontal axis coordinate scale transform on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `scale::Union{AbstractString, Symbol}`: Scale name (`"linear"`, `"log"`, `"symlog"`, or `"datetime"`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.5, 3.4))
freq = 10.0 .^ range(0.0, 4.0, length=120)
gain_db = -10.0 .* log10.(1.0 .+ (freq ./ 120.0).^2)
plot!(ax, freq, gain_db; color="#2b5b84")
xscale!(ax, "log")
format!(ax; title="RC Low-Pass Response", xlabel="Frequency (Hz)", ylabel="Gain (dB)")
```
"""
function xscale!(ax::Axes, scale::Union{AbstractString, Symbol})::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_scale),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring),
        fig,
        ax.index,
        String(scale),
        C_NULL,
    )
    _check_rc(rc)
    return ax
end

"""
    yscale!(ax::Axes, scale) -> Axes

Set the vertical axis coordinate scale transform on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `scale::Union{AbstractString, Symbol}`: Scale name (`"linear"`, `"log"`, `"symlog"`, or `"datetime"`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.5, 3.4))
t_hr = range(0.0, 48.0, length=100)
conc = 250.0 .* exp.(-0.14 .* t_hr) .+ 1.2
plot!(ax, t_hr, conc; color="#c0392b")
yscale!(ax, "log")
format!(ax; title="Plasma Clearance", xlabel="Time (h)", ylabel="Concentration (ng/mL)")
```
"""
function yscale!(ax::Axes, scale::Union{AbstractString, Symbol})::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_scale),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring),
        fig,
        ax.index,
        C_NULL,
        String(scale),
    )
    _check_rc(rc)
    return ax
end

"""
    grid!(ax::Axes, visible::Bool = true) -> Axes

Toggle visibility of major background gridlines on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `visible::Bool = true`: Show (`true`) or hide (`false`) major gridlines.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
x = range(0.0, 10.0, length=80)
plot!(ax, x, 1.2 .* x .+ 0.5 .* sin.(2.0 .* x); color="#2b5b84")
grid!(ax, true)
format!(ax; title="Calibration Curve", xlabel="Standard (mmol/L)", ylabel="Absorbance")
```
"""
function grid!(ax::Axes, visible::Bool = true)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_grid),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32),
        fig,
        ax.index,
        Int32(visible ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

function _parse_axis_id(axis::Union{Integer, Symbol, AbstractString})::Int32
    if axis isa Integer
        (axis == 0 || axis == 1) || throw(ArgumentError("axis must be 0 (:x) or 1 (:y), got $axis"))
        return Int32(axis)
    end
    s = lowercase(strip(String(axis)))
    if s == "x"
        return Int32(0)
    elseif s == "y"
        return Int32(1)
    else
        throw(ArgumentError("axis must be :x/\"x\"/0 or :y/\"y\"/1, got $(repr(axis))"))
    end
end

"""
    date_format!(ax::Axes; axis=:x, fmt=nothing, tz_offset_secs=0) -> Axes
    date_format!(ax::Axes, fmt; axis=:x, tz_offset_secs=0) -> Axes

Configure a `DateTime` tick formatter on the X or Y axis of `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `axis::Union{Integer, Symbol, AbstractString} = :x`: Axis selector (`:x` / `"x"` / `0`, or `:y` / `"y"` / `1`).
- `fmt::Union{Nothing, AbstractString} = nothing`: Optional strftime format string (e.g. `"%Y-%m-%d"`, `"%b %Y"`); `nothing` uses adaptive concise labels.
- `tz_offset_secs::Integer = 0`: UTC timezone offset in seconds applied to formatted timestamps.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato, Dates

fig, ax = subplots(1, 1; figsize=(6.2, 3.4))
days = Date(2025, 1, 1):Day(7):Date(2025, 12, 25)
anomaly = [0.6 * sin(2pi * i / 52) + 0.15 * cos(4pi * i / 52) for i in 1:length(days)]
plot!(ax, collect(days), anomaly; color="#1b6ca8")
date_format!(ax; axis=:x, fmt="%b %Y")
format!(ax; title="Weekly SST Anomaly", xlabel="Date", ylabel="Anomaly (deg C)")
```
"""
function date_format!(
    ax::Axes;
    axis::Union{Integer, Symbol, AbstractString} = :x,
    fmt::Union{Nothing, AbstractString} = nothing,
    tz_offset_secs::Integer = 0,
)::Axes
    fig = ax.fig
    ax_id = _parse_axis_id(axis)
    rc = GC.@preserve fig ccall(
        _sym(:plotato_set_axes_date_format),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32, Cstring, Int32),
        fig,
        ax.index,
        ax_id,
        _opt_cstr(fmt),
        Int32(tz_offset_secs),
    )
    _check_rc(rc)
    return ax
end

function date_format!(
    ax::Axes,
    fmt::Union{Nothing, AbstractString};
    axis::Union{Integer, Symbol, AbstractString} = :x,
    tz_offset_secs::Integer = 0,
)::Axes
    return date_format!(ax; axis = axis, fmt = fmt, tz_offset_secs = tz_offset_secs)
end

"""
    broken_axes!(fig::Figure, axes_list, segments; axis=:x, diagonal_slash_size=8.0, apply_ratios=true) -> Figure

Configure adjacent panels `axes_list` as a broken (split-scale) axis spanning
disjoint `(lo, hi)` `segments` with diagonal break slash marks and proportional
panel widths or heights.

# Arguments
- `fig::Figure`: Parent Plotato figure containing `axes_list`.
- `axes_list::AbstractVector{Axes}`: Ordered vector of adjacent `Axes` panels forming the split axis.
- `segments::AbstractVector{<:Tuple{Real, Real}}`: Disjoint `(lo, hi)` data intervals, one per panel in `axes_list`.

# Keywords
- `axis::Union{AbstractString, Symbol} = :x`: Split direction (`:x` / `"x"` for horizontal break, `:y` / `"y"` for vertical break).
- `diagonal_slash_size::Real = 8.0`: Size of the diagonal axis-break slash indicators in points.
- `apply_ratios::Bool = true`: Automatically scale subplot widths/heights proportionally to segment spans.

# Returns
- `Figure`: The mutated `fig` handle.

# Examples
```julia
using Plotato

fig, axs = subplots(1, 2; figsize=(7.2, 3.2))
t_early = range(0.0, 2.0, length=60)
t_late = range(48.0, 52.0, length=60)
for ax in axs
    plot!(ax, vcat(t_early, t_late), vcat(exp.(-t_early), 0.14 .+ 0.05 .* sin.(t_late)); color="#2b5b84")
end
broken_axes!(fig, axs, [(0.0, 2.0), (48.0, 52.0)]; axis=:x, diagonal_slash_size=7.5)
format!(axs[1]; xlabel="Time (h)", ylabel="Fluorescence (AU)")
format!(axs[2]; xlabel="Time (h)")
```
"""
function broken_axes!(
    fig::Figure,
    axes_list::AbstractVector{Axes},
    segments::AbstractVector{<:Tuple{Real, Real}};
    axis::Union{AbstractString, Symbol} = :x,
    diagonal_slash_size::Real = 8.0,
    apply_ratios::Bool = true,
)::Figure
    n = length(axes_list)
    length(segments) == n ||
        throw(DimensionMismatch("axes_list length ($n) != segments length ($(length(segments)))"))
    ax_mode = _parse_axis_id(axis)
    ids = UInt32[a.index for a in axes_list]
    los = Float64[Float64(s[1]) for s in segments]
    his = Float64[Float64(s[2]) for s in segments]
    rc = GC.@preserve fig ids los his ccall(
        _sym(:plotato_configure_broken_axes),
        Int32,
        (Ptr{Cvoid}, Ptr{UInt32}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Int32, Cdouble, Int32),
        fig,
        isempty(ids) ? C_NULL : ids,
        isempty(los) ? C_NULL : los,
        isempty(his) ? C_NULL : his,
        Csize_t(n),
        ax_mode,
        Float64(diagonal_slash_size),
        Int32(apply_ratios ? 1 : 0),
    )
    _check_rc(rc)
    return fig
end

"""
    annotate!(ax::Axes, text, x, y; fontsize=0.0, color=nothing) -> Axes

Place a text annotation at data coordinates `(x, y)` on `ax`. Coordinates accept
`Real` numbers or `Dates.Date` / `Dates.DateTime` values.

# Arguments
- `ax::Axes`: Target subplot axes.
- `text::AbstractString`: Label text to draw.
- `x::Union{Real, Dates.TimeType}`: Horizontal anchor coordinate in data units.
- `y::Union{Real, Dates.TimeType}`: Vertical anchor coordinate in data units.

# Keywords
- `fontsize::Real = 0.0`: Font size in points (`0.0` uses the active theme default).
- `color::Union{Nothing, AbstractString} = nothing`: Optional CSS/hex text color override.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.5, 3.4))
wl = range(400.0, 700.0, length=180)
spec = exp.(-((wl .- 532.0) ./ 14.0).^2)
plot!(ax, wl, spec; color="#1b9e77")
annotate!(ax, "532 nm Nd:YAG peak", 545.0, 0.92; fontsize=9.5, color="#1b9e77")
format!(ax; title="Emission Spectrum", xlabel="Wavelength (nm)", ylabel="Intensity (norm.)")
```
"""
function annotate!(
    ax::Axes,
    text::AbstractString,
    x::Union{Real, Dates.TimeType},
    y::Union{Real, Dates.TimeType};
    fontsize::Real = 0.0,
    color::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_annotation),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cdouble, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        String(text),
        _limit_to_f64(x),
        _limit_to_f64(y),
        Float64(fontsize),
        _opt_cstr(color),
    )
    _check_rc(rc)
    return ax
end

"""
    format!(ax::Axes; title=nothing, xlabel=nothing, ylabel=nothing) -> Axes

Configure the panel title and axis labels on `ax`. Any keyword argument left as
`nothing` preserves the existing value.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `title::Union{Nothing, AbstractString} = nothing`: Subplot title text.
- `xlabel::Union{Nothing, AbstractString} = nothing`: Horizontal axis label text.
- `ylabel::Union{Nothing, AbstractString} = nothing`: Vertical axis label text.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
pressure = range(1.0, 10.0, length=60)
plot!(ax, pressure, 24.5 ./ pressure; color="#2b5b84")
format!(ax; title="Ideal Gas Isotherm (298 K)", xlabel="Pressure (atm)", ylabel="Molar volume (L/mol)")
```
"""
function format!(
    ax::Axes;
    title::Union{Nothing, AbstractString} = nothing,
    xlabel::Union{Nothing, AbstractString} = nothing,
    ylabel::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_format_axes),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Cstring),
        fig,
        ax.index,
        _opt_cstr(title),
        _opt_cstr(xlabel),
        _opt_cstr(ylabel),
    )
    _check_rc(rc)
    return ax
end

"""
    legend!(ax::Axes; loc=nothing) -> Axes
    legend!(ax::Axes, loc::AbstractString) -> Axes

Attach an automatic legend to `ax` collecting labels from plotted series.

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `loc::Union{Nothing, AbstractString} = nothing`: Legend placement specifier (e.g. `"upper right"`, `"lower left"`, `"ul"`, `"outer right"`, `"outer bottom"`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.5))
t = range(0.0, 8.0, length=100)
plot!(ax, t, exp.(-0.25 .* t); color="#1b6ca8", label="Catalyst A")
plot!(ax, t, exp.(-0.55 .* t); color="#d95f02", label="Catalyst B")
format!(ax; title="First-Order Decay", xlabel="Time (min)", ylabel="Remaining fraction")
legend!(ax; loc="upper right")
```
"""
function legend!(
    ax::Axes;
    loc::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_legend),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        _opt_cstr(loc),
    )
    _check_rc(rc)
    return ax
end

legend!(ax::Axes, loc::AbstractString)::Axes = legend!(ax; loc = loc)

"""
    colorbar!(ax::Axes; side="right", cmap=nothing, vmin=0.0, vmax=1.0, label=nothing) -> Axes

Attach a standalone colorbar guide with explicit scalar bounds to `ax`.
For automatic synchronization with a plotted heatmap or contour series, prefer
[`series_colorbar!`](@ref).

# Arguments
- `ax::Axes`: Target subplot axes.

# Keywords
- `side::Union{Nothing, AbstractString} = "right"`: Edge where the colorbar is docked (`"right"`, `"left"`, `"top"`, `"bottom"`).
- `cmap::Union{Nothing, AbstractString} = nothing`: Colormap name (e.g. `"viridis"`, `"magma"`, `"RdBu_r"`).
- `vmin::Real = 0.0`: Minimum scalar value on the colorbar scale.
- `vmax::Real = 1.0`: Maximum scalar value on the colorbar scale.
- `label::Union{Nothing, AbstractString} = nothing`: Optional colorbar title/units label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 4.0))
grid = [sin(0.3 * i) * cos(0.3 * j) for i in 1:30, j in 1:30]
heatmap!(ax, grid; cmap="RdBu_r", vmin=-1.0, vmax=1.0)
colorbar!(ax; side="right", cmap="RdBu_r", vmin=-1.0, vmax=1.0, label="Vorticity (1/s)")
format!(ax; title="2D Shear Field", xlabel="Grid X", ylabel="Grid Y")
```
"""
function colorbar!(
    ax::Axes;
    side::Union{Nothing, AbstractString} = "right",
    cmap::Union{Nothing, AbstractString} = nothing,
    vmin::Real = 0.0,
    vmax::Real = 1.0,
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_colorbar),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Cdouble, Cdouble, Cstring),
        fig,
        ax.index,
        _opt_cstr(side),
        _opt_cstr(cmap),
        Float64(vmin),
        Float64(vmax),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    series_colorbar!(ax::Axes; series_idx=-1, side="right", label=nothing) -> Axes

Attach a mappable-synced colorbar to `ax`, automatically inheriting `colormap`,
`vmin`, `vmax`, and contour `extend` arrows from the targeted series.

# Arguments
- `ax::Axes`: Target subplot axes containing at least one colormapped series.

# Keywords
- `series_idx::Integer = -1`: Zero-based series index on `ax`, or `< 0` (`-1`) to bind to the most recently added colormapped series.
- `side::Union{Nothing, AbstractString} = "right"`: Edge where the colorbar is docked (`"right"`, `"left"`, `"top"`, `"bottom"`).
- `label::Union{Nothing, AbstractString} = nothing`: Optional colorbar title/units label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 4.0))
xs = range(-2.5, 2.5, length=45)
ys = range(-2.0, 2.0, length=40)
z = [exp(-(x^2 + y^2)) - 0.5 * exp(-((x - 1.0)^2 + (y + 0.6)^2)) for y in ys, x in xs]
contourf!(ax, xs, ys, z; levels=12, cmap="inferno")
series_colorbar!(ax; side="right", label="Potential (eV)")
format!(ax; title="Electrostatic Potential", xlabel="x (nm)", ylabel="y (nm)")
```
"""
function series_colorbar!(
    ax::Axes;
    series_idx::Integer = -1,
    side::Union{Nothing, AbstractString} = "right",
    label::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_series_colorbar),
        Int32,
        (Ptr{Cvoid}, UInt32, Int32, Cstring, Cstring),
        fig,
        ax.index,
        Int32(series_idx),
        _opt_cstr(side),
        _opt_cstr(label),
    )
    _check_rc(rc)
    return ax
end

"""
    card!(ax::Axes, x, y, w, h; title=nothing, body=nothing, accent=nothing) -> Axes

Add a rounded editorial callout card anchored at data coordinates `(x, y)` with
width `w` and height `h` on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::Real`: Lower-left horizontal anchor in data coordinates.
- `y::Real`: Lower-left vertical anchor in data coordinates.
- `w::Real`: Card width in data units.
- `h::Real`: Card height in data units.

# Keywords
- `title::Union{Nothing, AbstractString} = nothing`: Optional bold header line on the card.
- `body::Union{Nothing, AbstractString} = nothing`: Optional body text displayed inside the card.
- `accent::Union{Nothing, AbstractString} = nothing`: Optional hex/CSS accent bar color.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.6))
years = collect(2015.0:2025.0)
capacity = [42.0, 51.0, 64.0, 79.0, 96.0, 118.0, 148.0, 185.0, 232.0, 286.0, 348.0]
plot!(ax, years, capacity; color="#1b9e77", linewidth=2.0)
card!(ax, 2016.0, 210.0, 4.2, 95.0; title="Grid Milestone", body="8.3x solar growth", accent="#1b9e77")
format!(ax; title="Installed Solar Capacity", xlabel="Year", ylabel="Capacity (GW)")
```
"""
function card!(
    ax::Axes,
    x::Real,
    y::Real,
    w::Real,
    h::Real;
    title::Union{Nothing, AbstractString} = nothing,
    body::Union{Nothing, AbstractString} = nothing,
    accent::Union{Nothing, AbstractString} = nothing,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_card),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cdouble, Cstring, Cstring, Cstring),
        fig,
        ax.index,
        Float64(x),
        Float64(y),
        Float64(w),
        Float64(h),
        _opt_cstr(title),
        _opt_cstr(body),
        _opt_cstr(accent),
    )
    _check_rc(rc)
    return ax
end

"""
    adjust_text!(ax::Axes, x, y, labels; obstacle_x=nothing, obstacle_y=nothing, pad_pt=2.5, point_pad_pt=4.0, max_iter=150, draw_arrows=true, arrow_color=nothing, arrow_lw=0.7, min_arrow_len_pt=6.0, fontsize=nothing, color=nothing, bold=false, clamp_to_box=true) -> Axes

Place non-overlapping point labels `(x, y, labels)` on `ax` using Plotato's
deterministic pure-Rust bounding-box collision-avoidance solver, emitting
repositioned text annotations and optional leader arrows.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: Horizontal anchor coordinates of the labeled points.
- `y::AbstractVector{<:Real}`: Vertical anchor coordinates of the labeled points.
- `labels::AbstractVector{<:AbstractString}`: Text label for each `(x[i], y[i])` anchor.

# Keywords
- `obstacle_x::Union{Nothing, AbstractVector{<:Real}} = nothing`: Optional X coordinates of additional unlabeled points to avoid overlapping.
- `obstacle_y::Union{Nothing, AbstractVector{<:Real}} = nothing`: Optional Y coordinates paired with `obstacle_x`.
- `pad_pt::Real = 2.5`: Minimum clearance between neighboring label boxes in points.
- `point_pad_pt::Real = 4.0`: Minimum clearance between label boxes and data points in points.
- `max_iter::Integer = 150`: Maximum solver iterations for collision relaxation.
- `draw_arrows::Bool = true`: Draw leader arrows from displaced labels back to their anchor points.
- `arrow_color::Union{Nothing, AbstractString} = nothing`: Optional leader arrow color override.
- `arrow_lw::Real = 0.7`: Leader arrow line width in points.
- `min_arrow_len_pt::Real = 6.0`: Minimum label displacement in points before drawing a leader arrow.
- `fontsize::Union{Nothing, Real} = nothing`: Label font size in points (`nothing` uses theme default).
- `color::Union{Nothing, AbstractString} = nothing`: Optional label text color override.
- `bold::Bool = false`: Render labels in bold font weight when `true`.
- `clamp_to_box::Bool = true`: Keep displaced labels inside the axes plot frame.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 4.0))
lfc = [-2.8, -2.4, -2.1, 1.9, 2.3, 2.5, 3.1]
neglogp = [6.2, 5.9, 5.7, 4.8, 5.2, 5.4, 7.8]
genes = ["BRCA1", "TP53", "RB1", "MYC", "EGFR", "KRAS", "CDK2"]
scatter!(ax, lfc, neglogp; size=32.0, color="#c0392b")
adjust_text!(ax, lfc, neglogp, genes; pad_pt=3.0, draw_arrows=true, fontsize=8.5, bold=true)
format!(ax; title="Top Differentially Expressed Genes", xlabel="log2(fold change)", ylabel="-log10(p-value)")
```
"""
function adjust_text!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    labels::AbstractVector{<:AbstractString};
    obstacle_x::Union{Nothing, AbstractVector{<:Real}} = nothing,
    obstacle_y::Union{Nothing, AbstractVector{<:Real}} = nothing,
    pad_pt::Real = 2.5,
    point_pad_pt::Real = 4.0,
    max_iter::Integer = 150,
    draw_arrows::Bool = true,
    arrow_color::Union{Nothing, AbstractString} = nothing,
    arrow_lw::Real = 0.7,
    min_arrow_len_pt::Real = 6.0,
    fontsize::Union{Nothing, Real} = nothing,
    color::Union{Nothing, AbstractString} = nothing,
    bold::Bool = false,
    clamp_to_box::Bool = true,
)::Axes
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    length(labels) == n ||
        throw(DimensionMismatch("x length ($n) != labels length ($(length(labels)))"))
    vx = Float64.(x)
    vy = Float64.(y)
    lbl_strs = String[String(s) for s in labels]
    lbl_ptrs = Ptr{Cchar}[Base.unsafe_convert(Ptr{Cchar}, Base.cconvert(Cstring, s)) for s in lbl_strs]

    if !isnothing(obstacle_x) || !isnothing(obstacle_y)
        (!isnothing(obstacle_x) && !isnothing(obstacle_y)) ||
            throw(ArgumentError("obstacle_x and obstacle_y must both be provided"))
        length(obstacle_x) == length(obstacle_y) || throw(
            DimensionMismatch(
                "obstacle_x length ($(length(obstacle_x))) != obstacle_y length ($(length(obstacle_y)))",
            ),
        )
        ox = Float64.(obstacle_x)
        oy = Float64.(obstacle_y)
    else
        ox = Float64[]
        oy = Float64[]
    end
    n_obs = length(ox)
    fs_val = isnothing(fontsize) ? NaN : Float64(fontsize)
    fig = ax.fig
    rc = GC.@preserve fig vx vy lbl_strs lbl_ptrs ox oy ccall(
        _sym(:plotato_add_adjusted_labels),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Ptr{Cchar}},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cdouble,
            Cdouble,
            Csize_t,
            Int32,
            Cstring,
            Cdouble,
            Cdouble,
            Cdouble,
            Cstring,
            Int32,
            Int32,
        ),
        fig,
        ax.index,
        isempty(vx) ? C_NULL : vx,
        isempty(vy) ? C_NULL : vy,
        isempty(lbl_ptrs) ? C_NULL : lbl_ptrs,
        Csize_t(n),
        isempty(ox) ? C_NULL : ox,
        isempty(oy) ? C_NULL : oy,
        Csize_t(n_obs),
        Float64(pad_pt),
        Float64(point_pad_pt),
        Csize_t(max_iter),
        Int32(draw_arrows ? 1 : 0),
        _opt_cstr(arrow_color),
        Float64(arrow_lw),
        Float64(min_arrow_len_pt),
        fs_val,
        _opt_cstr(color),
        Int32(bold ? 1 : 0),
        Int32(clamp_to_box ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end
