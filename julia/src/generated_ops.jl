# AUTO-GENERATED from schema/api_ops.json by tools/gen_bindings.py — DO NOT EDIT.

const GENERATED_OP_SCHEMA_VERSION = "0.3.0"
const GENERATED_OPS = (:plot, :scatter, :bar, :heatmap, :histogram, :curved_quiver)

"""Draw a 1D line series on an axes."""
function _generated_plot(ax, x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; label::Union{AbstractString, Nothing}=nothing, color::Union{AbstractString, Nothing}=nothing, linewidth::Union{Real, Nothing}=nothing)
    return (op="plot", ax=ax)
end

"""Draw a 2D scatter series on an axes."""
function _generated_scatter(ax, x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; label::Union{AbstractString, Nothing}=nothing, color::Union{AbstractString, Nothing}=nothing, size::Union{Real, Nothing}=nothing)
    return (op="scatter", ax=ax)
end

"""Draw vertical bars at x positions with given heights."""
function _generated_bar(ax, x::AbstractVector{<:Real}, height::AbstractVector{<:Real}; width::Union{Real, Nothing}=0.8, label::Union{AbstractString, Nothing}=nothing, color::Union{AbstractString, Nothing}=nothing)
    return (op="bar", ax=ax)
end

"""Draw a 2D colormapped matrix heatmap."""
function _generated_heatmap(ax, values::AbstractVector{<:Real}, nrows::Integer, ncols::Integer; cmap::AbstractString="Fire")
    return (op="heatmap", ax=ax)
end

"""Compute and draw a 1D histogram in Rust."""
function _generated_histogram(ax, values::AbstractVector{<:Real}; bins::Integer=20, label::Union{AbstractString, Nothing}=nothing)
    return (op="histogram", ax=ax)
end

"""Draw RK4 streamline-integrated curved vector arrows."""
function _generated_curved_quiver(ax, x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, u::AbstractVector{<:Real}, v::AbstractVector{<:Real}; density::Union{Real, Nothing}=1.2, color::Union{AbstractString, Nothing}=nothing)
    return (op="curved_quiver", ax=ax)
end

