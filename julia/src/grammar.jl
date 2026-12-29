# ---------------------------------------------------------------------------
# Declarative Grammar & FacetGrid (shared Rust engine via libplotato_ffi)
# ---------------------------------------------------------------------------

struct PlotatoGrammarColumn
    name::Ptr{Cchar}
    kind::Int32
    len::Csize_t
    f64_data::Ptr{Cdouble}
    i64_data::Ptr{Int64}
    str_data::Ptr{Ptr{Cchar}}
    bool_data::Ptr{UInt8}
    valid_mask::Ptr{UInt8}
end

# Minimal RFC 8259 JSON encoder for Grammar specs (zero external Julia deps).
function _json_escape(io::IO, s::AbstractString)
    write(io, '"')
    for ch in s
        if ch == '"'
            write(io, "\\\"")
        elseif ch == '\\'
            write(io, "\\\\")
        elseif ch == '\n'
            write(io, "\\n")
        elseif ch == '\r'
            write(io, "\\r")
        elseif ch == '\t'
            write(io, "\\t")
        elseif codepoint(ch) < 0x20
            write(io, "\\u", lpad(string(UInt32(codepoint(ch)), base = 16), 4, '0'))
        else
            write(io, ch)
        end
    end
    write(io, '"')
end

function _grammar_write_json(io::IO, val)
    if val === nothing || val === missing
        write(io, "null")
    elseif val isa Bool
        write(io, val ? "true" : "false")
    elseif val isa Integer
        print(io, val)
    elseif val isa Real
        f = Float64(val)
        if isfinite(f)
            print(io, f)
        elseif isfinite(val)
            throw(ArgumentError("Grammar JSON numeric value overflows Float64: $val"))
        else
            write(io, "null")
        end
    elseif val isa AbstractString || val isa Symbol
        _json_escape(io, String(val))
    elseif val isa AbstractVector || val isa Tuple
        write(io, '[')
        for (i, item) in enumerate(val)
            i > 1 && write(io, ',')
            _grammar_write_json(io, item)
        end
        write(io, ']')
    elseif val isa AbstractDict
        write(io, '{')
        first_item = true
        for (k, v) in val
            v === nothing && continue
            first_item || write(io, ',')
            first_item = false
            _json_escape(io, string(k))
            write(io, ':')
            _grammar_write_json(io, v)
        end
        write(io, '}')
    elseif val isa NamedTuple
        write(io, '{')
        first_item = true
        for (k, v) in pairs(val)
            v === nothing && continue
            first_item || write(io, ',')
            first_item = false
            _json_escape(io, string(k))
            write(io, ':')
            _grammar_write_json(io, v)
        end
        write(io, '}')
    else
        _json_escape(io, string(val))
    end
end

function _to_json_str(obj)::String
    io = IOBuffer()
    _grammar_write_json(io, obj)
    return String(take!(io))
end

# Extract `(column_names, column_vectors)` from any Tables.jl-compatible table,
# NamedTuple of vectors, Vector of NamedTuples, or Dict of vectors.
function _extract_table_columns(data)::Vector{Pair{String, Vector{Any}}}
    if data === nothing
        return Pair{String, Vector{Any}}[]
    end
    # 1. Dict / AbstractDict mapping column names to vectors
    if data isa AbstractDict
        out = Pair{String, Vector{Any}}[]
        for (k, v) in data
            push!(out, String(k) => collect(Any, v))
        end
        return out
    end
    # 2. NamedTuple of vectors (standard Tables.jl column table)
    if data isa NamedTuple
        out = Pair{String, Vector{Any}}[]
        for k in keys(data)
            push!(out, String(k) => collect(Any, getfield(data, k)))
        end
        return out
    end
    # 3. Vector of NamedTuples (standard Tables.jl row table)
    if data isa AbstractVector && !isempty(data) && first(data) isa NamedTuple
        col_names = collect(keys(first(data)))
        n = length(data)
        out = Pair{String, Vector{Any}}[]
        for k in col_names
            vec = Vector{Any}(undef, n)
            for i in 1:n
                vec[i] = getfield(data[i], k)
            end
            push!(out, String(k) => vec)
        end
        return out
    end
    # 4. Generic Tables.jl / DataFrames.jl object: prefer Tables.columns if loaded,
    #    otherwise duck-type propertynames/getproperty or columnnames/getcolumn.
    if isdefined(Main, :Tables)
        tbl_mod = getfield(Main, :Tables)
        if isdefined(tbl_mod, :istable) && tbl_mod.istable(data)
            cols = tbl_mod.columns(data)
            cnames = tbl_mod.columnnames(cols)
            out = Pair{String, Vector{Any}}[]
            for cname in cnames
                push!(out, String(cname) => collect(Any, tbl_mod.getcolumn(cols, cname)))
            end
            return out
        end
    end
    if applicable(propertynames, data)
        pnames = propertynames(data)
        out = Pair{String, Vector{Any}}[]
        for p in pnames
            val = getproperty(data, p)
            if val isa AbstractVector
                push!(out, String(p) => collect(Any, val))
            end
        end
        if !isempty(out)
            return out
        end
    end
    throw(
        ArgumentError(
            "Unsupported table type $(typeof(data)); pass a Tables.jl-compatible table, NamedTuple of vectors, Vector of NamedTuples, or Dict",
        ),
    )
end

struct _PreparedColumns
    c_cols::Vector{PlotatoGrammarColumn}
    roots::Vector{Any}
end

function _prepare_ffi_columns(data)::_PreparedColumns
    raw_cols = _extract_table_columns(data)
    c_cols = Vector{PlotatoGrammarColumn}(undef, length(raw_cols))
    roots = Any[]

    for (idx, (name, vals)) in enumerate(raw_cols)
        n = length(vals)
        name_buf = Base.cconvert(Cstring, name)
        push!(roots, name_buf)
        name_ptr = Base.unsafe_convert(Ptr{Cchar}, name_buf)

        # Classify column element type ignoring missing/nothing.
        saw_str = false
        saw_float = false
        saw_int = false
        saw_bool = false
        has_missing = false
        for v in vals
            if v === missing || v === nothing
                has_missing = true
            elseif v isa Bool
                saw_bool = true
            elseif v isa Integer
                saw_int = true
            elseif v isa AbstractFloat
                saw_float = true
            elseif v isa AbstractString || v isa Symbol
                saw_str = true
            else
                saw_str = true
            end
        end

        valid_mask_vec = has_missing ? Vector{UInt8}(undef, n) : UInt8[]
        valid_ptr = Ptr{UInt8}(C_NULL)
        if has_missing
            for i in 1:n
                v = vals[i]
                valid_mask_vec[i] = (v === missing || v === nothing) ? UInt8(0) : UInt8(1)
            end
            push!(roots, valid_mask_vec)
            valid_ptr = pointer(valid_mask_vec)
        end

        if saw_str || (saw_bool && (saw_int || saw_float))
            str_objs = Vector{Any}(undef, n)
            str_ptrs = Vector{Ptr{Cchar}}(undef, n)
            for i in 1:n
                v = vals[i]
                if v === missing || v === nothing
                    str_objs[i] = nothing
                    str_ptrs[i] = Ptr{Cchar}(C_NULL)
                else
                    s = Base.cconvert(Cstring, string(v))
                    str_objs[i] = s
                    str_ptrs[i] = Base.unsafe_convert(Ptr{Cchar}, s)
                end
            end
            push!(roots, str_objs)
            push!(roots, str_ptrs)
            c_cols[idx] = PlotatoGrammarColumn(
                name_ptr,
                Int32(2),
                Csize_t(n),
                Ptr{Cdouble}(C_NULL),
                Ptr{Int64}(C_NULL),
                pointer(str_ptrs),
                Ptr{UInt8}(C_NULL),
                valid_ptr,
            )
        elseif saw_float
            fvec = Vector{Float64}(undef, n)
            for i in 1:n
                v = vals[i]
                fvec[i] = (v === missing || v === nothing) ? NaN : Float64(v)
            end
            push!(roots, fvec)
            c_cols[idx] = PlotatoGrammarColumn(
                name_ptr,
                Int32(0),
                Csize_t(n),
                pointer(fvec),
                Ptr{Int64}(C_NULL),
                Ptr{Ptr{Cchar}}(C_NULL),
                Ptr{UInt8}(C_NULL),
                valid_ptr,
            )
        elseif saw_int
            ivec = Vector{Int64}(undef, n)
            for i in 1:n
                v = vals[i]
                ivec[i] = (v === missing || v === nothing) ? Int64(0) : Int64(v)
            end
            push!(roots, ivec)
            c_cols[idx] = PlotatoGrammarColumn(
                name_ptr,
                Int32(1),
                Csize_t(n),
                Ptr{Cdouble}(C_NULL),
                pointer(ivec),
                Ptr{Ptr{Cchar}}(C_NULL),
                Ptr{UInt8}(C_NULL),
                valid_ptr,
            )
        elseif saw_bool
            bvec = Vector{UInt8}(undef, n)
            for i in 1:n
                v = vals[i]
                bvec[i] = (v === missing || v === nothing) ? UInt8(0) : UInt8(v ? 1 : 0)
            end
            push!(roots, bvec)
            c_cols[idx] = PlotatoGrammarColumn(
                name_ptr,
                Int32(3),
                Csize_t(n),
                Ptr{Cdouble}(C_NULL),
                Ptr{Int64}(C_NULL),
                Ptr{Ptr{Cchar}}(C_NULL),
                pointer(bvec),
                valid_ptr,
            )
        else
            fvec = fill(NaN, n)
            push!(roots, fvec)
            c_cols[idx] = PlotatoGrammarColumn(
                name_ptr,
                Int32(0),
                Csize_t(n),
                pointer(fvec),
                Ptr{Int64}(C_NULL),
                Ptr{Ptr{Cchar}}(C_NULL),
                Ptr{UInt8}(C_NULL),
                valid_ptr,
            )
        end
    end

    return _PreparedColumns(c_cols, roots)
end

"""
    Grammar

Declarative grammar-of-graphics specification over a `Tables.jl`-compatible table,
compiled by Plotato's shared Rust `plotato-grammar` engine.

# Example
```julia
tbl = (x = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
       y = [1.2, 2.4, 3.1, 2.0, 3.3, 4.5],
       grp = ["A", "A", "A", "B", "B", "B"])
g = Grammar(tbl; x = :x, y = :y, color = :grp) |>
    geom_point() |>
    geom_smooth(method = "ols", se = true) |>
    facet_wrap(:grp; ncol = 2)
fig = build_figure(g)
savefig(fig, "grammar.svg")
```
"""
mutable struct Grammar
    data::Any
    aes::Dict{String, Any}
    layers::Vector{Dict{String, Any}}
    facet::Dict{String, Any}
    scales::Dict{String, Any}
    labels::Dict{String, Any}
    theme::Dict{String, Any}
end

"""
    Grammar(data; x=nothing, y=nothing, color=nothing, hue=nothing, size=nothing, shape=nothing, group=nothing, ymin=nothing, ymax=nothing, label=nothing) -> Grammar

Construct a declarative grammar-of-graphics plot specification over a
`Tables.jl`-compatible table, `NamedTuple` of vectors, row table, or `Dict`.
Pipe the returned `Grammar` through `geom_*`, [`facet_wrap`](@ref),
[`facet_grid`](@ref), [`grammar_labs`](@ref), and [`grammar_theme`](@ref), then
compile with [`build_figure`](@ref).

# Arguments
- `data`: Tabular dataset (`NamedTuple` of column vectors, `DataFrame`, `Tables.jl` table, or `Dict`).

# Keywords
- `x`: Column name (`Symbol` or `String`) mapped to horizontal position (default `nothing`).
- `y`: Column name mapped to vertical position (default `nothing`).
- `color`: Column name mapped to stroke/fill color grouping (default `nothing`).
- `hue`: Alias for `color` when `color` is `nothing`.
- `size`: Column name mapped to marker size (default `nothing`).
- `shape`: Column name mapped to marker glyph shape (default `nothing`).
- `group`: Column name defining discrete line/ribbon groups (default `nothing`).
- `ymin`: Lower bound column name for `geom_ribbon` (default `nothing`).
- `ymax`: Upper bound column name for `geom_ribbon` (default `nothing`).
- `label`: Column name providing point text labels (default `nothing`).

# Returns
- `Grammar`: Immutable-style grammar specification ready for `|>` layer piping.

# Examples
```julia
using Plotato

tbl = (
    dose = [0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0],
    response = [12.0, 24.5, 48.0, 74.2, 9.5, 18.0, 34.5, 58.1],
    cohort = ["WT", "WT", "WT", "WT", "KO", "KO", "KO", "KO"],
)
g = Grammar(tbl; x=:dose, y=:response, color=:cohort) |>
    geom_point(; size=38.0) |>
    geom_smooth(; method="ols", se=true) |>
    grammar_labs(; title="Dose Scaling", xlabel="Dose (mg/kg)", ylabel="Activity (%)")
fig = build_figure(g)
```
"""
function Grammar(
    data;
    x = nothing,
    y = nothing,
    color = nothing,
    hue = nothing,
    size = nothing,
    shape = nothing,
    group = nothing,
    ymin = nothing,
    ymax = nothing,
    label = nothing,
)
    aes = Dict{String, Any}()
    x !== nothing && (aes["x"] = String(x))
    y !== nothing && (aes["y"] = String(y))
    eff_color = color !== nothing ? color : hue
    eff_color !== nothing && (aes["color"] = String(eff_color))
    size !== nothing && (aes["size"] = String(size))
    shape !== nothing && (aes["shape"] = String(shape))
    group !== nothing && (aes["group"] = String(group))
    ymin !== nothing && (aes["ymin"] = String(ymin))
    ymax !== nothing && (aes["ymax"] = String(ymax))
    label !== nothing && (aes["label"] = String(label))
    return Grammar(
        data,
        aes,
        Dict{String, Any}[],
        Dict{String, Any}("kind" => "none"),
        Dict{String, Any}(),
        Dict{String, Any}(),
        Dict{String, Any}("show_legend" => true),
    )
end

function _clone_grammar(g::Grammar)::Grammar
    return Grammar(
        g.data,
        copy(g.aes),
        [copy(l) for l in g.layers],
        copy(g.facet),
        copy(g.scales),
        copy(g.labels),
        copy(g.theme),
    )
end

function _push_layer(g::Grammar, layer::Dict{String, Any})::Grammar
    out = _clone_grammar(g)
    push!(out.layers, layer)
    return out
end

"""
    geom_point(; size=nothing, marker=nothing, alpha=nothing, color=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform adding scatter points mapped to
the grammar's `x` and `y` aesthetics.

# Keywords
- `size`: Fixed marker area in `pt^2` overriding theme default (default `nothing`).
- `marker`: Marker shape glyph (`"o"`, `"s"`, `"^"`, `"d"`; default `nothing`).
- `alpha`: Marker opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed hex/CSS color overriding palette cycling (default `nothing`).
- `label`: Explicit legend entry label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a point layer.

# Examples
```julia
using Plotato

tbl = (temp = [280.0, 300.0, 320.0, 340.0], pressure = [1.02, 1.15, 1.29, 1.44])
g = Grammar(tbl; x=:temp, y=:pressure) |>
    geom_point(; size=44.0, color="#1b6ca8", alpha=0.9) |>
    grammar_labs(; title="Isochoric Gas Measurements", xlabel="Temperature (K)", ylabel="Pressure (atm)")
fig = build_figure(g)
```
"""
geom_point(; size = nothing, marker = nothing, alpha = nothing, color = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "point",
            "size" => size,
            "marker" => marker,
            "alpha" => alpha,
            "color" => color,
            "label" => label,
        ),
    )

"""
    geom_line(; linewidth=nothing, linestyle=nothing, marker=nothing, alpha=nothing, color=nothing, sort_x=false, label=nothing)

Return a `Grammar -> Grammar` layer transform adding connected line traces per
color/group aesthetic.

# Keywords
- `linewidth`: Line stroke width in points (default `nothing`).
- `linestyle`: Dash pattern (`"solid"`, `"dashed"`, `"dotted"`, `"dashdot"`; default `nothing`).
- `marker`: Optional vertex marker glyph (default `nothing`).
- `alpha`: Line opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed line color override (default `nothing`).
- `sort_x`: Sort observations by ascending `x` within each group before connecting (default `false`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a line layer.

# Examples
```julia
using Plotato

tbl = (t = collect(range(0.0, 6.0, length=40)), y = exp.(-0.4 .* range(0.0, 6.0, length=40)))
g = Grammar(tbl; x=:t, y=:y) |>
    geom_line(; linewidth=1.8, color="#2b5b84", sort_x=true) |>
    grammar_labs(; title="Exponential Relaxation", xlabel="Time (s)", ylabel="Signal (AU)")
fig = build_figure(g)
```
"""
geom_line(; linewidth = nothing, linestyle = nothing, marker = nothing, alpha = nothing, color = nothing, sort_x = false, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "line",
            "linewidth" => linewidth,
            "linestyle" => linestyle,
            "marker" => marker,
            "alpha" => alpha,
            "color" => color,
            "sort_x" => sort_x,
            "label" => label,
        ),
    )

"""
    geom_bar(; width=nothing, position="identity", horizontal=false, alpha=nothing, color=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform adding categorical or binned bar
geometry.

# Keywords
- `width`: Bar width in data units (`nothing` chooses automatic spacing).
- `position`: Multi-group bar arrangement (`"identity"`, `"dodge"`, `"stack"`; default `"identity"`).
- `horizontal`: Orient bars horizontally when `true` (default `false`).
- `alpha`: Bar fill opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed bar fill color override (default `nothing`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a bar layer.

# Examples
```julia
using Plotato

tbl = (site = ["North", "South", "East", "West"], yield_t = [4.2, 5.1, 3.8, 4.9])
g = Grammar(tbl; x=:site, y=:yield_t) |>
    geom_bar(; width=0.6, color="#1b9e77", alpha=0.9) |>
    grammar_labs(; title="Field Trial Yield", xlabel="Station", ylabel="Yield (t/ha)")
fig = build_figure(g)
```
"""
geom_bar(; width = nothing, position = "identity", horizontal = false, alpha = nothing, color = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "bar",
            "width" => width,
            "position" => String(position),
            "horizontal" => horizontal,
            "alpha" => alpha,
            "color" => color,
            "label" => label,
        ),
    )

"""
    geom_area(; position="identity", alpha=nothing, color=nothing, outline=true, label=nothing)

Return a `Grammar -> Grammar` layer transform filling the area between `y` and
zero (or stacking across groups when `position="stack"`).

# Keywords
- `position`: Multi-group arrangement (`"identity"` or `"stack"`; default `"identity"`).
- `alpha`: Fill opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed fill color override (default `nothing`).
- `outline`: Stroke the upper boundary contour when `true` (default `true`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending an area layer.

# Examples
```julia
using Plotato

hrs = collect(0.0:2.0:22.0)
tbl = (hour = hrs, solar_mw = max.(0.0, 120.0 .* sin.((hrs .- 6.0) .* (pi / 12.0))))
g = Grammar(tbl; x=:hour, y=:solar_mw) |>
    geom_area(; alpha=0.45, color="#e69f00", outline=true) |>
    grammar_labs(; title="Diurnal Solar Generation", xlabel="Hour", ylabel="Power (MW)")
fig = build_figure(g)
```
"""
geom_area(; position = "identity", alpha = nothing, color = nothing, outline = true, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "area",
            "position" => String(position),
            "alpha" => alpha,
            "color" => color,
            "outline" => outline,
            "label" => label,
        ),
    )

"""
    geom_ribbon(; alpha=nothing, color=nothing, edgecolor=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform shading an uncertainty band
between the grammar's `ymin` and `ymax` aesthetics along `x`.

# Keywords
- `alpha`: Band fill opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fill color override (default `nothing`).
- `edgecolor`: Optional boundary stroke color (default `nothing`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a ribbon layer.

# Examples
```julia
using Plotato

t = collect(range(0.0, 10.0, length=40))
mu = 2.0 .* (1.0 .- exp.(-0.3 .* t))
tbl = (t = t, y = mu, lo = mu .- 0.18, hi = mu .+ 0.18)
g = Grammar(tbl; x=:t, y=:y, ymin=:lo, ymax=:hi) |>
    geom_ribbon(; alpha=0.25, color="#1b6ca8") |>
    geom_line(; linewidth=1.8, color="#1b6ca8")
fig = build_figure(g)
```
"""
geom_ribbon(; alpha = nothing, color = nothing, edgecolor = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "ribbon",
            "alpha" => alpha,
            "color" => color,
            "edgecolor" => edgecolor,
            "label" => label,
        ),
    )

"""
    geom_hist(; bins=0, density=false, cumulative=false, alpha=nothing, color=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform computing a 1D histogram over the
grammar's `x` aesthetic.

# Keywords
- `bins::Integer = 0`: Number of histogram bins (`0` selects an automatic bin rule).
- `density::Bool = false`: Normalize heights to probability density when `true`.
- `cumulative::Bool = false`: Plot cumulative bin totals when `true`.
- `alpha`: Fill opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed fill color override (default `nothing`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a histogram layer.

# Examples
```julia
using Plotato

vals = [10.0 + 1.8 * sin(0.7 * i) + 0.6 * cos(1.9 * i) for i in 1:120]
g = Grammar((energy = vals,); x=:energy) |>
    geom_hist(; bins=18, density=true, color="#2b5b84", alpha=0.8) |>
    grammar_labs(; title="Detector Energy Resolution", xlabel="Energy (MeV)", ylabel="Density")
fig = build_figure(g)
```
"""
geom_hist(; bins::Integer = 0, density::Bool = false, cumulative::Bool = false, alpha = nothing, color = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "hist",
            "bins" => Int(bins),
            "density" => density,
            "cumulative" => cumulative,
            "alpha" => alpha,
            "color" => color,
            "label" => label,
        ),
    )

"""
    geom_box(; width=nothing, show_fliers=true, show_means=false, alpha=nothing, color=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform adding quartile box-and-whisker
summaries grouped by the `x` aesthetic.

# Keywords
- `width`: Box width in category units (default `nothing`).
- `show_fliers::Bool = true`: Display outlier points beyond 1.5x IQR whiskers.
- `show_means::Bool = false`: Overlay sample mean markers inside each box.
- `alpha`: Box fill opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed box color override (default `nothing`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a boxplot layer.

# Examples
```julia
using Plotato

tbl = (
    group = vcat(fill("Control", 12), fill("Drug", 12)),
    score = vcat([5.0 + 0.5 * sin(i) for i in 1:12], [7.2 + 0.6 * cos(i) for i in 1:12]),
)
g = Grammar(tbl; x=:group, y=:score) |>
    geom_box(; show_means=true, alpha=0.75) |>
    grammar_labs(; title="Assay Score Summary", xlabel="Cohort", ylabel="Score")
fig = build_figure(g)
```
"""
geom_box(; width = nothing, show_fliers::Bool = true, show_means::Bool = false, alpha = nothing, color = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "box",
            "width" => width,
            "show_fliers" => show_fliers,
            "show_means" => show_means,
            "alpha" => alpha,
            "color" => color,
            "label" => label,
        ),
    )

"""
    geom_violin(; width=nothing, show_box=true, show_median=true, alpha=nothing, color=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform adding mirrored kernel-density
violin distributions grouped by the `x` aesthetic.

# Keywords
- `width`: Maximum half-violin width in category units (default `nothing`).
- `show_box::Bool = true`: Draw an inner interquartile range box.
- `show_median::Bool = true`: Mark each group median inside the violin.
- `alpha`: Violin fill opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed fill color override (default `nothing`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a violin layer.

# Examples
```julia
using Plotato

tbl = (
    cell = vcat(fill("Neuron", 20), fill("Glia", 20)),
    rate = vcat([14.0 + 3.2 * sin(0.8 * i) for i in 1:20], [5.5 + 1.4 * cos(0.9 * i) for i in 1:20]),
)
g = Grammar(tbl; x=:cell, y=:rate) |>
    geom_violin(; show_box=true, show_median=true, alpha=0.7) |>
    grammar_labs(; title="Spontaneous Firing Rates", xlabel="Cell type", ylabel="Rate (Hz)")
fig = build_figure(g)
```
"""
geom_violin(; width = nothing, show_box::Bool = true, show_median::Bool = true, alpha = nothing, color = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "violin",
            "width" => width,
            "show_box" => show_box,
            "show_median" => show_median,
            "alpha" => alpha,
            "color" => color,
            "label" => label,
        ),
    )

"""
    geom_smooth(; method="ols", span=0.75, window=5, se=true, linewidth=nothing, alpha=nothing, color=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform fitting and plotting a regression
or smoothing trend (`"ols"`, `"loess"`, or `"rolling"`) with an optional
confidence envelope.

# Keywords
- `method`: Smoother kernel: `"ols"` linear regression, `"loess"` local polynomial regression, or `"rolling"` moving average (default `"ols"`).
- `span::Real = 0.75`: Neighborhood fraction in `(0, 1]` used when `method="loess"`.
- `window::Integer = 5`: Window length in samples used when `method="rolling"`.
- `se::Bool = true`: Shade the 95% confidence band around the fitted curve when `true`.
- `linewidth`: Fitted curve line width in points (default `nothing`).
- `alpha`: Confidence band opacity in `[0.0, 1.0]` (default `nothing`).
- `color`: Fixed curve color override (default `nothing`).
- `label`: Explicit legend label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a smoothing layer.

# Examples
```julia
using Plotato

xs = collect(range(0.0, 10.0, length=35))
ys = 1.6 .* xs .+ 2.5 .* sin.(0.6 .* xs)
g = Grammar((x = xs, y = ys); x=:x, y=:y) |>
    geom_point(; size=28.0) |>
    geom_smooth(; method="loess", span=0.65, se=true, color="#c0392b")
fig = build_figure(g)
```
"""
function geom_smooth(; method = "ols", span::Real = 0.75, window::Integer = 5, se::Bool = true, linewidth = nothing, alpha = nothing, color = nothing, label = nothing)
    m = lowercase(String(method))
    method_dict = if m == "loess"
        Dict{String, Any}("kind" => "loess", "span" => Float64(span))
    elseif m == "rolling"
        Dict{String, Any}("kind" => "rolling", "window" => Int(window))
    else
        Dict{String, Any}("kind" => "ols")
    end
    return g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "smooth",
            "method" => method_dict,
            "se" => se,
            "linewidth" => linewidth,
            "alpha" => alpha,
            "color" => color,
            "label" => label,
        ),
    )
end

"""
    geom_hline(yintercept::Real; color=nothing, linewidth=nothing, linestyle=nothing, alpha=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform adding a horizontal reference line
across every panel at `y = yintercept`.

# Arguments
- `yintercept::Real`: Vertical coordinate of the horizontal reference line.

# Keywords
- `color`: Reference line color override (default `nothing`).
- `linewidth`: Stroke width in points (default `nothing`).
- `linestyle`: Dash style (`"solid"`, `"dashed"`, `"dotted"`; default `nothing`).
- `alpha`: Opacity in `[0.0, 1.0]` (default `nothing`).
- `label`: Optional legend entry label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a horizontal guide layer.

# Examples
```julia
using Plotato

tbl = (day = collect(1.0:10.0), score = [0.2, 0.5, 0.8, 1.3, 1.6, 1.4, 1.9, 2.2, 2.1, 2.5])
g = Grammar(tbl; x=:day, y=:score) |>
    geom_line(; color="#1b6ca8") |>
    geom_hline(1.5; color="#c0392b", linestyle="dashed", label="Threshold")
fig = build_figure(g)
```
"""
geom_hline(yintercept::Real; color = nothing, linewidth = nothing, linestyle = nothing, alpha = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "h_line",
            "yintercept" => Float64(yintercept),
            "color" => color,
            "linewidth" => linewidth,
            "linestyle" => linestyle,
            "alpha" => alpha,
            "label" => label,
        ),
    )

"""
    geom_vline(xintercept::Real; color=nothing, linewidth=nothing, linestyle=nothing, alpha=nothing, label=nothing)

Return a `Grammar -> Grammar` layer transform adding a vertical reference line
across every panel at `x = xintercept`.

# Arguments
- `xintercept::Real`: Horizontal coordinate of the vertical reference line.

# Keywords
- `color`: Reference line color override (default `nothing`).
- `linewidth`: Stroke width in points (default `nothing`).
- `linestyle`: Dash style (`"solid"`, `"dashed"`, `"dotted"`; default `nothing`).
- `alpha`: Opacity in `[0.0, 1.0]` (default `nothing`).
- `label`: Optional legend entry label (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` appending a vertical guide layer.

# Examples
```julia
using Plotato

tbl = (t = collect(0.0:1.0:12.0), y = [0.1, 0.1, 0.2, 0.2, 0.8, 1.5, 2.1, 2.4, 2.5, 2.5, 2.4, 2.4, 2.3])
g = Grammar(tbl; x=:t, y=:y) |>
    geom_line(; color="#2b5b84") |>
    geom_vline(4.0; color="#d95f02", linestyle="dashed", label="Stimulus onset")
fig = build_figure(g)
```
"""
geom_vline(xintercept::Real; color = nothing, linewidth = nothing, linestyle = nothing, alpha = nothing, label = nothing) =
    g::Grammar -> _push_layer(
        g,
        Dict{String, Any}(
            "geom" => "v_line",
            "xintercept" => Float64(xintercept),
            "color" => color,
            "linewidth" => linewidth,
            "linestyle" => linestyle,
            "alpha" => alpha,
            "label" => label,
        ),
    )

"""
    facet_grid(; rows=nothing, cols=nothing, share_x=true, share_y=true, row_order=nothing, col_order=nothing, margin_titles=nothing)

Return a `Grammar -> Grammar` transform splitting data into a 2D matrix of
small-multiple panels indexed by categorical `rows` and/or `cols` variables.

# Keywords
- `rows`: Optional column name defining facet grid rows (default `nothing`).
- `cols`: Optional column name defining facet grid columns (default `nothing`).
- `share_x::Bool = true`: Share X-axis limits across columns when `true`.
- `share_y::Bool = true`: Share Y-axis limits across rows when `true`.
- `row_order`: Optional explicit ordering of row facet levels (default `nothing`).
- `col_order`: Optional explicit ordering of column facet levels (default `nothing`).
- `margin_titles`: Place row/column strip titles on outer margins (`nothing` enables automatically for 2D grids).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` configuring grid faceting.

# Examples
```julia
using Plotato

tbl = (
    x = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
    y = [1.1, 2.0, 3.2, 1.4, 2.6, 3.8, 0.9, 1.5, 2.2, 1.2, 2.1, 2.9],
    drug = ["A", "A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "B"],
    sex = ["F", "F", "F", "M", "M", "M", "F", "F", "F", "M", "M", "M"],
)
g = Grammar(tbl; x=:x, y=:y) |> geom_point() |> facet_grid(; rows=:drug, cols=:sex)
fig = build_figure(g)
```
"""
function facet_grid(;
    rows = nothing,
    cols = nothing,
    share_x::Bool = true,
    share_y::Bool = true,
    row_order = nothing,
    col_order = nothing,
    margin_titles = nothing,
)
    return function (g::Grammar)
        out = _clone_grammar(g)
        mt = margin_titles === nothing ? (rows !== nothing && cols !== nothing) : Bool(margin_titles)
        out.facet = Dict{String, Any}(
            "kind" => "grid",
            "rows" => rows === nothing ? nothing : String(rows),
            "cols" => cols === nothing ? nothing : String(cols),
            "share_x" => share_x,
            "share_y" => share_y,
            "row_order" => row_order === nothing ? nothing : [String(v) for v in row_order],
            "col_order" => col_order === nothing ? nothing : [String(v) for v in col_order],
            "margin_titles" => mt,
        )
        return out
    end
end

"""
    facet_wrap(by; ncol=nothing, scales="fixed", order=nothing)

Return a `Grammar -> Grammar` transform wrapping a single categorical faceting
variable `by` into a compact multi-panel grid.

# Arguments
- `by`: Column name (`Symbol` or `String`) partitioning observations into facet panels.

# Keywords
- `ncol`: Maximum number of panel columns (`nothing` chooses a balanced layout).
- `scales`: Axis sharing mode (`"fixed"`, `"free"`, `"free_x"`, or `"free_y"`; default `"fixed"`).
- `order`: Optional explicit ordering of facet level labels (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` configuring wrapped faceting.

# Examples
```julia
using Plotato

tbl = (
    t = repeat([1.0, 2.0, 3.0, 4.0], 3),
    val = [1.2, 2.1, 2.9, 3.8, 0.8, 1.5, 2.2, 2.7, 1.5, 2.8, 3.9, 4.7],
    site = vcat(fill("Lab 1", 4), fill("Lab 2", 4), fill("Lab 3", 4)),
)
g = Grammar(tbl; x=:t, y=:val) |> geom_line() |> geom_point() |> facet_wrap(:site; ncol=3, scales="fixed")
fig = build_figure(g)
```
"""
function facet_wrap(
    by;
    ncol = nothing,
    scales = "fixed",
    order = nothing,
)
    return function (g::Grammar)
        out = _clone_grammar(g)
        out.facet = Dict{String, Any}(
            "kind" => "wrap",
            "by" => String(by),
            "ncol" => ncol === nothing ? nothing : Int(ncol),
            "scales" => lowercase(String(scales)),
            "order" => order === nothing ? nothing : [String(v) for v in order],
        )
        return out
    end
end

"""
    grammar_labs(; title=nothing, xlabel=nothing, ylabel=nothing, color=nothing, shape=nothing)

Return a `Grammar -> Grammar` transform setting figure/panel titles, axis
labels, and legend headings.

# Keywords
- `title`: Plot or super-title text (default `nothing`).
- `xlabel`: Horizontal axis label (default `nothing`).
- `ylabel`: Vertical axis label (default `nothing`).
- `color`: Legend heading for the `color` aesthetic (default `nothing`).
- `shape`: Legend heading for the `shape` aesthetic (default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` updating grammar labels.

# Examples
```julia
using Plotato

tbl = (conc = [0.5, 1.0, 2.0, 4.0], rate = [0.22, 0.39, 0.61, 0.79])
g = Grammar(tbl; x=:conc, y=:rate) |>
    geom_point(; size=40.0) |>
    grammar_labs(; title="Enzyme Kinetics", xlabel="Substrate (mM)", ylabel="Velocity (uM/s)")
fig = build_figure(g)
```
"""
function grammar_labs(; title = nothing, xlabel = nothing, ylabel = nothing, color = nothing, shape = nothing)
    return function (g::Grammar)
        out = _clone_grammar(g)
        title !== nothing && (out.labels["title"] = String(title))
        xlabel !== nothing && (out.labels["xlabel"] = String(xlabel))
        ylabel !== nothing && (out.labels["ylabel"] = String(ylabel))
        color !== nothing && (out.labels["color"] = String(color))
        shape !== nothing && (out.labels["shape"] = String(shape))
        return out
    end
end

"""
    grammar_theme(; name=nothing, grid=nothing, dpi=nothing, legend_loc=nothing, show_legend=nothing, abc=nothing)

Return a `Grammar -> Grammar` transform configuring visual theme, gridlines,
DPI, legend layout, and subplot panel lettering.

# Keywords
- `name`: Built-in theme name (e.g. `"publication"`, `"nature"`, `"dark"`; default `nothing`).
- `grid`: Toggle major background gridlines (`true` / `false`; default `nothing`).
- `dpi`: Raster resolution in dots per inch (default `nothing`).
- `legend_loc`: Legend placement specifier (e.g. `"upper right"`, `"outer right"`; default `nothing`).
- `show_legend`: Show or hide the automatic legend (`true` / `false`; default `nothing`).
- `abc`: Panel label format for multi-panel facets (e.g. `"a"`, `"A"`, `"(a)"`; default `nothing`).

# Returns
- `Function`: Callable `g::Grammar -> Grammar` updating theme properties.

# Examples
```julia
using Plotato

tbl = (x = [1.0, 2.0, 3.0, 4.0], y = [2.1, 3.4, 4.2, 5.6], grp = ["A", "A", "B", "B"])
g = Grammar(tbl; x=:x, y=:y, color=:grp) |>
    geom_point() |>
    grammar_theme(; name="publication", grid=true, dpi=200.0, legend_loc="upper left")
fig = build_figure(g)
```
"""
function grammar_theme(; name = nothing, grid = nothing, dpi = nothing, legend_loc = nothing, show_legend = nothing, abc = nothing)
    return function (g::Grammar)
        out = _clone_grammar(g)
        name !== nothing && (out.theme["name"] = String(name))
        grid !== nothing && (out.theme["grid"] = Bool(grid))
        dpi !== nothing && (out.theme["dpi"] = Float64(dpi))
        legend_loc !== nothing && (out.theme["legend_loc"] = String(legend_loc))
        show_legend !== nothing && (out.theme["show_legend"] = Bool(show_legend))
        abc !== nothing && (out.theme["abc"] = String(abc))
        return out
    end
end

"""
    grammar_spec_json(g::Grammar) -> String

Serialize a [`Grammar`](@ref) specification's aesthetics, layers, faceting,
scales, labels, and theme into a portable JSON string for inspection or
[`render_grammar_spec`](@ref).

# Arguments
- `g::Grammar`: Grammar specification to serialize.

# Returns
- `String`: JSON string representing the declarative grammar specification.

# Examples
```julia
using Plotato

tbl = (x = [1.0, 2.0, 3.0, 4.0], y = [1.4, 2.8, 3.9, 5.1])
g = Grammar(tbl; x=:x, y=:y) |> geom_point() |> geom_smooth(; method="ols")
spec_str = grammar_spec_json(g)
println("Spec length (bytes): ", sizeof(spec_str))
```
"""
function grammar_spec_json(g::Grammar)::String
    payload = Dict{String, Any}(
        "aes" => g.aes,
        "layers" => g.layers,
        "facet" => g.facet,
        "scales" => g.scales,
        "labels" => g.labels,
        "theme" => g.theme,
    )
    return _to_json_str(payload)
end

"""
    build_figure(g::Grammar) -> Figure

Compile a [`Grammar`](@ref) specification and its bound table through Plotato's
shared pure-Rust `plotato-grammar` engine and return an owned [`Figure`](@ref).

# Arguments
- `g::Grammar`: Declarative grammar specification with data and at least one layer.

# Returns
- `Figure`: Compiled Plotato figure ready for further edits or export.

# Examples
```julia
using Plotato

tbl = (
    x = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
    y = [1.0, 1.8, 2.9, 4.1, 0.7, 1.3, 2.0, 2.8],
    arm = ["A", "A", "A", "A", "B", "B", "B", "B"],
)
g = Grammar(tbl; x=:x, y=:y, color=:arm) |> geom_point() |> geom_line()
fig = build_figure(g)
svg = to_svg(fig)
```
"""
function build_figure(g::Grammar)::Figure
    spec_json = grammar_spec_json(g)
    prep = _prepare_ffi_columns(g.data)
    cols_ptr = isempty(prep.c_cols) ? Ptr{PlotatoGrammarColumn}(C_NULL) : pointer(prep.c_cols)
    ptr = GC.@preserve prep ccall(
        _req_opt_sym(:plotato_grammar_build_figure, "Grammar / FacetGrid"),
        Ptr{Cvoid},
        (Cstring, Ptr{PlotatoGrammarColumn}, Csize_t),
        spec_json,
        cols_ptr,
        Csize_t(length(prep.c_cols)),
    )
    return _wrap_composed_figure(ptr, Float64(get(g.theme, "dpi", 150.0)))
end

"""
    render_grammar_spec(spec_json::AbstractString, data=nothing; format="svg", dpi=0.0) -> Vector{UInt8}

Compile a portable JSON grammar spec together with an optional table and render
directly to output bytes via `plotato_render_grammar_spec`.

# Arguments
- `spec_json::AbstractString`: JSON grammar specification (such as from [`grammar_spec_json`](@ref)).
- `data`: Optional tabular dataset providing columns referenced in `spec_json` (default `nothing`).

# Keywords
- `format::AbstractString = "svg"`: Output format (`"svg"`, `"png"`, `"pdf"`, or `"html"`).
- `dpi::Real = 0.0`: Raster DPI for `"png"` output (`0.0` uses spec/default DPI).

# Returns
- `Vector{UInt8}`: Encoded output artifact bytes.

# Examples
```julia
using Plotato

tbl = (x = [1.0, 2.0, 3.0, 4.0], y = [2.2, 3.5, 4.9, 6.0])
g = Grammar(tbl; x=:x, y=:y) |> geom_point() |> geom_line()
spec_json = grammar_spec_json(g)
svg_bytes = render_grammar_spec(spec_json, tbl; format="svg", dpi=150.0)
```
"""
function render_grammar_spec(
    spec_json::AbstractString,
    data = nothing;
    format::AbstractString = "svg",
    dpi::Real = 0.0,
)::Vector{UInt8}
    prep = _prepare_ffi_columns(data)
    cols_ptr = isempty(prep.c_cols) ? Ptr{PlotatoGrammarColumn}(C_NULL) : pointer(prep.c_cols)
    buf = GC.@preserve prep ccall(
        _req_opt_sym(:plotato_render_grammar_spec, "render_grammar_spec"),
        PlotatoBuffer,
        (Cstring, Ptr{PlotatoGrammarColumn}, Csize_t, Cstring, Cdouble),
        String(spec_json),
        cols_ptr,
        Csize_t(length(prep.c_cols)),
        String(format),
        Float64(dpi),
    )
    return _take_bytes(buf)
end
