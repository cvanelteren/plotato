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

function _write_json(io::IO, val)
    if val === nothing || val === missing
        write(io, "null")
    elseif val isa Bool
        write(io, val ? "true" : "false")
    elseif val isa Integer
        print(io, Int64(val))
    elseif val isa AbstractFloat
        if isfinite(val)
            print(io, Float64(val))
        else
            write(io, "null")
        end
    elseif val isa AbstractString || val isa Symbol
        _json_escape(io, String(val))
    elseif val isa AbstractVector || val isa Tuple
        write(io, '[')
        for (i, item) in enumerate(val)
            i > 1 && write(io, ',')
            _write_json(io, item)
        end
        write(io, ']')
    elseif val isa AbstractDict
        write(io, '{')
        first_item = true
        for (k, v) in val
            v === nothing && continue
            first_item || write(io, ',')
            first_item = false
            _json_escape(io, String(k))
            write(io, ':')
            _write_json(io, v)
        end
        write(io, '}')
    else
        _json_escape(io, string(val))
    end
end

function _to_json_str(obj)::String
    io = IOBuffer()
    _write_json(io, obj)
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
    facet_grid(; rows=nothing, cols=nothing, share_x=true, share_y=true, margin_titles=nothing)

Return a `Grammar -> Grammar` transform configuring a 2D `FacetGrid` layout.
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

Return a `Grammar -> Grammar` transform configuring a wrapped 1D facet layout.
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

Compile `g` through Plotato's shared Rust `plotato-grammar` engine and return an owned [`Figure`](@ref).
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

Compile and render a JSON grammar spec and optional table directly through `plotato_render_grammar_spec`.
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
