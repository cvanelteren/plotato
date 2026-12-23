"""
    welch_ttest_pvalue(a, b) -> Float64

Compute two-sample Welch's t-test two-sided p-value (returns `NaN` if insufficient).
"""
function welch_ttest_pvalue(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})::Float64
    va = Float64.(a)
    vb = Float64.(b)
    p = GC.@preserve va vb ccall(
        _sym(:plotato_welch_ttest_pvalue),
        Cdouble,
        (Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
        isempty(va) ? C_NULL : va,
        Csize_t(length(va)),
        isempty(vb) ? C_NULL : vb,
        Csize_t(length(vb)),
    )
    return Float64(p)
end

"""
    mann_whitney_u_pvalue(a, b) -> Float64

Compute two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value (returns `NaN` if insufficient).
"""
function mann_whitney_u_pvalue(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})::Float64
    va = Float64.(a)
    vb = Float64.(b)
    p = GC.@preserve va vb ccall(
        _sym(:plotato_mann_whitney_u_pvalue),
        Cdouble,
        (Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
        isempty(va) ? C_NULL : va,
        Csize_t(length(va)),
        isempty(vb) ? C_NULL : vb,
        Csize_t(length(vb)),
    )
    return Float64(p)
end

"""
    stat_bracket!(ax::Axes, x1, x2; y=NaN, label=nothing, pvalue=NaN) -> Axes

Add a statistical significance bracket spanning `[x1, x2]` on `ax`.
"""
function stat_bracket!(
    ax::Axes,
    x1::Real,
    x2::Real;
    y::Real = NaN,
    label::Union{Nothing, AbstractString} = nothing,
    pvalue::Real = NaN,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_stat_bracket),
        Int32,
        (Ptr{Cvoid}, UInt32, Cdouble, Cdouble, Cdouble, Cstring, Cdouble),
        fig,
        ax.index,
        Float64(x1),
        Float64(x2),
        Float64(y),
        _opt_cstr(label),
        Float64(pvalue),
    )
    _check_rc(rc)
    return ax
end

"""
    kaplan_meier!(ax::Axes, groups; labels=nothing, show_ci=true, show_censors=true, show_median=true, show_pvalue=true) -> Axes

Plot Kaplan-Meier survival curves on `ax` for `groups`, a vector of `(times, events)` tuples.
"""
function kaplan_meier!(
    ax::Axes,
    groups::AbstractVector{<:Tuple{AbstractVector{<:Real}, AbstractVector}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    show_ci::Bool = true,
    show_censors::Bool = true,
    show_median::Bool = true,
    show_pvalue::Bool = true,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[]
    flat_t = Float64[]
    flat_e = Int32[]
    for (i, (t, e)) in enumerate(groups)
        length(t) == length(e) ||
            throw(DimensionMismatch("group $i times length ($(length(t))) != events length ($(length(e)))"))
        push!(lens, Csize_t(length(t)))
        append!(flat_t, Float64.(t))
        for ev in e
            push!(flat_e, Int32(Bool(ev) ? 1 : 0))
        end
    end
    fig = ax.fig
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    rc = GC.@preserve fig flat_t flat_e lens lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_kaplan_meier),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Int32},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Int32,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat_t) ? C_NULL : flat_t,
            isempty(flat_e) ? C_NULL : flat_e,
            isempty(lens) ? C_NULL : lens,
            lbl_ptrs,
            Csize_t(n_groups),
            Int32(show_ci ? 1 : 0),
            Int32(show_censors ? 1 : 0),
            Int32(show_median ? 1 : 0),
            Int32(show_pvalue ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    dose_response!(ax::Axes, curves; labels=nothing, show_ic50=true, show_replicates=true) -> Axes

Fit and plot 4-parameter logistic (4PL) Hill dose-response curves on `ax` for `curves`,
a vector of `(doses, responses)` tuples.
"""
function dose_response!(
    ax::Axes,
    curves::AbstractVector{<:Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    show_ic50::Bool = true,
    show_replicates::Bool = true,
)::Axes
    n_groups = length(curves)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of curves ($n_groups)"))
    end
    lens = Csize_t[]
    flat_d = Float64[]
    flat_r = Float64[]
    for (i, (d, r)) in enumerate(curves)
        length(d) == length(r) ||
            throw(DimensionMismatch("curve $i doses length ($(length(d))) != responses length ($(length(r)))"))
        push!(lens, Csize_t(length(d)))
        append!(flat_d, Float64.(d))
        append!(flat_r, Float64.(r))
    end
    fig = ax.fig
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    rc = GC.@preserve fig flat_d flat_r lens lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_dose_response),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat_d) ? C_NULL : flat_d,
            isempty(flat_r) ? C_NULL : flat_r,
            isempty(lens) ? C_NULL : lens,
            lbl_ptrs,
            Csize_t(n_groups),
            Int32(show_ic50 ? 1 : 0),
            Int32(show_replicates ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    manhattan!(ax::Axes, chroms, positions, pvalues; genome_wide_p=5e-8, suggestive_p=1e-5) -> Axes

Plot a GWAS Manhattan plot (`-log10(p)` across chromosomes) on `ax`.
"""
function manhattan!(
    ax::Axes,
    chroms::AbstractVector{<:AbstractString},
    positions::AbstractVector{<:Real},
    pvalues::AbstractVector{<:Real};
    genome_wide_p::Real = 5e-8,
    suggestive_p::Real = 1e-5,
)::Axes
    n = length(chroms)
    (length(positions) == n && length(pvalues) == n) ||
        throw(DimensionMismatch("chroms, positions, and pvalues must have equal lengths"))
    chr_strs = String[String(c) for c in chroms]
    pos_v = Float64.(positions)
    p_v = Float64.(pvalues)
    fig = ax.fig
    rc = GC.@preserve fig chr_strs pos_v p_v begin
        chr_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in chr_strs]
        GC.@preserve chr_ptrs ccall(
            _sym(:plotato_add_manhattan),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Cdouble),
            fig,
            ax.index,
            isempty(chr_ptrs) ? Ptr{Cstring}(C_NULL) : chr_ptrs,
            isempty(pos_v) ? C_NULL : pos_v,
            isempty(p_v) ? C_NULL : p_v,
            Csize_t(n),
            Float64(genome_wide_p),
            Float64(suggestive_p),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    phylo_tree!(ax::Axes, newick; layout="rectangular", use_branch_lengths=true, show_support=true) -> Axes

Parse a Newick string and render a phylogenetic tree (`"rectangular"`, `"slanted"`, or
`"circular"`) on `ax`.
"""
function phylo_tree!(
    ax::Axes,
    newick::AbstractString;
    layout::Union{AbstractString, Symbol} = "rectangular",
    use_branch_lengths::Bool = true,
    show_support::Bool = true,
)::Axes
    fig = ax.fig
    rc = GC.@preserve fig ccall(
        _sym(:plotato_add_phylo_tree),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring, Cstring, Int32, Int32),
        fig,
        ax.index,
        String(newick),
        String(layout),
        Int32(use_branch_lengths ? 1 : 0),
        Int32(show_support ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end

"""
    seqlogo!(ax::Axes, pwm::AbstractMatrix{<:Real}; alphabet="dna", sample_size=0) -> Axes

Plot a Shannon sequence logo on `ax` from an `(n_positions, K)` position weight matrix.
"""
function seqlogo!(
    ax::Axes,
    pwm::AbstractMatrix{<:Real};
    alphabet::Union{AbstractString, Symbol} = "dna",
    sample_size::Integer = 0,
)::Axes
    sample_size >= 0 || throw(ArgumentError("sample_size must be >= 0, got $sample_size"))
    n_pos = size(pwm, 1)
    # Convert Julia column-major (n_pos, K) matrix to row-major flat Vector{Float64}.
    flat = Float64.(vec(permutedims(pwm)))
    fig = ax.fig
    rc = GC.@preserve fig flat ccall(
        _sym(:plotato_add_seqlogo),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Cstring, Csize_t),
        fig,
        ax.index,
        isempty(flat) ? C_NULL : flat,
        Csize_t(n_pos),
        String(alphabet),
        Csize_t(sample_size),
    )
    _check_rc(rc)
    return ax
end

"""
    hierarchical_cluster(data::AbstractMatrix{<:Real}; metric="euclidean", method="ward") -> Vector{Int}

Cluster the rows of `data` and return the 1-based leaf permutation order.
"""
function hierarchical_cluster(
    data::AbstractMatrix{<:Real};
    metric::Union{AbstractString, Symbol} = "euclidean",
    method::Union{AbstractString, Symbol} = "ward",
)::Vector{Int}
    nrows, ncols = size(data)
    flat = Float64.(vec(permutedims(data)))
    order_raw = Vector{Csize_t}(undef, nrows)
    rc = GC.@preserve flat order_raw ccall(
        _sym(:plotato_hierarchical_cluster_order),
        Int32,
        (Ptr{Cdouble}, Csize_t, Csize_t, Cstring, Cstring, Ptr{Csize_t}),
        isempty(flat) ? C_NULL : flat,
        Csize_t(nrows),
        Csize_t(ncols),
        String(metric),
        String(method),
        order_raw,
    )
    _check_rc(rc)
    return Int[Int(i) + 1 for i in order_raw]
end

"""
    dendrogram!(ax::Axes, data::AbstractMatrix{<:Real}; metric="euclidean", method="ward", orientation="top", color=nothing, linewidth=1.0) -> Axes

Cluster the rows of `data` and render a hierarchical clustering dendrogram on `ax`.
"""
function dendrogram!(
    ax::Axes,
    data::AbstractMatrix{<:Real};
    metric::Union{AbstractString, Symbol} = "euclidean",
    method::Union{AbstractString, Symbol} = "ward",
    orientation::Union{AbstractString, Symbol} = "top",
    color::Union{Nothing, AbstractString} = nothing,
    linewidth::Real = 1.0,
)::Axes
    nrows, ncols = size(data)
    flat = Float64.(vec(permutedims(data)))
    fig = ax.fig
    rc = GC.@preserve fig flat ccall(
        _sym(:plotato_add_dendrogram),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Csize_t,
            Csize_t,
            Cstring,
            Cstring,
            Cstring,
            Cstring,
            Cdouble,
            Ptr{Csize_t},
        ),
        fig,
        ax.index,
        isempty(flat) ? C_NULL : flat,
        Csize_t(nrows),
        Csize_t(ncols),
        String(metric),
        String(method),
        String(orientation),
        _opt_cstr(color),
        Float64(linewidth),
        Ptr{Csize_t}(C_NULL),
    )
    _check_rc(rc)
    return ax
end

"""
    clustermap(data::AbstractMatrix{<:Real}; metric="euclidean", method="ward", cmap="Viridis", figsize=(7.0, 6.5), dpi=150.0, title=nothing, colorbar_label=nothing) -> Tuple{Figure, Matrix{Axes}, Vector{Int}, Vector{Int}}

Build a hierarchically clustered heatmap figure with top column dendrogram, left row
dendrogram, reordered heatmap, and colorbar. Returns `(fig, axs, row_order, col_order)`.
"""
function clustermap(
    data::AbstractMatrix{<:Real};
    metric::Union{AbstractString, Symbol} = "euclidean",
    method::Union{AbstractString, Symbol} = "ward",
    cmap::AbstractString = "Viridis",
    figsize = (7.0, 6.5),
    dpi::Real = 150.0,
    title::Union{Nothing, AbstractString} = nothing,
    colorbar_label::Union{Nothing, AbstractString} = nothing,
)
    row_order = hierarchical_cluster(data; metric = metric, method = method)
    col_order = hierarchical_cluster(permutedims(data); metric = metric, method = method)
    fig, axs = subplots(2, 2; figsize = figsize, dpi = dpi)
    dendrogram!(axs[1, 2], permutedims(data); metric = metric, method = method, orientation = "top")
    dendrogram!(axs[2, 1], data; metric = metric, method = method, orientation = "left")
    heatmap!(axs[2, 2], data[row_order, col_order]; cmap = String(cmap))
    series_colorbar!(axs[2, 2]; label = colorbar_label)
    if title !== nothing
        suptitle!(fig, String(title))
    end
    return (fig, axs, row_order, col_order)
end

function _risk_table_impl(
    ax::Axes,
    group_names::AbstractVector{<:AbstractString},
    eval_times::AbstractVector{<:Real},
    flat_counts::Vector{Csize_t},
    colors::Union{Nothing, AbstractVector{<:AbstractString}},
)::Axes
    ng = length(group_names)
    nt = length(eval_times)
    if colors !== nothing && length(colors) != ng
        throw(DimensionMismatch("colors length ($(length(colors))) != number of groups ($ng)"))
    end
    g_strs = String[String(s) for s in group_names]
    t_v = Float64.(eval_times)
    c_strs = colors === nothing ? String[] : String[String(s) for s in colors]
    fig = ax.fig
    rc = GC.@preserve fig g_strs t_v flat_counts c_strs begin
        g_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in g_strs]
        c_ptrs = colors === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in c_strs]
        GC.@preserve g_ptrs c_ptrs ccall(
            _sym(:plotato_add_risk_table),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Csize_t}, Ptr{Cstring}),
            fig,
            ax.index,
            isempty(g_ptrs) ? Ptr{Cstring}(C_NULL) : g_ptrs,
            Csize_t(ng),
            isempty(t_v) ? C_NULL : t_v,
            Csize_t(nt),
            isempty(flat_counts) ? C_NULL : flat_counts,
            c_ptrs,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    risk_table!(ax::Axes, group_names, eval_times, counts; colors=nothing) -> Axes

Populate a number-at-risk table aligned to `eval_times` on `ax`.
`counts` may be an `(n_groups × n_times)` integer matrix or a vector of per-group count vectors.
"""
function risk_table!(
    ax::Axes,
    group_names::AbstractVector{<:AbstractString},
    eval_times::AbstractVector{<:Real},
    counts::AbstractMatrix{<:Integer};
    colors::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    ng, nt = size(counts)
    (ng == length(group_names) && nt == length(eval_times)) ||
        throw(DimensionMismatch("counts size ($(ng), $(nt)) must match ($(length(group_names)), $(length(eval_times)))"))
    flat = Csize_t.(vec(permutedims(counts)))
    return _risk_table_impl(ax, group_names, eval_times, flat, colors)
end

function risk_table!(
    ax::Axes,
    group_names::AbstractVector{<:AbstractString},
    eval_times::AbstractVector{<:Real},
    counts::AbstractVector{<:AbstractVector{<:Integer}};
    colors::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
)::Axes
    ng = length(group_names)
    nt = length(eval_times)
    length(counts) == ng ||
        throw(DimensionMismatch("counts length ($(length(counts))) != number of groups ($ng)"))
    flat = Csize_t[]
    sizehint!(flat, ng * nt)
    for (i, row) in enumerate(counts)
        length(row) == nt ||
            throw(DimensionMismatch("counts row $i length ($(length(row))) != eval_times length ($nt)"))
        for v in row
            push!(flat, Csize_t(v))
        end
    end
    return _risk_table_impl(ax, group_names, eval_times, flat, colors)
end

"""
    miami!(ax::Axes, chroms_top, pos_top, p_top, chroms_bottom, pos_bottom, p_bottom; labels_top=nothing, labels_bottom=nothing, genome_wide_p=5e-8, suggestive_p=1e-5, top_label=nothing, bottom_label=nothing) -> Axes

Plot a mirrored two-trait GWAS Miami plot on `ax`.
"""
function miami!(
    ax::Axes,
    chroms_top::AbstractVector{<:AbstractString},
    pos_top::AbstractVector{<:Real},
    p_top::AbstractVector{<:Real},
    chroms_bottom::AbstractVector{<:AbstractString},
    pos_bottom::AbstractVector{<:Real},
    p_bottom::AbstractVector{<:Real};
    labels_top::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    labels_bottom::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    genome_wide_p::Real = 5e-8,
    suggestive_p::Real = 1e-5,
    top_label::Union{Nothing, AbstractString} = nothing,
    bottom_label::Union{Nothing, AbstractString} = nothing,
)::Axes
    nt = length(chroms_top)
    nb = length(chroms_bottom)
    (length(pos_top) == nt && length(p_top) == nt) ||
        throw(DimensionMismatch("top chroms, positions, and pvalues must have equal lengths"))
    (length(pos_bottom) == nb && length(p_bottom) == nb) ||
        throw(DimensionMismatch("bottom chroms, positions, and pvalues must have equal lengths"))
    if labels_top !== nothing && length(labels_top) != nt
        throw(DimensionMismatch("labels_top length must match top length ($nt)"))
    end
    if labels_bottom !== nothing && length(labels_bottom) != nb
        throw(DimensionMismatch("labels_bottom length must match bottom length ($nb)"))
    end
    ct_strs = String[String(c) for c in chroms_top]
    cb_strs = String[String(c) for c in chroms_bottom]
    lt_strs = labels_top === nothing ? String[] : String[String(s) for s in labels_top]
    lb_strs = labels_bottom === nothing ? String[] : String[String(s) for s in labels_bottom]
    pt_v = Float64.(pos_top)
    pvt_v = Float64.(p_top)
    pb_v = Float64.(pos_bottom)
    pvb_v = Float64.(p_bottom)
    fig = ax.fig
    rc = GC.@preserve fig ct_strs cb_strs lt_strs lb_strs pt_v pvt_v pb_v pvb_v begin
        ct_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in ct_strs]
        cb_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in cb_strs]
        lt_ptrs = labels_top === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lt_strs]
        lb_ptrs = labels_bottom === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lb_strs]
        GC.@preserve ct_ptrs cb_ptrs lt_ptrs lb_ptrs ccall(
            _sym(:plotato_add_miami),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cstring},
                Csize_t,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cstring},
                Csize_t,
                Cdouble,
                Cdouble,
                Cstring,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(ct_ptrs) ? Ptr{Cstring}(C_NULL) : ct_ptrs,
            isempty(pt_v) ? C_NULL : pt_v,
            isempty(pvt_v) ? C_NULL : pvt_v,
            lt_ptrs,
            Csize_t(nt),
            isempty(cb_ptrs) ? Ptr{Cstring}(C_NULL) : cb_ptrs,
            isempty(pb_v) ? C_NULL : pb_v,
            isempty(pvb_v) ? C_NULL : pvb_v,
            lb_ptrs,
            Csize_t(nb),
            Float64(genome_wide_p),
            Float64(suggestive_p),
            _opt_cstr(top_label),
            _opt_cstr(bottom_label),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    scrna_dotplot!(ax::Axes, groups, genes, pct_expressed::AbstractMatrix, mean_expr::AbstractMatrix; cmap="Reds", vmin=NaN, vmax=NaN, min_dot_size=8.0, max_dot_size=220.0, show_grid=true, gene_label_rotation=45.0) -> Axes

Plot an scRNA-seq marker dot plot encoding percent expressed (dot size) and mean expression (color) on `ax`.
"""
function scrna_dotplot!(
    ax::Axes,
    groups::AbstractVector{<:AbstractString},
    genes::AbstractVector{<:AbstractString},
    pct_expressed::AbstractMatrix{<:Real},
    mean_expr::AbstractMatrix{<:Real};
    cmap::AbstractString = "Reds",
    vmin::Real = NaN,
    vmax::Real = NaN,
    min_dot_size::Real = 8.0,
    max_dot_size::Real = 220.0,
    show_grid::Bool = true,
    gene_label_rotation::Real = 45.0,
)::Axes
    ng = length(groups)
    nm = length(genes)
    size(pct_expressed) == (ng, nm) ||
        throw(DimensionMismatch("pct_expressed size $(size(pct_expressed)) must match ($ng, $nm)"))
    size(mean_expr) == (ng, nm) ||
        throw(DimensionMismatch("mean_expr size $(size(mean_expr)) must match ($ng, $nm)"))
    g_strs = String[String(s) for s in groups]
    gene_strs = String[String(s) for s in genes]
    pct_flat = Float64.(vec(permutedims(pct_expressed)))
    expr_flat = Float64.(vec(permutedims(mean_expr)))
    fig = ax.fig
    rc = GC.@preserve fig g_strs gene_strs pct_flat expr_flat begin
        g_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in g_strs]
        gene_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in gene_strs]
        GC.@preserve g_ptrs gene_ptrs ccall(
            _sym(:plotato_add_scrna_dotplot),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Csize_t,
                Ptr{Cstring},
                Csize_t,
                Ptr{Cdouble},
                Ptr{Cdouble},
                Cstring,
                Cdouble,
                Cdouble,
                Cdouble,
                Cdouble,
                Int32,
                Cdouble,
            ),
            fig,
            ax.index,
            isempty(g_ptrs) ? Ptr{Cstring}(C_NULL) : g_ptrs,
            Csize_t(ng),
            isempty(gene_ptrs) ? Ptr{Cstring}(C_NULL) : gene_ptrs,
            Csize_t(nm),
            isempty(pct_flat) ? C_NULL : pct_flat,
            isempty(expr_flat) ? C_NULL : expr_flat,
            String(cmap),
            Float64(vmin),
            Float64(vmax),
            Float64(min_dot_size),
            Float64(max_dot_size),
            Int32(show_grid ? 1 : 0),
            Float64(gene_label_rotation),
        )
    end
    _check_rc(rc)
    return ax
end

function _upset_to_masks(n_sets::Int, masks_or_sets::AbstractVector)::Vector{UInt64}
    if isempty(masks_or_sets)
        return UInt64[]
    end
    if eltype(masks_or_sets) <: Integer || all(x -> x isa Integer, masks_or_sets)
        return UInt64[UInt64(m) for m in masks_or_sets]
    end
    length(masks_or_sets) == n_sets ||
        throw(DimensionMismatch("sets length ($(length(masks_or_sets))) != set_names length ($n_sets)"))
    n_sets <= 64 || throw(ArgumentError("upset supports at most 64 sets, got $n_sets"))
    item_masks = Dict{Any, UInt64}()
    for (s_idx, members) in enumerate(masks_or_sets)
        bit = UInt64(1) << (s_idx - 1)
        for item in members
            item_masks[item] = get(item_masks, item, UInt64(0)) | bit
        end
    end
    return collect(values(item_masks))
end

function _upset_panel_impl(
    sym::Symbol,
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes
    min_count >= 0 || throw(ArgumentError("min_count must be >= 0"))
    max_intersections >= 0 || throw(ArgumentError("max_intersections must be >= 0"))
    n_sets = length(set_names)
    masks = _upset_to_masks(n_sets, masks_or_sets)
    name_strs = String[String(s) for s in set_names]
    fig = ax.fig
    rc = GC.@preserve fig name_strs masks begin
        name_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in name_strs]
        GC.@preserve name_ptrs ccall(
            _sym(sym),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{UInt64}, Csize_t, Cstring, Csize_t, Csize_t, Int32),
            fig,
            ax.index,
            isempty(name_ptrs) ? Ptr{Cstring}(C_NULL) : name_ptrs,
            Csize_t(n_sets),
            isempty(masks) ? C_NULL : masks,
            Csize_t(length(masks)),
            String(sort_by),
            Csize_t(min_count),
            Csize_t(max_intersections),
            Int32(show_counts ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    upset_bars!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the intersection-size bar panel of an UpSet diagram on `ax`.
`masks_or_sets` may be a vector of integer bitmasks (one per item) or a vector of per-set member collections.
"""
upset_bars!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes = _upset_panel_impl(
    :plotato_add_upset_bars,
    ax,
    set_names,
    masks_or_sets;
    sort_by = sort_by,
    min_count = min_count,
    max_intersections = max_intersections,
    show_counts = show_counts,
)

"""
    upset_matrix!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the membership dot-matrix panel of an UpSet diagram on `ax`.
"""
upset_matrix!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes = _upset_panel_impl(
    :plotato_add_upset_matrix,
    ax,
    set_names,
    masks_or_sets;
    sort_by = sort_by,
    min_count = min_count,
    max_intersections = max_intersections,
    show_counts = show_counts,
)

"""
    upset_set_sizes!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the horizontal per-set totals panel of an UpSet diagram on `ax`.
"""
upset_set_sizes!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes = _upset_panel_impl(
    :plotato_add_upset_set_sizes,
    ax,
    set_names,
    masks_or_sets;
    sort_by = sort_by,
    min_count = min_count,
    max_intersections = max_intersections,
    show_counts = show_counts,
)

"""
    upset!(ax_bars::Axes, ax_matrix::Axes, ax_set_sizes::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Tuple{Axes, Axes, Axes}

Populate all three UpSet panels (intersection bars, dot matrix, set sizes) across three axes belonging to the same figure.
"""
function upset!(
    ax_bars::Axes,
    ax_matrix::Axes,
    ax_set_sizes::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Tuple{Axes, Axes, Axes}
    (ax_bars.fig === ax_matrix.fig && ax_bars.fig === ax_set_sizes.fig) ||
        throw(ArgumentError("upset! axes must belong to the same Figure"))
    min_count >= 0 || throw(ArgumentError("min_count must be >= 0"))
    max_intersections >= 0 || throw(ArgumentError("max_intersections must be >= 0"))
    n_sets = length(set_names)
    masks = _upset_to_masks(n_sets, masks_or_sets)
    name_strs = String[String(s) for s in set_names]
    fig = ax_bars.fig
    rc = GC.@preserve fig name_strs masks begin
        name_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in name_strs]
        GC.@preserve name_ptrs ccall(
            _sym(:plotato_add_upset),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                UInt32,
                UInt32,
                Ptr{Cstring},
                Csize_t,
                Ptr{UInt64},
                Csize_t,
                Cstring,
                Csize_t,
                Csize_t,
                Int32,
            ),
            fig,
            ax_bars.index,
            ax_matrix.index,
            ax_set_sizes.index,
            isempty(name_ptrs) ? Ptr{Cstring}(C_NULL) : name_ptrs,
            Csize_t(n_sets),
            isempty(masks) ? C_NULL : masks,
            Csize_t(length(masks)),
            String(sort_by),
            Csize_t(min_count),
            Csize_t(max_intersections),
            Int32(show_counts ? 1 : 0),
        )
    end
    _check_rc(rc)
    return (ax_bars, ax_matrix, ax_set_sizes)
end

"""
    gene_track!(ax::Axes, name, exons; strand="+", coverage=nothing, junctions=nothing, exon_color=nothing, utr_color=nothing, intron_color=nothing, coverage_color=nothing, junction_color=nothing, min_junction_reads=1, show_junction_labels=true, show_gene_name=true) -> Axes

Plot a gene structure / Sashimi exon-intron track with optional RNA-seq coverage and splice junctions on `ax`.
`exons` is a vector of NamedTuples/Dicts `(start=..., end=..., kind="cds"|"utr")` or `(start, end)` tuples.
"""
function gene_track!(
    ax::Axes,
    name::AbstractString,
    exons::AbstractVector;
    strand::Union{AbstractString, Symbol} = "+",
    coverage = nothing,
    junctions::Union{Nothing, AbstractVector} = nothing,
    exon_color::Union{Nothing, AbstractString} = nothing,
    utr_color::Union{Nothing, AbstractString} = nothing,
    intron_color::Union{Nothing, AbstractString} = nothing,
    coverage_color::Union{Nothing, AbstractString} = nothing,
    junction_color::Union{Nothing, AbstractString} = nothing,
    min_junction_reads::Integer = 1,
    show_junction_labels::Bool = true,
    show_gene_name::Bool = true,
)::Axes
    norm_exons = map(exons) do e
        if e isa Tuple && length(e) == 2 && e[1] isa Real && e[2] isa Real
            Dict{String, Any}("start" => Float64(e[1]), "end" => Float64(e[2]), "kind" => "cds")
        elseif e isa Tuple && length(e) == 3 && e[1] isa Real && e[2] isa Real
            Dict{String, Any}("start" => Float64(e[1]), "end" => Float64(e[2]), "kind" => string(e[3]))
        else
            e
        end
    end
    spec = Dict{String, Any}(
        "name" => String(name),
        "strand" => String(strand),
        "exons" => norm_exons,
        "min_junction_reads" => Int(min_junction_reads),
        "show_junction_labels" => show_junction_labels,
        "show_gene_name" => show_gene_name,
    )
    if coverage !== nothing
        spec["coverage"] = coverage
    end
    if junctions !== nothing
        spec["junctions"] = junctions
    end
    exon_color !== nothing && (spec["exon_color"] = String(exon_color))
    utr_color !== nothing && (spec["utr_color"] = String(utr_color))
    intron_color !== nothing && (spec["intron_color"] = String(intron_color))
    coverage_color !== nothing && (spec["coverage_color"] = String(coverage_color))
    junction_color !== nothing && (spec["junction_color"] = String(junction_color))
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_gene_track),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    waterfall!(ax::Axes, patient_ids, change_pct; responses=nothing, sort_descending=true, pd_threshold=20.0, pr_threshold=-30.0, show_thresholds=true, show_legend=true) -> Axes

Plot an oncology RECIST waterfall chart of best tumor-size change on `ax`.
"""
function waterfall!(
    ax::Axes,
    patient_ids::AbstractVector{<:AbstractString},
    change_pct::AbstractVector{<:Real};
    responses::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    sort_descending::Bool = true,
    pd_threshold::Real = 20.0,
    pr_threshold::Real = -30.0,
    show_thresholds::Bool = true,
    show_legend::Bool = true,
)::Axes
    n = length(patient_ids)
    length(change_pct) == n ||
        throw(DimensionMismatch("patient_ids length ($n) != change_pct length ($(length(change_pct)))"))
    if responses !== nothing && length(responses) != n
        throw(DimensionMismatch("responses length ($(length(responses))) != patient count ($n)"))
    end
    id_strs = String[String(s) for s in patient_ids]
    pct_v = Float64.(change_pct)
    resp_strs = responses === nothing ? String[] : String[String(s) for s in responses]
    fig = ax.fig
    rc = GC.@preserve fig id_strs pct_v resp_strs begin
        id_ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in id_strs]
        resp_ptrs = responses === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in resp_strs]
        GC.@preserve id_ptrs resp_ptrs ccall(
            _sym(:plotato_add_waterfall),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Cdouble,
                Cdouble,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(id_ptrs) ? Ptr{Cstring}(C_NULL) : id_ptrs,
            isempty(pct_v) ? C_NULL : pct_v,
            resp_ptrs,
            Csize_t(n),
            Int32(sort_descending ? 1 : 0),
            Float64(pd_threshold),
            Float64(pr_threshold),
            Int32(show_thresholds ? 1 : 0),
            Int32(show_legend ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    swimmer!(ax::Axes, patients; sort_by_duration=true, bar_height=0.68, show_patient_labels=true, show_legend=true, time_unit="months") -> Axes

Plot a clinical swimmer lane timeline on `ax`.
`patients` is a vector of NamedTuples/Dicts with `:patient_id`, `:duration`, and optional
`:start_time`, `:cohort`, `:ongoing`, `:events` (`[(time=..., kind=..., label=...), ...]`).
"""
function swimmer!(
    ax::Axes,
    patients::AbstractVector;
    sort_by_duration::Bool = true,
    bar_height::Real = 0.68,
    show_patient_labels::Bool = true,
    show_legend::Bool = true,
    time_unit::AbstractString = "months",
)::Axes
    spec = Dict{String, Any}(
        "patients" => patients,
        "sort_by_duration" => sort_by_duration,
        "bar_height" => Float64(bar_height),
        "show_patient_labels" => show_patient_labels,
        "show_legend" => show_legend,
        "time_unit" => String(time_unit),
    )
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_swimmer),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    oncoprint!(ax::Axes, gene_names, sample_names, alterations; sort_genes_by_freq=true, sort_samples_memo=true, show_frequency_labels=true, show_sample_labels=false, show_legend=true) -> Axes

Plot a genomic OncoPrint alteration matrix on `ax`.
`alterations` may be a 2D `(n_genes × n_samples)` matrix or nested vector-of-vectors where each
cell is a string (e.g. `"missense"`, `""`) or vector of alteration strings (e.g. `["truncating", "amp"]`).
"""
function oncoprint!(
    ax::Axes,
    gene_names::AbstractVector{<:AbstractString},
    sample_names::AbstractVector{<:AbstractString},
    alterations::AbstractArray;
    sort_genes_by_freq::Bool = true,
    sort_samples_memo::Bool = true,
    show_frequency_labels::Bool = true,
    show_sample_labels::Bool = false,
    show_legend::Bool = true,
)::Axes
    alt_rows = if alterations isa AbstractMatrix
        nrows, ncols = size(alterations)
        (nrows == length(gene_names) && ncols == length(sample_names)) ||
            throw(DimensionMismatch("alterations matrix size ($(nrows), $(ncols)) must match ($(length(gene_names)), $(length(sample_names)))"))
        [[alterations[i, j] for j in 1:ncols] for i in 1:nrows]
    else
        alterations
    end
    spec = Dict{String, Any}(
        "gene_names" => String[String(g) for g in gene_names],
        "sample_names" => String[String(s) for s in sample_names],
        "alterations" => alt_rows,
        "sort_genes_by_freq" => sort_genes_by_freq,
        "sort_samples_memo" => sort_samples_memo,
        "show_frequency_labels" => show_frequency_labels,
        "show_sample_labels" => show_sample_labels,
        "show_legend" => show_legend,
    )
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_oncoprint),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

"""
    ramachandran!(ax::Axes, phi, psi; labels=nothing, show_crosshairs=true, show_region_labels=true, label_outliers=true, show_legend=true) -> Axes

Plot a protein backbone Ramachandran `(phi, psi)` torsion-angle diagram on `ax`.
"""
function ramachandran!(
    ax::Axes,
    phi::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    show_crosshairs::Bool = true,
    show_region_labels::Bool = true,
    label_outliers::Bool = true,
    show_legend::Bool = true,
)::Axes
    n = length(phi)
    length(psi) == n || throw(DimensionMismatch("phi length ($n) != psi length ($(length(psi)))"))
    if labels !== nothing && length(labels) != n
        throw(DimensionMismatch("labels length ($(length(labels))) != residue count ($n)"))
    end
    vphi = Float64.(phi)
    vpsi = Float64.(psi)
    lbl_strs = labels === nothing ? String[] : String[String(s) for s in labels]
    fig = ax.fig
    rc = GC.@preserve fig vphi vpsi lbl_strs begin
        lbl_ptrs = labels === nothing ? Ptr{Cstring}(C_NULL) : Cstring[Base.unsafe_convert(Cstring, s) for s in lbl_strs]
        GC.@preserve lbl_ptrs ccall(
            _sym(:plotato_add_ramachandran),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cstring}, Csize_t, Int32, Int32, Int32, Int32),
            fig,
            ax.index,
            isempty(vphi) ? C_NULL : vphi,
            isempty(vpsi) ? C_NULL : vpsi,
            lbl_ptrs,
            Csize_t(n),
            Int32(show_crosshairs ? 1 : 0),
            Int32(show_region_labels ? 1 : 0),
            Int32(label_outliers ? 1 : 0),
            Int32(show_legend ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    circos!(ax::Axes, chromosomes; tracks=nothing, ribbons=nothing, gap_deg=2.5, start_angle_deg=90.0, show_ticks=true, show_labels=true, ribbon_alpha=0.45) -> Axes

Plot a circular Circos chromosome ideogram with optional radial tracks and synteny ribbons on `ax`.
`chromosomes` is a vector of NamedTuples/Dicts `(name=..., length=..., color=..., bands=...)`
or `(name, length)` tuples. Track `chrom_idx` and ribbon `src_chrom`/`dst_chrom` may be either
chromosome name strings or 0-based integer indices.
"""
function circos!(
    ax::Axes,
    chromosomes::AbstractVector;
    tracks::Union{Nothing, AbstractVector} = nothing,
    ribbons::Union{Nothing, AbstractVector} = nothing,
    gap_deg::Real = 2.5,
    start_angle_deg::Real = 90.0,
    show_ticks::Bool = true,
    show_labels::Bool = true,
    ribbon_alpha::Real = 0.45,
)::Axes
    norm_chroms = map(chromosomes) do c
        if c isa Tuple && length(c) == 2 && c[1] isa AbstractString && c[2] isa Real
            Dict{String, Any}("name" => String(c[1]), "length" => Float64(c[2]))
        else
            c
        end
    end
    spec = Dict{String, Any}(
        "chromosomes" => norm_chroms,
        "gap_deg" => Float64(gap_deg),
        "start_angle_deg" => Float64(start_angle_deg),
        "show_ticks" => show_ticks,
        "show_labels" => show_labels,
        "ribbon_alpha" => Float64(ribbon_alpha),
    )
    if tracks !== nothing
        spec["tracks"] = tracks
    end
    if ribbons !== nothing
        spec["ribbons"] = ribbons
    end
    payload = _to_json(spec)
    fig = ax.fig
    rc = GC.@preserve fig payload ccall(
        _sym(:plotato_add_circos_ideogram),
        Int32,
        (Ptr{Cvoid}, UInt32, Cstring),
        fig,
        ax.index,
        payload,
    )
    _check_rc(rc)
    return ax
end

const circos_ideogram! = circos!

"""
    cytometry_gate!(ax::Axes, x, y, gate_x, gate_y; gate_name=nothing, plot_mode="scatter", x_logicle=false, y_logicle=false, transform_gate_vertices=false, show_counts=false, show_legend=true, gate_color=nothing) -> Axes
    cytometry_gate!(ax::Axes, x, y, gate_polygon; ...) -> Axes

Plot flow cytometry events `(x, y)` with a polygon gate and gated percentage badge on `ax`.
"""
function cytometry_gate!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    gate_x::AbstractVector{<:Real},
    gate_y::AbstractVector{<:Real};
    gate_name::Union{Nothing, AbstractString} = nothing,
    plot_mode::Union{AbstractString, Symbol} = "scatter",
    x_logicle::Bool = false,
    y_logicle::Bool = false,
    transform_gate_vertices::Bool = false,
    show_counts::Bool = false,
    show_legend::Bool = true,
    gate_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    n = length(x)
    ng = length(gate_x)
    length(y) == n || throw(DimensionMismatch("x length ($n) != y length ($(length(y)))"))
    length(gate_y) == ng ||
        throw(DimensionMismatch("gate_x length ($ng) != gate_y length ($(length(gate_y)))"))
    vx = Float64.(x)
    vy = Float64.(y)
    gx = Float64.(gate_x)
    gy = Float64.(gate_y)
    fig = ax.fig
    rc = GC.@preserve fig vx vy gx gy ccall(
        _sym(:plotato_add_cytometry_gate),
        Int32,
        (
            Ptr{Cvoid},
            UInt32,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Ptr{Cdouble},
            Ptr{Cdouble},
            Csize_t,
            Cstring,
            Cstring,
            Int32,
            Int32,
            Int32,
            Int32,
            Int32,
            Cstring,
        ),
        fig,
        ax.index,
        isempty(vx) ? C_NULL : vx,
        isempty(vy) ? C_NULL : vy,
        Csize_t(n),
        isempty(gx) ? C_NULL : gx,
        isempty(gy) ? C_NULL : gy,
        Csize_t(ng),
        _opt_cstr(gate_name),
        String(plot_mode),
        Int32(x_logicle ? 1 : 0),
        Int32(y_logicle ? 1 : 0),
        Int32(transform_gate_vertices ? 1 : 0),
        Int32(show_counts ? 1 : 0),
        Int32(show_legend ? 1 : 0),
        _opt_cstr(gate_color),
    )
    _check_rc(rc)
    return ax
end

function cytometry_gate!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    gate_polygon::AbstractMatrix{<:Real};
    gate_name::Union{Nothing, AbstractString} = nothing,
    plot_mode::Union{AbstractString, Symbol} = "scatter",
    x_logicle::Bool = false,
    y_logicle::Bool = false,
    transform_gate_vertices::Bool = false,
    show_counts::Bool = false,
    show_legend::Bool = true,
    gate_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    size(gate_polygon, 2) == 2 ||
        throw(DimensionMismatch("gate_polygon matrix must have 2 columns, got $(size(gate_polygon))"))
    return cytometry_gate!(
        ax,
        x,
        y,
        view(gate_polygon, :, 1),
        view(gate_polygon, :, 2);
        gate_name = gate_name,
        plot_mode = plot_mode,
        x_logicle = x_logicle,
        y_logicle = y_logicle,
        transform_gate_vertices = transform_gate_vertices,
        show_counts = show_counts,
        show_legend = show_legend,
        gate_color = gate_color,
    )
end

function cytometry_gate!(
    ax::Axes,
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    gate_polygon::AbstractVector;
    gate_name::Union{Nothing, AbstractString} = nothing,
    plot_mode::Union{AbstractString, Symbol} = "scatter",
    x_logicle::Bool = false,
    y_logicle::Bool = false,
    transform_gate_vertices::Bool = false,
    show_counts::Bool = false,
    show_legend::Bool = true,
    gate_color::Union{Nothing, AbstractString} = nothing,
)::Axes
    gx = Float64[Float64(p[1]) for p in gate_polygon]
    gy = Float64[Float64(p[2]) for p in gate_polygon]
    return cytometry_gate!(
        ax,
        x,
        y,
        gx,
        gy;
        gate_name = gate_name,
        plot_mode = plot_mode,
        x_logicle = x_logicle,
        y_logicle = y_logicle,
        transform_gate_vertices = transform_gate_vertices,
        show_counts = show_counts,
        show_legend = show_legend,
        gate_color = gate_color,
    )
end
