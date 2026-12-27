"""
    welch_ttest_pvalue(a, b) -> Float64

Compute the two-sided unequal-variance Welch's t-test p-value comparing two
numeric sample vectors `a` and `b`. Returns `NaN` when sample sizes or variance
are insufficient.

# Arguments
- `a::AbstractVector{<:Real}`: First sample vector.
- `b::AbstractVector{<:Real}`: Second sample vector.

# Returns
- `Float64`: Two-sided Welch's t-test p-value in `[0.0, 1.0]`, or `NaN`.

# Examples
```julia
using Plotato

ctrl = [10.2, 10.8, 11.1, 10.5, 11.4, 10.9]
treated = [13.1, 13.8, 14.2, 12.9, 13.6, 14.0]
pval = welch_ttest_pvalue(ctrl, treated)
fig, ax = subplots(1, 1; figsize=(5.0, 3.6))
beeswarm!(ax, [ctrl, treated]; labels=["Control", "Treated"])
stat_bracket!(ax, 0.0, 1.0; pvalue=pval)
```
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

Compute the two-sided non-parametric Mann-Whitney U (Wilcoxon rank-sum) p-value
comparing sample vectors `a` and `b`. Returns `NaN` if insufficient data.

# Arguments
- `a::AbstractVector{<:Real}`: First numeric sample vector.
- `b::AbstractVector{<:Real}`: Second numeric sample vector.

# Returns
- `Float64`: Two-sided Mann-Whitney U p-value in `[0.0, 1.0]`, or `NaN`.

# Examples
```julia
using Plotato

baseline = [2.1, 2.4, 2.8, 3.0, 2.6, 2.9]
stim = [4.5, 5.1, 4.8, 5.4, 4.9, 5.2]
pval = mann_whitney_u_pvalue(baseline, stim)
fig, ax = subplots(1, 1; figsize=(5.0, 3.6))
beeswarm!(ax, [baseline, stim]; labels=["Baseline", "Stimulated"])
stat_bracket!(ax, 0.0, 1.0; pvalue=pval)
```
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

Add a publication-style pairwise significance bracket spanning `[x1, x2]` on
`ax`, automatically formatting significance stars from `pvalue` when `label`
is omitted.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x1::Real`: Left bracket anchor along the X axis.
- `x2::Real`: Right bracket anchor along the X axis.

# Keywords
- `y::Real = NaN`: Vertical bracket height in data units (`NaN` auto-places above plotted data).
- `label::Union{Nothing, AbstractString} = nothing`: Explicit bracket label (overrides automatic star formatting).
- `pvalue::Real = NaN`: Optional p-value used to format significance stars (`*`, `**`, `***`, `ns`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.6))
g1 = [4.2, 4.5, 4.8, 4.4, 4.7, 4.9]
g2 = [6.1, 6.4, 6.8, 6.2, 6.5, 6.7]
beeswarm!(ax, [g1, g2]; labels=["Vehicle", "Inhibitor"])
p = welch_ttest_pvalue(g1, g2)
stat_bracket!(ax, 0.0, 1.0; pvalue=p)
format!(ax; title="Target Engagement Assay", ylabel="Signal (AU)")
```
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

Plot Kaplan-Meier survival step functions with Greenwood confidence bands,
right-censoring ticks, median survival drop-lines, and log-rank p-value on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `groups::AbstractVector{<:Tuple{AbstractVector{<:Real}, AbstractVector}}`: Vector of `(times, events)` tuples where `events` are booleans or `0`/`1` indicators (`1` = event occurred, `0` = right-censored).

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Cohort legend names matching `length(groups)`.
- `show_ci::Bool = true`: Shade pointwise 95% Greenwood survival confidence intervals.
- `show_censors::Bool = true`: Draw tick marks at right-censored observation times.
- `show_median::Bool = true`: Annotate median survival lines at `S(t) = 0.5`.
- `show_pvalue::Bool = true`: Display the multi-group log-rank test p-value badge.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 4.0))
t_ctrl = [2.0, 4.5, 6.0, 8.2, 10.5, 12.0, 14.0, 16.5]
e_ctrl = [true, true, false, true, true, false, true, true]
t_trt = [3.5, 7.0, 11.0, 14.5, 18.0, 21.0, 24.0, 28.0]
e_trt = [true, false, true, false, true, false, true, false]
kaplan_meier!(ax, [(t_ctrl, e_ctrl), (t_trt, e_trt)]; labels=["Standard", "Targeted"])
format!(ax; title="Progression-Free Survival", xlabel="Time (months)", ylabel="Survival probability")
```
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

Fit and plot four-parameter logistic (4PL) Hill dose-response curves on a
logarithmic concentration axis with optional IC50/EC50 vertical markers and
replicate scatter points.

# Arguments
- `ax::Axes`: Target subplot axes.
- `curves::AbstractVector{<:Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}}}`: Vector of `(doses, responses)` tuples with positive concentrations `doses`.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Compound legend names matching `length(curves)`.
- `show_ic50::Bool = true`: Annotate fitted IC50/EC50 inflection markers on each curve.
- `show_replicates::Bool = true`: Plot raw replicate observations alongside fitted Hill curves.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
doses = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
resp_a = [98.0, 94.0, 76.0, 32.0, 9.0, 4.0]
resp_b = [99.0, 97.0, 89.0, 61.0, 21.0, 7.0]
dose_response!(ax, [(doses, resp_a), (doses, resp_b)]; labels=["Lead A", "Analog B"], show_ic50=true)
format!(ax; title="Kinase Inhibition Assay", xlabel="Concentration (uM)", ylabel="Viability (%)")
```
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

Plot a genome-wide association study (GWAS) Manhattan plot (`-log10(p)` across
concatenated chromosomes) with alternating chromosome colors and significance
threshold lines.

# Arguments
- `ax::Axes`: Target subplot axes.
- `chroms::AbstractVector{<:AbstractString}`: Chromosome identifiers per variant (e.g. `"1"`, `"2"`, `"X"`).
- `positions::AbstractVector{<:Real}`: Base-pair genomic positions matching `length(chroms)`.
- `pvalues::AbstractVector{<:Real}`: Association p-values in `(0, 1]` matching `length(chroms)`.

# Keywords
- `genome_wide_p::Real = 5e-8`: Genome-wide significance threshold drawn as a dashed guide line.
- `suggestive_p::Real = 1e-5`: Suggestive association threshold drawn as a lighter guide line.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(7.0, 3.6))
chroms = vcat(fill("1", 20), fill("2", 20), fill("3", 20))
pos = repeat(collect(1_000_000.0:1_000_000.0:20_000_000.0), 3)
pvals = fill(0.15, 60)
pvals[12] = 2e-9; pvals[34] = 8e-7; pvals[51] = 4e-10
manhattan!(ax, chroms, pos, pvals; genome_wide_p=5e-8, suggestive_p=1e-5)
format!(ax; title="GWAS Locus Scan", xlabel="Chromosome", ylabel="-log10(p-value)")
```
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

Parse a standard Newick phylogeny string and render a cladogram or phylogram on
`ax` in rectangular, slanted, or circular layout.

# Arguments
- `ax::Axes`: Target subplot axes.
- `newick::AbstractString`: Valid Newick tree string (with optional branch lengths and internal bootstrap support values).

# Keywords
- `layout::Union{AbstractString, Symbol} = "rectangular"`: Tree geometry (`"rectangular"`, `"slanted"`, or `"circular"`).
- `use_branch_lengths::Bool = true`: Scale branch lengths proportionally to evolutionary distance when `true`.
- `show_support::Bool = true`: Annotate internal node bootstrap/posterior support values when present.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
nwk = "((Human:0.06,Chimp:0.07)99:0.12,(Gorilla:0.10,Orangutan:0.18)95:0.09);"
phylo_tree!(ax, nwk; layout="rectangular", use_branch_lengths=true, show_support=true)
format!(ax; title="Primate COI Phylogeny", xlabel="Substitutions per site")
```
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

Render a Shannon information-content sequence motif logo on `ax` from an
`(n_positions, K)` nucleotide or amino-acid position weight matrix.

# Arguments
- `ax::Axes`: Target subplot axes.
- `pwm::AbstractMatrix{<:Real}`: Frequency or probability matrix of size `(n_positions, K)` (`K = 4` for DNA/RNA, `20` for protein).

# Keywords
- `alphabet::Union{AbstractString, Symbol} = "dna"`: Residue alphabet (`"dna"`, `"rna"`, or `"protein"`).
- `sample_size::Integer = 0`: Optional finite-sample small-sample correction count (`0` disables correction).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 2.8))
pwm = [0.05 0.05 0.05 0.85; 0.88 0.04 0.04 0.04; 0.05 0.05 0.05 0.85; 0.90 0.03 0.03 0.04; 0.82 0.06 0.06 0.06; 0.78 0.07 0.08 0.07]
seqlogo!(ax, pwm; alphabet="dna", sample_size=120)
format!(ax; title="TATA-Box Core Promoter Motif", xlabel="Position (bp)", ylabel="Bits")
```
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

Perform agglomerative hierarchical clustering on the rows of `data` using
Plotato's pure-Rust clustering engine and return the 1-based optimal leaf
permutation order.

# Arguments
- `data::AbstractMatrix{<:Real}`: Numeric feature matrix of shape `(n_samples, n_features)`.

# Keywords
- `metric::Union{AbstractString, Symbol} = "euclidean"`: Pairwise distance metric (`"euclidean"`, `"manhattan"`, `"cosine"`, `"correlation"`).
- `method::Union{AbstractString, Symbol} = "ward"`: Linkage criterion (`"ward"`, `"average"`, `"complete"`, `"single"`).

# Returns
- `Vector{Int}`: 1-based row permutation indices ordered by the clustering dendrogram leaves.

# Examples
```julia
using Plotato

expr = [1.2 1.4 0.1 0.2; 0.2 0.1 2.3 2.5; 1.1 1.3 0.2 0.1; 0.1 0.3 2.1 2.4]
order = hierarchical_cluster(expr; metric="euclidean", method="ward")
fig, ax = subplots(1, 1; figsize=(4.8, 4.0))
heatmap!(ax, expr[order, :]; cmap="viridis")
format!(ax; title="Clustered Gene Expression")
```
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

Hierarchically cluster the rows of `data` and draw the resulting linkage tree
dendrogram onto `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `data::AbstractMatrix{<:Real}`: Numeric matrix of shape `(n_items, n_features)`.

# Keywords
- `metric::Union{AbstractString, Symbol} = "euclidean"`: Pairwise distance metric (`"euclidean"`, `"manhattan"`, `"cosine"`, `"correlation"`).
- `method::Union{AbstractString, Symbol} = "ward"`: Linkage criterion (`"ward"`, `"average"`, `"complete"`, `"single"`).
- `orientation::Union{AbstractString, Symbol} = "top"`: Tree root placement (`"top"`, `"bottom"`, `"left"`, `"right"`).
- `color::Union{Nothing, AbstractString} = nothing`: Branch line color override.
- `linewidth::Real = 1.0`: Branch stroke width in points.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.2))
profiles = [1.0 1.2 0.1; 1.1 1.0 0.2; 0.1 0.2 2.4; 0.2 0.1 2.2; 0.8 0.9 1.1]
dendrogram!(ax, profiles; metric="euclidean", method="ward", orientation="top", color="#2b5b84")
format!(ax; title="Sample Linkage Tree", ylabel="Ward distance")
```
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

Construct a complete hierarchically clustered heatmap figure featuring a top
column dendrogram, left row dendrogram, leaf-reordered heatmap, and synced
colorbar.

# Arguments
- `data::AbstractMatrix{<:Real}`: 2D numeric matrix of shape `(n_rows, n_cols)` to cluster along both axes.

# Keywords
- `metric::Union{AbstractString, Symbol} = "euclidean"`: Distance metric (`"euclidean"`, `"manhattan"`, `"cosine"`, `"correlation"`).
- `method::Union{AbstractString, Symbol} = "ward"`: Hierarchical linkage method (`"ward"`, `"average"`, `"complete"`, `"single"`).
- `cmap::AbstractString = "Viridis"`: Heatmap colormap name.
- `figsize = (7.0, 6.5)`: 2-tuple `(width_in, height_in)` in inches.
- `dpi::Real = 150.0`: Raster export resolution in dots per inch.
- `title::Union{Nothing, AbstractString} = nothing`: Optional figure super-title.
- `colorbar_label::Union{Nothing, AbstractString} = nothing`: Optional colorbar units label.

# Returns
- `Tuple{Figure, Matrix{Axes}, Vector{Int}, Vector{Int}}`: `(fig, axs, row_order, col_order)` with 1-based leaf permutations.

# Examples
```julia
using Plotato

mat = [2.1 1.9 -1.2 -1.0; 1.8 2.2 -1.1 -1.3; -1.4 -1.1 2.0 1.8; -1.2 -1.3 1.9 2.3]
fig, axs, r_ord, c_ord = clustermap(mat; metric="euclidean", method="ward", cmap="RdBu_r", title="Gene Co-Expression", colorbar_label="Z-score")
svg = to_svg(fig)
```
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

Populate a clinical number-at-risk table aligned to `eval_times` on `ax`
(typically placed directly beneath a [`kaplan_meier!`](@ref) survival curve).

# Arguments
- `ax::Axes`: Target subplot axes for the risk table.
- `group_names::AbstractVector{<:AbstractString}`: Cohort row labels.
- `eval_times::AbstractVector{<:Real}`: Time landmarks along the horizontal axis matching the survival plot.
- `counts::AbstractMatrix{<:Integer}`: `(n_groups, n_times)` integer matrix or vector of per-group count vectors.

# Keywords
- `colors::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional cohort label colors matching `length(group_names)`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 2.0))
times = [0.0, 6.0, 12.0, 18.0, 24.0]
counts = [120 98 72 48 25; 124 112 95 76 54]
risk_table!(ax, ["Standard", "Immunotherapy"], times, counts; colors=["#1b6ca8", "#d95f02"])
format!(ax; xlabel="Months since randomization")
```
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

Plot a mirrored two-trait GWAS Miami diagram comparing `-log10(p)` for an upper
study against inverted `log10(p)` for a lower study on aligned genomic coordinates.

# Arguments
- `ax::Axes`: Target subplot axes.
- `chroms_top::AbstractVector{<:AbstractString}`: Chromosome labels for the upper GWAS cohort.
- `pos_top::AbstractVector{<:Real}`: Base-pair positions for the upper cohort.
- `p_top::AbstractVector{<:Real}`: Association p-values for the upper cohort.
- `chroms_bottom::AbstractVector{<:AbstractString}`: Chromosome labels for the lower mirrored cohort.
- `pos_bottom::AbstractVector{<:Real}`: Base-pair positions for the lower cohort.
- `p_bottom::AbstractVector{<:Real}`: Association p-values for the lower cohort.

# Keywords
- `labels_top::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional variant annotations for the upper track.
- `labels_bottom::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional variant annotations for the lower track.
- `genome_wide_p::Real = 5e-8`: Genome-wide significance guide threshold.
- `suggestive_p::Real = 1e-5`: Suggestive significance guide threshold.
- `top_label::Union{Nothing, AbstractString} = nothing`: Trait title for the upper half.
- `bottom_label::Union{Nothing, AbstractString} = nothing`: Trait title for the lower half.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(7.2, 4.4))
chrs = vcat(fill("1", 15), fill("2", 15))
pos = repeat(collect(1e6:2e6:29e6), 2)
p_a = fill(0.2, 30); p_a[8] = 3e-9
p_b = fill(0.2, 30); p_b[22] = 6e-10
miami!(ax, chrs, pos, p_a, chrs, pos, p_b; top_label="HDL-C", bottom_label="LDL-C")
format!(ax; title="Lipid Trait GWAS Comparison")
```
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

Plot a single-cell RNA-seq marker dot plot encoding the fraction of expressing
cells as dot area (`pct_expressed`) and average normalized expression as color
(`mean_expr`).

# Arguments
- `ax::Axes`: Target subplot axes.
- `groups::AbstractVector{<:AbstractString}`: Cell-type or cluster names along rows.
- `genes::AbstractVector{<:AbstractString}`: Marker gene symbols along columns.
- `pct_expressed::AbstractMatrix{<:Real}`: Matrix of size `(length(groups), length(genes))` giving fraction or percent of expressing cells.
- `mean_expr::AbstractMatrix{<:Real}`: Matrix of size `(length(groups), length(genes))` giving mean expression intensity.

# Keywords
- `cmap::AbstractString = "Reds"`: Colormap encoding `mean_expr`.
- `vmin::Real = NaN`: Lower color scale bound (`NaN` auto-scales).
- `vmax::Real = NaN`: Upper color scale bound (`NaN` auto-scales).
- `min_dot_size::Real = 8.0`: Minimum marker area in `pt^2`.
- `max_dot_size::Real = 220.0`: Maximum marker area in `pt^2`.
- `show_grid::Bool = true`: Draw subtle background gridlines behind dots.
- `gene_label_rotation::Real = 45.0`: X-axis gene label rotation angle in degrees.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
clusters = ["CD4 T", "CD8 T", "B cell", "Monocyte"]
genes = ["CD3D", "CD8A", "MS4A1", "LYZ"]
pct = [0.92 0.12 0.02 0.04; 0.89 0.86 0.01 0.03; 0.03 0.02 0.94 0.05; 0.04 0.02 0.03 0.96]
expr = [2.4 0.3 0.1 0.1; 2.2 2.7 0.0 0.1; 0.1 0.1 3.1 0.2; 0.2 0.1 0.1 3.5]
scrna_dotplot!(ax, clusters, genes, pct, expr; cmap="Reds")
format!(ax; title="PBMC Canonical Marker Expression")
```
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

Plot the vertical intersection-cardinality bar panel of an UpSet set-overlap
diagram on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes for the top bar panel.
- `set_names::AbstractVector{<:AbstractString}`: Ordered set labels (at most 64 sets).
- `masks_or_sets::AbstractVector`: Either a vector of integer bitmasks (one per item) or a vector of per-set member collections aligned with `set_names`.

# Keywords
- `sort_by::Union{AbstractString, Symbol} = "frequency"`: Ordering of intersection bars (`"frequency"` / `"cardinality"`, `"degree"`, `"degree_desc"`).
- `min_count::Integer = 1`: Minimum intersection size required to display a bar.
- `max_intersections::Integer = 0`: Maximum number of intersections displayed (`0` shows all).
- `show_counts::Bool = true`: Annotate exact cardinality counts above each bar.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.2))
names = ["RNA-seq", "ATAC-seq", "ChIP-seq"]
sets = [["TP53", "MYC", "EGFR", "CDK2"], ["TP53", "MYC", "SOX2"], ["TP53", "SOX2", "BRCA1"]]
upset_bars!(ax, names, sets; sort_by="frequency", show_counts=true)
format!(ax; title="Multi-Omics Overlap Cardinalities")
```
"""
function upset_bars!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes
    return _upset_panel_impl(
        :plotato_add_upset_bars,
        ax,
        set_names,
        masks_or_sets;
        sort_by = sort_by,
        min_count = min_count,
        max_intersections = max_intersections,
        show_counts = show_counts,
    )
end

"""
    upset_matrix!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the connected dot-matrix membership panel of an UpSet diagram on `ax`,
aligned column-for-column with [`upset_bars!`](@ref).

# Arguments
- `ax::Axes`: Target subplot axes for the dot-matrix panel.
- `set_names::AbstractVector{<:AbstractString}`: Ordered set labels (at most 64 sets).
- `masks_or_sets::AbstractVector`: Vector of per-item integer bitmasks or per-set member collections.

# Keywords
- `sort_by::Union{AbstractString, Symbol} = "frequency"`: Intersection ordering matching [`upset_bars!`](@ref).
- `min_count::Integer = 1`: Minimum intersection count threshold.
- `max_intersections::Integer = 0`: Maximum intersection columns shown (`0` shows all).
- `show_counts::Bool = true`: Retain count metadata synchronization with companion panels.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 2.8))
names = ["RNA-seq", "ATAC-seq", "ChIP-seq"]
sets = [["TP53", "MYC", "EGFR", "CDK2"], ["TP53", "MYC", "SOX2"], ["TP53", "SOX2", "BRCA1"]]
upset_matrix!(ax, names, sets; sort_by="frequency")
format!(ax; title="Set Membership Matrix")
```
"""
function upset_matrix!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes
    return _upset_panel_impl(
        :plotato_add_upset_matrix,
        ax,
        set_names,
        masks_or_sets;
        sort_by = sort_by,
        min_count = min_count,
        max_intersections = max_intersections,
        show_counts = show_counts,
    )
end

"""
    upset_set_sizes!(ax::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Axes

Plot the horizontal per-set total size bar panel of an UpSet diagram on `ax`,
aligned row-for-row with [`upset_matrix!`](@ref).

# Arguments
- `ax::Axes`: Target subplot axes for the set-sizes panel.
- `set_names::AbstractVector{<:AbstractString}`: Ordered set labels (at most 64 sets).
- `masks_or_sets::AbstractVector`: Vector of per-item integer bitmasks or per-set member collections.

# Keywords
- `sort_by::Union{AbstractString, Symbol} = "frequency"`: Intersection sorting rule kept consistent across panels.
- `min_count::Integer = 1`: Minimum intersection count threshold.
- `max_intersections::Integer = 0`: Maximum intersections included (`0` shows all).
- `show_counts::Bool = true`: Annotate total set cardinalities beside each bar.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(3.6, 2.8))
names = ["RNA-seq", "ATAC-seq", "ChIP-seq"]
sets = [["TP53", "MYC", "EGFR", "CDK2"], ["TP53", "MYC", "SOX2"], ["TP53", "SOX2", "BRCA1"]]
upset_set_sizes!(ax, names, sets; show_counts=true)
format!(ax; title="Assay Set Sizes")
```
"""
function upset_set_sizes!(
    ax::Axes,
    set_names::AbstractVector{<:AbstractString},
    masks_or_sets::AbstractVector;
    sort_by::Union{AbstractString, Symbol} = "frequency",
    min_count::Integer = 1,
    max_intersections::Integer = 0,
    show_counts::Bool = true,
)::Axes
    return _upset_panel_impl(
        :plotato_add_upset_set_sizes,
        ax,
        set_names,
        masks_or_sets;
        sort_by = sort_by,
        min_count = min_count,
        max_intersections = max_intersections,
        show_counts = show_counts,
    )
end

"""
    upset!(ax_bars::Axes, ax_matrix::Axes, ax_set_sizes::Axes, set_names, masks_or_sets; sort_by="frequency", min_count=1, max_intersections=0, show_counts=true) -> Tuple{Axes, Axes, Axes}

Populate all three synchronized UpSet diagram panels (intersection cardinality
bars, connected dot membership matrix, and horizontal per-set totals) across
three subplot axes belonging to the same [`Figure`](@ref).

# Arguments
- `ax_bars::Axes`: Top-right axes for intersection size bars.
- `ax_matrix::Axes`: Bottom-right axes for the set-membership dot matrix.
- `ax_set_sizes::Axes`: Bottom-left axes for per-set total size bars.
- `set_names::AbstractVector{<:AbstractString}`: Ordered set labels (at most 64 sets).
- `masks_or_sets::AbstractVector`: Per-item integer bitmasks or vector of per-set member collections.

# Keywords
- `sort_by::Union{AbstractString, Symbol} = "frequency"`: Intersection ordering (`"frequency"`, `"degree"`, `"degree_desc"`).
- `min_count::Integer = 1`: Drop intersections with fewer than `min_count` items.
- `max_intersections::Integer = 0`: Cap displayed intersection columns (`0` shows all).
- `show_counts::Bool = true`: Display numeric count labels on bars.

# Returns
- `Tuple{Axes, Axes, Axes}`: `(ax_bars, ax_matrix, ax_set_sizes)`.

# Examples
```julia
using Plotato

fig, axs = subplots(2, 2; figsize=(7.6, 5.2))
assays = ["RNA-seq", "ATAC-seq", "ChIP-seq", "CRISPR"]
hits = [
    ["TP53", "BRCA1", "MYC", "EGFR", "CDK2"],
    ["TP53", "MYC", "SOX2", "EGFR"],
    ["TP53", "MYC", "SOX2", "BRCA1"],
    ["TP53", "MYC", "CDK2", "RB1"],
]
upset!(axs[1, 2], axs[2, 2], axs[2, 1], assays, hits; sort_by="frequency", show_counts=true)
suptitle!(fig, "Multi-Omics Target Intersection (UpSet)")
```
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

Plot a genomic exon-intron transcript structure and Sashimi splice-junction
track with optional RNA-seq read coverage wiggle on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `name::AbstractString`: Gene or transcript label.
- `exons::AbstractVector`: Vector of `(start, end)` / `(start, end, kind)` tuples or NamedTuples/Dicts with `:start`, `:end`, and optional `:kind` (`"cds"` or `"utr"`).

# Keywords
- `strand::Union{AbstractString, Symbol} = "+"`: Transcription strand direction (`"+"` or `"-"`).
- `coverage`: Optional coverage track dictionary or NamedTuple (`positions`, `values`; default `nothing`).
- `junctions::Union{Nothing, AbstractVector} = nothing`: Optional vector of splice junction arcs (`start`, `end`, `reads`).
- `exon_color::Union{Nothing, AbstractString} = nothing`: Coding exon block fill color.
- `utr_color::Union{Nothing, AbstractString} = nothing`: Untranslated region (UTR) exon color.
- `intron_color::Union{Nothing, AbstractString} = nothing`: Intron backbone and directional chevron color.
- `coverage_color::Union{Nothing, AbstractString} = nothing`: RNA-seq coverage fill color.
- `junction_color::Union{Nothing, AbstractString} = nothing`: Splice-junction arc stroke color.
- `min_junction_reads::Integer = 1`: Minimum supporting read count required to display a splice junction arc.
- `show_junction_labels::Bool = true`: Annotate read counts on splice-junction arcs.
- `show_gene_name::Bool = true`: Display `name` alongside the transcript track.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.8, 3.0))
exons = [(1000, 1250, "utr"), (1250, 1650, "cds"), (2300, 2850, "cds"), (3600, 4100, "cds"), (4100, 4450, "utr")]
juncs = [(start=1650, var"end"=2300, reads=48), (start=2850, var"end"=3600, reads=42), (start=1650, var"end"=3600, reads=11)]
gene_track!(ax, "TP53-201", exons; strand="+", junctions=juncs, min_junction_reads=5)
format!(ax; title="Alternative Exon Skipping (Sashimi)", xlabel="Genomic coordinate (bp)")
```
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

Plot an oncology RECIST best tumor-size change waterfall chart on `ax` with
progressive-disease (`+20%`) and partial-response (`-30%`) threshold lines.

# Arguments
- `ax::Axes`: Target subplot axes.
- `patient_ids::AbstractVector{<:AbstractString}`: Patient identifiers matching `length(change_pct)`.
- `change_pct::AbstractVector{<:Real}`: Best percentage change in target lesion sum of diameters.

# Keywords
- `responses::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional RECIST categories (`"CR"`, `"PR"`, `"SD"`, `"PD"`) overriding threshold-derived colors.
- `sort_descending::Bool = true`: Sort bars from highest increase to deepest shrinkage when `true`.
- `pd_threshold::Real = 20.0`: Progressive disease reference threshold (%).
- `pr_threshold::Real = -30.0`: Partial response reference threshold (%).
- `show_thresholds::Bool = true`: Draw dashed horizontal RECIST threshold lines.
- `show_legend::Bool = true`: Display response category legend.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.4, 3.8))
pids = ["PT01", "PT02", "PT03", "PT04", "PT05", "PT06", "PT07", "PT08"]
chg = [34.0, 22.0, 8.0, -12.0, -28.0, -45.0, -68.0, -92.0]
waterfall!(ax, pids, chg; sort_descending=true, show_thresholds=true, show_legend=true)
format!(ax; title="Phase II Best Target Lesion Response", xlabel="Patient", ylabel="Change from baseline (%)")
```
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

Plot a clinical trial swimmer-lane timeline displaying per-patient treatment
durations, ongoing response arrows, and overlaid clinical milestone events.

# Arguments
- `ax::Axes`: Target subplot axes.
- `patients::AbstractVector`: Vector of NamedTuples/Dicts with `:patient_id`, `:duration`, and optional `:start_time`, `:cohort`, `:ongoing`, and `:events` (`[(time=..., kind=..., label=...), ...]`).

# Keywords
- `sort_by_duration::Bool = true`: Order patient lanes by descending treatment duration.
- `bar_height::Real = 0.68`: Vertical thickness of each swimmer lane in row units.
- `show_patient_labels::Bool = true`: Display patient IDs on the Y axis.
- `show_legend::Bool = true`: Display cohort and event-marker legend.
- `time_unit::AbstractString = "months"`: Time unit suffix for the horizontal axis label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.6, 3.8))
patients = [
    (patient_id="P01", duration=18.5, cohort="Arm A", ongoing=true, events=[(time=4.0, kind="PR"), (time=10.5, kind="CR")]),
    (patient_id="P02", duration=13.0, cohort="Arm A", ongoing=false, events=[(time=3.5, kind="PR"), (time=12.0, kind="PD")]),
    (patient_id="P03", duration=9.5, cohort="Arm B", ongoing=true, events=[(time=5.0, kind="SD")]),
]
swimmer!(ax, patients; sort_by_duration=true, time_unit="months")
format!(ax; title="Oncology Duration of Response")
```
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

Plot a genomic OncoPrint somatic alteration matrix on `ax` with mutual-exclusivity
sample sorting (MEMo), gene alteration frequency percentages, and multi-hit
layered glyph encoding.

# Arguments
- `ax::Axes`: Target subplot axes.
- `gene_names::AbstractVector{<:AbstractString}`: Gene symbols along rows.
- `sample_names::AbstractVector{<:AbstractString}`: Tumor sample identifiers along columns.
- `alterations::AbstractArray`: 2D `(n_genes, n_samples)` matrix or nested row vector where each cell is an alteration string (e.g. `"missense"`, `"amp"`, `""`) or vector of strings (`["truncating", "del"]`).

# Keywords
- `sort_genes_by_freq::Bool = true`: Sort genes top-to-bottom by alteration frequency.
- `sort_samples_memo::Bool = true`: Order samples left-to-right via mutual-exclusivity (MEMo) waterfall sorting.
- `show_frequency_labels::Bool = true`: Display per-gene alteration percentages beside rows.
- `show_sample_labels::Bool = false`: Draw sample IDs along the horizontal axis.
- `show_legend::Bool = true`: Display alteration type color/glyph legend.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.8, 3.6))
genes = ["TP53", "KRAS", "PIK3CA"]
samples = ["S1", "S2", "S3", "S4", "S5", "S6"]
alts = [
    ["missense", "truncating", "missense", "", "missense", ""],
    ["", "missense", "amp", "missense", "", ""],
    ["", "", "", "missense", "amp", ""],
]
oncoprint!(ax, genes, samples, alts; show_sample_labels=true)
format!(ax; title="Cohort Driver Alteration Landscape")
```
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

Plot a protein backbone Ramachandran `(phi, psi)` dihedral torsion-angle diagram
on `ax` with favored/allowed secondary-structure contours and automatic
stereochemical outlier highlighting.

# Arguments
- `ax::Axes`: Target subplot axes.
- `phi::AbstractVector{<:Real}`: Backbone `phi` torsion angles in degrees (`[-180, 180]`).
- `psi::AbstractVector{<:Real}`: Backbone `psi` torsion angles in degrees matching `length(phi)`.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional residue names (e.g. `"Ala42"`) used to annotate outliers.
- `show_crosshairs::Bool = true`: Draw dashed axes crosshairs at `(0, 0)`.
- `show_region_labels::Bool = true`: Label alpha-helix, beta-sheet, and left-handed helix favored regions.
- `label_outliers::Bool = true`: Annotate residues falling outside allowed conformations.
- `show_legend::Bool = true`: Display conformation class legend.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.8))
phi = [-62.0, -58.0, -65.0, -125.0, -135.0, -118.0, 58.0, 95.0]
psi = [-44.0, -41.0, -47.0, 132.0, 145.0, 128.0, 42.0, -120.0]
res = ["Ala12", "Leu13", "Val14", "Ile31", "Phe32", "Tyr33", "Gly55", "Asp78"]
ramachandran!(ax, phi, psi; labels=res, label_outliers=true)
format!(ax; title="Cryo-EM Structure Validation", xlabel="Phi (deg)", ylabel="Psi (deg)")
```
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

Plot a circular Circos genomic ideogram with optional concentric radial data
tracks and quadratic Bezier synteny or structural-variant ribbons on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `chromosomes::AbstractVector`: Vector of `(name, length)` tuples or NamedTuples/Dicts with `:name`, `:length`, and optional `:color`, `:bands`.

# Keywords
- `tracks::Union{Nothing, AbstractVector} = nothing`: Optional vector of radial track specs (`kind`, `chrom_idx`, `positions`, `values`).
- `ribbons::Union{Nothing, AbstractVector} = nothing`: Optional vector of synteny links (`src_chrom`, `src_start`, `src_end`, `dst_chrom`, `dst_start`, `dst_end`).
- `gap_deg::Real = 2.5`: Angular gap between adjacent chromosome ideograms in degrees.
- `start_angle_deg::Real = 90.0`: Starting compass angle of the first chromosome in degrees (`90.0` = top).
- `show_ticks::Bool = true`: Draw genomic coordinate ticks around the outer ideogram ring.
- `show_labels::Bool = true`: Display chromosome labels around the ideogram perimeter.
- `ribbon_alpha::Real = 0.45`: Opacity of interior synteny ribbons in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 5.4))
chroms = [("chr1", 249.0), ("chr2", 242.0), ("chr3", 198.0), ("chr4", 190.0)]
ribbons = [(src_chrom="chr1", src_start=40.0, src_end=75.0, dst_chrom="chr3", dst_start=60.0, dst_end=95.0)]
circos!(ax, chroms; ribbons=ribbons, gap_deg=3.0, ribbon_alpha=0.55)
format!(ax; title="Syntenic Rearrangement Map")
```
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

"""
    circos_ideogram!(ax::Axes, chromosomes; tracks=nothing, ribbons=nothing, gap_deg=2.5, start_angle_deg=90.0, show_ticks=true, show_labels=true, ribbon_alpha=0.45) -> Axes

Alias for [`circos!`](@ref) rendering a circular Circos chromosome ideogram with
optional concentric tracks and synteny ribbons on `ax`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `chromosomes::AbstractVector`: Vector of `(name, length)` tuples or NamedTuples/Dicts defining each ideogram arc.

# Keywords
- `tracks::Union{Nothing, AbstractVector} = nothing`: Optional radial data tracks.
- `ribbons::Union{Nothing, AbstractVector} = nothing`: Optional cross-chromosome synteny ribbons.
- `gap_deg::Real = 2.5`: Angular spacing between chromosomes in degrees.
- `start_angle_deg::Real = 90.0`: Starting angle of the first chromosome in degrees.
- `show_ticks::Bool = true`: Show coordinate tick marks along the outer ring.
- `show_labels::Bool = true`: Show chromosome labels around the ideogram.
- `ribbon_alpha::Real = 0.45`: Opacity of interior ribbons in `[0.0, 1.0]`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 5.4))
chroms = [("chr1", 249.0), ("chr2", 242.0), ("chr3", 198.0)]
ribbons = [(src_chrom="chr1", src_start=20.0, src_end=55.0, dst_chrom="chr2", dst_start=110.0, dst_end=145.0)]
circos_ideogram!(ax, chroms; ribbons=ribbons, gap_deg=3.5)
format!(ax; title="Chromosomal Translocation Ideogram")
```
"""
function circos_ideogram!(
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
    return circos!(
        ax,
        chromosomes;
        tracks = tracks,
        ribbons = ribbons,
        gap_deg = gap_deg,
        start_angle_deg = start_angle_deg,
        show_ticks = show_ticks,
        show_labels = show_labels,
        ribbon_alpha = ribbon_alpha,
    )
end

"""
    cytometry_gate!(ax::Axes, x, y, gate_x, gate_y; gate_name=nothing, plot_mode="scatter", x_logicle=false, y_logicle=false, transform_gate_vertices=false, show_counts=false, show_legend=true, gate_color=nothing) -> Axes
    cytometry_gate!(ax::Axes, x, y, gate_polygon; ...) -> Axes

Plot flow or mass cytometry single-cell events `(x, y)` overlaid with a closed
polygon gate, automatic point-in-polygon event classification, gated population
percentage badge, and optional biexponential Logicle transforms.

# Arguments
- `ax::Axes`: Target subplot axes.
- `x::AbstractVector{<:Real}`: First fluorescence or scatter channel measurements (e.g. CD4-FITC).
- `y::AbstractVector{<:Real}`: Second channel measurements matching `length(x)` (e.g. CD8-PE).
- `gate_x::AbstractVector{<:Real}`: Polygon gate X vertices (or pass a 2-column `gate_polygon` matrix/vector).
- `gate_y::AbstractVector{<:Real}`: Polygon gate Y vertices matching `length(gate_x)`.

# Keywords
- `gate_name::Union{Nothing, AbstractString} = nothing`: Label for the gated population badge (e.g. `"CD4+ T cells"`).
- `plot_mode::Union{AbstractString, Symbol} = "scatter"`: Event rendering mode (`"scatter"`, `"density"`, `"contour"`).
- `x_logicle::Bool = false`: Apply Parks-Moore-Roederer biexponential Logicle transform to `x`.
- `y_logicle::Bool = false`: Apply biexponential Logicle transform to `y`.
- `transform_gate_vertices::Bool = false`: Apply the same Logicle transform to `(gate_x, gate_y)` vertices.
- `show_counts::Bool = false`: Include raw gated event counts alongside the percentage badge.
- `show_legend::Bool = true`: Display gated vs ungated population legend.
- `gate_color::Union{Nothing, AbstractString} = nothing`: Polygon outline color override.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 4.4))
cd4 = vcat([1.2 + 0.3 * sin(i) for i in 1:60], [3.6 + 0.35 * cos(i) for i in 1:60])
cd8 = vcat([3.4 + 0.3 * cos(i) for i in 1:60], [1.1 + 0.25 * sin(i) for i in 1:60])
gx = [2.6, 4.4, 4.4, 2.6]
gy = [0.4, 0.4, 2.0, 2.0]
cytometry_gate!(ax, cd4, cd8, gx, gy; gate_name="CD4+CD8-", show_counts=true, gate_color="#c0392b")
format!(ax; title="T-Cell Lymphocyte Gating", xlabel="CD4-FITC (log10)", ylabel="CD8-PE (log10)")
```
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
