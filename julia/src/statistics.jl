"""
    beeswarm!(ax::Axes, groups; labels=nothing, max_width=0.72, marker_size=22.0, horizontal=false) -> Axes

Add a deterministic collision-avoiding beeswarm plot on `ax` displaying every
individual observation in each group without point overlap.

# Arguments
- `ax::Axes`: Target subplot axes.
- `groups::AbstractVector{<:AbstractVector{<:Real}}`: Vector of numeric sample vectors, one per group.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional group tick labels matching `length(groups)`.
- `max_width::Real = 0.72`: Maximum swarm lateral spread in category units.
- `marker_size::Real = 22.0`: Point marker area in `pt^2`.
- `horizontal::Bool = false`: Draw horizontal swarms along the Y category axis when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.6))
ctrl = [11.2, 11.8, 12.1, 12.4, 12.6, 13.0, 11.5, 12.2, 12.8, 11.9]
low_dose = [13.5, 14.1, 14.4, 14.8, 15.0, 13.9, 14.2, 14.6, 15.3, 14.0]
high_dose = [16.2, 16.8, 17.4, 17.9, 18.1, 16.6, 17.1, 17.5, 18.4, 17.0]
beeswarm!(ax, [ctrl, low_dose, high_dose]; labels=["Control", "5 mg", "20 mg"], marker_size=26.0)
format!(ax; title="Cytokine Response by Dose", xlabel="Treatment", ylabel="IFN-gamma (pg/mL)")
```
"""
function beeswarm!(
    ax::Axes,
    groups::AbstractVector{<:AbstractVector{<:Real}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    max_width::Real = 0.72,
    marker_size::Real = 22.0,
    horizontal::Bool = false,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[Csize_t(length(g)) for g in groups]
    flat = Float64[]
    sizehint!(flat, sum(length, groups; init = 0))
    for g in groups
        append!(flat, Float64.(g))
    end
    fig = ax.fig
    horiz_flag = Int32(horizontal ? 1 : 0)
    rc = if labels === nothing
        GC.@preserve fig flat lens ccall(
            _sym(:plotato_add_beeswarm),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Csize_t}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Int32),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Ptr{Cstring}(C_NULL),
            Csize_t(n_groups),
            Float64(max_width),
            Float64(marker_size),
            horiz_flag,
        )
    else
        lbl_vec = String[String(s) for s in labels]
        GC.@preserve fig flat lens lbl_vec ccall(
            _sym(:plotato_add_beeswarm),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Csize_t}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Int32),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            lbl_vec,
            Csize_t(n_groups),
            Float64(max_width),
            Float64(marker_size),
            horiz_flag,
        )
    end
    _check_rc(rc)
    return ax
end

function _call_grouped_dist!(
    sym_name::Symbol,
    ax::Axes,
    categories::AbstractVector{<:AbstractString},
    hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}},
    hue_labels::Union{Nothing, AbstractVector{<:AbstractString}},
    group_width::Real,
    horizontal::Bool,
)::Axes
    n_cats = length(categories)
    n_hues = length(hue_groups)
    if hue_labels !== nothing && length(hue_labels) != n_hues
        throw(DimensionMismatch("hue_labels length ($(length(hue_labels))) != number of hues ($n_hues)"))
    end
    for (h_idx, row) in enumerate(hue_groups)
        length(row) == n_cats ||
            throw(DimensionMismatch("hue_groups[$h_idx] length ($(length(row))) != number of categories ($n_cats)"))
    end

    lens = Csize_t[]
    sizehint!(lens, n_hues * n_cats)
    flat = Float64[]
    for row in hue_groups
        for cell in row
            push!(lens, Csize_t(length(cell)))
            append!(flat, Float64.(cell))
        end
    end
    cat_vec = String[String(s) for s in categories]
    fig = ax.fig
    horiz_flag = Int32(horizontal ? 1 : 0)
    rc = if hue_labels === nothing
        GC.@preserve fig cat_vec flat lens ccall(
            _sym(sym_name),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{Cstring}, Csize_t, Ptr{Cdouble}, Ptr{Csize_t}, Cdouble, Int32),
            fig,
            ax.index,
            isempty(cat_vec) ? Ptr{Cstring}(C_NULL) : cat_vec,
            Csize_t(n_cats),
            Ptr{Cstring}(C_NULL),
            Csize_t(n_hues),
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Float64(group_width),
            horiz_flag,
        )
    else
        hue_vec = String[String(s) for s in hue_labels]
        GC.@preserve fig cat_vec hue_vec flat lens ccall(
            _sym(sym_name),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cstring}, Csize_t, Ptr{Cstring}, Csize_t, Ptr{Cdouble}, Ptr{Csize_t}, Cdouble, Int32),
            fig,
            ax.index,
            isempty(cat_vec) ? Ptr{Cstring}(C_NULL) : cat_vec,
            Csize_t(n_cats),
            isempty(hue_vec) ? Ptr{Cstring}(C_NULL) : hue_vec,
            Csize_t(n_hues),
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Float64(group_width),
            horiz_flag,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    grouped_boxplot!(ax::Axes, categories, hue_groups; hue_labels=nothing, group_width=0.78, horizontal=false) -> Axes

Add a dodged multi-hue grouped boxplot to `ax`. `hue_groups[h][c]` holds the
numeric observations for hue level `h` within category `c`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `categories::AbstractVector{<:AbstractString}`: Primary category axis labels.
- `hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}}`: Nested vector of sample vectors indexed as `hue_groups[hue][category]`.

# Keywords
- `hue_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Legend labels for each hue level matching `length(hue_groups)`.
- `group_width::Real = 0.78`: Total horizontal span occupied by each dodged category cluster.
- `horizontal::Bool = false`: Orient boxes horizontally when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.6))
sites = ["Alpine", "Boreal", "Temperate"]
wt = [[4.1, 4.5, 4.8, 5.2, 5.6], [6.2, 6.7, 7.0, 7.4, 7.8], [8.1, 8.6, 9.0, 9.4, 9.8]]
mut = [[3.4, 3.8, 4.0, 4.3, 4.6], [5.1, 5.5, 5.9, 6.2, 6.6], [6.8, 7.3, 7.6, 8.0, 8.5]]
grouped_boxplot!(ax, sites, [wt, mut]; hue_labels=["Wild-type", "Knockout"])
format!(ax; title="Soil Respiration by Biome", xlabel="Biome", ylabel="Flux (umol/m^2/s)")
legend!(ax; loc="upper left")
```
"""
function grouped_boxplot!(
    ax::Axes,
    categories::AbstractVector{<:AbstractString},
    hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}};
    hue_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    group_width::Real = 0.78,
    horizontal::Bool = false,
)::Axes
    return _call_grouped_dist!(
        :plotato_add_grouped_boxplot,
        ax,
        categories,
        hue_groups,
        hue_labels,
        group_width,
        horizontal,
    )
end

"""
    grouped_violin!(ax::Axes, categories, hue_groups; hue_labels=nothing, group_width=0.80, horizontal=false) -> Axes

Add a dodged multi-hue grouped violin plot to `ax`. `hue_groups[h][c]` holds
the numeric observations for hue level `h` within category `c`.

# Arguments
- `ax::Axes`: Target subplot axes.
- `categories::AbstractVector{<:AbstractString}`: Primary category axis labels.
- `hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}}`: Nested vector of sample vectors indexed as `hue_groups[hue][category]`.

# Keywords
- `hue_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Legend labels for each hue level matching `length(hue_groups)`.
- `group_width::Real = 0.80`: Total span allocated to each category group of violins.
- `horizontal::Bool = false`: Orient violins horizontally when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 3.6))
tissues = ["Liver", "Kidney", "Cortex"]
ctrl = [[2.1, 2.4, 2.7, 2.9, 3.2, 3.5], [1.8, 2.0, 2.3, 2.6, 2.9, 3.1], [3.5, 3.8, 4.1, 4.4, 4.6, 4.9]]
drug = [[3.4, 3.8, 4.1, 4.5, 4.8, 5.2], [2.5, 2.8, 3.1, 3.4, 3.7, 4.0], [3.7, 4.0, 4.3, 4.5, 4.8, 5.0]]
grouped_violin!(ax, tissues, [ctrl, drug]; hue_labels=["Vehicle", "Treated"])
format!(ax; title="Transcript Expression", xlabel="Tissue", ylabel="log2(TPM + 1)")
legend!(ax; loc="upper left")
```
"""
function grouped_violin!(
    ax::Axes,
    categories::AbstractVector{<:AbstractString},
    hue_groups::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}};
    hue_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    group_width::Real = 0.80,
    horizontal::Bool = false,
)::Axes
    return _call_grouped_dist!(
        :plotato_add_grouped_violin,
        ax,
        categories,
        hue_groups,
        hue_labels,
        group_width,
        horizontal,
    )
end

"""
    raincloud!(ax::Axes, groups; labels=nothing, horizontal=true, width=0.38, show_box=true, show_means=false, show_rain=true) -> Axes

Add a publication-grade raincloud plot combining a half-KDE density cloud,
compact quartile box summary, and deterministic beeswarm raw-data points.

# Arguments
- `ax::Axes`: Target subplot axes.
- `groups::AbstractVector{<:AbstractVector{<:Real}}`: Vector of numeric sample vectors, one per condition.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional condition labels matching `length(groups)`.
- `horizontal::Bool = true`: Draw horizontal rainclouds (`true`) or vertical orientation (`false`).
- `width::Real = 0.38`: Half-density cloud amplitude in category units.
- `show_box::Bool = true`: Overlay a compact interquartile range box and median bar.
- `show_means::Bool = false`: Draw group mean diamonds when `true`.
- `show_rain::Bool = true`: Draw individual observations underneath the density cloud.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
g1 = [210.0 + 18.0 * sin(i) + 6.0 * cos(2.3 * i) for i in 1:35]
g2 = [245.0 + 22.0 * sin(i + 0.5) + 8.0 * cos(1.7 * i) for i in 1:35]
g3 = [192.0 + 14.0 * sin(i + 1.1) + 5.0 * cos(2.1 * i) for i in 1:35]
raincloud!(ax, [g1, g2, g3]; labels=["Baseline", "Sleep Deprived", "Caffeine"], show_means=true)
format!(ax; title="Visual Reaction Time", xlabel="Reaction time (ms)", ylabel="Condition")
```
"""
function raincloud!(
    ax::Axes,
    groups::AbstractVector{<:AbstractVector{<:Real}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    horizontal::Bool = true,
    width::Real = 0.38,
    show_box::Bool = true,
    show_means::Bool = false,
    show_rain::Bool = true,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[Csize_t(length(g)) for g in groups]
    flat = Float64[]
    sizehint!(flat, sum(length, groups; init = 0))
    for g in groups
        append!(flat, Float64.(g))
    end
    fig = ax.fig
    horiz_flag = Int32(horizontal ? 1 : 0)
    box_flag = Int32(show_box ? 1 : 0)
    means_flag = Int32(show_means ? 1 : 0)
    rain_flag = Int32(show_rain ? 1 : 0)
    rc = if labels === nothing
        GC.@preserve fig flat lens ccall(
            _sym(:plotato_add_raincloud),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Cdouble,
                Int32,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Ptr{Cstring}(C_NULL),
            Csize_t(n_groups),
            horiz_flag,
            Float64(width),
            box_flag,
            means_flag,
            rain_flag,
        )
    else
        lbl_vec = String[String(s) for s in labels]
        GC.@preserve fig flat lens lbl_vec ccall(
            _sym(:plotato_add_raincloud),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Int32,
                Cdouble,
                Int32,
                Int32,
                Int32,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            lbl_vec,
            Csize_t(n_groups),
            horiz_flag,
            Float64(width),
            box_flag,
            means_flag,
            rain_flag,
        )
    end
    _check_rc(rc)
    return ax
end

"""
    ridgeline!(ax::Axes, groups; labels=nothing, overlap=1.5, bandwidth=nothing, show_medians=false, cmap=nothing) -> Axes

Add a stacked overlapping kernel-density ridgeline (joy) plot to `ax` for
comparing distribution shifts across ordered groups or time slices.

# Arguments
- `ax::Axes`: Target subplot axes.
- `groups::AbstractVector{<:AbstractVector{<:Real}}`: Vector of numeric sample vectors, ordered bottom-to-top.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional row labels matching `length(groups)`.
- `overlap::Real = 1.5`: Vertical ridge height multiplier controlling overlap between adjacent densities.
- `bandwidth::Union{Nothing, Real} = nothing`: Fixed Gaussian KDE bandwidth (`nothing` uses Silverman's rule).
- `show_medians::Bool = false`: Mark each distribution's median with a vertical tick when `true`.
- `cmap::Union{Nothing, AbstractString} = nothing`: Colormap name shading ridges across groups.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.0, 4.2))
months = ["Jan", "Apr", "Jul", "Oct"]
means = [2.5, 11.4, 23.2, 12.8]
temps = [[m + 3.5 * sin(0.6 * i) + 1.4 * cos(1.7 * i) for i in 1:45] for m in means]
ridgeline!(ax, temps; labels=months, overlap=1.6, show_medians=true, cmap="plasma")
format!(ax; title="Seasonal Daily Temperature", xlabel="Temperature (deg C)", ylabel="Month")
```
"""
function ridgeline!(
    ax::Axes,
    groups::AbstractVector{<:AbstractVector{<:Real}};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    overlap::Real = 1.5,
    bandwidth::Union{Nothing, Real} = nothing,
    show_medians::Bool = false,
    cmap::Union{Nothing, AbstractString} = nothing,
)::Axes
    n_groups = length(groups)
    if labels !== nothing && length(labels) != n_groups
        throw(DimensionMismatch("labels length ($(length(labels))) != number of groups ($n_groups)"))
    end
    lens = Csize_t[Csize_t(length(g)) for g in groups]
    flat = Float64[]
    sizehint!(flat, sum(length, groups; init = 0))
    for g in groups
        append!(flat, Float64.(g))
    end
    bw_val = bandwidth === nothing ? 0.0 : Float64(bandwidth)
    med_flag = Int32(show_medians ? 1 : 0)
    fig = ax.fig
    rc = if labels === nothing
        GC.@preserve fig flat lens ccall(
            _sym(:plotato_add_ridgeline),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Cdouble,
                Cdouble,
                Int32,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            Ptr{Cstring}(C_NULL),
            Csize_t(n_groups),
            Float64(overlap),
            bw_val,
            med_flag,
            _opt_cstr(cmap),
        )
    else
        lbl_vec = String[String(s) for s in labels]
        GC.@preserve fig flat lens lbl_vec ccall(
            _sym(:plotato_add_ridgeline),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cdouble},
                Ptr{Csize_t},
                Ptr{Cstring},
                Csize_t,
                Cdouble,
                Cdouble,
                Int32,
                Cstring,
            ),
            fig,
            ax.index,
            isempty(flat) ? C_NULL : flat,
            isempty(lens) ? C_NULL : lens,
            lbl_vec,
            Csize_t(n_groups),
            Float64(overlap),
            bw_val,
            med_flag,
            _opt_cstr(cmap),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    volcano!(ax::Axes, log2fc, pvalues; labels=nothing, fc_thresh=1.0, p_thresh=0.05, top_n_labels=10) -> Axes

Add a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`) on
`ax` with significance threshold guides, color-coded up/down-regulated hits,
and automatic top-hit gene labeling.

# Arguments
- `ax::Axes`: Target subplot axes.
- `log2fc::AbstractVector{<:Real}`: Log2 fold-change values for each feature/gene.
- `pvalues::AbstractVector{<:Real}`: Statistical p-values (or adjusted q-values) matching `length(log2fc)`.

# Keywords
- `labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing`: Optional feature names for annotating top significant hits.
- `fc_thresh::Real = 1.0`: Symmetric `|log2fc|` fold-change significance threshold.
- `p_thresh::Real = 0.05`: P-value significance threshold.
- `top_n_labels::Integer = 10`: Maximum number of top-ranked significant points to label.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 4.2))
lfc = [-3.1, -2.4, -1.7, -0.4, 0.1, 0.3, 1.5, 2.2, 2.9, 3.6]
pvals = [1e-8, 3e-6, 4e-4, 0.42, 0.81, 0.29, 8e-4, 2e-6, 5e-8, 1e-10]
genes = ["TP53", "BRCA1", "CDKN1A", "ACTB", "GAPDH", "TUBB", "CCND1", "MYC", "EGFR", "VEGFA"]
volcano!(ax, lfc, pvals; labels=genes, fc_thresh=1.0, p_thresh=0.01, top_n_labels=6)
format!(ax; title="RNA-seq Differential Expression", xlabel="log2(fold change)", ylabel="-log10(p-value)")
```
"""
function volcano!(
    ax::Axes,
    log2fc::AbstractVector{<:Real},
    pvalues::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    fc_thresh::Real = 1.0,
    p_thresh::Real = 0.05,
    top_n_labels::Integer = 10,
)::Axes
    length(log2fc) == length(pvalues) ||
        throw(DimensionMismatch("log2fc length ($(length(log2fc))) != pvalues length ($(length(pvalues)))"))
    if labels !== nothing && length(labels) != length(log2fc)
        throw(DimensionMismatch("labels length ($(length(labels))) != log2fc length ($(length(log2fc)))"))
    end
    top_n_labels >= 0 || throw(ArgumentError("top_n_labels must be >= 0, got $top_n_labels"))
    fcv = collect(Float64, log2fc)
    pv = collect(Float64, pvalues)
    fig = ax.fig
    rc = if labels === nothing
        GC.@preserve fig fcv pv ccall(
            _sym(:plotato_add_volcano),
            Int32,
            (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Csize_t),
            fig,
            ax.index,
            isempty(fcv) ? C_NULL : fcv,
            isempty(pv) ? C_NULL : pv,
            Ptr{Cstring}(C_NULL),
            Csize_t(length(fcv)),
            Float64(fc_thresh),
            Float64(p_thresh),
            Csize_t(top_n_labels),
        )
    else
        lbls = String[String(s) for s in labels]
        GC.@preserve fig fcv pv lbls begin
            ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbls]
            GC.@preserve ptrs ccall(
                _sym(:plotato_add_volcano),
                Int32,
                (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cstring}, Csize_t, Cdouble, Cdouble, Csize_t),
                fig,
                ax.index,
                isempty(fcv) ? C_NULL : fcv,
                isempty(pv) ? C_NULL : pv,
                isempty(ptrs) ? Ptr{Cstring}(C_NULL) : ptrs,
                Csize_t(length(fcv)),
                Float64(fc_thresh),
                Float64(p_thresh),
                Csize_t(top_n_labels),
            )
        end
    end
    _check_rc(rc)
    return ax
end

"""
    forest!(ax::Axes, labels, estimates, ci_low, ci_high; weights=nothing, null_value=0.0, show_pooled=false) -> Axes

Add a meta-analysis or regression effect-size forest plot displaying point
estimates, confidence intervals, study-weight markers, a null reference line,
and an optional pooled summary diamond.

# Arguments
- `ax::Axes`: Target subplot axes.
- `labels::AbstractVector{<:AbstractString}`: Study or covariate names displayed along the Y axis.
- `estimates::AbstractVector{<:Real}`: Point effect estimates matching `length(labels)`.
- `ci_low::AbstractVector{<:Real}`: Lower confidence interval bounds matching `length(labels)`.
- `ci_high::AbstractVector{<:Real}`: Upper confidence interval bounds matching `length(labels)`.

# Keywords
- `weights::Union{Nothing, AbstractVector{<:Real}} = nothing`: Optional inverse-variance study weights scaling marker sizes and pooled estimates.
- `null_value::Real = 0.0`: Vertical null-effect reference line (e.g. `0.0` for log odds ratio, `1.0` for odds ratio).
- `show_pooled::Bool = false`: Draw a pooled summary diamond at the bottom when `true`.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(6.2, 3.8))
studies = ["Cohort A (2021)", "Cohort B (2022)", "Cohort C (2023)", "Cohort D (2024)"]
est = [-0.42, -0.28, -0.51, -0.35]
lo = [-0.68, -0.55, -0.79, -0.58]
hi = [-0.16, -0.01, -0.23, -0.12]
forest!(ax, studies, est, lo, hi; weights=[18.0, 14.0, 16.0, 24.0], null_value=0.0, show_pooled=true)
format!(ax; title="Random-Effects Meta-Analysis", xlabel="Log hazard ratio", ylabel="Study")
```
"""
function forest!(
    ax::Axes,
    labels::AbstractVector{<:AbstractString},
    estimates::AbstractVector{<:Real},
    ci_low::AbstractVector{<:Real},
    ci_high::AbstractVector{<:Real};
    weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
    null_value::Real = 0.0,
    show_pooled::Bool = false,
)::Axes
    n = length(estimates)
    (length(labels) == n && length(ci_low) == n && length(ci_high) == n) ||
        throw(DimensionMismatch("labels, estimates, ci_low, and ci_high must have equal lengths"))
    if weights !== nothing && length(weights) != n
        throw(DimensionMismatch("weights length ($(length(weights))) != estimates length ($n)"))
    end
    lbls = String[String(s) for s in labels]
    estv = collect(Float64, estimates)
    lov = collect(Float64, ci_low)
    hiv = collect(Float64, ci_high)
    wtv = weights === nothing ? Float64[] : collect(Float64, weights)
    fig = ax.fig
    rc = GC.@preserve fig lbls estv lov hiv wtv begin
        ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in lbls]
        GC.@preserve ptrs ccall(
            _sym(:plotato_add_forest),
            Int32,
            (
                Ptr{Cvoid},
                UInt32,
                Ptr{Cstring},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Csize_t,
                Cdouble,
                Int32,
            ),
            fig,
            ax.index,
            isempty(ptrs) ? Ptr{Cstring}(C_NULL) : ptrs,
            isempty(estv) ? C_NULL : estv,
            isempty(lov) ? C_NULL : lov,
            isempty(hiv) ? C_NULL : hiv,
            weights === nothing ? C_NULL : wtv,
            Csize_t(n),
            Float64(null_value),
            Int32(show_pooled ? 1 : 0),
        )
    end
    _check_rc(rc)
    return ax
end

"""
    qqplot!(ax::Axes, samples; show_ci=true, ci_level=0.95) -> Axes

Add a Normal quantile-quantile (Q-Q) diagnostic plot comparing empirical sample
quantiles against theoretical standard Normal quantiles, with a reference line
and optional pointwise confidence envelope.

# Arguments
- `ax::Axes`: Target subplot axes.
- `samples::AbstractVector{<:Real}`: Numeric observations or model residuals to assess for normality.

# Keywords
- `show_ci::Bool = true`: Shade the pointwise normal-theory confidence envelope around the reference line.
- `ci_level::Real = 0.95`: Two-sided confidence level in `(0, 1)` (e.g. `0.95` or `0.99`).

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 4.0))
residuals = [0.85 * sin(0.9 * i) + 0.45 * cos(2.1 * i) for i in 1:60]
qqplot!(ax, residuals; show_ci=true, ci_level=0.95)
format!(ax; title="Model Residual Normality Check", xlabel="Theoretical quantiles", ylabel="Sample quantiles")
```
"""
function qqplot!(
    ax::Axes,
    samples::AbstractVector{<:Real};
    show_ci::Bool = true,
    ci_level::Real = 0.95,
)::Axes
    sv = collect(Float64, samples)
    fig = ax.fig
    rc = GC.@preserve fig sv ccall(
        _sym(:plotato_add_qqplot),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Csize_t, Int32, Cdouble),
        fig,
        ax.index,
        isempty(sv) ? C_NULL : sv,
        Csize_t(length(sv)),
        Int32(show_ci ? 1 : 0),
        Float64(ci_level),
    )
    _check_rc(rc)
    return ax
end

"""
    bland_altman!(ax::Axes, m1, m2; loa_sd=1.96, show_band=true) -> Axes

Add a Bland-Altman method-comparison plot displaying paired differences
`m1 - m2` against paired means `(m1 + m2) / 2`, along with mean bias and
limits of agreement (`mean +/- loa_sd * SD`).

# Arguments
- `ax::Axes`: Target subplot axes.
- `m1::AbstractVector{<:Real}`: Measurements from method 1.
- `m2::AbstractVector{<:Real}`: Paired measurements from method 2 matching `length(m1)`.

# Keywords
- `loa_sd::Real = 1.96`: Standard-deviation multiplier for upper and lower limits of agreement.
- `show_band::Bool = true`: Shade the agreement region between the lower and upper limits of agreement.

# Returns
- `Axes`: The mutated `ax` handle.

# Examples
```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.8, 3.8))
ref_bp = [108.0, 114.0, 119.0, 124.0, 129.0, 134.0, 141.0, 147.0, 152.0, 158.0]
cuff_bp = [109.5, 113.2, 120.4, 125.1, 128.0, 135.8, 140.2, 148.6, 151.1, 159.4]
bland_altman!(ax, cuff_bp, ref_bp; loa_sd=1.96, show_band=true)
format!(ax; title="Systolic BP Device Agreement", xlabel="Mean systolic BP (mmHg)", ylabel="Difference (mmHg)")
```
"""
function bland_altman!(
    ax::Axes,
    m1::AbstractVector{<:Real},
    m2::AbstractVector{<:Real};
    loa_sd::Real = 1.96,
    show_band::Bool = true,
)::Axes
    length(m1) == length(m2) ||
        throw(DimensionMismatch("m1 length ($(length(m1))) != m2 length ($(length(m2)))"))
    v1 = collect(Float64, m1)
    v2 = collect(Float64, m2)
    fig = ax.fig
    rc = GC.@preserve fig v1 v2 ccall(
        _sym(:plotato_add_bland_altman),
        Int32,
        (Ptr{Cvoid}, UInt32, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cdouble, Int32),
        fig,
        ax.index,
        isempty(v1) ? C_NULL : v1,
        isempty(v2) ? C_NULL : v2,
        Csize_t(length(v1)),
        Float64(loa_sd),
        Int32(show_band ? 1 : 0),
    )
    _check_rc(rc)
    return ax
end
