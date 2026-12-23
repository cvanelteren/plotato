"""
    beeswarm!(ax::Axes, groups; labels=nothing, max_width=0.72, marker_size=22.0, horizontal=false) -> Axes

Add a deterministic collision-avoiding beeswarm plot on `ax` for `groups` (a vector of numeric vectors).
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

Add a dodged grouped boxplot on `ax`. `hue_groups[h][c]` contains the samples for hue `h` and category `c`.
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

Add a dodged grouped violin plot on `ax`. `hue_groups[h][c]` contains the samples for hue `h` and category `c`.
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

Add a publication-grade raincloud plot (half-KDE cloud + compact quartile box + deterministic beeswarm rain) to `ax`.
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

Add a stacked overlapping KDE ridgeline (joy) plot to `ax`.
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

Add a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`) to `ax`.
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

Add a meta-analysis / effect-size forest plot to `ax`.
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

Add a Normal Q-Q plot with reference line and optional pointwise confidence band to `ax`.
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

Add a Bland-Altman method-comparison plot (`(m1 + m2) / 2` vs `m1 - m2`) to `ax`.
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
