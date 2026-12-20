using Test
using Plotato

@testset "Plotato.jl smoke" begin
    fig, ax = subplots(1, 1; figsize=(4.5, 3.0), dpi=150.0)
    x = collect(range(0.0, 2π; length=64))
    plot!(ax, x, sin.(x); label="sin(x)", color="#ebb04d", linewidth=1.8)
    scatter!(ax, x[1:8:end], cos.(x[1:8:end]); size=18.0, label="cos(x)")
    format!(ax; title="Plotato.jl smoke test", xlabel="x", ylabel="y")
    legend!(ax; loc="upper right")

    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg")
    @test occursin("</svg>", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    png = to_png(fig)
    @test length(png) > 500
    @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

    free!(fig)
end

@testset "Plotato.jl ternary and card" begin
    fig, axs = subplots(1, 2; figsize=(8.0, 4.0), dpi=150.0)
    ternary!(axs[1]; scale=100.0, nticks=5, tlabel="Clay (%)", llabel="Silt (%)", rlabel="Sand (%)")
    ternary_scatter!(axs[1], [70.0, 35.0, 20.0], [20.0, 45.0, 60.0], [10.0, 20.0, 20.0]; color="#e8a355", size=28.0)

    card!(axs[2], 0.1, 0.2, 0.8, 0.5; title="Julia Card", body="Native rounded callout via C99 FFI.", accent="#2b5b84")

    svg = to_svg(fig)
    @test occursin("Clay (%)", svg)
    @test occursin("Silt (%)", svg)
    @test occursin("Sand (%)", svg)
    @test occursin("Julia Card", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl treemap, sankey, and curved_quiver" begin
    fig, axs = subplots(1, 3; figsize=(12.0, 4.0), dpi=150.0)
    treemap!(axs[1], ["Compute", "Storage", "Network"], [55.0, 30.0, 15.0]; show_values=true)
    sankey!(
        axs[2],
        [("Budget", "R&D", 6.0), ("Budget", "Ops", 4.0), ("R&D", "Launch", 6.0)];
        show_values=true,
    )
    gx = collect(range(-2.0, 2.0; length=10))
    gy = collect(range(-2.0, 2.0; length=10))
    u = [-y for y in gy, x in gx]
    v = [x for y in gy, x in gx]
    curved_quiver!(axs[3], gx, gy, u, v; density=1.0, cmap="Viridis")

    svg = to_svg(fig)
    @test occursin("Compute", svg)
    @test occursin("Budget", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl GC, finalizer, and library safety" begin
    # Verify Base.unsafe_convert and double-free safety
    fig, ax = subplots(1, 1; figsize=(3.5, 2.5), dpi=100.0)
    @test Base.unsafe_convert(Ptr{Cvoid}, fig) != C_NULL
    free!(fig)
    free!(fig) # idempotent
    @test_throws ErrorException Base.unsafe_convert(Ptr{Cvoid}, fig)
    @test_throws ErrorException to_svg(fig)

    # Repeated create/plot/render/GC stress without explicit free!
    x = collect(range(0.0, 2π; length=32))
    for i in 1:40
        local_fig, local_ax = subplots(1, 1; figsize=(3.0, 2.0), dpi=96.0)
        plot!(local_ax, x, sin.(x .+ 0.1 * i); label="s$i")
        svg = to_svg(local_fig)
        @test occursin("</svg>", svg)
        if i % 8 == 0
            GC.gc()
        end
    end
    GC.gc()

    # Transient figure handle preserved across ccall even under immediate GC
    svg_transient = to_svg(first(subplots(1, 1; figsize=(2.5, 2.0), dpi=96.0)))
    GC.gc()
    @test occursin("</svg>", svg_transient)

    # Calling set_library! after figures exist keeps old handle mapped so finalizers stay safe
    live_fig, live_ax = subplots(1, 1; figsize=(3.0, 2.0), dpi=96.0)
    plot!(live_ax, [0.0, 1.0], [1.0, 2.0])
    current_lib = library_path()
    set_library!(current_lib)
    @test occursin("</svg>", to_svg(live_fig))
    live_fig = nothing
    live_ax = nothing
    GC.gc()

    # Huge subplot grid rejected cleanly by C ABI
    @test_throws ErrorException Figure(200, 200)
end

@testset "Plotato.jl categorical beeswarm, grouped boxplot, and grouped violin" begin
    fig, axs = subplots(1, 3; figsize=(10.5, 3.6), dpi=120.0)
    beeswarm!(
        axs[1],
        [[1.0, 1.05, 1.1, 1.4, 1.9], [2.0, 2.02, 2.1, 2.5, 2.8]];
        labels=["Ctrl", "Drug"],
    )
    format!(axs[1]; title="Julia Beeswarm")

    cats = ["Q1", "Q2"]
    hue_data = [
        [[1.0, 1.5, 2.0, 2.5], [2.0, 2.5, 3.0, 3.5]],
        [[1.3, 1.8, 2.3, 2.8], [2.4, 2.9, 3.4, 3.9]],
    ]
    grouped_boxplot!(axs[2], cats, hue_data; hue_labels=["Run A", "Run B"])
    legend!(axs[2]; loc="upper left")
    grouped_violin!(axs[3], cats, hue_data; hue_labels=["Run A", "Run B"], horizontal=true)

    svg = to_svg(fig)
    @test occursin("Julia Beeswarm", svg)
    @test occursin("Ctrl", svg)
    @test occursin("Run A", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end

@testset "Plotato.jl portable embed HTML and text/html show" begin
    fig, ax = subplots(1, 1; figsize=(4.5, 3.0), dpi=150.0)
    x = collect(range(0.0, 2π; length=40))
    plot!(ax, x, sin.(x); label="sin(x)", color="#2b5b84", linewidth=1.6)
    format!(ax; title="Julia Embed", xlabel="x", ylabel="sin(x)")
    legend!(ax; loc="upper right")

    full_html = to_html(fig)
    @test startswith(full_html, "<!doctype html>")
    @test occursin("class=\"plotato-embed\"", full_html)

    embed1 = to_embed_html(fig)
    embed2 = to_embed_html(fig)
    @test startswith(lstrip(embed1), "<div class=\"plotato-embed\"")
    @test !occursin("<!doctype", lowercase(embed1))
    @test !occursin("<html", lowercase(embed1))
    @test !occursin("<body", lowercase(embed1))
    @test occursin("data-mp-action=\"download-svg\"", embed1)
    @test occursin("data-mp-action=\"download-png\"", embed1)

    # Base.show(::IO, ::MIME"text/html", fig) emits the portable embed fragment
    mime_html = sprint(show, MIME("text/html"), fig)
    @test startswith(lstrip(mime_html), "<div class=\"plotato-embed\"")
    @test !occursin("<!doctype", lowercase(mime_html))

    # Zero duplicate id="..." collisions when concatenating two embeds on one page
    combined = embed1 * "\n" * embed2
    ids = [m.captures[1] for m in eachmatch(r"\bid=\"([^\"]+)\"", combined)]
    @test length(ids) >= 6
    @test length(ids) == length(unique(ids))

@testset "Plotato.jl raincloud and ridgeline" begin
    fig, axs = subplots(1, 2; figsize=(10.0, 4.2), dpi=120.0)
    groups = [
        [-1.0, -0.4, 0.0, 0.3, 0.7, 1.1, 1.4],
        [0.6, 1.0, 1.4, 1.8, 2.2, 2.5, 2.9],
        [1.8, 2.2, 2.6, 3.0, 3.3, 3.7, 4.1],
    ]
    labels = ["Control", "Low Dose", "High Dose"]

    raincloud!(axs[1], groups; labels=labels, horizontal=true, show_means=true)
    format!(axs[1]; title="Julia Raincloud", xlabel="Response")

    ridgeline!(axs[2], groups; labels=labels, overlap=1.5, show_medians=true, cmap="Viridis")
    format!(axs[2]; title="Julia Ridgeline", xlabel="Response")

    svg = to_svg(fig)
    @test occursin("Julia Raincloud", svg)
    @test occursin("Julia Ridgeline", svg)
    @test occursin("Control", svg)
    @test occursin("High Dose", svg)

    pdf = to_pdf(fig)
    @test length(pdf) > 500
    @test String(pdf[1:4]) == "%PDF"

    free!(fig)
end
