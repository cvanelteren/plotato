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
