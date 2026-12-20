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
