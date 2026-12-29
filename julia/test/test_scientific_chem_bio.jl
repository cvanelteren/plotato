using Test
using Plotato

@testset "Plotato.jl scientific projections full coverage" begin
    fig, axs = subplots(2, 3; figsize=(13.0, 8.0), dpi=96.0)

    # Stereonet planes & poles
    stereonet_grid!(axs[1, 1]; kind="wulff", grid_spacing_deg=15.0, show_cardinals=true)
    stereonet_planes!(axs[1, 1], [35.0, 120.0], [42.0, 68.0]; kind="wulff", color="#1b6ca8", linewidth=1.4)
    stereonet_poles!(axs[1, 1], [125.0, 210.0], [48.0, 22.0]; kind="wulff", color="#c0392b", marker_size=36.0)
    @test_throws DimensionMismatch stereonet_planes!(axs[1, 1], [10.0, 20.0], [30.0])
    @test_throws DimensionMismatch stereonet_poles!(axs[1, 1], [10.0, 20.0], [30.0])

    # Smith chart grid & impedance sweep (verify smith_grid! actually populates grid/VSWR geometry)
    json_before_smith = to_json(fig)
    smith_grid!(axs[1, 2]; show_admittance=true, show_vswr_circles=true)
    json_after_smith = to_json(fig)
    @test length(json_after_smith) > length(json_before_smith) + 10_000
    @test occursin("VSWR", json_after_smith) && occursin("\"Line\"", json_after_smith)
    smith_impedance!(axs[1, 2], [50.0, 65.0, 40.0], [0.0, 25.0, -30.0]; z0=50.0, color="#1b6ca8", label="S11")
    @test_throws DimensionMismatch smith_impedance!(axs[1, 2], [50.0, 60.0], [10.0])

    # Skew-T Log-P grid & sounding (with and without dewpoint)
    skewt_grid!(axs[1, 3]; p_top=150.0, p_bottom=1020.0, tmin=-35.0, tmax=45.0)
    p = [1000.0, 850.0, 700.0, 500.0, 300.0]
    t = [26.0, 15.0, 5.0, -14.0, -40.0]
    td = [21.0, 10.0, -2.0, -25.0, -52.0]
    skewt_sounding!(axs[1, 3], p, t; dewpoint_c=td, show_parcel=true, shade_cape_cin=true)
    skewt_sounding!(axs[1, 3], p, t .- 2.0; dewpoint_c=nothing, show_parcel=false, shade_cape_cin=false)
    @test_throws DimensionMismatch skewt_sounding!(axs[1, 3], p, [1.0, 2.0])
    @test_throws DimensionMismatch skewt_sounding!(axs[1, 3], p, t; dewpoint_c=[1.0])

    # IPF triangle matrix overload & validation
    ipf_mat = [0.0 0.0 1.0; 1.0 0.0 1.0; 1.0 1.0 1.0]
    ipf_triangle!(axs[2, 1], ipf_mat; kind="wulff", show_grid=true, color_by_ipf=true)
    @test_throws DimensionMismatch ipf_triangle!(axs[2, 1], [1.0 2.0; 3.0 4.0])
    @test_throws DimensionMismatch ipf_triangle!(axs[2, 1], ipf_mat; labels=["OnlyOne"])
    @test_throws DimensionMismatch ipf_triangle!(axs[2, 1], [(1.0, 2.0)])

    # Poincare grid with tiling, matrix & 4-tuple geodesics, matrix & unlabelled nodes
    poincare_grid!(axs[2, 2]; show_rings=true, tiling_p=7, tiling_q=3)
    poincare_geodesics!(axs[2, 2], [0.0 0.0 0.4 0.2; 0.0 0.0 -0.4 0.2]; color="#2b5b84")
    poincare_geodesics!(axs[2, 2], [(0.1, 0.1, -0.2, -0.3)]; color="#d95f02")
    poincare_nodes!(axs[2, 2], [0.0 0.0; 0.4 0.2; -0.4 0.2]; marker_size=36.0)
    @test_throws ArgumentError poincare_grid!(axs[2, 2]; tiling_p=-1, tiling_q=3)
    @test_throws DimensionMismatch poincare_geodesics!(axs[2, 2], [0.0 0.0 1.0])
    @test_throws DimensionMismatch poincare_geodesics!(axs[2, 2], [(0.1, 0.2, 0.3)])
    @test_throws DimensionMismatch poincare_geodesics!(axs[2, 2], [((0.1, 0.2, 0.3), (0.1, 0.2))])
    @test_throws DimensionMismatch poincare_nodes!(axs[2, 2], [0.0, 0.1], [0.0])
    @test_throws DimensionMismatch poincare_nodes!(axs[2, 2], [0.0, 0.1], [0.0, 0.1]; labels=["OnlyOne"])
    @test_throws DimensionMismatch poincare_nodes!(axs[2, 2], [0.0 0.1 0.2])

    # Quaternary scatter & validation
    quaternary_frame!(axs[2, 3]; azim_deg=-40.0, elev_deg=22.0, labels=("Fe", "Cr", "Ni", "Mo"))
    quaternary_scatter!(
        axs[2, 3],
        [0.5, 0.4, 0.3],
        [0.2, 0.25, 0.3],
        [0.2, 0.2, 0.25],
        [0.1, 0.15, 0.15];
        azim_deg=-40.0,
        elev_deg=22.0,
        color="#1b6ca8",
        label="Alloy",
    )
    @test_throws DimensionMismatch quaternary_scatter!(axs[2, 3], [0.5, 0.5], [0.2], [0.2, 0.2], [0.1, 0.1])
    @test_throws DimensionMismatch quaternary_line!(axs[2, 3], [0.5, 0.5], [0.2], [0.2, 0.2], [0.1, 0.1])

    spec_sci = to_json(fig)
    @test !occursin("\"series\": []", spec_sci)
    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg") && occursin("</svg>", svg) && length(svg) > 5000
    @test occursin("<path", svg) && occursin("<circle", svg) && occursin("#1b6ca8", svg)
    @test occursin("Fe", svg) && occursin("Cr", svg)
    free!(fig)

    # Fixed points Bool / Int / nothing-labels / error validation
    fig_fp, ax_fp = subplots(1, 1; figsize=(5.0, 3.5), dpi=96.0)
    fixed_points!(ax_fp, [-1.0, 0.0], [0.0, 0.0], Bool[true, false]; labels=nothing)
    fixed_points!(ax_fp, [1.0, 2.0], [0.0, 0.0], Int[0, 2]; labels=nothing)
    fixed_points!(ax_fp, [0.5, 1.5], [0.2, 0.4], [1, -1]; labels=[nothing, "Source"])
    @test occursin("Source", to_svg(fig_fp))
    @test_throws ArgumentError fixed_points!(ax_fp, [0.0], [0.0], [99])
    @test_throws ArgumentError fixed_points!(ax_fp, [0.0], [0.0], [3.14])
    @test_throws DimensionMismatch fixed_points!(ax_fp, [0.0, 1.0], [0.0], [:stable, :unstable])
    @test_throws DimensionMismatch fixed_points!(ax_fp, [0.0, 1.0], [0.0, 1.0], [:stable])
    @test_throws DimensionMismatch fixed_points!(ax_fp, [0.0, 1.0], [0.0, 1.0], [:stable, :unstable]; labels=["OnlyOne"])
    @test_throws ArgumentError trajectory!(ax_fp, [0.0, 1.0], [0.0, 1.0]; n_arrows=-1)
    free!(fig_fp)
end

@testset "Plotato.jl chemistry suite full coverage" begin
    # format_chem_formula exact Unicode subscript/superscript/arrow transformations
    h2so4 = format_chem_formula("H2SO4")
    @test h2so4 == "H\u2082SO\u2084"
    @test h2so4 != "H2SO4"
    fe3 = format_chem_formula("Fe^3+")
    @test fe3 == "Fe\u00b3\u207a"
    @test fe3 != "Fe^3+"
    rxn = format_chem_formula("2 H2 + O2 -> 2 H2O")
    @test rxn == "2 H\u2082 + O\u2082 \u2192 2 H\u2082O"
    @test rxn != "2 H2 + O2 -> 2 H2O"

    fig, axs = subplots(3, 3; figsize=(13.5, 10.5), dpi=96.0)

    # 1. NMR spectrum
    ppm = collect(range(0.5, 5.0; length=120))
    sig = [1.0 / (1.0 + ((x - 1.25) / 0.05)^2) + 0.7 / (1.0 + ((x - 3.65) / 0.06)^2) for x in ppm]
    nmr_spectrum!(axs[1, 1], ppm, sig; invert_x=true, auto_pick_peaks=true, color="#1b6ca8", label="1H NMR")
    @test_throws DimensionMismatch nmr_spectrum!(axs[1, 1], [1.0, 2.0], [1.0])

    # 2. IR spectrum
    wn = collect(range(400.0, 4000.0; length=120))
    tr = [95.0 - 45.0 * exp(-((w - 1715.0) / 40.0)^2) for w in wn]
    ir_spectrum!(axs[1, 2], wn, tr; transmittance=true, show_bands=true, color="#2b5b84", label="FTIR")
    @test_throws DimensionMismatch ir_spectrum!(axs[1, 2], [400.0, 500.0], [90.0])

    # 3. Cyclic voltammetry
    fwd = collect(range(-0.2, 0.8; length=40))
    rev = reverse(fwd)
    ep = vcat(fwd, rev)
    cur = vcat(40.0 .* exp.(-((fwd .- 0.34) ./ 0.12) .^ 2), -35.0 .* exp.(-((rev .- 0.27) ./ 0.12) .^ 2))
    cyclic_voltammetry!(axs[1, 3], ep, cur; iupac=true, detect_peaks=true, label="50 mV/s")
    @test_throws DimensionMismatch cyclic_voltammetry!(axs[1, 3], [0.0, 0.1], [1.0])

    # 4. Nyquist
    freqs = 10.0 .^ range(-1.0, 4.0; length=25)
    w = 2pi .* freqs
    z = 12.0 .+ 85.0 ./ (1.0 .+ im .* w .* 85.0 .* 2.5e-5)
    nyquist!(axs[2, 1], real.(z), imag.(z); fit_randles=true, color="#1b6ca8", label="Cell A")
    @test_throws DimensionMismatch nyquist!(axs[2, 1], [10.0, 20.0], [-5.0])

    # 5. Arrhenius
    temps = [298.0, 313.0, 328.0, 343.0, 358.0]
    rates = 2.5e9 .* exp.(-62000.0 ./ (8.314 .* temps))
    arrhenius!(axs[2, 2], temps, rates; log10_mode=false, show_confidence_band=true, show_celsius_top=true, label="Fit")
    @test_throws DimensionMismatch arrhenius!(axs[2, 2], [300.0, 310.0], [1.0])

    # 6. Tie-line
    comp = collect(range(0.0, 1.0; length=25))
    plot!(axs[2, 3], comp, 600.0 .+ 300.0 .* comp .- 100.0 .* comp .^ 2)
    tie_line!(axs[2, 3], 0.25, 0.70, 720.0, 0.45; alpha_name="L", beta_name="S", show_brackets=true)

    # 7. Molecule 2D (full axes + inset box)
    molecule2d!(axs[3, 1], "caffeine")
    plot!(axs[3, 2], [0.0, 10.0], [0.0, 10.0])
    molecule2d!(axs[3, 2], :benzene; x=5.0, y=5.0, width=4.0, height=4.0)

    # 8. Energy diagram single-pathway (tuples + Dict state + energy_label & energy_symbol)
    energy_diagram!(
        axs[3, 3],
        Any[("R", 0.0), Dict("label" => "TS", "energy" => 15.0, "is_transition_state" => true), ("P", -4.0)];
        energy_label="Free Energy",
        energy_symbol="dG",
        units="kcal/mol",
    )

    # Direct bode_magnitude! and bode_phase! dimension checks
    @test_throws DimensionMismatch bode_magnitude!(axs[3, 2], [1.0, 10.0], [10.0], [-1.0, -2.0])
    @test_throws DimensionMismatch bode_phase!(axs[3, 2], [1.0, 10.0], [10.0], [-1.0, -2.0])
    @test_throws DimensionMismatch ms_mirror!(axs[3, 2], [100.0, 200.0], [50.0], [100.0], [50.0])
    @test_throws DimensionMismatch ms_mirror!(axs[3, 2], [100.0], [50.0], [100.0, 200.0], [50.0])

    spec_chem = to_json(fig)
    @test !occursin("\"series\": []", spec_chem)
    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg") && occursin("</svg>", svg) && length(svg) > 5000
    @test occursin("<path", svg) && occursin("Free Energy", svg)
    free!(fig)
end

@testset "Plotato.jl biology and clinical suite full coverage" begin
    # Statistical p-value helpers
    ctrl = [10.1, 10.5, 10.9, 11.2, 10.6, 10.8]
    trt = [13.2, 13.8, 14.1, 13.5, 14.0, 13.7]
    p_welch = welch_ttest_pvalue(ctrl, trt)
    p_mwu = mann_whitney_u_pvalue(ctrl, trt)
    @test isfinite(p_welch) && 0.0 <= p_welch < 0.01
    @test isfinite(p_mwu) && 0.0 <= p_mwu < 0.01

    fig, axs = subplots(3, 3; figsize=(14.0, 11.0), dpi=96.0)

    # 1. stat_bracket!
    beeswarm!(axs[1, 1], [ctrl, trt]; labels=["Ctrl", "Trt"])
    stat_bracket!(axs[1, 1], 0.0, 1.0; pvalue=p_welch)

    # 2. kaplan_meier! (with and without labels + errors)
    t_c = [2.0, 4.5, 6.0, 8.2, 10.5, 12.0]
    e_c = [true, true, false, true, true, false]
    t_t = [3.5, 7.0, 11.0, 14.5, 18.0, 21.0]
    e_t = [true, false, true, false, true, false]
    kaplan_meier!(axs[1, 2], [(t_c, e_c), (t_t, e_t)]; labels=["Std", "Trt"])
    kaplan_meier!(axs[1, 2], [(t_c, e_c)]; show_ci=false, show_pvalue=false)
    @test_throws DimensionMismatch kaplan_meier!(axs[1, 2], [(t_c, e_c)]; labels=["A", "B"])
    @test_throws DimensionMismatch kaplan_meier!(axs[1, 2], [([1.0, 2.0], [true])])

    # 3. dose_response! (with and without labels + errors)
    doses = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    resp = [98.0, 93.0, 74.0, 31.0, 9.0, 4.0]
    dose_response!(axs[1, 3], [(doses, resp)]; labels=["Lead A"])
    dose_response!(axs[1, 3], [(doses, resp .+ 2.0)]; show_ic50=false, show_replicates=false)
    @test_throws DimensionMismatch dose_response!(axs[1, 3], [(doses, resp)]; labels=["A", "B"])
    @test_throws DimensionMismatch dose_response!(axs[1, 3], [([1.0, 10.0], [50.0])])

    # 4. manhattan!
    manhattan!(axs[2, 1], ["1", "1", "2", "2"], [1e6, 2e6, 1.5e6, 3e6], [1e-2, 1e-9, 5e-4, 2e-6])
    @test_throws DimensionMismatch manhattan!(axs[2, 1], ["1", "2"], [1.0], [0.1, 0.2])

    # 5. phylo_tree!
    phylo_tree!(axs[2, 2], "((Human:0.06,Chimp:0.07)99:0.12,(Gorilla:0.10,Orangutan:0.18)95:0.09);"; layout="rectangular")

    # 6. seqlogo!
    pwm = [0.05 0.05 0.05 0.85; 0.88 0.04 0.04 0.04; 0.05 0.05 0.05 0.85]
    seqlogo!(axs[2, 3], pwm; alphabet="dna", sample_size=100)
    @test_throws ArgumentError seqlogo!(axs[2, 3], pwm; sample_size=-1)

    # 7. upset_bars!, upset_matrix!, upset_set_sizes! with integer bitmasks & empty check
    masks = UInt64[0b001, 0b011, 0b111, 0b101, 0b010]
    upset_bars!(axs[3, 1], ["A", "B", "C"], masks; sort_by="frequency")
    upset_matrix!(axs[3, 2], ["A", "B", "C"], masks; sort_by="frequency")
    upset_set_sizes!(axs[3, 3], ["A", "B", "C"], masks; sort_by="frequency")
    @test Plotato._upset_to_masks(3, UInt64[]) == UInt64[]
    @test_throws ArgumentError upset_bars!(axs[3, 1], ["A", "B"], masks; min_count=-1)
    @test_throws ArgumentError upset_bars!(axs[3, 1], ["A", "B"], masks; max_intersections=-1)
    @test_throws DimensionMismatch upset_bars!(axs[3, 1], ["A", "B"], [["x"]])

    spec_bio = to_json(fig)
    @test occursin("\"Scatter\"", spec_bio) && occursin("\"Line\"", spec_bio) && occursin("\"Bar\"", spec_bio)
    @test occursin("Human", spec_bio) && occursin("Lead A", spec_bio)
    svg = to_svg(fig)
    @test startswith(strip(svg), "<svg") && occursin("</svg>", svg) && length(svg) > 5000
    @test occursin("<rect", svg) && occursin("<path", svg) && occursin("Human", svg)

    # Cross-figure upset! error + risk_table vector-of-vectors & colors + miami labels + gene_track 2-tuple/Dict + waterfall responses + oncoprint Matrix + ramachandran unlabelled + circos Dict + cytometry Matrix/5-arg
    fig_b, axs_b = subplots(2, 3; figsize=(12.0, 7.5), dpi=96.0)
    @test_throws ArgumentError upset!(axs[3, 1], axs_b[1, 1], axs_b[1, 2], ["A", "B"], masks)

    risk_table!(axs_b[1, 1], ["G1", "G2"], [0.0, 6.0], [[20, 12], [22, 18]]; colors=["#1b6ca8", "#d95f02"])
    @test_throws DimensionMismatch risk_table!(axs_b[1, 1], ["G1", "G2"], [0.0, 6.0], [[20, 12]]; colors=["#1b6ca8", "#d95f02"])
    @test_throws DimensionMismatch risk_table!(axs_b[1, 1], ["G1", "G2"], [0.0, 6.0], [[20, 12], [22]])
    @test_throws DimensionMismatch risk_table!(axs_b[1, 1], ["G1", "G2"], [0.0, 6.0], [20 12; 22 18]; colors=["#1b6ca8"])

    miami!(
        axs_b[1, 2],
        ["1", "2"],
        [100.0, 200.0],
        [1e-8, 0.2],
        ["1", "2"],
        [100.0, 200.0],
        [0.1, 1e-7];
        labels_top=["rs1", "rs2"],
        labels_bottom=["rs3", "rs4"],
    )
    @test_throws DimensionMismatch miami!(axs_b[1, 2], ["1", "2"], [100.0], [0.1, 0.2], ["1"], [100.0], [0.1])
    @test_throws DimensionMismatch miami!(axs_b[1, 2], ["1"], [100.0], [0.1], ["1", "2"], [100.0], [0.1, 0.2])
    @test_throws DimensionMismatch miami!(axs_b[1, 2], ["1"], [100.0], [0.1], ["1"], [100.0], [0.1]; labels_top=["a", "b"])
    @test_throws DimensionMismatch miami!(axs_b[1, 2], ["1"], [100.0], [0.1], ["1"], [100.0], [0.1]; labels_bottom=["a", "b"])

    @test_throws DimensionMismatch scrna_dotplot!(axs_b[1, 2], ["T", "B"], ["G1"], ones(1, 1), ones(2, 1))
    @test_throws DimensionMismatch scrna_dotplot!(axs_b[1, 2], ["T", "B"], ["G1"], ones(2, 1), ones(1, 1))

    gene_track!(
        axs_b[1, 3],
        "BRCA1",
        Any[(100.0, 250.0), Dict("start" => 400.0, "end" => 650.0, "kind" => "cds")];
        exon_color="#1b6ca8",
        utr_color="#94a3b8",
        intron_color="#475569",
        coverage_color="#38bdf8",
        junction_color="#d95f02",
    )

    waterfall!(axs_b[2, 1], ["P1", "P2", "P3"], [25.0, -10.0, -45.0]; responses=["PD", "SD", "PR"])
    @test_throws DimensionMismatch waterfall!(axs_b[2, 1], ["P1", "P2"], [10.0])
    @test_throws DimensionMismatch waterfall!(axs_b[2, 1], ["P1", "P2"], [10.0, -20.0]; responses=["PD"])

    alt_mat = ["missense" "" "amp"; "" "del" "missense"]
    oncoprint!(axs_b[2, 2], ["TP53", "KRAS"], ["S1", "S2", "S3"], alt_mat; show_sample_labels=true)
    @test_throws DimensionMismatch oncoprint!(axs_b[2, 2], ["TP53"], ["S1", "S2"], alt_mat)

    ramachandran!(axs_b[2, 3], [-60.0, -120.0], [-45.0, 130.0]; labels=nothing)
    @test_throws DimensionMismatch ramachandran!(axs_b[2, 3], [-60.0, -120.0], [-45.0])
    @test_throws DimensionMismatch ramachandran!(axs_b[2, 3], [-60.0, -120.0], [-45.0, 130.0]; labels=["OnlyOne"])

    # Direct circos! with Dict chromosome + cytometry_gate! Matrix & 5-arg overloads
    fig_c, axs_c = subplots(1, 2; figsize=(9.0, 4.2), dpi=96.0)
    circos!(axs_c[1], Any[Dict("name" => "chr1", "length" => 100.0), ("chr2", 80.0)])
    gate_mat = [1.5 1.5; 5.5 1.5; 5.5 4.5; 1.5 4.5]
    cytometry_gate!(axs_c[2], [1.0, 2.5, 4.0, 7.0], [1.0, 2.5, 3.5, 7.0], gate_mat; gate_name="GateMat")
    cytometry_gate!(axs_c[2], [1.0, 2.5, 4.0], [1.0, 2.5, 3.5], [1.5, 5.5, 5.5, 1.5], [1.5, 1.5, 4.5, 4.5]; gate_color="#c0392b")
    @test_throws DimensionMismatch cytometry_gate!(axs_c[2], [1.0, 2.0], [1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0])
    @test_throws DimensionMismatch cytometry_gate!(axs_c[2], [1.0], [1.0], [0.0, 1.0, 1.0], [0.0, 1.0])
    @test_throws DimensionMismatch cytometry_gate!(axs_c[2], [1.0], [1.0], ones(3, 3))

    @test occursin("BRCA1", to_svg(fig_b))
    @test occursin("GateMat", to_svg(fig_c))
    free!(fig_c)
    free!(fig_b)
    free!(fig)
end
