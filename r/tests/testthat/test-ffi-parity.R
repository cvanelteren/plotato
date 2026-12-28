test_that("2D convenience layers, reference lines, guides, patchwork operators, and broken axes work", {
  gx <- seq(-1, 1, length.out = 6)
  gy <- seq(-1, 1, length.out = 5)
  gz <- outer(gy, gx, function(y, x) exp(-(x^2 + y^2)))

  f1 <- plotato_figure(1, 2, width = 7, height = 3.5) |>
    plt_contourf(gx, gy, gz, ax = 1, n_levels = 6, cmap = "Viridis") |>
    plt_series_colorbar(ax = 1, side = "right", label = "Z") |>
    plt_axhline(0.0, ax = 1, linestyle = "--", color = "#333333") |>
    plt_axvline(0.0, ax = 1, linestyle = ":", color = "#333333") |>
    plt_pcolormesh(gx, gy, gz, ax = 2, cmap = "Plasma") |>
    plt_card(0.05, 0.75, 0.35, 0.2, ax = 2, title = "Note", body = "Field", accent = "#1d4e89")

  expect_true(startsWith(plt_to_svg(f1), "<svg"))

  f2 <- plotato_figure(1, 1, width = 4, height = 3) |>
    plt_imshow(matrix(1:16, nrow = 4), cmap = "Viridis")

  f3 <- plotato_figure(1, 1, width = 4, height = 3) |>
    plt_plot(c(1700000000, 1700086400, 1700172800), c(1, 3, 2)) |>
    plt_format(xscale = "datetime") |>
    plt_date_format(axis = "x", fmt = "%Y-%m-%d", tz_offset_secs = 0L) |>
    plt_adjust_text(c(1700000000, 1700086400), c(1, 3), c("Start", "Peak"))

  expect_true(startsWith(plt_to_svg(f2 | f3), "<svg"))
  expect_true(startsWith(plt_to_svg(f2 / f3), "<svg"))

  grid_fig <- plt_compose(
    list(list(f2, f3), list(f3, NULL)),
    width_ratios = c(1, 1.2),
    height_ratios = c(1, 1),
    abc = "(a)",
    suptitle = "Patchwork Grid"
  )
  expect_true(startsWith(plt_to_svg(grid_fig), "<svg"))
  expect_identical(plt_axes_at_cell(grid_fig, 1, 1), 1L)
  expect_true(is.na(plt_axes_at_cell(grid_fig, 2, 2)))

  broken <- plotato_figure(1, 2, width = 6, height = 3) |>
    plt_plot(c(1, 2, 3), c(1, 2, 3), ax = 1) |>
    plt_plot(c(100, 101, 102), c(2, 3, 4), ax = 2) |>
    plt_broken_axes(c(1L, 2L), c(0, 99), c(4, 103), axis = "x")
  expect_true(startsWith(plt_to_svg(broken), "<svg"))

  sim <- plt_simulate_cvd_rgb(220L, 40L, 40L, cvd = "deuteranopia", severity = 1.0)
  expect_named(sim, c("r", "g", "b"))
  expect_length(sim, 3L)
})

test_that("statistical, distribution, flow, multivariate, datashader, and dynamics plots work", {
  groups <- list(Ctrl = c(1.1, 1.4, 1.8, 2.0, 2.2), Treat = c(2.5, 2.9, 3.1, 3.4, 3.8))
  hue_groups <- list(
    ArmA = list(T1 = c(1, 2, 3, 4), T2 = c(2, 3, 4, 5)),
    ArmB = list(T1 = c(2, 4, 5, 6), T2 = c(3, 5, 6, 8))
  )

  p_welch <- plt_welch_ttest(groups$Ctrl, groups$Treat)
  p_mw <- plt_mann_whitney_u(groups$Ctrl, groups$Treat)
  expect_true(is.finite(p_welch) && p_welch > 0 && p_welch < 0.05)
  expect_true(is.finite(p_mw) && p_mw > 0 && p_mw < 0.05)

  fig <- plotato_figure(3, 4, width = 12, height = 9) |>
    plt_beeswarm(groups, ax = 1) |>
    plt_stat_bracket(1, 2, ax = 1, pvalue = p_welch) |>
    plt_boxplot(hue_groups, ax = 2) |>
    plt_violin(hue_groups, ax = 3) |>
    plt_raincloud(groups, ax = 4) |>
    plt_ridgeline(groups, ax = 5, cmap = "Viridis") |>
    plt_treemap(c(A = 40, B = 30, C = 20, D = 10), ax = 6) |>
    plt_sankey(c("In", "In", "Mid"), c("Mid", "Out", "Out"), c(10, 5, 8), ax = 7) |>
    plt_qqplot(c(-1.5, -0.7, -0.2, 0.1, 0.6, 1.3, 1.8), ax = 8) |>
    plt_bland_altman(c(10, 12, 15, 18, 20), c(10.5, 11.7, 15.3, 17.6, 20.4), ax = 9) |>
    plt_chord(matrix(c(0, 5, 2, 3, 0, 4, 1, 2, 0), nrow = 3), labels = c("X", "Y", "Z"), ax = 10) |>
    plt_parallel_coords(
      data.frame(a = c(1, 2, 3, 4), b = c(4, 3, 2, 1), c = c(2, 4, 1, 3)),
      ax = 11,
      group_ids = c("G1", "G1", "G2", "G2")
    ) |>
    plt_radar(
      matrix(c(0.8, 0.6, 0.9, 0.7, 0.5, 0.9, 0.4, 0.8), nrow = 2, byrow = TRUE),
      axes_labels = c("Speed", "Accuracy", "Memory", "Cost"),
      series_labels = c("Model A", "Model B"),
      ax = 12
    )

  expect_true(startsWith(plt_to_svg(fig), "<svg"))

  qx <- seq(-1, 1, length.out = 8)
  qy <- seq(-1, 1, length.out = 8)
  qu <- outer(qy, qx, function(y, x) -y)
  qv <- outer(qy, qx, function(y, x) x)

  mat_cl <- matrix(c(0, 0, 0.1, 0.1, 5, 5, 5.2, 4.9), nrow = 4, byrow = TRUE)
  ord <- plt_cluster_order(mat_cl)
  expect_length(ord, 4L)
  expect_setequal(ord, 1:4)

  t_seq <- seq(0, 2 * pi, length.out = 60)
  fig2 <- plotato_figure(2, 4, width = 10, height = 5) |>
    plt_quiver(qx, qy, qu, qv, ax = 1) |>
    plt_streamplot(qx, qy, qu, qv, ax = 2) |>
    plt_dendrogram(mat_cl, ax = 3) |>
    plt_hexbin(cos(t_seq), sin(t_seq), ax = 4, gridsize = 16) |>
    plt_datashade(cos(t_seq), sin(t_seq), ax = 5, nx = 64, ny = 64, cmap = "Fire") |>
    plt_datashade_lines(t_seq, sin(t_seq), ax = 6, nx = 64, ny = 64) |>
    plt_datashade_categorical(
      c(0, 1, 2, 3), c(0, 1, 0, 1),
      categories = c("A", "B", "A", "B"),
      colors = c("#1d4e89", "#e07a5f"),
      ax = 7, nx = 32, ny = 32
    ) |>
    plt_trajectory(cos(t_seq), sin(t_seq), ax = 8, n_arrows = 3) |>
    plt_fixed_points(c(0, 1), c(0, 0), stability = c(-1L, 1L), ax = 8) |>
    plt_bifurcation(c(-1, -0.5, 0, 0.5, 1), c(0, 0, 0, 0.5, 1), stable = c(TRUE, TRUE, FALSE, FALSE, FALSE), ax = 8)

  expect_length(attr(fig2, "dendrogram_order"), 4L)
  expect_true(startsWith(plt_to_svg(fig2), "<svg"))
})

test_that("geo and cartography wrappers render cleanly", {
  geojson_doc <- paste0(
    '{"type":"FeatureCollection","features":[',
    '{"type":"Feature","properties":{"val":1.5},',
    '"geometry":{"type":"Polygon","coordinates":[[[-10,40],[10,40],[10,55],[-10,55],[-10,40]]]}}',
    ']}'
  )
  dem <- outer(seq(-1, 1, length.out = 10), seq(-1, 1, length.out = 12), function(y, x) exp(-(x^2 + y^2)))
  glon <- seq(-60, 60, length.out = 12)
  glat <- seq(-30, 30, length.out = 10)

  fig <- plotato_figure(2, 2, width = 9, height = 6) |>
    plt_geo_axes("robinson", ax = 1) |>
    plt_basemap("physical", ax = 1) |>
    plt_choropleth(c("USA", "FRA", "JPN", "BRA"), c(10, 20, 30, 15), ax = 1) |>
    plt_great_circle(-74, 40.7, 2.35, 48.85, ax = 1, color = "#d62728", label = "NYC-PAR") |>
    plt_tissot(c(-60, 0, 60), c(0, 30, -30), ax = 1, radius_km = 600) |>
    plt_north_arrow(ax = 1) |>
    plt_geo_scalebar(ax = 1) |>
    plt_geo_axes("natural_earth", ax = 2) |>
    plt_geojson(geojson_doc, "val", ax = 2) |>
    plt_geo_scatter(c(-5, 0, 5), c(45, 50, 48), ax = 2, color = "#e63946") |>
    plt_geo_line(c(-5, 0, 5), c(45, 50, 48), ax = 2, color = "#1d4e89") |>
    plt_geo_barbs(c(-5, 0, 5), c(45, 50, 48), c(10, -5, 15), c(5, 10, -5), ax = 2) |>
    plt_geo_axes("mollweide", ax = 3) |>
    plt_geo_raster(dem, ax = 3, out_rows = 32, out_cols = 64) |>
    plt_geo_contourf(glon, glat, dem, ax = 3, n_levels = 4) |>
    plt_hillshade(dem, ax = 4)

  expect_true(startsWith(plt_to_svg(fig), "<svg"))
})

test_that("scientific projections and chemistry/spectroscopy wrappers render cleanly", {
  energy_json <- paste0(
    '{"pathways":[{"name":"Cat","color":"#2b5b84","states":[',
    '{"label":"R","energy":0.0},',
    '{"label":"TS","energy":18.0,"is_transition_state":true},',
    '{"label":"P","energy":-5.0}]}],',
    '"brackets":[{"from_state":0,"to_state":1,"pathway":0}],',
    '"connector_style":"smooth","show_zero_line":true}'
  )

  fig1 <- plotato_figure(2, 4, width = 12, height = 6) |>
    plt_ternary(ax = 1, scale = 100, tlabel = "A", llabel = "B", rlabel = "C") |>
    plt_ternary_scatter(c(60, 20), c(30, 50), c(10, 30), ax = 1) |>
    plt_stereonet_grid(ax = 2) |>
    plt_stereonet_planes(c(30, 120), c(45, 60), ax = 2) |>
    plt_stereonet_poles(c(45, 210), c(30, 50), ax = 2) |>
    plt_stereonet_small_circle(90, 45, 20, ax = 2) |>
    plt_ipf_triangle(matrix(c(0, 0, 1, 1, 0, 1, 1, 1, 1), nrow = 3, byrow = TRUE), ax = 3) |>
    plt_smith_grid(ax = 4, show_admittance = TRUE, show_vswr = TRUE) |>
    plt_smith_impedance(c(25, 50, 75), c(-20, 0, 30), ax = 4) |>
    plt_skewt_grid(ax = 5) |>
    plt_skewt_sounding(c(1000, 850, 700, 500, 300), c(22, 12, 2, -14, -40), c(18, 9, -3, -24, -50), ax = 5) |>
    plt_poincare_grid(ax = 6, show_rings = TRUE, tiling_p = 7L, tiling_q = 3L) |>
    plt_poincare_geodesics(matrix(c(-0.4, 0.0, 0.4, 0.2), nrow = 1), ax = 6) |>
    plt_poincare_nodes(c(-0.4, 0.4), c(0.0, 0.2), ax = 6, labels = c("u", "v")) |>
    plt_quaternary_frame(ax = 7) |>
    plt_quaternary_scatter(c(0.4, 0.2), c(0.3, 0.3), c(0.2, 0.3), c(0.1, 0.2), ax = 7) |>
    plt_quaternary_line(c(0.4, 0.2), c(0.3, 0.3), c(0.2, 0.3), c(0.1, 0.2), ax = 7) |>
    plt_molecule2d("caffeine", ax = 8)

  expect_true(startsWith(plt_to_svg(fig1), "<svg"))

  ppm <- seq(0, 10, length.out = 80)
  nmr_i <- exp(-((ppm - 2.1) / 0.15)^2) + 0.7 * exp(-((ppm - 7.3) / 0.2)^2)
  wn <- seq(400, 4000, length.out = 80)
  ir_t <- 95 - 50 * exp(-((wn - 1715) / 40)^2)
  freqs <- 10^seq(-1, 4, length.out = 20)
  zr <- 10 + 100 / (1 + (freqs / 100)^2)
  zi <- -100 * (freqs / 100) / (1 + (freqs / 100)^2)

  fig2 <- plotato_figure(2, 5, width = 14, height = 6) |>
    plt_energy_diagram(energy_json, ax = 1) |>
    plt_nmr_spectrum(ppm, nmr_i, ax = 2) |>
    plt_ir_spectrum(wn, ir_t, ax = 3) |>
    plt_ms_mirror(c(50, 77, 105), c(40, 80, 100), c(50, 77, 105), c(35, 75, 100), ax = 4) |>
    plt_cyclic_voltammetry(c(-0.5, 0, 0.5, 0, -0.5), c(-1, 4, 1, -4, -1), ax = 5) |>
    plt_nyquist(zr, zi, ax = 6) |>
    plt_bode_magnitude(freqs, zr, zi, ax = 7) |>
    plt_bode_phase(freqs, zr, zi, ax = 8) |>
    plt_arrhenius(c(300, 320, 340, 360, 380), c(0.01, 0.04, 0.14, 0.45, 1.3), ax = 9) |>
    plt_tie_line(0.15, 0.85, 650, 0.42, ax = 10, alpha_name = "alpha", beta_name = "beta")

  expect_true(startsWith(plt_to_svg(fig2), "<svg"))
})

test_that("bioinformatics, clinical, and genomics wrappers render cleanly", {
  gene_json <- paste0(
    '{"name":"TP53","strand":"+",',
    '"exons":[{"start":100,"end":220,"kind":"utr"},{"start":220,"end":420,"kind":"cds"},{"start":650,"end":880,"kind":"cds"}],',
    '"coverage":{"positions":[100,300,500,750],"depth":[4,28,2,35]},',
    '"junctions":[{"start":420,"end":650,"count":48}]}'
  )
  swim_json <- paste0(
    '{"patients":[',
    '{"patient_id":"P01","duration":14.0,"cohort":"Arm A","ongoing":true,"events":[{"time":3.0,"kind":"PR"}]},',
    '{"patient_id":"P02","duration":9.5,"cohort":"Arm B","ongoing":false,"events":[{"time":7.0,"kind":"PD"}]}]}'
  )
  onco_json <- paste0(
    '{"gene_names":["TP53","KRAS"],"sample_names":["S1","S2","S3"],',
    '"alterations":[[["missense"],["truncating","amp"],[]],[[],["missense"],["del"]]]}'
  )
  circos_json <- paste0(
    '{"chromosomes":[{"name":"chr1","length":100.0},{"name":"chr2","length":80.0}],',
    '"tracks":[{"kind":"scatter","r_inner":0.72,"r_outer":0.85,"points":[{"chrom_idx":0,"pos":25.0,"value":0.8},{"chrom_idx":1,"pos":40.0,"value":0.4}]}],',
    '"ribbons":[{"src_chrom":"chr1","src_start":10.0,"src_end":30.0,"dst_chrom":"chr2","dst_start":20.0,"dst_end":45.0}]}'
  )

  fig1 <- plotato_figure(3, 4, width = 13, height = 9) |>
    plt_volcano(c(-2.5, -0.4, 0.2, 2.7), c(1e-6, 0.4, 0.7, 1e-8), ax = 1, labels = c("G1", "G2", "G3", "G4")) |>
    plt_forest(c(0.5, 0.8, 1.1), c(0.1, 0.4, 0.6), c(0.9, 1.2, 1.6), ax = 2, labels = c("S1", "S2", "S3")) |>
    plt_kaplan_meier(c(1, 2.5, 4, 1.5, 3, 5), c(1, 0, 1, 1, 1, 0), group = c("Ctrl", "Ctrl", "Ctrl", "Trt", "Trt", "Trt"), ax = 3) |>
    plt_risk_table(c("Ctrl", "Trt"), c(0, 2, 4), matrix(c(3, 2, 1, 3, 2, 1), nrow = 2, byrow = TRUE), ax = 4) |>
    plt_dose_response(c(0.01, 0.1, 1, 10, 100), c(5, 18, 52, 85, 96), ax = 5) |>
    plt_manhattan(c("1", "1", "2", "2"), c(1e6, 2e6, 1.5e6, 3e6), c(1e-2, 1e-9, 5e-4, 2e-6), ax = 6) |>
    plt_miami(
      c("1", "2"), c(1e6, 2e6), c(1e-8, 1e-3),
      c("1", "2"), c(1e6, 2e6), c(1e-4, 1e-7),
      ax = 7, top_label = "Trait A", bottom_label = "Trait B"
    ) |>
    plt_scrna_dotplot(
      c("T cell", "B cell"), c("CD3D", "MS4A1"),
      matrix(c(85, 5, 4, 90), nrow = 2, byrow = TRUE),
      matrix(c(2.4, 0.1, 0.2, 2.8), nrow = 2, byrow = TRUE),
      ax = 8
    ) |>
    plt_gene_track(gene_json, ax = 9) |>
    plt_phylo_tree("((A:0.1,B:0.2):0.3,(C:0.2,D:0.4):0.2);", ax = 10) |>
    plt_seqlogo(matrix(c(0.7, 0.1, 0.1, 0.1, 0.1, 0.8, 0.05, 0.05), nrow = 2, byrow = TRUE), ax = 11) |>
    plt_waterfall(c("P1", "P2", "P3", "P4"), c(-45, -15, 10, 35), ax = 12)

  expect_true(startsWith(plt_to_svg(fig1), "<svg"))

  upset_mat <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1), nrow = 4, byrow = TRUE)
  fig2 <- plotato_figure(2, 4, width = 12, height = 6) |>
    plt_upset(c("A", "B", "C"), upset_mat, ax_bars = 1, ax_matrix = 2, ax_set_sizes = 3) |>
    plt_swimmer(swim_json, ax = 4) |>
    plt_oncoprint(onco_json, ax = 5) |>
    plt_ramachandran(c(-60, -120, 60), c(-45, 130, 40), ax = 6, labels = c("ALA1", "VAL2", "GLY3")) |>
    plt_circos_ideogram(circos_json, ax = 7) |>
    plt_cytometry_gate(
      c(10, 20, 30, 40, 25), c(15, 25, 35, 10, 20),
      c(12, 35, 35, 12), c(12, 12, 36, 36),
      ax = 8, gate_name = "CD4+ T"
    )
  expect_true(startsWith(plt_to_svg(fig2), "<svg"))

  fig_upset_parts <- plotato_figure(1, 3, width = 9, height = 3) |>
    plt_upset_bars(c("A", "B", "C"), upset_mat, ax = 1) |>
    plt_upset_matrix(c("A", "B", "C"), upset_mat, ax = 2) |>
    plt_upset_set_sizes(c("A", "B", "C"), upset_mat, ax = 3)
  expect_true(startsWith(plt_to_svg(fig_upset_parts), "<svg"))
})

test_that("declarative grammar over R data.frames and streaming ring buffers work", {
  df <- data.frame(
    x = c(1, 2, 3, 4, 1, 2, 3, 4),
    y = c(1.2, 2.1, 3.0, 4.2, 2.0, 2.8, 3.9, 5.1),
    ymin = c(0.9, 1.8, 2.7, 3.8, 1.7, 2.5, 3.6, 4.7),
    ymax = c(1.5, 2.4, 3.3, 4.6, 2.3, 3.1, 4.2, 5.5),
    grp = factor(c("A", "A", "A", "A", "B", "B", "B", "B")),
    step = 1:8,
    flag = c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE, TRUE, FALSE)
  )

  g <- plt_grammar(df, x = "x", y = "y", color = "grp", ymin = "ymin", ymax = "ymax") |>
    plt_geom_ribbon(alpha = 0.2) |>
    plt_geom_line(linewidth = 1.4) |>
    plt_geom_point(size = 24) |>
    plt_geom_smooth(method = "ols", se = TRUE) |>
    plt_geom_hline(2.5, linestyle = "--") |>
    plt_geom_vline(2.5, linestyle = ":") |>
    plt_facet_wrap("grp", ncol = 2) |>
    plt_grammar_labs(title = "Grammar Demo", xlabel = "X", ylabel = "Y") |>
    plt_grammar_theme(name = "publication", grid = TRUE, dpi = 120)

  expect_s3_class(g, "plotato_grammar")
  expect_output(print(g), "<plotato_grammar:")

  gfig <- plt_grammar_build(g)
  expect_s3_class(gfig, "plotato_figure")
  expect_true(startsWith(plt_to_svg(gfig), "<svg"))

  svg_direct <- plt_render_grammar(g, format = "svg")
  expect_true(startsWith(svg_direct, "<svg"))

  png_direct <- plt_render_grammar(g, format = "png_cpu", dpi = 72)
  expect_type(png_direct, "raw")
  expect_identical(as.integer(png_direct[1:4]), c(0x89L, 0x50L, 0x4eL, 0x47L))

  g_grid <- plt_grammar(df, x = "grp", y = "y") |>
    plt_geom_box() |>
    plt_geom_violin(alpha = 0.3) |>
    plt_facet_grid(cols = "flag")
  expect_true(startsWith(plt_render_grammar(g_grid, format = "svg"), "<svg"))

  g_bar <- plt_grammar(df, x = "grp", y = "y", color = "flag") |>
    plt_geom_bar(position = "dodge")
  expect_true(startsWith(plt_render_grammar(g_bar, format = "svg"), "<svg"))

  g_hist <- plt_grammar(df, x = "y") |>
    plt_geom_hist(bins = 4L)
  expect_true(startsWith(plt_render_grammar(g_hist, format = "svg"), "<svg"))

  g_area <- plt_grammar(df[df$grp == "A", ], x = "x", y = "y") |>
    plt_geom_area(alpha = 0.4)
  expect_true(startsWith(plt_render_grammar(g_area, format = "svg"), "<svg"))

  # Streaming telemetry ring buffers
  sp <- plt_stream_plot(capacity = 512L, window = 10.0, label = "sensor", color = "#1d4e89")
  expect_s3_class(sp, "plotato_stream")
  plt_stream_push(sp, 0.0, 0.0)
  plt_stream_push_batch(sp, seq(0.1, 5.0, length.out = 50), sin(seq(0.1, 5.0, length.out = 50)))
  dirty <- plt_stream_sync(sp)
  expect_type(dirty, "logical")
  expect_true(startsWith(plt_to_svg(sp$fig), "<svg"))

  plt_stream_push(sp, 5.1, sin(5.1))
  delta <- plt_stream_delta_json(sp)
  expect_type(delta, "character")
  expect_gt(nchar(delta), 5L)

  plt_stream_clear(sp)
  expect_type(plt_stream_sync(sp), "logical")
})

test_that("custom DisplayList JSON layers render via plt_display_list_json", {
  dl_json <- paste0(
    '{"commands":[{"Rect":{"rect":{"x":1.0,"y":1.0,"width":3.0,"height":2.0},',
    '"fill":{"color":{"r":0.15,"g":0.39,"b":0.92,"a":1.0},"alpha":0.85},',
    '"stroke":{"color":{"r":0.1,"g":0.1,"b":0.1,"a":1.0},"width_pt":1.0}}}]}'
  )
  fig <- plotato_figure(width = 5.5, height = 3.6, dpi = 120) |>
    plt_plot(c(0, 5), c(0, 4), label = "Baseline") |>
    plt_display_list_json(
      dl_json,
      ax = 1L,
      label = "Custom Recipe",
      legend_color = "#2563eb",
      zorder = 5L
    ) |>
    plt_legend(loc = "upper right")

  svg <- plt_to_svg(fig)
  expect_true(startsWith(svg, "<svg"))
  expect_true(grepl("<rect", svg, fixed = TRUE))
  expect_true(grepl("Custom Recipe", svg, fixed = TRUE))

  expect_error(plt_display_list_json(fig, "{not valid json"))
})
