test_that("core pipe API builds and renders SVG, PDF, PNG, and HTML", {
  x <- seq(0, 2 * pi, length.out = 40)

  fig <- plotato_figure(2, 2, width = 7.0, height = 5.0, dpi = 120) |>
    plt_theme("publication") |>
    plt_suptitle("R Package Smoke Test") |>
    plt_spacing(wspace = 18, hspace = 18) |>
    plt_plot(x, sin(x), ax = 1, label = "sin", color = "#1d4e89", linewidth = 1.5, linestyle = "-") |>
    plt_scatter(x[seq(1, 40, 5)], cos(x[seq(1, 40, 5)]), ax = 1, size = 24, label = "cos", alpha = 0.85) |>
    plt_format(ax = 1, title = "Waveforms", xlabel = "x", ylabel = "y", grid = TRUE) |>
    plt_legend(ax = 1, loc = "upper right") |>
    plt_bar(c("A", "B", "C"), c(3.2, 5.1, 2.4), ax = 2, width = 0.65, color = "#e07a5f") |>
    plt_format(ax = 2, title = "Categories", ylabel = "Count") |>
    plt_hist(c(0.1, 0.4, 0.5, 0.8, 1.1, 1.2, 1.3, 1.9, 2.0, 2.5), ax = 3, bins = 5, density = TRUE) |>
    plt_format(ax = 3, title = "Histogram", xlabel = "Value", ylabel = "Density") |>
    plt_heatmap(matrix(1:9, nrow = 3, ncol = 3), ax = 4, cmap = "Viridis") |>
    plt_colorbar(ax = 4, side = "right", cmap = "Viridis", vmin = 1, vmax = 9, label = "Intensity") |>
    plt_format(ax = 4, title = "Heatmap")

  expect_s3_class(fig, "plotato_figure")
  expect_match(format(fig), "<plotato_figure: 2x2 grid")
  expect_output(print(fig), "<plotato_figure: 2x2 grid")

  svg <- plt_to_svg(fig)
  expect_type(svg, "character")
  expect_true(startsWith(svg, "<svg"))
  expect_identical(as.character(fig), svg)

  pdf <- plt_to_pdf(fig)
  expect_type(pdf, "raw")
  expect_identical(rawToChar(pdf[1:4]), "%PDF")

  png_default <- plt_to_png(fig, dpi = 96)
  expect_type(png_default, "raw")
  expect_identical(as.integer(png_default[1:4]), c(0x89L, 0x50L, 0x4eL, 0x47L))

  png_cpu <- plt_to_png(fig, dpi = 96, cpu = TRUE)
  expect_type(png_cpu, "raw")
  expect_identical(as.integer(png_cpu[1:4]), c(0x89L, 0x50L, 0x4eL, 0x47L))

  tiff_cpu <- plt_to_tiff(fig, dpi = 96, compression = "lzw", alpha = FALSE, cpu = TRUE)
  expect_type(tiff_cpu, "raw")
  expect_identical(as.integer(tiff_cpu[1:4]), c(0x49L, 0x49L, 0x2aL, 0x00L))

  html <- plt_to_html(fig, embed = FALSE)
  expect_type(html, "character")
  expect_gt(nchar(html), 50L)

  embed_html <- plt_to_html(fig, embed = TRUE)
  expect_type(embed_html, "character")
  expect_gt(nchar(embed_html), 20L)
})

test_that("additional layers, formatting, JSON roundtrip, patch, compose, and QA work", {
  gx <- seq(-1, 1, length.out = 5)
  gy <- seq(-1, 1, length.out = 4)
  gz <- outer(gy, gx, function(y, x) x^2 + y^2)

  fig1 <- plotato_figure(1, 1, width = 4.5, height = 3.5) |>
    plt_errorbar(1:4, c(1.0, 2.0, 1.5, 2.5), yerr = c(0.1, 0.2, 0.15, 0.2), label = "obs") |>
    plt_fill_between(1:4, c(0.8, 1.7, 1.2, 2.2), c(1.2, 2.3, 1.8, 2.8), alpha = 0.25) |>
    plt_annotate("Peak", x = 4, y = 2.5, fontsize = 9) |>
    plt_format(
      title = "Panel A",
      xlabel = "Step",
      ylabel = "Signal",
      xlim = c(0.5, 4.5),
      ylim = c(0, 3.2),
      xscale = "linear",
      yscale = "linear",
      inbounds = TRUE,
      xbounds = c(1, 4),
      ybounds = c(0.5, 3.0)
    )

  fig2 <- plotato_figure(1, 1, width = 4.5, height = 3.5) |>
    plt_contour(gx, gy, gz, n_levels = 5, filled = TRUE, cmap = "Viridis") |>
    plt_format(title = "Panel B")

  composed_h <- plt_compose_h(fig1, fig2, width_ratios = c(1, 1))
  expect_true(startsWith(plt_to_svg(composed_h), "<svg"))

  composed_v <- plt_compose_v(fig1, fig2, height_ratios = c(1, 1))
  expect_true(startsWith(plt_to_svg(composed_v), "<svg"))

  js <- plt_to_json(fig1)
  expect_gt(nchar(js), 20L)
  roundtrip <- plotato_from_json(js)
  expect_true(startsWith(plt_to_svg(roundtrip), "<svg"))

  plt_apply_patch(roundtrip, '[{"op":"replace","path":"/dpi","value":200.0}]')
  expect_match(plt_to_json(roundtrip), "200")

  plt_journal_preset(fig1, "nature", columns = 1)
  report <- plt_check(fig1, journal = "nature", check_cvd = TRUE)
  expect_type(report, "character")
  expect_gt(nchar(report), 10L)

  cvd_png <- plt_to_cvd_png(fig1, cvd = "deuteranopia", severity = 1.0, dpi = 72)
  expect_type(cvd_png, "raw")
  expect_identical(as.integer(cvd_png[1:4]), c(0x89L, 0x50L, 0x4eL, 0x47L))

  projs <- plt_geo_projections()
  expect_type(projs, "character")
  expect_gt(length(projs), 5L)

  chem <- plt_format_chem("H2SO4")
  expect_type(chem, "character")
  expect_gt(nchar(chem), 0L)
})

test_that("plt_save writes all supported formats and rejects unknown extensions", {
  fig <- plotato_figure(1, 1, width = 4, height = 3, dpi = 96) |>
    plt_plot(1:5, (1:5)^2, color = "#2b5b84")

  tmp_dir <- tempfile("plotato_r_save_")
  dir.create(tmp_dir)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  for (ext in c("svg", "pdf", "png", "html", "json")) {
    out <- file.path(tmp_dir, paste0("test.", ext))
    ret <- plt_save(fig, out, cpu = TRUE)
    expect_identical(ret, out)
    expect_true(file.exists(out))
    expect_gt(file.info(out)$size, 20)
  }

  expect_error(plt_save(fig, file.path(tmp_dir, "bad.xyz")), "Unsupported output extension")
})

test_that("input validation catches invalid arguments cleanly", {
  fig <- plotato_figure(1, 1)
  expect_error(plt_plot(fig, 1:3, 1:4), "same length")
  expect_error(plt_format(fig, ax = 0), "positive 1-based")
  expect_error(plt_format(fig, xlim = c(1)), "length 2")
  expect_error(plt_to_svg(list()), "plotato_figure")
})

test_that("declarative interactive spec builders preserve static SVG export", {
  base_fig <- plotato_figure(1, 2, width = 6.0, height = 3.2, dpi = 96) |>
    plt_plot(c(0, 1, 2), c(1, 2, 1.5), ax = 1, label = "Wave") |>
    plt_scatter(c(0, 1, 2), c(0.5, 1.5, 2.5), ax = 2, label = "Pts")
  base_svg <- plt_to_svg(base_fig)

  fig <- plotato_figure(1, 2, width = 6.0, height = 3.2, dpi = 96) |>
    plt_plot(c(0, 1, 2), c(1, 2, 1.5), ax = 1, label = "Wave") |>
    plt_scatter(c(0, 1, 2), c(0.5, 1.5, 2.5), ax = 2, label = "Pts")

  expect_identical(plt_interactive_json(fig), "null")

  fig |>
    plt_add_slider("t", 0, 10, step = 0.5, value = 2, play = TRUE, fps = 30) |>
    plt_add_toggle(
      "grid",
      "Grid",
      value = TRUE,
      bindings_json = '[{"kind":"grid_visibility","axes_ids":[0,1]}]'
    ) |>
    plt_add_dropdown("mode", c("fast", "exact"), selected = "fast") |>
    plt_add_keyframes(
      '{"id":"sim","frames":[{"at":0.0,"series_deltas":[{"axes_id":0,"series_index":0,"y":[1.0,2.0,1.5]}]},{"at":10.0,"series_deltas":[{"axes_id":0,"series_index":0,"y":[2.0,3.0,2.5]}]}]}'
    ) |>
    plt_link_axes(c(1L, 2L), x = TRUE, y = FALSE) |>
    plt_enable_brush(mode = "lasso", linked = TRUE, unselected_alpha = 0.25)

  ij <- plt_interactive_json(fig)
  expect_match(ij, '"t"')
  expect_match(ij, '"grid"')
  expect_match(ij, '"mode"')
  expect_match(ij, '"sim"')
  expect_match(ij, '"lasso"')

  # Static SVG export must be byte-for-byte identical
  expect_identical(plt_to_svg(fig), base_svg)

  # Clearing interactive spec restores "null"
  plt_set_interactive_json(fig, NULL)
  expect_identical(plt_interactive_json(fig), "null")

  # Linking cameras on 2D axes fails cleanly
  expect_error(plt_link_cameras(fig, c(1L, 2L)))
})
