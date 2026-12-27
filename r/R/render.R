#' Render a Plotato Figure to Publication Vector SVG
#'
#' Renders `fig` to a self-contained UTF-8 SVG XML document string.
#'
#' @param fig A `plotato_figure` object.
#'
#' @return A UTF-8 character scalar containing the SVG document.
#' @examples
#' freq <- seq(1, 100, length.out = 100)
#' profile <- 1 / (1 + (freq / 20)^2)
#' fig <- plotato_figure(width = 5.4, height = 3.4) |>
#'   plt_plot(freq, profile, color = "#1b6ca8", label = "Lorentzian") |>
#'   plt_format(title = "Resonance Line Profile", xlabel = "Frequency (MHz)", ylabel = "Intensity")
#' svg_text <- plt_to_svg(fig)
plt_to_svg <- function(fig) {
  .Call(C_plotato_render_svg, assert_figure(fig))
}

#' Render a Plotato Figure to Vector PDF Bytes
#'
#' Renders `fig` to publication-grade vector PDF 1.7 bytes suitable for LaTeX
#' manuscripts and print submission.
#'
#' @param fig A `plotato_figure` object.
#'
#' @return A raw byte vector containing the encoded PDF document.
#' @examples
#' lag_km <- seq(0, 12, length.out = 120)
#' corr <- sin(lag_km) / (1 + 0.2 * lag_km)
#' fig <- plotato_figure(width = 5.2, height = 3.2) |>
#'   plt_plot(lag_km, corr, color = "#2b5b84") |>
#'   plt_format(title = "Spatial Autocorrelation", xlabel = "Lag (km)", ylabel = "Correlation")
#' pdf_bytes <- plt_to_pdf(fig)
plt_to_pdf <- function(fig) {
  .Call(C_plotato_render_pdf, assert_figure(fig))
}

#' Render a Plotato Figure to RGBA8 PNG Bytes
#'
#' Rasterizes `fig` to PNG bytes using Plotato's GPU or deterministic pure-Rust
#' CPU rasterizer.
#'
#' @param fig A `plotato_figure` object.
#' @param dpi Optional rasterization DPI (`NULL` uses the figure's configured DPI).
#' @param cpu Logical; force the pure-Rust CPU rasterizer when `TRUE`.
#'
#' @return A raw byte vector containing the encoded PNG image.
#' @examples
#' z_vals <- seq(-3, 3, length.out = 120)
#' fig <- plotato_figure(width = 5.2, height = 3.4, dpi = 150) |>
#'   plt_plot(z_vals, dnorm(z_vals), color = "#1b6ca8", label = "N(0, 1)") |>
#'   plt_format(title = "Standard Normal Density", xlabel = "z-score", ylabel = "Density")
#' png_bytes <- plt_to_png(fig, dpi = 300, cpu = TRUE)
plt_to_png <- function(fig, dpi = NULL, cpu = FALSE) {
  d <- if (is.null(dpi)) 0.0 else as.numeric(dpi)
  .Call(C_plotato_render_png, assert_figure(fig), d, isTRUE(cpu))
}

#' Render a Plotato Figure to Publication Lossless TIFF Bytes
#'
#' Rasterizes `fig` to lossless TIFF bytes with LZW, Deflate, or uncompressed
#' encoding and optional RGB8 (print-ready) or RGBA8 channels.
#'
#' @param fig A `plotato_figure` object.
#' @param dpi Optional rasterization DPI (`NULL` uses the figure's configured DPI).
#' @param compression Lossless TIFF compression: `"lzw"`, `"deflate"`, or `"none"`.
#' @param alpha Logical; include alpha channel (RGBA8) when `TRUE`, or emit 3-channel RGB8 when `FALSE`.
#' @param cpu Logical; force the pure-Rust CPU rasterizer when `TRUE`.
#'
#' @return A raw byte vector containing the encoded TIFF image.
#' @examples
#' t_min <- seq(0, 20, length.out = 100)
#' fig <- plotato_figure() |>
#'   plt_journal_preset("science", columns = 1.0) |>
#'   plt_plot(t_min, 1 - exp(-0.22 * t_min), color = "#1b6ca8") |>
#'   plt_format(title = "Adsorption Kinetics", xlabel = "Time (min)", ylabel = "Coverage")
#' tiff_bytes <- plt_to_tiff(fig, dpi = 300, compression = "lzw", alpha = FALSE, cpu = TRUE)
plt_to_tiff <- function(fig, dpi = NULL, compression = "lzw", alpha = FALSE, cpu = FALSE) {
  d <- if (is.null(dpi)) 0.0 else as.numeric(dpi)
  .Call(C_plotato_render_tiff, assert_figure(fig), d, compression, isTRUE(alpha), isTRUE(cpu))
}

#' Render a Plotato Figure to Interactive HTML5
#'
#' Exports `fig` as either a standalone interactive HTML5 document or a scoped,
#' collision-free embeddable HTML fragment for Quarto and R Markdown.
#'
#' @param fig A `plotato_figure` object.
#' @param embed Logical; return an embeddable HTML fragment when `TRUE` instead
#'   of a standalone HTML5 document.
#'
#' @return A UTF-8 character scalar containing HTML markup.
#' @examples
#' t_sec <- seq(0, 15, length.out = 120)
#' fig <- plotato_figure(width = 6.0, height = 3.5) |>
#'   plt_plot(t_sec, sin(t_sec) + 0.3 * cos(3 * t_sec), color = "#1b9e77", label = "Sensor") |>
#'   plt_format(title = "Interactive Telemetry", xlabel = "Time (s)", ylabel = "Signal (V)")
#' html_fragment <- plt_to_html(fig, embed = TRUE)
plt_to_html <- function(fig, embed = FALSE) {
  .Call(C_plotato_render_html, assert_figure(fig), isTRUE(embed))
}

#' Render a Color-Vision-Deficiency Simulated PNG
#'
#' Rasterizes `fig` and applies physiologically accurate protanopia,
#' deuteranopia, tritanopia, or achromatopsia simulation directly to the pixels.
#'
#' @param fig A `plotato_figure` object.
#' @param cvd Color vision deficiency type: `"deuteranopia"`, `"protanopia"`,
#'   `"tritanopia"`, or `"achromatopsia"`.
#' @param severity Numeric severity in `[0, 1]` (default `1.0`).
#' @param dpi Optional rasterization DPI (`NULL` uses the figure's configured DPI).
#'
#' @return A raw byte vector containing the CVD-simulated PNG image.
#' @examples
#' x <- seq(0, 8, length.out = 90)
#' fig <- plotato_figure(width = 5.4, height = 3.4) |>
#'   plt_plot(x, sin(x), color = "#0072B2", label = "Okabe-Ito Blue") |>
#'   plt_plot(x, cos(x), color = "#D55E00", label = "Okabe-Ito Vermillion") |>
#'   plt_format(title = "CVD Accessibility Check", xlabel = "Phase (rad)", ylabel = "Amplitude") |>
#'   plt_legend(loc = "upper right")
#' cvd_png <- plt_to_cvd_png(fig, cvd = "deuteranopia", severity = 1.0, dpi = 150)
plt_to_cvd_png <- function(fig, cvd = c("deuteranopia", "protanopia", "tritanopia", "achromatopsia"),
                           severity = 1.0, dpi = NULL) {
  cvd <- match.arg(cvd)
  code <- switch(
    cvd,
    protanopia = 0L,
    deuteranopia = 1L,
    tritanopia = 2L,
    achromatopsia = 3L
  )
  d <- if (is.null(dpi)) 0.0 else as.numeric(dpi)
  .Call(C_plotato_figure_to_cvd_png, assert_figure(fig), code, as.numeric(severity), d)
}

#' Save a Plotato Figure to Disk
#'
#' Automatically dispatches output format from the file extension of `path`:
#' `.svg`, `.pdf`, `.png`, `.tif`, `.tiff`, `.html`, `.htm`, or `.json`.
#'
#' @param fig A `plotato_figure` object.
#' @param path Output file path whose extension selects the export format.
#' @param dpi Optional DPI override for `.png` and `.tiff` output (`NULL` uses figure DPI).
#' @param cpu Logical; force CPU rasterizer for `.png` and `.tiff` output when `TRUE`.
#' @param compression Lossless TIFF compression codec: `"lzw"`, `"deflate"`, or `"none"`.
#' @param alpha Logical; include alpha channel (RGBA8) in TIFF output when `TRUE`.
#'
#' @return `path`, invisibly.
#' @examples
#' x <- seq(0, 2 * pi, length.out = 100)
#' fig <- plotato_figure(width = 5.4, height = 3.4, dpi = 200) |>
#'   plt_plot(x, sin(x), color = "#1b6ca8", label = "Measured") |>
#'   plt_format(title = "Harmonic Signal", xlabel = "Phase (rad)", ylabel = "Amplitude")
#' out_file <- tempfile(fileext = ".svg")
#' plt_save(fig, out_file)
plt_save <- function(fig, path, dpi = NULL, cpu = FALSE, compression = "lzw", alpha = FALSE) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop("`path` must be a non-empty length-1 character file path.", call. = FALSE)
  }
  ext <- tolower(tools::file_ext(path))
  if (ext == "svg") {
    svg <- plt_to_svg(fig)
    writeBin(charToRaw(enc2utf8(svg)), path)
  } else if (ext == "pdf") {
    writeBin(plt_to_pdf(fig), path)
  } else if (ext == "png") {
    writeBin(plt_to_png(fig, dpi = dpi, cpu = cpu), path)
  } else if (ext %in% c("tif", "tiff")) {
    writeBin(plt_to_tiff(fig, dpi = dpi, compression = compression, alpha = alpha, cpu = cpu), path)
  } else if (ext %in% c("html", "htm")) {
    html <- plt_to_html(fig, embed = FALSE)
    writeBin(charToRaw(enc2utf8(html)), path)
  } else if (ext == "json") {
    js <- plt_to_json(fig)
    writeBin(charToRaw(enc2utf8(js)), path)
  } else {
    stop(
      sprintf(
        "Unsupported output extension '.%s' for '%s' (expected .svg, .pdf, .png, .tif, .tiff, .html, or .json).",
        ext, path
      ),
      call. = FALSE
    )
  }
  invisible(path)
}
