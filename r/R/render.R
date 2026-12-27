#' Render a Plotato Figure to SVG, PDF, PNG, HTML, or CVD-Simulated PNG
#'
#' @param fig A `plotato_figure` object.
#'
#' @return `plt_to_svg()` and `plt_to_html()` return UTF-8 character scalars.
#'   `plt_to_pdf()`, `plt_to_png()`, and `plt_to_cvd_png()` return raw byte vectors.
plt_to_svg <- function(fig) {
  .Call(C_plotato_render_svg, assert_figure(fig))
}

#' @rdname plt_to_svg
plt_to_pdf <- function(fig) {
  .Call(C_plotato_render_pdf, assert_figure(fig))
}

#' @rdname plt_to_svg
#' @param dpi Optional rasterization DPI (`NULL` uses the figure's configured DPI).
#' @param cpu Logical; force the pure-Rust CPU rasterizer when `TRUE`.
plt_to_png <- function(fig, dpi = NULL, cpu = FALSE) {
  d <- if (is.null(dpi)) 0.0 else as.numeric(dpi)
  .Call(C_plotato_render_png, assert_figure(fig), d, isTRUE(cpu))
}

#' @rdname plt_to_svg
#' @param compression Lossless TIFF compression: `"lzw"`, `"deflate"`, or `"none"`.
#' @param alpha Logical; include alpha channel (RGBA8) when `TRUE`, or emit 3-channel RGB8 when `FALSE`.
plt_to_tiff <- function(fig, dpi = NULL, compression = "lzw", alpha = FALSE, cpu = FALSE) {
  d <- if (is.null(dpi)) 0.0 else as.numeric(dpi)
  .Call(C_plotato_render_tiff, assert_figure(fig), d, compression, isTRUE(alpha), isTRUE(cpu))
}

#' @rdname plt_to_svg
#' @param embed Logical; return an embeddable HTML fragment when `TRUE` instead
#'   of a standalone HTML5 document.
plt_to_html <- function(fig, embed = FALSE) {
  .Call(C_plotato_render_html, assert_figure(fig), isTRUE(embed))
}

#' @rdname plt_to_svg
#' @param cvd Color vision deficiency type: `"protanopia"`, `"deuteranopia"`,
#'   `"tritanopia"`, or `"achromatopsia"`.
#' @param severity Numeric severity in `[0, 1]` (default `1.0`).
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
#' `.svg`, `.pdf`, `.png`, `.html`, `.htm`, or `.json`.
#'
#' @param fig A `plotato_figure` object.
#' @param path Output file path.
#' @param dpi Optional DPI override for `.png` output (`NULL` uses figure DPI).
#' @param cpu Logical; force CPU rasterizer for `.png` output when `TRUE`.
#'
#' @return `path`, invisibly.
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
