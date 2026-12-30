suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(data.table)
  library(scales)
  library(svglite)
  library(ragg)
})

options(stringsAsFactors = FALSE)
grDevices::pdfFonts(Arial = grDevices::pdfFonts()[["ArialMT"]])

ROOT <- normalizePath(".", winslash = "/")
FIG_DIR <- file.path(ROOT, "outputs", "r_figures_v1")
QA_DIR <- file.path(FIG_DIR, "qa")
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(QA_DIR, recursive = TRUE, showWarnings = FALSE)

FONT <- "Arial"

PAL <- list(
  geneformer = "#0E8B88",
  scgpt = "#E37632",
  hvg_logistic = "#3E5B85",
  hvg_knn = "#A7BB81",
  scanvi = "#885287",
  random = "#D9CC97",
  inner = "#0E8B88",
  shuffled = "#E37632",
  primary = "#0E8B88",
  neutral = "#D9CC97",
  accent = "#F2C81C",
  white = "#FFFFFF",
  black = "#000000"
)

METHOD_COLS <- c(
  "Geneformer" = PAL$geneformer,
  "Geneformer-V2-104M" = PAL$geneformer,
  "scGPT" = PAL$scgpt,
  "scGPT whole-human" = PAL$scgpt,
  "HVG-logistic" = PAL$hvg_logistic,
  "HVG-KNN" = PAL$hvg_knn,
  "scANVI" = PAL$scanvi
)

base_theme <- theme_minimal(base_size = 7, base_family = FONT) +
  theme(
    text = element_text(family = FONT, colour = "black"),
    plot.title = element_text(family = FONT, colour = "black", size = 7.4, face = "bold", hjust = 0),
    plot.subtitle = element_text(family = FONT, colour = "black", size = 6.4),
    plot.caption = element_text(family = FONT, colour = "black", size = 5.8, hjust = 0),
    plot.tag = element_text(family = FONT, colour = "black", size = 9, face = "bold"),
    axis.title = element_text(family = FONT, colour = "black", size = 6.5),
    axis.text = element_text(family = FONT, colour = "black", size = 6),
    axis.ticks = element_line(colour = "black", linewidth = 0.28),
    axis.line = element_line(colour = "black", linewidth = 0.34),
    panel.grid = element_blank(),
    strip.background = element_rect(fill = "#D9CC97", colour = NA),
    strip.text = element_text(family = FONT, colour = "black", face = "bold", size = 6.4),
    legend.title = element_text(family = FONT, colour = "black", size = 6.2, face = "bold"),
    legend.text = element_text(family = FONT, colour = "black", size = 5.8),
    legend.key.size = unit(3.1, "mm"),
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key = element_rect(fill = "white", colour = NA),
    plot.background = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA),
    panel.border = element_blank(),
    plot.margin = margin(3, 3, 2, 2),
    panel.spacing = unit(3.5, "mm")
  )

theme_set(base_theme)
theme_pub <- base_theme
update_geom_defaults("text", list(family = FONT, colour = "black"))
update_geom_defaults("label", list(family = FONT, colour = "black"))

read_source <- function(relative_path) {
  fread(file.path(ROOT, relative_path), na.strings = c("", "NA"))
}

read_patch <- function(...) {
  patchwork::wrap_plots(..., ncol = 1)
}

plot_title <- function(text) {
  labs(title = text)
}

.hex_to_rgb <- function(hex) {
  rgb <- grDevices::col2rgb(hex) / 255
  rgb
}

relative_luminance <- function(hex) {
  rgb <- .hex_to_rgb(hex)
  lin <- ifelse(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055)^2.4)
  0.2126 * lin[1, ] + 0.7152 * lin[2, ] + 0.0722 * lin[3, ]
}

contrast_text <- function(hex, threshold = 0.48) {
  ifelse(relative_luminance(hex) < threshold, "white", "black")
}

sequential_palette <- function(low = "#D9CC97", high = "#0E8B88") {
  grDevices::colorRampPalette(
    c(low, "#F8E288", "#CAE462", "#A7BB81", "#28B6D1", high)
  )(256)
}

diverging_palette <- function(n = 11) {
  grDevices::colorRampPalette(c("#AA3844", "#D9CC97", "#0E8B88"))(n)
}

save_panel_label <- function(plot, stem, width_in, height_in, panel_ids = NULL,
                             row_groups = NULL, column_groups = NULL, exemptions = list()) {
  if (!is.null(panel_ids) && length(panel_ids) >= 2) {
    require_patchwork_panel_alignment(
      plot = plot,
      manifest_path = file.path(QA_DIR, paste0(stem, ".alignment-layout.json")),
      report_path = file.path(QA_DIR, paste0(stem, ".alignment.json")),
      overlay_svg = file.path(QA_DIR, paste0(stem, ".alignment.svg")),
      width_in = width_in,
      height_in = height_in,
      panel_ids = panel_ids,
      row_groups = row_groups,
      column_groups = column_groups,
      exemptions = exemptions,
      audit_script = Sys.getenv(
        "R_FIGURE_ALIGNMENT_AUDIT",
        "scripts/r_figures/audit_panel_alignment.py"
      ),
      python = Sys.getenv("R_FIGURE_PYTHON", Sys.which("python")),
      tolerance_pt = 1.5,
      gutter_tolerance_pt = 1.5,
      strict = TRUE
    )
  }
}

export_plot <- function(plot, stem, width_in, height_in) {
  svglite::svglite(
    file.path(FIG_DIR, paste0(stem, ".svg")),
    width = width_in,
    height = height_in,
    bg = "white"
  )
  print(plot)
  grDevices::dev.off()

  pdf_path <- file.path(FIG_DIR, paste0(stem, ".pdf"))
  if (identical(Sys.getenv("NATURE_FIGURE_PDF_DEVICE"), "cairo")) {
    grDevices::cairo_pdf(
      pdf_path, width = width_in, height = height_in, family = FONT, bg = "white"
    )
  } else {
    grDevices::pdf(
      pdf_path, width = width_in, height = height_in, bg = "white", useDingbats = FALSE
    )
  }
  print(plot)
  grDevices::dev.off()

  ragg::agg_tiff(
    file.path(FIG_DIR, paste0(stem, ".tiff")),
    width = width_in,
    height = height_in,
    units = "in",
    res = 600,
    background = "white",
    compression = "lzw"
  )
  print(plot)
  grDevices::dev.off()

  ragg::agg_png(
    file.path(FIG_DIR, paste0(stem, ".png")),
    width = width_in,
    height = height_in,
    units = "in",
    res = 300,
    background = "white"
  )
  print(plot)
  grDevices::dev.off()
}

finish_figure <- function(plot, stem, width_in, height_in, panel_ids = NULL,
                          row_groups = NULL, column_groups = NULL, exemptions = list()) {
  save_panel_label(
    plot, stem, width_in, height_in, panel_ids,
    row_groups, column_groups, exemptions
  )
  export_plot(plot, stem, width_in, height_in)
  message("Exported ", stem)
  invisible(plot)
}

method_scale <- function(name = "Model", breaks = NULL) {
  scale_fill_manual(name = name, values = METHOD_COLS, breaks = breaks)
}

method_shape <- function(name = "Model", breaks = NULL) {
  scale_shape_manual(
    name = name,
    values = c(
      "Geneformer" = 21, "Geneformer-V2-104M" = 21,
      "scGPT" = 22, "scGPT whole-human" = 22,
      "HVG-logistic" = 23, "HVG-KNN" = 24, "scANVI" = 25
    ),
    breaks = breaks
  )
}

