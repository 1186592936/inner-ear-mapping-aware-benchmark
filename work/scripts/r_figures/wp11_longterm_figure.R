Sys.setenv(R_LIBS_USER = "F:/mafm_rlib")
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(data.table)
  library(svglite)
  library(ragg)
})

options(stringsAsFactors = FALSE)
grDevices::pdfFonts(Arial = grDevices::pdfFonts()[["ArialMT"]])
FONT <- "Arial"
ROOT <- "F:/mafm_work"
SRC <- file.path(ROOT, "work/wp11_independent_models/synthesis")
OUT <- "F:/mafm_fig7"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

gse <- fread(file.path(SRC, "independent_families_gse207817_raw_metrics.csv"))
liver <- fread(file.path(SRC, "independent_families_human_liver_metrics.csv"))
vis <- fread(file.path(SRC, "human_liver_visibility_summary.csv"))

method_cols <- c(
  "Geneformer-V2-104M" = "#0E8B88",
  "scGPT whole-human" = "#E37632",
  "UCE 4-layer" = "#D4A21C",
  "scFoundation" = "#7A4FA3",
  "scBERT" = "#B84A55",
  "HVG-logistic" = "#3E5B85",
  "scANVI" = "#885287"
)

theme_cell <- theme_minimal(base_size = 8, base_family = FONT) +
  theme(
    text = element_text(family = FONT, colour = "black"),
    plot.title = element_text(family = FONT, colour = "black", size = 8.5, face = "bold", hjust = 0),
    plot.subtitle = element_text(family = FONT, colour = "black", size = 7),
    plot.tag = element_text(family = FONT, colour = "black", size = 11, face = "bold"),
    axis.title = element_text(family = FONT, colour = "black", size = 7.5),
    axis.text = element_text(family = FONT, colour = "black", size = 7),
    axis.ticks = element_line(colour = "black", linewidth = 0.3),
    axis.line = element_line(colour = "black", linewidth = 0.35),
    panel.grid.major.x = element_line(colour = "#D9D9D9", linewidth = 0.25),
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    strip.background = element_rect(fill = "#E9E2C4", colour = NA),
    strip.text = element_text(family = FONT, colour = "black", face = "bold", size = 7.2),
    legend.title = element_blank(),
    legend.text = element_text(family = FONT, colour = "black", size = 6.6),
    legend.key.size = unit(3.1, "mm"),
    plot.margin = margin(4, 6, 3, 3)
  )

# A: random and leave-sample transfer on the same raw-UMI utricle cells.
a_models <- c(
  "scBERT", "scGPT whole-human", "UCE 4-layer", "Geneformer-V2-104M",
  "scFoundation", "scANVI", "HVG-logistic"
)
a_df <- gse[match(a_models, gse$model), ]
a_long <- data.frame(
  model = rep(a_df$model, 2),
  split = rep(c("Random five-fold", "Leave-sample"), each = nrow(a_df)),
  value = c(a_df$random_percent, a_df$leave_sample_percent),
  family = rep(a_df$family, 2)
)
a_long$model <- factor(a_long$model, levels = a_df$model)
a <- ggplot(a_long, aes(x = value, y = model, colour = model)) +
  geom_line(aes(group = model), colour = "#B9B9B9", linewidth = 0.75) +
  geom_point(aes(shape = split), size = 2.6, fill = "white", stroke = 0.8) +
  scale_shape_manual(values = c("Random five-fold" = 21, "Leave-sample" = 16)) +
  scale_colour_manual(values = method_cols, guide = "none") +
  scale_x_continuous(limits = c(58, 96), breaks = seq(60, 95, 5)) +
  labs(
    title = "Independent families on raw-UMI utricle",
    subtitle = "Balanced logistic heads on frozen encodings",
    x = "Balanced accuracy (%)", y = NULL, shape = NULL,
    tag = "A"
  ) +
  theme_cell +
  theme(legend.position = "bottom")

# B: condition-direction asymmetry.
b_models <- setdiff(a_models, "scANVI")
b_df <- gse[match(b_models, gse$model), ]
b_long <- data.frame(
  model = rep(b_df$model, 2),
  direction = rep(c("od to vs", "vs to od"), each = nrow(b_df)),
  value = c(b_df$od_to_vs_percent, b_df$vs_to_od_percent)
)
b_long$model <- factor(b_long$model, levels = rev(b_models))
b <- ggplot(b_long, aes(x = value, y = model, colour = direction, shape = direction)) +
  geom_line(aes(group = model), colour = "#C8C8C8", linewidth = 0.8) +
  geom_point(size = 2.7, stroke = 0.8) +
  scale_colour_manual(values = c("od to vs" = "#0E8B88", "vs to od" = "#E37632")) +
  scale_shape_manual(values = c("od to vs" = 16, "vs to od" = 17)) +
  scale_x_continuous(limits = c(45, 95), breaks = seq(50, 95, 5)) +
  labs(
    title = "Condition transfer is direction-dependent",
    subtitle = "Frozen heads under exchanged train/test conditions",
    x = "Balanced accuracy (%)", y = NULL,
    colour = NULL, shape = NULL, tag = "B"
  ) +
  theme_cell +
  theme(legend.position = "bottom")

# C: human liver visibility has different gene and expression denominators.
c_map <- c(
  "Geneformer_gc30M" = "Geneformer-30M",
  "Geneformer_gc104M" = "Geneformer-104M",
  "scGPT_whole_human" = "scGPT whole-human",
  "scGPT_census" = "scGPT Census",
  "scFoundation" = "scFoundation",
  "UCE4layer" = "UCE 4-layer",
  "scBERT" = "scBERT"
)
c_df <- vis[match(names(c_map), vis$model), ]
c_long <- data.frame(
  model = rep(unname(c_map), 2),
  metric = rep(c("Gene-level visibility", "Expression-weighted visibility"), each = nrow(c_df)),
  value = c(c_df$gene_level_visibility_percent, c_df$expression_mass_pooled_percent)
)
c_long$model <- factor(c_long$model, levels = rev(unname(c_map)))
c <- ggplot(c_long, aes(x = value, y = model, colour = metric, shape = metric)) +
  geom_line(aes(group = model), colour = "#BDBDBD", linewidth = 0.8) +
  geom_point(size = 2.8, stroke = 0.8) +
  scale_colour_manual(values = c(
    "Gene-level visibility" = "#D4A21C",
    "Expression-weighted visibility" = "#6A4C93"
  )) +
  scale_shape_manual(values = c("Gene-level visibility" = 17, "Expression-weighted visibility" = 16)) +
  scale_x_continuous(limits = c(48, 102), breaks = seq(50, 100, 10)) +
  labs(
    title = "Gene coverage differs from expression capture",
    subtitle = "8,444 liver cells; 32,088 genes; raw counts",
    x = "Visibility (%)", y = NULL,
    colour = NULL, shape = NULL, tag = "C"
  ) +
  theme_cell +
  theme(legend.position = "bottom")

# D: balanced liver transfer under random and donor holdout.
d_order <- c(
  "scBERT", "HVG-KNN", "HVG-logistic", "PCA50-HVG-logistic",
  "UCE", "scFoundation"
)
d_df <- liver[match(d_order, liver$model), ]
d_long <- data.frame(
  model = rep(d_df$model, 2),
  split = rep(c("Random five-fold", "Leave-donor"), each = nrow(d_df)),
  value = c(d_df$random_percent, d_df$leave_donor_percent)
)
d_long$model <- factor(d_long$model, levels = d_df$model)
d <- ggplot(d_long, aes(x = value, y = model, fill = split)) +
  geom_line(aes(group = model), colour = "#BDBDBD", linewidth = 0.8) +
  geom_point(aes(shape = split, fill = split), size = 2.9, colour = "black", stroke = 0.55) +
  scale_shape_manual(values = c("Random five-fold" = 21, "Leave-donor" = 24)) +
  scale_fill_manual(values = c("Random five-fold" = "#D4A21C", "Leave-donor" = "#0E8B88")) +
  scale_x_continuous(limits = c(63, 96), breaks = seq(65, 95, 5)) +
  labs(
    title = "Human liver: third complete transcriptome",
    subtitle = "600 donor-balanced cells; six broad classes",
    x = "Balanced accuracy (%)", y = NULL,
    fill = NULL, shape = NULL, tag = "D"
  ) +
  theme_cell +
  theme(legend.position = "bottom")

figure <- (a + b) / (c + d) +
  plot_layout(heights = c(1, 1.04)) +
  plot_annotation(
    caption = "Independent families and a third complete transcriptome refine the transportability envelope. Points summarize frozen representations with identical labels and partitions."
  ) &
  theme(
    text = element_text(family = FONT, colour = "black"),
    plot.caption = element_text(family = FONT, colour = "black", size = 6.5, hjust = 0)
  )

stem <- file.path(OUT, "figure_7_independent_families_third_tissue")
svglite(paste0(stem, ".svg"), width = 7.2, height = 6.2, bg = "white")
print(figure); dev.off()
pdf(paste0(stem, ".pdf"), width = 7.2, height = 6.2, bg = "white", useDingbats = FALSE)
print(figure); dev.off()
ragg::agg_tiff(paste0(stem, ".tiff"), width = 7.2, height = 6.2, units = "in", res = 600, background = "white", compression = "lzw")
print(figure); dev.off()
ragg::agg_png(paste0(stem, ".png"), width = 7.2, height = 6.2, units = "in", res = 300, background = "white")
print(figure); dev.off()
print(paste0("Wrote ", stem, ".{svg,pdf,tiff,png}"))
