build_extended_figures <- function() {
  model_map <- c(
    Geneformer_V2_104M = "Geneformer",
    scGPT_whole_human = "scGPT"
  )
  method_map <- c(
    geneformer = "Geneformer",
    scgpt = "scGPT",
    HVG2000_logistic = "HVG-logistic",
    scANVI_B = "scANVI"
  )

  # Extended Data Figure 1
  ed1 <- read_source("outputs/manuscript_figures_extended/ed1_conventional_baselines_source.csv")
  ed1[, `:=`(
    model = factor(
      c(
        hvg2000_knn5_cosine = "HVG-KNN",
        hvg2000_logreg = "HVG-logistic",
        marker_score_nearest_centroid = "Marker-score",
        pca50_hvg2000_logreg = "PCA50-HVG-logistic"
      )[model],
      levels = c("HVG-KNN", "Marker-score", "HVG-logistic", "PCA50-HVG-logistic")
    ),
    scheme = factor(
      c(
        stratified5 = "Random five-fold",
        leave_one_sample = "Leave-sample",
        cross_condition = "Condition transfer"
      )[scheme],
      levels = c("Random five-fold", "Leave-sample", "Condition transfer")
    ),
    ba = balanced_accuracy * 100,
    lo = balanced_accuracy_lo95 * 100,
    hi = balanced_accuracy_hi95 * 100
  )]
  method_fill <- c(
    "HVG-KNN" = PAL$hvg_knn,
    "Marker-score" = PAL$accent,
    "HVG-logistic" = PAL$hvg_logistic,
    "PCA50-HVG-logistic" = PAL$geneformer
  )
  pe1a <- ggplot(ed1, aes(x = scheme, y = ba, fill = model)) +
    geom_errorbar(
      aes(ymin = lo, ymax = hi, group = model),
      position = position_dodge(width = 0.68), width = 0.14, colour = "black", linewidth = 0.32
    ) +
    geom_point(
      position = position_dodge(width = 0.68), shape = 21,
      size = 2.25, colour = "black", stroke = 0.2
    ) +
    scale_fill_manual(values = method_fill, name = NULL) +
    scale_y_continuous(limits = c(60, 98), breaks = seq(60, 95, 5)) +
    labs(title = "Conventional expression-space baselines", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub +
    theme(axis.text.x = element_text(angle = 18, hjust = 1), legend.position = "bottom") +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))

  paired <- read_source("outputs/manuscript_figures_extended/ed1_paired_contrast_source.csv")
  paired[, label := c(
    stratified5 = "Random five-fold",
    leave_one_sample = "Leave-sample",
    od_to_vs = "od to vs",
    vs_to_od = "vs to od"
  )[fifelse(scheme == "cross_condition", direction, scheme)]]
  paired[, label := factor(label, levels = rev(c("vs to od", "od to vs", "Leave-sample", "Random five-fold")))]
  paired[, `:=`(
    delta = delta_foundation_minus_baseline * 100,
    lo = delta_lo95 * 100,
    hi = delta_hi95 * 100
  )]
  pe1b <- ggplot(paired, aes(y = label, x = delta, fill = delta < 0)) +
    geom_col(width = 0.56, colour = "black", linewidth = 0.2, show.legend = FALSE) +
    geom_errorbarh(
      aes(xmin = lo, xmax = hi), height = 0.15, colour = "black", linewidth = 0.38
    ) +
    geom_vline(xintercept = 0, colour = "black", linewidth = 0.4) +
    scale_fill_manual(values = c(`TRUE` = PAL$scgpt, `FALSE` = PAL$primary)) +
    scale_x_continuous(limits = c(-45, 3), breaks = seq(-40, 0, 10)) +
    labs(title = "Paired contrast: Geneformer minus HVG-logistic", x = "Change in balanced accuracy (percentage points)", y = NULL) +
    theme_pub

  fig_ed1 <- (pe1a | pe1b) +
    plot_layout(widths = c(1.15, 1)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig_ed1, "extended_data_1_conventional_baselines", 6.46, 2.60,
    panel_ids = c("a", "b"), row_groups = list(c("a", "b"))
  )

  # Extended Data Figure 2
  message("Building ED2 data")
  mod <- read_source("outputs/manuscript_figures_extended/ed2_module_retention_source.csv")
  module_map <- c(
    mechanotransduction = "Mechanotransduction",
    ihc_ohc_maturation = "IHC/OHC maturation",
    synapse_ion_channels = "Synapse / ion channels",
    development_transcription = "Development / TFs",
    classic_hair_markers = "Classic hair markers",
    hereditary_deafness_panelapp = "Hereditary deafness"
  )
  policy_map <- c(
    NCBI_single = "NCBI single",
    gOrth_unique = "g:Orth",
    HCOP_strict_single = "HCOP strict",
    HCOP_primary_supported = "HCOP primary"
  )
  mod[, `:=`(
    module_lab = factor(module_map[module], levels = rev(unname(module_map))),
    policy_lab = factor(policy_map[resource_policy], levels = c("NCBI single", "g:Orth", "HCOP strict", "HCOP primary")),
    expression_pct = expression_fraction_mapped * 100
  )]
  pal2 <- sequential_palette("#F4F1EA", "#005A6B")
  mod[, fill_hex := pal2[pmin(256, pmax(1, round(rescale(expression_pct, to = c(1, 256)))))]]
  mod[, text_col := contrast_text(fill_hex, threshold = 0.42)]
  pe2a <- ggplot(mod, aes(x = policy_lab, y = module_lab)) +
    geom_tile(aes(fill = expression_pct), colour = "white", linewidth = 0.5) +
    geom_text(
      aes(label = sprintf("%.2f", expression_pct), colour = text_col),
      family = FONT, size = 2.05, fontface = "bold"
    ) +
    scale_colour_identity() +
    scale_fill_gradientn(colours = pal2, limits = c(0, 100), name = "Expression retention (%)") +
    labs(title = "Functional-module expression retention", x = NULL, y = NULL) +
    theme_pub +
    theme(axis.text.x = element_text(angle = 22, hjust = 1))
  message("ED2 panel a")

  or <- read_source("outputs/manuscript_figures_extended/ed2_adjusted_module_or_source.csv")
  or[, `:=`(
    module_lab = factor(module_map[module], levels = rev(unname(module_map))),
    or = odds_ratio_hcop_single_mapping,
    lo = or_lo95,
    hi = or_hi95,
    q = fifelse(q_value_bh < 0.001, "q<0.001", sprintf("q=%.3f", q_value_bh))
  )]
  pe2b <- ggplot(or, aes(x = or, y = module_lab)) +
    geom_vline(xintercept = 1, linetype = "22", colour = "black", linewidth = 0.35) +
    geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.14, colour = "black", linewidth = 0.38) +
    geom_point(aes(fill = or), shape = 21, size = 2.7, colour = "black", stroke = 0.24) +
    geom_text(aes(label = q), x = 1.82, family = FONT, size = 1.85, colour = "black") +
    scale_fill_gradient2(
      low = PAL$primary, mid = "#F4F1EA", high = PAL$scgpt,
      midpoint = 1, trans = "log10", name = "OR"
    ) +
    scale_x_log10(limits = c(0.018, 4.2), breaks = c(0.03, 0.1, 0.3, 1, 3)) +
    labs(title = "Adjusted strict-single odds ratio", x = "Odds ratio (log scale)", y = NULL) +
    theme_pub +
    theme(legend.position = "none")
  message("ED2 panel b")

  bio <- read_source("outputs/manuscript_figures_extended/ed2_biotype_retention_source.csv")
  bio_long <- data.table::melt(
    bio,
    id.vars = "biotype",
    measure.vars = c("hcop_single_expression_fraction", "hcop_primary_expression_fraction"),
    variable.name = "policy", value.name = "retention"
  )
  bio_long[, `:=`(
    policy = factor(fifelse(policy == "hcop_single_expression_fraction", "HCOP strict", "HCOP primary"),
                    levels = c("HCOP strict", "HCOP primary")),
    retention_pct = retention * 100,
    biotype_lab = factor(
      c(
        `protein-coding` = "Protein-coding",
        ncRNA = "ncRNA",
        pseudo = "Pseudogene",
        unknown = "Unknown",
        other = "Other",
        rRNA = "rRNA",
        snRNA = "snRNA",
        snoRNA = "snoRNA"
      )[biotype]
    )
  )]
  bio_cols <- c(
    "Protein-coding" = PAL$primary, "ncRNA" = PAL$scgpt, "Pseudogene" = PAL$accent,
    "Unknown" = PAL$hvg_logistic, "Other" = PAL$hvg_knn, "rRNA" = "#B58B85",
    "snRNA" = "#7D8FA3", "snoRNA" = "#7A9C8A"
  )
  pe2c <- ggplot(bio_long, aes(x = policy, y = retention_pct, colour = biotype_lab, group = biotype_lab)) +
    geom_line(linewidth = 0.52) +
    geom_point(aes(fill = biotype_lab), shape = 21, size = 1.55, colour = "black", stroke = 0.16) +
    scale_colour_manual(values = bio_cols, name = NULL) +
    scale_fill_manual(values = bio_cols, name = NULL) +
    labs(title = "Biotype retention under candidate policy", x = NULL, y = "Retention (%)") +
    theme_pub +
    theme(legend.position = "bottom", legend.text = element_text(size = 5.15)) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE), fill = "none")
  message("ED2 panel c")

  pe2a <- pe2a + labs(tag = "A")
  pe2b <- pe2b + labs(tag = "B")
  pe2c <- pe2c + labs(tag = "C")
  fig_ed2 <- patchwork::wrap_plots(
    pe2a, pe2b, pe2c, design = "AA\nBC", heights = c(1.05, 1)
  )
  message("ED2 combined")
  finish_figure(
    fig_ed2, "extended_data_2_module_mapping_loss", 6.46, 3.09,
    panel_ids = c("a", "b", "c"),
    exemptions = list(list(
      panels = c("a"), checks = c("column"),
      reason = "Panel a is a full-width hero heatmap; panels b and c form the aligned lower row."
    ))
  )

  # Extended Data Figure 3
  risk <- read_source("outputs/manuscript_figures_extended/ed3_risk_validation_source.csv")
  val_map <- c(
    utricle_leave_one_sample = "Utricle\nleave-sample",
    tissue_to_organoid = "Tissue to\norganoid",
    organoid_to_tissue = "Organoid to\ntissue"
  )
  risk[, `:=`(
    validation_lab = factor(val_map[validation], levels = unname(val_map)),
    model_lab = factor(c(Geneformer_V2_104M = "Geneformer", scGPT_whole_human = "scGPT")[model])
  )]
  auroc_long <- data.table::melt(
    risk,
    id.vars = c("validation_lab", "model_lab"),
    measure.vars = c("risk_auroc", "simple_auroc"),
    variable.name = "score", value.name = "auroc"
  )
  auroc_long[, score := factor(fifelse(score == "risk_auroc", "Six-feature composite", "Simple probability"),
                               levels = c("Simple probability", "Six-feature composite"))]
  score_cols <- c("Simple probability" = PAL$hvg_knn, "Six-feature composite" = PAL$scanvi)
  pe3a <- ggplot(auroc_long, aes(y = interaction(validation_lab, model_lab, sep = " | "), x = auroc, colour = score)) +
    geom_segment(
      data = dcast(auroc_long, validation_lab + model_lab ~ score, value.var = "auroc"),
      aes(
        y = interaction(validation_lab, model_lab, sep = " | "),
        yend = interaction(validation_lab, model_lab, sep = " | "),
        x = `Simple probability`, xend = `Six-feature composite`
      ),
      inherit.aes = FALSE, colour = "#788288", linewidth = 0.55
    ) +
    geom_point(aes(fill = score), shape = 21, size = 2.2, colour = "black", stroke = 0.2) +
    scale_colour_manual(values = score_cols, name = NULL) +
    scale_fill_manual(values = score_cols, name = NULL) +
    scale_x_continuous(limits = c(0.6, 0.9), breaks = seq(0.6, 0.9, 0.1)) +
    labs(title = "AUROC: simple versus composite score", x = "AUROC", y = NULL) +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal") +
    guides(colour = "none", fill = guide_legend(nrow = 1))

  cal_long <- data.table::melt(
    risk,
    id.vars = c("validation_lab", "model_lab"),
    measure.vars = c(
      "risk_brier", "risk_ece_quantile10",
      "simple_brier", "simple_ece_quantile10"
    ),
    variable.name = "metric", value.name = "value"
  )
  cal_long[, score := fifelse(grepl("^risk_", metric), "Six-feature composite", "Simple probability")]
  brier <- cal_long[grepl("brier", metric), .(validation_lab, model_lab, score, brier = value)]
  ece <- cal_long[grepl("ece", metric), .(validation_lab, model_lab, score, ece = value)]
  cal <- merge(brier, ece, by = c("validation_lab", "model_lab", "score"))
  pe3b <- ggplot(cal, aes(x = brier, y = ece, colour = model_lab, shape = score)) +
    geom_point(size = 2.65, stroke = 0) +
    facet_wrap(~validation_lab, nrow = 1) +
    scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    scale_shape_manual(values = c(`Simple probability` = 16, `Six-feature composite` = 17), name = NULL) +
    scale_x_continuous(limits = c(0.08, 0.40), breaks = seq(0.1, 0.4, 0.1)) +
    scale_y_continuous(limits = c(0.05, 0.40), breaks = seq(0.1, 0.4, 0.1)) +
    labs(title = "Calibration tradeoff", x = "Brier score", y = "Expected calibration error") +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal", legend.box = "vertical") +
    guides(colour = guide_legend(order = 1, nrow = 1), shape = guide_legend(order = 2, nrow = 1))

  fig_ed3 <- (pe3a | pe3b) +
    plot_layout(widths = c(1, 1.1)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig_ed3, "extended_data_3_risk_calibration", 6.46, 2.69,
    panel_ids = c("a", "b"), row_groups = list(c("a", "b")),
    exemptions = list(list(
      panels = c("a", "b"), checks = c("panel-width"),
      reason = "Panel b contains the shared calibration legend and three validation facets."
    ))
  )

  # Extended Data Figure 4
  stage_counts <- read_source("outputs/manuscript_figures/figure2a_source_data.csv")
  label_map <- c(
    Hair_cell = "Hair",
    Prosensory_or_support = "Support",
    Kolliker_organ = "KO",
    Cochlear_roof = "Roof",
    Unassigned_low_confidence = "Unassigned"
  )
  stage_counts[, `:=`(
    stage_num = match(stage, c("E14", "E16", "P1", "P7")),
    label = factor(label_map[label], levels = rev(unname(label_map)))
  )]
  count_cols <- c(
    "Hair" = PAL$primary,
    "Support" = PAL$scgpt,
    "KO" = PAL$accent,
    "Roof" = PAL$hvg_logistic,
    "Unassigned" = PAL$hvg_knn
  )
  stage_counts[, label_order := as.integer(label)]
  data.table::setorder(stage_counts, stage_num, label_order)
  stage_counts[, ymax := cumsum(cells), by = stage_num]
  stage_counts[, ymin := ymax - cells]
  pe4a <- ggplot(stage_counts, aes(x = stage_num, y = cells, fill = label)) +
    geom_ribbon(
      aes(x = stage_num, ymin = ymin, ymax = ymax, fill = label, group = label),
      colour = "white", linewidth = 0.16
    ) +
    scale_fill_manual(
      values = count_cols, name = NULL,
      breaks = c("Hair", "Support", "KO", "Roof", "Unassigned")
    ) +
    scale_x_continuous(breaks = 1:4, labels = c("E14", "E16", "P1", "P7"), expand = c(0.01, 0.01)) +
    scale_y_continuous(labels = label_comma()) +
    labs(title = "Cell-state composition", x = NULL, y = "Cells") +
    theme_pub +
    theme(
      legend.position = "bottom",
      legend.text = element_text(size = 4.8),
      legend.key.size = unit(2.2, "mm"),
      legend.spacing.x = unit(0.8, "mm")
    ) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))

  stage_vis <- read_source("outputs/manuscript_figures/figure2b_source_data.csv")
  stage_vis[, `:=`(
    stage = factor(stage, levels = c("E14", "E16", "P1", "P7")),
    source = factor(fifelse(source == "ncbi", "NCBI", "HCOP"), levels = c("NCBI", "HCOP")),
    model = factor(c(Geneformer_gc104M = "Geneformer", scGPT_whole_human = "scGPT")[model],
                   levels = c("Geneformer", "scGPT")),
    expression_pct = visible_expression_fraction * 100,
    row_lab = paste(fifelse(source == "ncbi", "NCBI", "HCOP"),
                    c(Geneformer_gc104M = "Geneformer", scGPT_whole_human = "scGPT")[model], sep = " | ")
  )]
  stage_vis[, row_lab := factor(row_lab, levels = rev(c("NCBI | Geneformer", "NCBI | scGPT", "HCOP | Geneformer", "HCOP | scGPT")))]
  stage_vis[, fill_hex := pal2[pmin(256, pmax(1, round(rescale(expression_pct, limits = c(60, 100), to = c(1, 256)))))]]
  stage_vis[, text_col := contrast_text(fill_hex, threshold = 0.42)]
  pe4b <- ggplot(stage_vis, aes(x = stage, y = row_lab)) +
    geom_tile(aes(fill = expression_pct), colour = "white", linewidth = 0.45) +
    geom_text(
      aes(label = sprintf("%.2f", expression_pct), colour = text_col),
      family = FONT, size = 2.0, fontface = "bold"
    ) +
    scale_colour_identity() +
    scale_fill_gradientn(colours = pal2, limits = c(60, 100), name = "Expression retention (%)") +
    labs(title = "Developmental-stage visibility", x = NULL, y = NULL) +
    theme_pub +
    theme(axis.text.x = element_text(angle = 20, hjust = 1))

  stage_auc <- read_source("outputs/manuscript_figures/figure2c_source_data.csv")
  stage_auc[, `:=`(
    stage_num = match(stage, c("E14", "E16", "P1", "P7")),
    auroc = fraction
  )]
  pe4c <- ggplot(stage_auc, aes(x = stage_num, y = auroc)) +
    geom_area(fill = PAL$primary, alpha = 0.18, colour = NA) +
    geom_line(colour = "black", linewidth = 0.48) +
    geom_point(shape = 21, fill = PAL$primary, colour = "black", size = 2.25, stroke = 0.22) +
    geom_hline(yintercept = 0.5, linetype = "22", colour = "#737B80", linewidth = 0.35) +
    scale_x_continuous(breaks = 1:4, labels = c("E14", "E16", "P1", "P7"), expand = c(0.08, 0.08)) +
    scale_y_continuous(limits = c(0.45, 1.03), breaks = seq(0.5, 1.0, 0.1)) +
    labs(title = "Held-out AUROC", x = NULL, y = "AUROC") +
    theme_pub

  fig_ed4 <- (pe4a | pe4b | pe4c) +
    plot_layout(widths = c(1.05, 0.98, 0.92)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig_ed4, "extended_data_4_scale_stage_replication", 6.46, 2.56,
    panel_ids = c("a", "b", "c"),
    row_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("b", "c"), checks = c("panel-width"),
      reason = "Panel a retains the composition legend and counts axis; panels b and c carry the compact heatmap and trajectory axes."
    ), list(
      panels = c("a", "b", "c"), checks = c("horizontal-gutter"),
      reason = "The composition panel carries a multi-row legend, while the heatmap and trajectory panels use compact legends and shared row alignment."
    ))
  )

  # Extended Data Figure 5
  utr <- read_source("outputs/manuscript_figures/figure3a_source_data.csv")
  scheme_map <- c(
    random_cell_5fold = "Random cell",
    GroupKFold_8_samples = "Leave-sample",
    od_to_vs = "od to vs",
    vs_to_od = "vs to od"
  )
  utr[, `:=`(
    model = factor(model_map[model], levels = c("Geneformer", "scGPT")),
    scheme_lab = factor(scheme_map[train_test], levels = rev(c("Random cell", "Leave-sample", "od to vs", "vs to od"))),
    ba = balanced_accuracy * 100,
    lo = balanced_accuracy_lo95 * 100,
    hi = balanced_accuracy_hi95 * 100
  )]
  pe5a <- ggplot(utr, aes(y = scheme_lab, x = ba, colour = model)) +
    geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.14, linewidth = 0.35, position = position_dodge(width = 0.48)) +
    geom_point(aes(fill = model, size = n_test), shape = 21, colour = "black", stroke = 0.2,
               position = position_dodge(width = 0.48)) +
    scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    scale_size_continuous(range = c(2.1, 3.3), guide = "none") +
    scale_x_continuous(limits = c(45, 95), breaks = seq(50, 90, 10)) +
    labs(title = "Human utricle transfer", x = "Balanced accuracy (%)", y = NULL) +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal")

  trans <- read_source("outputs/manuscript_figures/figure3b_source_data.csv")
  transfer <- trans[scheme %in% c("tissue_leave_sample", "tissue_to_organoid", "organoid_leave_sample", "organoid_to_tissue")]
  transfer[, `:=`(
    model = factor(model_map[model], levels = c("Geneformer", "scGPT")),
    family = factor(fifelse(grepl("^tissue", scheme), "Tissue", "Organoid"), levels = c("Tissue", "Organoid")),
    transfer = factor(fifelse(grepl("leave_sample", scheme), "Within", "Directed"),
                      levels = c("Within", "Directed")),
    ba = balanced_accuracy * 100,
    lo = balanced_accuracy_lo95 * 100,
    hi = balanced_accuracy_hi95 * 100
  )]
  transfer[, group := interaction(model, family, drop = TRUE)]
  pe5b <- ggplot(transfer, aes(x = transfer, y = ba, colour = model, group = model)) +
    geom_line(linewidth = 0.55, position = position_dodge(width = 0.32)) +
    geom_errorbar(
      aes(ymin = lo, ymax = hi), width = 0.12, linewidth = 0.3,
      position = position_dodge(width = 0.32)
    ) +
    geom_point(aes(fill = model), shape = 21, colour = "black", size = 2.0,
               stroke = 0.18, position = position_dodge(width = 0.32)) +
    facet_wrap(~family, nrow = 1) +
    scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    scale_y_continuous(limits = c(58, 100), breaks = seq(60, 100, 10)) +
    labs(title = NULL, x = NULL, y = "Balanced accuracy (%)") +
    theme_pub

  hair <- read_source("outputs/manuscript_figures/figure3c_source_data.csv")
  hair <- hair[scheme %in% c("tissue_to_organoid", "organoid_to_tissue")]
  hair[, model := factor(model_map[model], levels = c("Geneformer", "scGPT"))]
  hair_delta <- dcast(hair, model ~ scheme, value.var = "f1")
  hair_delta[, `:=`(
    from = tissue_to_organoid * 100,
    to = organoid_to_tissue * 100,
    delta = (organoid_to_tissue - tissue_to_organoid) * 100
  )]
  pe5c <- ggplot(hair_delta, aes(y = model, x = delta, fill = model)) +
    geom_col(width = 0.5, colour = "black", linewidth = 0.2) +
    geom_vline(xintercept = 0, colour = "black", linewidth = 0.38) +
    geom_text(
      aes(label = sprintf("%.2f to %.2f", from, to), hjust = -0.08),
      family = FONT, size = 2.1, colour = "black"
    ) +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    scale_x_continuous(limits = c(0, 67), breaks = seq(0, 60, 20)) +
    labs(title = "Hair-cell F1 shift", x = "Change in F1 (percentage points)", y = NULL) +
    theme_pub

  fig_ed5 <- (pe5a | pe5b | pe5c) +
    plot_layout(widths = c(1.08, 1.02, 0.9)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig_ed5, "extended_data_5_tissue_organoid_transfer", 6.46, 2.56,
    panel_ids = c("a", "b", "c"),
    row_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("b", "c"), checks = c("panel-width"),
      reason = "Panel a carries the shared utricle legend and long scheme labels; panels b and c use compact directional panels."
    ), list(
      panels = c("a", "b", "c"), checks = c("horizontal-gutter"),
      reason = "Panel a carries the shared transfer legend and axis title, while panels b and c use compact faceted and directional labels."
    ))
  )

  # Extended Data Figure 6
  ext <- read_source("outputs/manuscript_figures/figure7_external_source_to_target_source.csv")
  metrics <- data.table::melt(
    ext,
    id.vars = "model",
    measure.vars = c("balanced_accuracy", "macro_f1", "hair_recall", "supporting_recall"),
    variable.name = "metric", value.name = "value"
  )
  metric_map <- c(
    balanced_accuracy = "Balanced\naccuracy",
    macro_f1 = "Macro-F1",
    hair_recall = "Hair\nrecall",
    supporting_recall = "Support\nrecall"
  )
  metrics[, `:=`(
    model_lab = factor(method_map[model], levels = rev(c("HVG-logistic", "Geneformer", "scGPT", "scANVI"))),
    metric = factor(metric_map[metric], levels = c("Balanced\naccuracy", "Macro-F1", "Hair\nrecall", "Support\nrecall")),
    value_pct = value * 100
  )]
  metrics[, fill_hex := pal2[pmin(256, pmax(1, round(rescale(value_pct, limits = c(55, 100), to = c(1, 256)))))]]
  metrics[, text_col := contrast_text(fill_hex, threshold = 0.43)]
  pe6a <- ggplot(metrics, aes(x = metric, y = model_lab)) +
    geom_tile(aes(fill = value_pct), colour = "white", linewidth = 0.5) +
    geom_text(
      aes(label = sprintf("%.2f", value_pct), colour = text_col),
      family = FONT, size = 2.0, fontface = "bold"
    ) +
    scale_colour_identity() +
    scale_fill_gradientn(colours = pal2, limits = c(55, 100), name = "Percent") +
    labs(title = "Source-to-target external performance", x = NULL, y = NULL) +
    theme_pub +
    theme(axis.text.x = element_text(angle = 0, hjust = 0.5, size = 5.5))

  groups <- read_source("outputs/manuscript_figures/figure7_external_group_source.csv")
  # Held-out rows are shown separately in panel c from the leave-sample source.
  groups <- groups[!grepl("^held_out_", group)]
  groups[, `:=`(
    model_lab = factor(method_map[model], levels = c("HVG-logistic", "Geneformer", "scGPT", "scANVI")),
    group = factor(group, levels = c("Time0", "Control", "Treated")),
    ba = balanced_accuracy * 100
  )]
  pe6b <- ggplot(groups, aes(x = group, y = ba, fill = model_lab)) +
    geom_point(
      shape = 21, size = 2.25, colour = "black", stroke = 0.2,
      position = position_dodge(width = 0.66)
    ) +
    geom_hline(yintercept = 50, linetype = "22", colour = "#737B80", linewidth = 0.35) +
    scale_fill_manual(values = METHOD_COLS[c("HVG-logistic", "Geneformer", "scGPT", "scANVI")], name = NULL) +
    scale_y_continuous(limits = c(45, 102), breaks = seq(50, 100, 10)) +
    labs(title = "External condition strata", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal") +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))

  leave <- read_source("outputs/manuscript_figures/figure7_external_leave_sample_source.csv")
  leave[, `:=`(
    model_lab = factor(method_map[model], levels = c("HVG-logistic", "Geneformer", "scGPT")),
    sample_lab = factor(
      c(
        GSM7805921_time0_2 = "Time0",
        GSM7805922_control_1 = "Control",
        GSM7807925_treated_2 = "Treated",
        GSM7805925_treated_2 = "Treated"
      )[held_out_sample],
      levels = c("Time0", "Control", "Treated")
    ),
    ba = balanced_accuracy * 100,
    size_n = n / max(n)
  )]
  pe6c <- ggplot(leave, aes(x = sample_lab, y = ba, colour = model_lab, group = model_lab)) +
    geom_line(linewidth = 0.56) +
    geom_point(aes(fill = model_lab, size = size_n), shape = 21, colour = "black", stroke = 0.2) +
    scale_colour_manual(values = c(`HVG-logistic` = PAL$hvg_logistic, Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    scale_fill_manual(values = c(`HVG-logistic` = PAL$hvg_logistic, Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    scale_size_continuous(range = c(1.8, 3.2), guide = "none") +
    scale_y_continuous(limits = c(45, 100), breaks = seq(50, 100, 10)) +
    labs(title = "Donor-proxy holdout", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub

  fig_ed6 <- (pe6a | pe6b | pe6c) +
    plot_layout(widths = c(1.08, 1.03, 0.89)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig_ed6, "extended_data_6_independent_adult_utricle", 6.46, 2.69,
    panel_ids = c("a", "b", "c"),
    row_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("b", "c"), checks = c("panel-width"),
      reason = "Panel a carries the external-performance color scale; panels b and c carry the shared model legend and donor-proxy strata."
    ), list(
      panels = c("a", "b", "c"), checks = c("horizontal-gutter"),
      reason = "Panel a carries the metric color scale, panel b the shared model legend, and panel c compact donor-proxy labels."
    ))
  )

  # Extended Data Figure 7
  arm_map <- c(
    random_init = "Random initialization",
    inner_ear_pretrained = "Real inner-ear corpus",
    shuffled_pretrained = "Shuffled matched corpus"
  )
  arm_cols <- c(
    "Random initialization" = PAL$random,
    "Real inner-ear corpus" = PAL$inner,
    "Shuffled matched corpus" = PAL$shuffled
  )
  geom <- read_source("work/wp7/matched_pretraining/synthesis/matched_pretraining_embedding_geometry_summary.csv")
  geom[, `:=`(
    arm_lab = factor(arm_map[arm], levels = rev(unname(arm_map))),
    architecture = factor(architecture, levels = c("d64", "d128"))
  )]
  pe7a <- ggplot(geom, aes(y = architecture, x = effective_rank_mean, fill = arm_lab)) +
    geom_errorbarh(
      aes(xmin = effective_rank_min, xmax = effective_rank_max, group = arm_lab),
      position = position_dodge(width = 0.56), height = 0.13, colour = "black", linewidth = 0.3
    ) +
    geom_point(
      shape = 21, size = 2.25, colour = "black", stroke = 0.18,
      position = position_dodge(width = 0.56)
    ) +
    scale_fill_manual(values = arm_cols, name = NULL) +
    scale_x_continuous(limits = c(8, 62), breaks = seq(10, 60, 10)) +
    labs(title = "Human embedding geometry", x = "Effective rank", y = NULL) +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal") +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))

  abl <- read_source("work/wp7/matched_pretraining/enhanced/matched_pretraining_ablation_summary.csv")
  abl[, `:=`(
    arm_lab = factor(arm_map[arm], levels = unname(arm_map)),
    architecture = factor(architecture, levels = c("d64", "d128")),
    ba = balanced_accuracy_mean * 100
  )]
  frozen <- abl[regime == "frozen"]
  test_map <- c(
    stratified5 = "Random",
    leave_one_sample = "Leave",
    cross_condition = "Condition"
  )
  frozen[, test_lab := factor(test_map[train_test], levels = c("Random", "Leave", "Condition"))]
  pe7b <- ggplot(frozen, aes(x = test_lab, y = ba, colour = arm_lab, group = arm_lab)) +
    geom_line(linewidth = 0.52) +
    geom_errorbar(
      aes(ymin = balanced_accuracy_min * 100, ymax = balanced_accuracy_max * 100),
      width = 0.11, linewidth = 0.28
    ) +
    geom_point(aes(fill = arm_lab), shape = 21, size = 1.95, colour = "black", stroke = 0.16) +
    facet_wrap(~architecture, nrow = 1) +
    scale_colour_manual(values = arm_cols, guide = "none") +
    scale_fill_manual(values = arm_cols, guide = "none") +
    scale_y_continuous(limits = c(40, 85), breaks = seq(40, 80, 10)) +
    labs(title = "Frozen transfer", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub +
    theme(axis.text.x = element_text(angle = 42, hjust = 1, size = 5.5))

  fine_metrics <- read_source("work/wp7/matched_pretraining/enhanced/matched_pretraining_ablation_metrics.csv")
  fine <- fine_metrics[regime == "finetuned"]
  fine[, `:=`(
    arm_lab = factor(arm_map[arm], levels = unname(arm_map)),
    architecture = factor(architecture, levels = c("d64", "d128"))
  )]
  budget_map <- c(`0.25` = "25% labels", all = "All labels")
  fine[, budget_lab := factor(budget_map[as.character(label_budget)], levels = c("25% labels", "All labels"))]
  fine_agg <- fine[, .(
    mean = mean(balanced_accuracy) * 100,
    sd = sd(balanced_accuracy) * 100
  ), by = .(architecture, arm_lab, budget_lab)]
  pe7c <- ggplot(fine_agg, aes(x = budget_lab, y = mean, colour = arm_lab, fill = arm_lab, group = arm_lab)) +
    geom_ribbon(aes(ymin = mean - sd, ymax = mean + sd), colour = NA, alpha = 0.15) +
    geom_line(linewidth = 0.55) +
    geom_point(aes(fill = arm_lab), shape = 21, size = 1.95, colour = "black", stroke = 0.16) +
    facet_wrap(~architecture, nrow = 1) +
    scale_colour_manual(values = arm_cols, guide = "none") +
    scale_fill_manual(values = arm_cols, guide = "none") +
    scale_y_continuous(limits = c(15, 80), breaks = seq(20, 80, 10)) +
    labs(title = "Full adaptation", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub

  perm <- read_source("work/wp7/matched_pretraining/enhanced/label_permutation_controls.csv")
  perm[, `:=`(
    arm_lab = factor(arm_map[arm], levels = unname(arm_map)),
    architecture = factor(architecture, levels = c("d64", "d128")),
    observed = observed_balanced_accuracy * 100,
    null_mean_pct = null_mean * 100,
    null_lo = null_lo95 * 100,
    null_hi = null_hi95 * 100,
    row_lab = factor(
      paste(architecture, arm_map[arm], sep = " | "),
      levels = rev(c(
        "d64 | Random initialization", "d64 | Real inner-ear corpus", "d64 | Shuffled matched corpus",
        "d128 | Random initialization", "d128 | Real inner-ear corpus", "d128 | Shuffled matched corpus"
      ))
    )
  )]
  pe7d <- ggplot(perm, aes(y = row_lab)) +
    geom_segment(
      aes(x = null_lo, xend = null_hi, yend = row_lab),
      colour = PAL$hvg_knn, linewidth = 2.3, lineend = "round"
    ) +
    geom_point(aes(x = null_mean_pct), shape = 21, size = 1.8, fill = PAL$hvg_knn, colour = "black", stroke = 0.18) +
    geom_point(aes(x = observed, fill = arm_lab), shape = 21, size = 2.35, colour = "black", stroke = 0.2) +
    scale_fill_manual(values = arm_cols, guide = "none") +
    scale_x_continuous(limits = c(15, 84), breaks = seq(20, 80, 10)) +
    labs(title = "Label-permutation specificity", x = "Balanced accuracy (%)", y = NULL) +
    theme_pub

  pe7a <- pe7a + labs(tag = "A")
  pe7b <- pe7b + labs(tag = "B")
  pe7c <- pe7c + labs(tag = "C")
  pe7d <- pe7d + labs(tag = "D")
  fig_ed7 <- patchwork::wrap_plots(pe7a, pe7b, pe7c, pe7d, ncol = 2, byrow = TRUE)
  finish_figure(
    fig_ed7, "extended_data_7_matched_pretraining", 6.46, 4.82,
    panel_ids = c("a", "b", "c", "d"),
    row_groups = list(c("a", "b"), c("c", "d")),
    column_groups = list(c("a", "c"), c("b", "d"))
  )
}
