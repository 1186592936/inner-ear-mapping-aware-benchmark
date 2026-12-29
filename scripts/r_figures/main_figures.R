build_main_figures <- function() {
  model_map <- c(
    Geneformer_gc30M = "Geneformer-30M",
    Geneformer_gc104M = "Geneformer-V2-104M",
    scGPT_whole_human = "scGPT whole-human",
    scGPT_census = "scGPT Census"
  )
  model_levels <- rev(unname(model_map))

  # Figure 1
  f1a <- read_source("outputs/manuscript_figures/figure1a_source_data.csv")
  cat_map <- c(
    A0_mouse_symbol_unresolved = "Unresolved mouse symbol",
    A_no_human_ortholog = "No human ortholog",
    C_single_ortholog_outside_vocab = "Outside vocabulary",
    D_single_ortholog_visible = "Visible"
  )
  f1a[, `:=`(
    model = factor(model_map[model], levels = model_levels),
    category = factor(cat_map[category], levels = unname(cat_map))
  )]
  cat_cols <- c(
    "Unresolved mouse symbol" = PAL$scgpt,
    "No human ortholog" = PAL$hvg_knn,
    "Outside vocabulary" = PAL$accent,
    "Visible" = PAL$primary
  )
  f1a[, text_col := contrast_text(unname(cat_cols[as.character(category)]))]
  f1a[, label := ifelse(percent >= 10, sprintf("%.2f%%", percent), "")]
  p1a <- ggplot(f1a, aes(x = percent, y = model, fill = category)) +
    geom_col(width = 0.68, colour = "black", linewidth = 0.18, position = position_stack(reverse = TRUE)) +
    scale_fill_manual(values = cat_cols, name = NULL) +
    scale_x_continuous(limits = c(0, 100.1), breaks = seq(0, 100, 25), expand = expansion(mult = c(0, 0.01))) +
    labs(title = "Gene-to-input pipeline", x = "Detected genes (%)", y = NULL) +
    theme_pub +
    theme(
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.box = "horizontal",
      legend.text = element_text(size = 5.35),
      legend.margin = margin(0, 0, 0, 0)
    ) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))

  f1b <- read_source("outputs/manuscript_figures/figure1b_source_data.csv")
  f1b[, `:=`(
    model = factor(model_map[model], levels = rev(unname(model_map))),
    group = factor(ifelse(group == "hair_cells", "Hair cells", "Non-hair cells"),
                   levels = c("Hair cells", "Non-hair cells"))
  )]
  group_cols <- c("Hair cells" = PAL$primary, "Non-hair cells" = PAL$scgpt)
  seg <- dcast(f1b, model ~ group, value.var = "visible_pct")
  p1b <- ggplot() +
    geom_segment(
      data = seg,
      aes(x = `Non-hair cells`, xend = `Hair cells`, y = model, yend = model),
      colour = "#737B80", linewidth = 0.55
    ) +
    geom_point(
      data = f1b,
      aes(x = visible_pct, y = model, fill = group),
      shape = 21, size = 2.5, colour = "black", stroke = 0.25
    ) +
    scale_fill_manual(values = group_cols, name = NULL) +
    scale_x_continuous(limits = c(89.9, 91.5), breaks = seq(90, 91.5, 0.5)) +
    labs(title = "Expression visibility", x = "Expression-weighted visibility (%)", y = NULL) +
    theme_pub +
    theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(),
          legend.position = "bottom", legend.direction = "horizontal") +
    guides(fill = guide_legend(nrow = 1))

  f1c <- read_source("outputs/manuscript_figures/figure1c_source_data.csv")
  f1c[, resource := factor(resource, levels = c("NCBI", "HCOP"))]
  policy <- data.table::melt(
    f1c,
    id.vars = "resource",
    measure.vars = c("single", "multiple", "none_unresolved"),
    variable.name = "policy", value.name = "percent"
  )
  policy[, policy := factor(
    fifelse(policy == "single", "Single", fifelse(policy == "multiple", "Multiple", "None/unresolved")),
    levels = c("Single", "Multiple", "None/unresolved")
  )]
  policy[, signed := fifelse(policy == "Single", percent, -percent)]
  policy_cols <- c("Single" = PAL$primary, "Multiple" = PAL$accent, "None/unresolved" = PAL$hvg_knn)
  policy[, text_col := contrast_text(unname(policy_cols[as.character(policy)]))]
  policy[, label := fifelse(percent >= 10, sprintf("%.2f%%", percent), "")]
  p1c <- ggplot(policy, aes(x = signed, y = resource, fill = policy)) +
    geom_col(width = 0.62, colour = "black", linewidth = 0.18, position = position_stack(reverse = TRUE)) +
    geom_vline(xintercept = 0, colour = "black", linewidth = 0.38) +
    scale_fill_manual(values = policy_cols, name = NULL) +
    scale_x_continuous(
      limits = c(-48, 82), breaks = seq(-40, 80, 40),
      labels = function(x) sprintf("%.0f", abs(x)),
      expand = expansion(mult = c(0.01, 0.01))
    ) +
    labs(title = "Ortholog policy", x = "Detected genes (%)", y = NULL) +
    theme_pub +
    theme(
      axis.text.y = element_blank(), axis.ticks.y = element_blank(),
      legend.position = "bottom", legend.direction = "horizontal",
      legend.text = element_text(size = 5.35)
    ) +
    guides(fill = guide_legend(nrow = 1))

  fig1 <- (p1a | p1b | p1c) +
    plot_layout(widths = c(1.22, 0.92, 0.92), guides = "keep") +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig1, "figure_1_mapping_architecture", 6.46, 2.47,
    panel_ids = c("a", "b", "c"),
    row_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("b", "c"), checks = c("panel-width"),
      reason = "Panel a retains model names; panels b and c use shared row categories with compact labels."
    ))
  )

  # Figure 2
  message("Building Figure 2")
  summary <- read_source("outputs/manuscript_figures/figure_controlled_interventions_summary_source.csv")
  policy_labels <- c(
    ncbi_single = "NCBI single",
    gorth_single = "g:Orth",
    hcop_single = "HCOP strict",
    hcop_primary_supported = "HCOP primary",
    ncbi_matched_drop_hcop_gap = "Matched drop",
    ncbi_token_count_matched = "Token-matched",
    ncbi_protein_coding_only = "Protein-only",
    ncbi_hair_marker_ablated = "Marker-ablated"
  )
  policy_levels <- unname(policy_labels)
  model_labels <- c(geneformer = "Geneformer", scgpt = "scGPT")
  data_model_labels <- c(Geneformer_V2_104M = "Geneformer", scGPT_whole_human = "scGPT")
  classifier_labels <- c(logreg_balanced = "Balanced logistic", knn5_cosine = "Cosine KNN")
  summary[, `:=`(
    policy_clean = factor(policy_labels[policy_clean], levels = policy_levels),
    model_lab = factor(model_labels[model], levels = unname(model_labels)),
    classifier_lab = factor(classifier_labels[classifier], levels = unname(classifier_labels)),
    row_lab = factor(
      paste(model_labels[model], ifelse(classifier == "logreg_balanced", "logistic", "KNN"), sep = " | "),
      levels = c("scGPT | KNN", "Geneformer | KNN", "scGPT | logistic", "Geneformer | logistic")
    )
  )]
  pal_seq <- sequential_palette("#F4F1EA", "#005A6B")
  summary[, fill_hex := pal_seq[pmin(256, pmax(1, round(rescale(balanced_accuracy_mean * 100, to = c(1, 256)))))], by = NULL]
  summary[, text_col := contrast_text(fill_hex)]
  p2a <- ggplot(summary, aes(x = policy_clean, y = row_lab, fill = balanced_accuracy_mean * 100)) +
    geom_tile(colour = "white", linewidth = 0.45) +
    geom_text(
      aes(label = sprintf("%.2f", balanced_accuracy_mean * 100), colour = text_col),
      family = FONT, size = 2.05, fontface = "bold"
    ) +
    scale_colour_identity() +
    scale_fill_gradientn(colours = pal_seq, limits = c(93, 100), name = "Balanced\naccuracy (%)") +
    labs(title = "Fixed-weight input intervention landscape", x = NULL, y = NULL) +
    theme_pub +
    theme(
      axis.text.x = element_text(angle = 25, hjust = 1),
      legend.position = "right",
      plot.title = element_text(size = 7.6)
    )

  raw <- read_source("work/wp6/controlled/controlled_intervention_metrics_by_seed.csv")
  raw[, `:=`(
    policy_clean = factor(policy_labels[sub("^(geneformer|scgpt)_", "", policy)], levels = policy_levels),
    model_lab = factor(model_labels[model], levels = unname(model_labels)),
    classifier_lab = factor(classifier_labels[classifier], levels = unname(classifier_labels))
  )]
  raw[, ba := balanced_accuracy * 100]
  mean_raw <- summary[, .(
    policy_clean,
    model_lab = factor(model_labels[model], levels = unname(model_labels)),
    classifier_lab = factor(classifier_labels[classifier], levels = unname(classifier_labels)),
    mean_ba = balanced_accuracy_mean * 100,
    sd_ba = balanced_accuracy_sd * 100
  )]
  make_trajectory <- function(classifier_code) {
    ggplot(
      raw[classifier == classifier_code],
      aes(x = policy_clean, y = ba, colour = model_lab, group = interaction(model_lab, seed))
    ) +
      geom_line(linewidth = 0.25, alpha = 0.22) +
      geom_point(size = 0.42, alpha = 0.32) +
      geom_errorbar(
        data = mean_raw[classifier_lab == classifier_labels[classifier_code]],
        aes(
          x = policy_clean,
          ymin = mean_ba - sd_ba,
          ymax = mean_ba + sd_ba,
          colour = model_lab,
          group = model_lab
        ),
        inherit.aes = FALSE, width = 0.12, linewidth = 0.35
      ) +
      geom_line(
        data = mean_raw[classifier_lab == classifier_labels[classifier_code]],
        aes(x = policy_clean, y = mean_ba, colour = model_lab, group = model_lab),
        inherit.aes = FALSE, linewidth = 0.72
      ) +
      geom_point(
        data = mean_raw[classifier_lab == classifier_labels[classifier_code]],
        aes(x = policy_clean, y = mean_ba, fill = model_lab),
        inherit.aes = FALSE, shape = 21, size = 1.7, colour = "black", stroke = 0.18
      ) +
      scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
      scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
      coord_cartesian(ylim = c(93.0, 100.0)) +
      labs(title = classifier_labels[classifier_code], x = NULL, y = "Balanced accuracy (%)") +
      theme_pub +
      theme(
        axis.text.x = element_text(angle = 28, hjust = 1),
        legend.position = "bottom",
        plot.title = element_text(size = 7.1, hjust = 0.5)
      )
  }
  p2a <- p2a + labs(tag = "A")
  p2b <- make_trajectory("logreg_balanced") + labs(tag = "B")
  p2c <- make_trajectory("knn5_cosine") + labs(tag = "C") + theme(legend.position = "none")

  message("Combining Figure 2")
  fig2 <- patchwork::wrap_plots(p2a, p2b, p2c, ncol = 1)
  message("Figure 2 layout")
  fig2 <- fig2 + plot_layout(heights = c(1.18, 1, 1))
  finish_figure(
    fig2, "figure_2_input_interventions", 6.46, 5.02,
    panel_ids = c("a", "b", "c"),
    column_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("a", "b", "c"), checks = c("vertical-gutter"),
      reason = "The heatmap hero panel intentionally uses a taller cell than the two matched trajectory panels."
    ))
  )

  # Figure 3
  message("Building Figure 3")
  envelope <- read_source("outputs/manuscript_figures/transportability_envelope_source.csv")
  envelope[, task := factor(task, levels = unique(task))]
  task_levels <- levels(envelope$task)
  task_labels <- c(
    "GSE207817\nleave-sample", "Tissue to\norganoid", "Organoid to\ntissue",
    "GSE207817 to\nLuca", "Luca to\nGSE207817", "GSE207817 to\nHIEDRA"
  )
  envelope[, task := factor(task_labels[as.integer(task)], levels = task_labels)]
  long <- data.table::melt(
    envelope,
    id.vars = "task",
    measure.vars = c("HVG-logistic", "HVG-KNN", "Geneformer", "scGPT", "scANVI"),
    variable.name = "method", value.name = "balanced_accuracy"
  )
  long[, method := factor(as.character(method), levels = c("HVG-logistic", "HVG-KNN", "Geneformer", "scGPT", "scANVI"))]
  long[, best := balanced_accuracy == max(balanced_accuracy), by = task]
  pal_t <- sequential_palette("#F5EFE3", "#005A6B")
  long[, fill_hex := pal_t[pmin(256, pmax(1, round(rescale(balanced_accuracy, to = c(1, 256)))))]]
  long[, text_col := contrast_text(fill_hex, threshold = 0.44)]
  fig3 <- ggplot(long, aes(x = task, y = method)) +
    geom_tile(aes(fill = balanced_accuracy), colour = "white", linewidth = 0.55) +
    geom_text(
      aes(label = sprintf("%.2f", balanced_accuracy), colour = text_col),
      family = FONT, size = 2.25, fontface = "bold"
    ) +
    scale_colour_identity() +
    scale_fill_gradientn(colours = pal_t, name = "Balanced accuracy (%)") +
    labs(
      title = "Transportability performance envelope",
      x = NULL, y = NULL
    ) +
    theme_pub +
    theme(
      axis.text.x = element_text(size = 5.9),
      axis.text.y = element_text(size = 6.1),
      legend.position = "right",
      legend.key.width = unit(2.5, "mm")
    )
  fig3 <- fig3 + labs(tag = "A")
  finish_figure(fig3, "figure_3_transportability_envelope", 6.46, 3.95)

  # Figure 4
  message("Building Figure 4")
  f4a <- read_source("outputs/manuscript_figures/figure4a_source_data.csv")
  f4a[, `:=`(
    model = factor(data_model_labels[model], levels = c("Geneformer", "scGPT")),
    budget = factor(budget_per_class, levels = c("5", "10", "20", "50", "100", "200", "all"))
  )]
  f4a[, `:=`(mean_ba = balanced_accuracy_mean * 100, sd_ba = balanced_accuracy_std * 100)]
  p4a <- ggplot(f4a, aes(x = budget, y = mean_ba, colour = model, fill = model, group = model)) +
    geom_ribbon(
      aes(ymin = mean_ba - sd_ba, ymax = mean_ba + sd_ba),
      colour = NA, alpha = 0.18
    ) +
    geom_line(linewidth = 0.72) +
    geom_point(aes(fill = model), shape = 21, size = 1.8, colour = "black", stroke = 0.22) +
    scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    labs(
      title = "Label-budget learning curves",
      x = "Labels per class", y = "Balanced accuracy (%)"
    ) +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal")

  f4b <- read_source("outputs/manuscript_figures/figure4b_source_data.csv")
  f4b[, model := factor(model_labels[model], levels = unname(model_labels))]
  slopes <- data.table::melt(
    f4b,
    id.vars = c("model", "seed"),
    measure.vars = c("head_balanced_accuracy", "full_balanced_accuracy"),
    variable.name = "stage", value.name = "balanced_accuracy"
  )
  slopes[, `:=`(
    stage = factor(fifelse(stage == "head_balanced_accuracy", "Frozen head", "Full model"),
                   levels = c("Frozen head", "Full model")),
    ba = balanced_accuracy * 100
  )]
  p4b <- ggplot(slopes, aes(x = stage, y = ba, colour = model, group = interaction(model, seed))) +
    geom_line(linewidth = 0.48, alpha = 0.82) +
    geom_point(aes(fill = model), shape = 21, size = 1.55, colour = "black", stroke = 0.18) +
    stat_summary(
      aes(group = model),
      fun = mean, geom = "line", linewidth = 0.85, linetype = "22",
      colour = "black", alpha = 0.72
    ) +
    scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    labs(title = "Paired adaptation", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub

  f4c <- read_source("outputs/manuscript_figures/figure4c_source_data.csv")
  f4c[, `:=`(
    model = factor(model_labels[model], levels = unname(model_labels)),
    ba = balanced_accuracy * 100
  )]
  means4c <- f4c[, .(mean_ba = mean(ba), sd_ba = sd(ba)), by = model]
  p4c <- ggplot(f4c, aes(x = model, y = ba, fill = model)) +
    geom_dotplot(
      binaxis = "y", stackdir = "center", binwidth = 1.05,
      dotsize = 0.58, colour = "black", stroke = 0.16
    ) +
    geom_errorbar(
      data = means4c,
      aes(x = model, ymin = mean_ba - sd_ba, ymax = mean_ba + sd_ba, y = mean_ba),
      inherit.aes = FALSE, width = 0.12, colour = "black", linewidth = 0.38
    ) +
    geom_point(
      data = means4c,
      aes(x = model, y = mean_ba),
      inherit.aes = FALSE, shape = 23, size = 2.2, fill = "white", colour = "black", stroke = 0.4
    ) +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), guide = "none") +
    labs(title = "Native-context full adaptation", x = NULL, y = "Balanced accuracy (%)") +
    theme_pub

  fig4 <- (p4a | p4b | p4c) +
    plot_layout(widths = c(1.12, 0.94, 0.94)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig4, "figure_4_supervised_adaptation", 6.46, 2.56,
    panel_ids = c("a", "b", "c"),
    row_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("b", "c"), checks = c("panel-width"),
      reason = "Panel a carries the shared model legend and the primary learning-curve axis labels."
    ))
  )

  # Figure 5
  message("Building Figure 5")
  f5 <- read_source("outputs/manuscript_figures/figure5_source_data.csv")
  f5_cells <- f5[!is.na(classifier)]
  f5_cells[, `:=`(
    model = factor(model, levels = c("Geneformer_V2_104M", "scGPT_whole_human"),
                   labels = c("Geneformer", "scGPT")),
    correctness = factor(ifelse(correct == TRUE | correct == "True", "Correct", "Incorrect"),
                         levels = c("Correct", "Incorrect"))
  )]
  correct_cols <- c(Correct = PAL$primary, Incorrect = PAL$scgpt)
  make_density <- function(model_code, title_text) {
    ggplot(f5_cells[model == model_code], aes(x = invisible_TPM_fraction * 100, fill = correctness)) +
      geom_density(aes(colour = correctness), alpha = 0.32, linewidth = 0.45, adjust = 0.95) +
      geom_rug(
        aes(colour = correctness), sides = "b", alpha = 0.24,
        length = unit(0.02, "npc"), outside = FALSE
      ) +
      scale_fill_manual(values = correct_cols, name = NULL) +
      scale_colour_manual(values = correct_cols, name = NULL) +
      coord_cartesian(xlim = c(0, 35)) +
      labs(title = title_text, x = "Invisible expressed fraction (%)", y = "Density") +
      theme_pub +
      theme(legend.position = "bottom", legend.direction = "horizontal")
  }
  p5a <- make_density("Geneformer", "Geneformer: mouse cells")
  p5b <- make_density("scGPT", "scGPT: mouse cells") + theme(legend.position = "none")

  rho <- f5[!is.na(spearman_rho)]
  rho2 <- data.table::copy(rho)
  rho2[, `:=`(
    model = fifelse(model == "GF", "Geneformer", "scGPT"),
    rho = as.numeric(spearman_rho)
  )]
  rho2[, context := fifelse(
    grepl("^Tissue", context), "Tissue to organoid",
    fifelse(grepl("^Organoid", context), "Organoid to tissue", context)
  )]
  context_order <- c(
    "Mouse 301 cells", "Utricle random", "Utricle leave-sample",
    "Tissue to organoid", "Organoid to tissue"
  )
  rho2[, context := factor(context, levels = rev(context_order))]
  rho_seg <- dcast(rho2, context ~ model, value.var = "rho")
  p5c <- ggplot(rho2, aes(x = rho, y = context, colour = model)) +
    geom_segment(
      data = rho_seg,
      aes(x = Geneformer, xend = scGPT, y = context, yend = context),
      inherit.aes = FALSE, colour = "#80888D", linewidth = 0.45
    ) +
    geom_vline(xintercept = 0, linetype = "22", colour = "black", linewidth = 0.35) +
    geom_point(aes(fill = model), shape = 21, size = 2.15, colour = "black", stroke = 0.2) +
    scale_colour_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    scale_fill_manual(values = c(Geneformer = PAL$geneformer, scGPT = PAL$scgpt), name = NULL) +
    scale_x_continuous(limits = c(-0.1, 0.18), breaks = seq(-0.1, 0.1, 0.1)) +
    labs(
      title = "Rank correlation across domains",
      x = "Spearman rho", y = NULL
    ) +
    theme_pub +
    theme(legend.position = "bottom", legend.direction = "horizontal")

  fig5 <- (p5a | p5b | p5c) +
    plot_layout(widths = c(0.92, 0.92, 1.16)) +
    plot_annotation(tag_levels = "A")
  finish_figure(
    fig5, "figure_5_representability_correctness", 6.46, 2.51,
    panel_ids = c("a", "b", "c"),
    row_groups = list(c("a", "b", "c")),
    exemptions = list(list(
      panels = c("b", "c"), checks = c("panel-width"),
      reason = "Panel c carries long domain labels while panels a and b share the same density axes."
    ), list(
      panels = c("a", "b", "c"), checks = c("horizontal-gutter"),
      reason = "The two density panels carry independent legends and y labels, while the wider correlation panel uses compact y labels."
    ))
  )
}
