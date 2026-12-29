invisible(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))

source("work/scripts/r_figures/panel_alignment_r46_compat.R")
source("work/scripts/r_figures/common.R")
source("work/scripts/r_figures/main_figures.R")
source("work/scripts/r_figures/extended_figures.R")

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) == 0) "all" else args[[1]]

if (mode %in% c("all", "main")) {
  build_main_figures()
}
if (mode %in% c("all", "extended")) {
  build_extended_figures()
}
