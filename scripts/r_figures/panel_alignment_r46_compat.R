# R 4.6 exposes gtable panel cells as zero-sized viewport containers. This
# render-time helper measures the actual panel backgrounds in an R-exported SVG
# probe, then invokes the official backend-neutral alignment auditor.

.nature_alignment_groups <- function(groups) {
  if (is.null(groups)) return(NULL)
  lapply(groups, function(group) {
    I(as.character(unlist(group, use.names = FALSE)))
  })
}

.panel_probe_colors <- function(n) {
  sprintf("#FE%04X", seq_len(n))
}

.parse_svg_rect <- function(line) {
  match <- regexec(
    "<rect x='([-0-9.]+)' y='([-0-9.]+)' width='([-0-9.]+)' height='([-0-9.]+)'",
    line
  )
  values <- regmatches(line, match)[[1]]
  if (length(values) != 5) return(NULL)
  as.numeric(values[2:5])
}

write_patchwork_panel_layout <- function(
  plot,
  manifest_path,
  width_in,
  height_in,
  panel_ids = NULL,
  row_groups = NULL,
  column_groups = NULL,
  exemptions = list()
) {
  if (!requireNamespace("svglite", quietly = TRUE) ||
      !requireNamespace("jsonlite", quietly = TRUE)) {
    stop("svglite and jsonlite are required for R render-time alignment measurement", call. = FALSE)
  }
  n_panels <- if (is.null(panel_ids)) length(plot) else length(panel_ids)
  if (n_panels < 2) {
    stop("At least two patchwork panels are required for alignment QA", call. = FALSE)
  }
  if (is.null(panel_ids)) {
    panel_ids <- if (n_panels <= length(letters)) letters[seq_len(n_panels)] else paste0("panel-", seq_len(n_panels))
  }
  panel_ids <- as.character(panel_ids)
  if (length(panel_ids) != n_panels || anyDuplicated(panel_ids) || any(!nzchar(panel_ids))) {
    stop("panel_ids must be unique, non-empty, and match the patchwork panels", call. = FALSE)
  }

  colors <- .panel_probe_colors(n_panels)
  probe <- plot
  for (index in seq_len(n_panels)) {
    probe[[index]] <- probe[[index]] +
      ggplot2::theme(
        panel.background = ggplot2::element_rect(
          fill = colors[[index]], colour = NA
        )
      )
  }
  probe_path <- tempfile(fileext = ".svg")
  svglite::svglite(probe_path, width = width_in, height = height_in, bg = "white")
  print(probe)
  grDevices::dev.off()
  lines <- readLines(probe_path, warn = FALSE)
  width_pt <- width_in * 72
  height_pt <- height_in * 72
  panels <- vector("list", n_panels)
  for (index in seq_len(n_panels)) {
    matching <- lines[
      grepl("<rect", lines, fixed = TRUE) &
      grepl(paste0("fill: ", colors[[index]]), lines, fixed = TRUE)
    ]
    rects <- lapply(matching, .parse_svg_rect)
    rects <- Filter(Negate(is.null), rects)
    if (!length(rects)) {
      stop(sprintf("Could not measure patchwork panel %s in the SVG probe", panel_ids[[index]]), call. = FALSE)
    }
    matrix_rects <- do.call(rbind, rects)
    xmin <- min(matrix_rects[, 1])
    ymin <- min(matrix_rects[, 2])
    xmax <- max(matrix_rects[, 1] + matrix_rects[, 3])
    ymax <- max(matrix_rects[, 2] + matrix_rects[, 4])
    panels[[index]] <- list(
      id = panel_ids[[index]],
      bbox_pt = c(xmin, height_pt - ymax, xmax, height_pt - ymin),
      grid_id = "r-svg-probe"
    )
  }
  unlink(probe_path)

  row_groups_supplied <- !is.null(row_groups)
  row_groups <- .nature_alignment_groups(row_groups)
  column_groups <- .nature_alignment_groups(column_groups)
  if (is.null(row_groups)) {
    y_centers <- vapply(panels, function(panel) {
      mean(panel$bbox_pt[c(2, 4)])
    }, numeric(1))
    panel_order <- order(-y_centers)
    groups <- list()
    current <- integer()
    current_center <- NA_real_
    for (index in panel_order) {
      center <- y_centers[[index]]
      if (!length(current) || abs(center - current_center) <= 12) {
        current <- c(current, index)
        current_center <- mean(y_centers[current])
      } else {
        groups[[length(groups) + 1L]] <- current
        current <- index
        current_center <- center
      }
    }
    if (length(current)) groups[[length(groups) + 1L]] <- current
    row_groups <- lapply(groups, function(indices) panel_ids[indices])
  }
  max_columns <- max(vapply(row_groups, length, integer(1)))
  for (index in seq_along(panels)) {
    id <- panels[[index]]$id
    row_index <- which(vapply(row_groups, function(group) id %in% group, logical(1)))
    if (!length(row_index)) row_index <- 1L
    panels[[index]]$row_start <- row_index[[1]] - 1L
    panels[[index]]$row_stop <- row_index[[1]]
    bbox <- panels[[index]]$bbox_pt
    if (max_columns == 1L || (bbox[3] - bbox[1]) > 0.82 * width_pt) {
      panels[[index]]$col_start <- 0L
      panels[[index]]$col_stop <- max_columns
    } else {
      peers <- panels[vapply(panels, function(peer) {
        any(vapply(row_groups, function(group) id %in% group && peer$id %in% group, logical(1)))
      }, logical(1))]
      peer_centers <- sort(vapply(peers, function(peer) mean(peer$bbox_pt[c(1, 3)]), numeric(1)))
      center <- mean(bbox[c(1, 3)])
      col_index <- which.min(abs(peer_centers - center))
      panels[[index]]$col_start <- col_index - 1L
      panels[[index]]$col_stop <- col_index
    }
  }
  manifest <- list(
    schema_version = 1L,
    backend = "r-svglite-patchwork-probe",
    figure = list(width_pt = width_pt, height_pt = height_pt),
    panels = panels,
    exemptions = exemptions
  )
  if (row_groups_supplied && !is.null(row_groups)) manifest$row_groups <- row_groups
  if (!is.null(column_groups)) manifest$column_groups <- column_groups
  dir.create(dirname(manifest_path), recursive = TRUE, showWarnings = FALSE)
  temporary_path <- tempfile(pattern = ".panel-layout-", tmpdir = dirname(manifest_path), fileext = ".json")
  jsonlite::write_json(manifest, temporary_path, auto_unbox = TRUE, pretty = TRUE, digits = NA)
  if (!file.rename(temporary_path, manifest_path)) {
    unlink(temporary_path)
    stop("Could not activate the patchwork alignment manifest atomically", call. = FALSE)
  }
  invisible(manifest)
}

require_patchwork_panel_alignment <- function(
  plot,
  manifest_path,
  report_path,
  width_in,
  height_in,
  panel_ids = NULL,
  row_groups = NULL,
  column_groups = NULL,
  exemptions = list(),
  audit_script = "skills/nature-figure/scripts/audit_panel_alignment.py",
  python = Sys.which("python"),
  overlay_svg = NULL,
  tolerance_pt = 1.5,
  gutter_tolerance_pt = 1.5,
  strict = TRUE
) {
  if (!nzchar(python)) stop("Python is required for the panel-alignment JSON audit", call. = FALSE)
  if (!file.exists(audit_script)) stop(sprintf("Panel-alignment audit script not found: %s", audit_script), call. = FALSE)
  write_patchwork_panel_layout(
    plot, manifest_path, width_in, height_in, panel_ids,
    row_groups, column_groups, exemptions
  )
  args <- c(
    shQuote(audit_script), shQuote(manifest_path),
    "--json-out", shQuote(report_path),
    "--tolerance-pt", format(tolerance_pt, scientific = FALSE),
    "--gutter-tolerance-pt", format(gutter_tolerance_pt, scientific = FALSE)
  )
  if (!is.null(overlay_svg)) args <- c(args, "--overlay-svg", shQuote(overlay_svg))
  if (isTRUE(strict)) args <- c(args, "--strict")
  output <- suppressWarnings(system2(python, args = args, stdout = TRUE, stderr = TRUE))
  status <- attr(output, "status")
  if (is.null(status)) status <- 0L
  if (length(output)) message(paste(output, collapse = "\n"))
  if (status != 0L) {
    stop(sprintf("Panel alignment gate failed with exit code %d; inspect %s", status, report_path), call. = FALSE)
  }
  invisible(jsonlite::read_json(report_path, simplifyVector = TRUE))
}
