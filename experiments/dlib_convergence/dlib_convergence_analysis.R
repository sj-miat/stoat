#!/usr/bin/env Rscript
# STOAT (Snarl Tree Orchestrated Association Test)
# Copyright (C) 2026  INRAE
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# ===========================================================================
# R script: simple analyses and plots from dlib_convergence.csv
#
# Objective: summarize Dlib BFGS convergence speed (Out_iterations) and the
#            C++ vs R log-likelihood gap (Out_delta_likelihood) as recorded
#            by the C++ experiment (dlib_convergence_plan.cpp).
#
# Features:
#   - Automatic CSV reading (no hard-coded modalities).
#   - Extensible: if new modalities (or columns) are added, the script
#     adapts without modification.
#   - All Fac_* columns are treated as factors (categorical) for plotting,
#     so points/boxes are equidistant (no numeric spacing).
#   - Base R only (no ggplot2).
#
# Column naming convention (produced by dlib_convergence_plan.cpp):
#   Fac_*   : input factors  (Fac_n, Fac_n_pred, Fac_penalize, Fac_conv_thresh)
#   Out_*   : outputs        (Out_iterations, Out_converged,
#                            Out_delta_likelihood, Out_rank, Out_nb_sample,
#                            Out_status)
#
# Usage:
#   Rscript experiments/dlib_convergence/dlib_convergence_analysis.R \
#       [csv_file] [output_dir]
#
#   csv_file    : path to dlib_convergence.csv
#                 (default: experiments/dlib_convergence/dlib_convergence.csv)
#   output_dir  : folder for plots and summary
#                 (default: experiments/dlib_convergence/dlib_convergence_out/)
# ===========================================================================

args <- commandArgs(trailingOnly = TRUE)

csv_file <- if (length(args) >= 1) args[1] else
    "experiments/dlib_convergence/dlib_convergence.csv"
out_dir  <- if (length(args) >= 2) args[2] else
    "experiments/dlib_convergence/dlib_convergence_out"

if (!file.exists(csv_file)) {
    stop("File not found: ", csv_file)
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------------------------
# 1. Read data
# ---------------------------------------------------------------------------
d <- read.csv(csv_file, stringsAsFactors = FALSE, strip.white = TRUE)

# Identify factor and output columns by prefix.
fac_cols <- grep("^Fac_", names(d), value = TRUE)
out_cols <- grep("^Out_", names(d), value = TRUE)

cat("Factor columns (Fac_*) :", paste(fac_cols, collapse = ", "), "\n")
cat("Output columns (Out_*) :", paste(out_cols, collapse = ", "), "\n\n")

# Convert numeric factor columns to numeric (for reference) but keep them as
# factors for plotting (equidistant positions).
num_cols <- intersect(c("Fac_n", "Fac_n_pred", "Fac_conv_thresh",
                        "Out_iterations", "Out_rank", "Out_nb_sample",
                        "Out_delta_likelihood", "Out_log_likelihood"), names(d))
for (cname in num_cols) {
    d[[cname]] <- suppressWarnings(as.numeric(d[[cname]]))
}

# Categorical columns as factors (extensible to new modalities).
cat_cols <- intersect(c("Fac_penalize", "Out_converged", "Out_status"), names(d))
for (cname in cat_cols) {
    d[[cname]] <- as.factor(d[[cname]])
}

# All Fac_* columns are factors for plotting (equidistant x positions).
for (cname in fac_cols) {
    d[[cname]] <- as.factor(d[[cname]])
}

# Keep only OK rows if the column exists.
if ("Out_status" %in% names(d)) {
    d_ok <- d[d$Out_status == "OK", , drop = FALSE]
} else {
    d_ok <- d
}

cat("Rows read :", nrow(d), "| OK rows :", nrow(d_ok), "\n\n")

# ---------------------------------------------------------------------------
# 2. Text summary (extensible: works for any factors / outputs)
# ---------------------------------------------------------------------------

cat("=== 2.1 Counts by factor combination ===\n")
if (length(fac_cols) > 0) {
    print(table(d_ok[, fac_cols, drop = FALSE]))
} else {
    cat("(no factor column found)\n")
}

summarize_output <- function(out_col, data, fac_cols) {
    cat("\n---", out_col, "statistics by each factor ---\n")
    for (f in fac_cols) {
        cat("-- by", f, "--\n")
        print(tapply(data[[out_col]], data[[f]],
                     function(x) c(n = length(x), mean = mean(x), sd = sd(x),
                                   min = min(x), median = median(x), max = max(x)),
                     simplify = FALSE))
        cat("\n")
    }
}

output_cols <- intersect(c("Out_iterations", "Out_delta_likelihood"), out_cols)
for (oc in output_cols) {
    summarize_output(oc, d_ok, fac_cols)
}

# ---------------------------------------------------------------------------
# 3. Plots: one plot per factor per output (Out_iterations and Out_delta_likelihood)
#         All factors treated as factors -> equidistant boxes/points per level.
# ---------------------------------------------------------------------------

palette_main <- c(None = "#1f77b4", Firth = "#ff7f0e")

get_color <- function(vec) {
    v <- as.character(vec)
    ifelse(v %in% names(palette_main), palette_main[v], "#7f7f7f")
}

plot_output_by_factor <- function(out_col, fac_col, data, out_dir) {
    if (!(out_col %in% names(data))) return(invisible(NULL))

    fname <- paste0(out_col, "_by_", fac_col, ".png")
    png(file.path(out_dir, fname), width = 1000, height = 500, res = 100)

    y <- data[[out_col]]

    if (fac_col == "Fac_penalize") {
        # x = penalize itself: 2 boxes (None / Firth), colored.
        x <- data$Fac_penalize
        boxplot(y ~ x, col = palette_main[levels(x)], border = "black", las = 1,
                main = paste(out_col, "by", fac_col),
                xlab = fac_col, ylab = out_col)
    } else {
        # x = interaction(fac_col, penalize): 2 boxes per factor level
        # (None then Firth), equidistant, colored by penalize.
        fac_lv <- levels(data[[fac_col]])
        pen_lv <- levels(data$Fac_penalize)
        all_lv <- c()
        for (a in fac_lv) {
            for (b in pen_lv) {
                all_lv <- c(all_lv, paste(a, b, sep = " / "))
            }
        }
        x <- interaction(data[[fac_col]], data$Fac_penalize, sep = " / ")
        x <- factor(x, levels = all_lv)
        col_per_level <- rep(palette_main[pen_lv], times = length(fac_lv))

        boxplot(y ~ x, col = col_per_level, border = "black", las = 2,
                cex.axis = 0.75,
                main = paste(out_col, "by", fac_col),
                xlab = fac_col, ylab = out_col)

        # Colored legend for penalization.
        legend("topright", legend = pen_lv,
               col = palette_main[pen_lv], pch = 19,
               title = "Penalization", bty = "n")
    }
    dev.off()
    cat("  wrote", fname, "\n")
    invisible(fname)
}

if (length(output_cols) > 0 && length(fac_cols) > 0) {
    cat("\n=== 2.2 One plot per output x factor ===\n")
    for (oc in output_cols) {
        for (f in fac_cols) {
            plot_output_by_factor(oc, f, d_ok, out_dir)
        }
    }
}

# ---------------------------------------------------------------------------
# 4. Export text summary
# ---------------------------------------------------------------------------
summary_file <- file.path(out_dir, "dlib_convergence_summary.txt")
sink(summary_file)
cat("Dlib CONVERGENCE EXPERIMENT SUMMARY\n")
cat("===================================\n\n")
cat("Source file :", csv_file, "\n")
cat("Rows read   :", nrow(d), "| OK rows   :", nrow(d_ok), "\n\n")
cat("Counts by factor combination:\n")
print(table(d_ok[, fac_cols, drop = FALSE]))
cat("\nOutput statistics by each factor:\n")
for (oc in output_cols) {
    cat("---", oc, "---\n")
    for (f in fac_cols) {
        cat("-- by", f, "--\n")
        print(tapply(d_ok[[oc]], d_ok[[f]],
                     function(x) c(n = length(x), mean = mean(x), sd = sd(x),
                                   min = min(x), median = median(x), max = max(x)),
                     simplify = FALSE))
        cat("\n")
    }
}
sink()

cat("\nPlots and summary written to:", out_dir, "\n")
cat("Files:\n")
print(list.files(out_dir))
