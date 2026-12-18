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
# Reference log-likelihood helper for the Dlib convergence experiment.
#
# Computes the reference log-likelihood to compare against the C++ fit:
#   - penalize = "None" : glm(Y ~ ., family = binomial)  -> logLik (MLE)
#   - penalize = "Firth": logistf(Y ~ .)                 -> unpenalized
#                           log-likelihood at the logistf coefficients
#
# This mirrors what the unit tests do:
#   - None  : R glm logLik
#   - Firth : logistf coefficients, then sum(y*log(p)+(1-y)*log(1-p))
#
# Usage:
#   Rscript dlib_reference_loglik.R <csv_path> <penalize>
#   csv_path  : CSV with predictor columns x1..xn_pred (no intercept col)
#               followed by a Y column.
#   penalize  : "None" or "Firth"
#
# Prints the log-likelihood (or NA on failure) to stdout.
# ===========================================================================

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 2) {
    cat("NA\n")
    quit(status = 1)
}

csv_file <- args[1]
penalize <- args[2]

if (!file.exists(csv_file)) {
    cat("NA\n")
    quit(status = 1)
}

d <- read.csv(csv_file, stringsAsFactors = FALSE, strip.white = TRUE)

# Last column is Y; the rest are predictors (no intercept column).
y_col <- ncol(d)
X <- d[, -y_col, drop = FALSE]
Y <- d[[y_col]]

safe_loglik <- function(expr) {
    res <- try(expr, silent = TRUE)
    if (inherits(res, "try-error")) {
        return(NA_real_)
    }
    as.numeric(res)
}

ref_ll <- if (identical(penalize, "Firth")) {
    if (!requireNamespace("logistf", quietly = TRUE)) {
        NA_real_
    } else {
        safe_loglik({
            m <- logistf::logistf(Y ~ ., data = d)
            b <- coef(m)
            # model.matrix includes the intercept column, matching coef(m).
            Xm <- model.matrix(~ ., data = X)
            eta <- as.vector(Xm %*% b)
            p <- plogis(eta)
            # Unpenalized log-likelihood at the logistf optimum.
            ll <- sum(Y * log(p) + (1 - Y) * log(1 - p))
            ll
        })
    }
} else {
    # "None" : unpenalized MLE via glm.
    safe_loglik({
        m <- glm(Y ~ ., data = d, family = binomial())
        as.numeric(logLik(m))
    })
}

if (is.na(ref_ll) || !is.finite(ref_ll)) {
    cat("NA\n")
} else {
    cat(sprintf("%.10f\n", ref_ll))
}
