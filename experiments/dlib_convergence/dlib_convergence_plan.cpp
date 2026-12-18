/*
STOAT (Snarl Tree Orchestrated Association Test)
Copyright (C) 2026  INRAE

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// Convergence experiment: Dlib BFGS optimization speed for logistic regression
// via LogisticRegressionLrt::fit.
//
// Factors (full factorial plan, kept separate from the unit tests):
//   - Number of individuals        : 10, 50, 100
//   - Number of predictors (excluding intercept) : 3, 6, 10, 15
//   - Penalization                 : None, Firth
//   - Dlib convergence threshold   : 1e-9, 1e-8, 1e-7
//
// Total : 3 x 4 x 2 x 3 = 72 configurations.
//
// Measurements:
//   Out_iterations   : int iterations of LogisticFitResult (Dlib BFGS iterations)
//   Out_delta_likelihood : C++ log-likelihood minus R reference log-likelihood
//                          (R reference computed by calling Rscript to fit a
//                           glm(Y ~ ., family = binomial) on the same data)
//
// Data: deterministic generation (no random seed) so results are reproducible.
//
// Output: CSV on stdout (redirect to a file).
//
// Compilation and execution: see Makefile and README.md in this directory.

#include "../../src/anova_svd.hpp"
#include "../../src/stat_utils.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using stoat::IndexList;
using stoat::LogisticFitResult;
using stoat::LogisticRegressionLrt;
using stoat::Penalize;

namespace {

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Deterministic "draw" u_i in [0, 1) used to generate Y.
double deterministic_draw(std::size_t i) {
    return static_cast<double>((i * 2654435761u) % 1000u) / 1000.0;
}

// Deterministic pseudo-random value in [-1, 1) used to fill predictor
// columns. Distinct (i, j) give effectively independent columns, so the
// design matrix stays full rank even when n_pred is large relative to n.
double hash_val(std::size_t i, std::size_t j) {
    std::size_t h = i * 1000003u + j * 7919u + 2654435761u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae3du;
    h ^= h >> 16;
    return (static_cast<double>(h % 10000u) / 10000.0) * 2.0 - 1.0;
}

// Generate the columns of X (column 0 = intercept) deterministically.
// Predictor columns are filled with pseudo-random deterministic values so
// they are linearly independent (full column rank) for any n_pred.
void generate_X(Eigen::MatrixXd& X, std::size_t n_pred) {
    const std::size_t n = X.rows();
    X.col(0).setOnes(); // intercept
    for (std::size_t j = 1; j <= n_pred; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            X(i, j) = hash_val(i, j);
        }
    }
}

// R reference log-likelihood for the same data.
// Writes predictor columns (excluding the intercept column 0) and Y to a temp
// CSV, then calls the R helper dlib_reference_loglik.R which returns:
//   - penalize = "None"  : glm MLE log-likelihood
//   - penalize = "Firth" : unpenalized log-likelihood at the logistf optimum
// Returns NaN if R/helper is unavailable or the fit fails.
double r_reference_log_likelihood(const Eigen::MatrixXd& X,
                                  const Eigen::VectorXd& Y,
                                  std::size_t n_pred,
                                  Penalize penalize) {
    const std::size_t n = X.rows();

    // Temp file for the data passed to R.
    char tmpl[] = "/tmp/dlib_ref_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return std::numeric_limits<double>::quiet_NaN();
    close(fd);
    std::string path(tmpl);

    std::ofstream f(path);
    if (!f) {
        std::remove(path.c_str());
        return std::numeric_limits<double>::quiet_NaN();
    }
    // Header: predictor columns x1..xn_pred (intercept col 0 excluded; R adds
    // its own intercept), then Y.
    for (std::size_t j = 1; j <= n_pred; ++j) {
        if (j > 1) f << ",";
        f << "x" << j;
    }
    f << ",Y\n";
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 1; j <= n_pred; ++j) {
            if (j > 1) f << ",";
            f << std::setprecision(15) << X(i, j);
        }
        f << "," << Y(i) << "\n";
    }
    f.close();

    // Call the R helper script located next to this program's working dir.
    // penalize string: "None" or "Firth".
    const char* pen_str = (penalize == Penalize::None) ? "None" : "Firth";
    std::string cmd = "Rscript ./dlib_reference_loglik.R \"";
    cmd += path + "\" " + pen_str;

    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        std::remove(path.c_str());
        return std::numeric_limits<double>::quiet_NaN();
    }
    char buf[256];
    std::string result;
    while (fgets(buf, sizeof(buf), pipe) != nullptr) result += buf;
    int rc = pclose(pipe);
    std::remove(path.c_str());
    if (rc != 0) return std::numeric_limits<double>::quiet_NaN();

    std::size_t pos = result.find_first_not_of(" \t\r\n");
    if (pos == std::string::npos) return std::numeric_limits<double>::quiet_NaN();
    std::string token = result.substr(pos);
    // Stop at first whitespace.
    std::size_t end = token.find_first_of(" \t\r\n");
    if (end != std::string::npos) token = token.substr(0, end);
    if (token == "NA") return std::numeric_limits<double>::quiet_NaN();
    try {
        return std::stod(token);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

// Fit the full model. If Y has only one modality (fit throws), try several
// beta_true variants until one yields both classes. Returns true on success;
// out receives the fit and out_y receives the Y used (for the R reference).
bool try_fit(const Eigen::MatrixXd& X, std::size_t n_pred, Penalize penalize,
             double conv_thresh, LogisticFitResult& out,
             Eigen::VectorXd& out_y) {
    const std::size_t n = X.rows();
    IndexList full;
    for (std::size_t j = 0; j <= n_pred; ++j) full.add(j);

    const std::vector<std::vector<double>> beta_sets = {
        {0.0, 0.8, -0.5, 0.3, -0.2, 0.1, -0.1, 0.4, -0.3, 0.2, -0.15},
        {0.0, 0.5, -0.3, 0.2, -0.1, 0.05, -0.05, 0.3, -0.2, 0.1, -0.1},
        {0.0, 1.0, -0.8, 0.6, -0.4, 0.2, -0.2, 0.5, -0.4, 0.3, -0.2},
        {0.0, 0.3, -0.2, 0.1, -0.05, 0.02, -0.02, 0.15, -0.1, 0.05, -0.05},
        {0.0, -0.6, 0.4, -0.2, 0.1, -0.05, 0.05, -0.3, 0.2, -0.1, 0.05},
    };

    for (const auto& beta : beta_sets) {
        Eigen::VectorXd Y(n);
        bool has_zero = false, has_one = false;
        for (std::size_t i = 0; i < n; ++i) {
            double eta = 0.0;
            std::size_t k = 0;
            for (; k < beta.size() && k <= n_pred; ++k) {
                eta += beta[k] * X(i, k);
            }
            double p = sigmoid(eta);
            double y = (deterministic_draw(i) < p) ? 1.0 : 0.0;
            Y(i) = y;
            if (y == 0.0) has_zero = true;
            if (y == 1.0) has_one = true;
        }
        if (!has_zero || !has_one) continue;
        try {
            out = LogisticRegressionLrt::fit(X, Y, full, 1e-10, penalize,
                                             conv_thresh);
            out_y = Y;
            return true;
        } catch (...) {
            continue;
        }
    }
    return false;
}

} // namespace

int main() {
    const std::vector<std::size_t> n_values{10, 50, 100};
    const std::vector<std::size_t> n_pred_values{3, 6, 10, 15};
    const std::vector<Penalize> penalize_values{Penalize::None, Penalize::Firth};
    const std::vector<double> conv_values{1e-9, 1e-8, 1e-7};

    // Column headers: factors first (Fac_*), then outputs (Out_*).
    std::cout << "Fac_n,Fac_n_pred,Fac_penalize,Fac_conv_thresh,"
              << "Out_iterations,Out_converged,Out_delta_likelihood,Out_rank,"
              << "Out_nb_sample,Out_status\n";

    std::size_t total = 0, success = 0, failed = 0;
    for (std::size_t n : n_values) {
        for (std::size_t n_pred : n_pred_values) {
            Eigen::MatrixXd X(n, 1 + n_pred);
            generate_X(X, n_pred);

            for (Penalize penalize : penalize_values) {
                for (double conv_thresh : conv_values) {
                    ++total;
                    LogisticFitResult fit;
                    Eigen::VectorXd Y_used;
                    bool ok = try_fit(X, n_pred, penalize, conv_thresh, fit,
                                      Y_used);
                    if (!ok) {
                        ++failed;
                        std::cout << n << "," << n_pred << ","
                                  << (penalize == Penalize::None ? "None" : "Firth")
                                  << "," << conv_thresh
                                  << ",-,-,-,-,-,FAILED\n";
                        continue;
                    }
                    ++success;
                    // R reference log-likelihood on the same data.
                    double r_ll = r_reference_log_likelihood(X, Y_used, n_pred,
                                                             penalize);
                    double delta = fit.log_likelihood - r_ll;

                    std::cout << n << "," << n_pred << ","
                              << (penalize == Penalize::None ? "None" : "Firth")
                              << "," << conv_thresh
                              << "," << fit.iterations
                              << "," << (fit.converged ? "true" : "false")
                              << "," << std::setprecision(10) << delta
                              << "," << fit.rank << "," << fit.nb_sample
                              << ",OK\n";
                }
            }
        }
    }

    std::cerr << "Plan complete : " << success << "/" << total
              << " succeeded, " << failed << " failed.\n";
    return 0;
}
