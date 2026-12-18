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

#include "anova_svd.hpp"

#include "log.hpp"

#include <algorithm>
#include <boost/math/distributions/chi_squared.hpp>
#include <cmath>
#include <dlib/matrix.h>
#include <dlib/optimization.h>
#include <limits>
#include <memory>
#include <stdexcept>

namespace stoat {

// ===========================================================================
// ANOVA F-test via SVD-based least squares
// ===========================================================================

AnovaSvd::AnovaSvd(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y,
                   double svd_tolerance)
    : X_(X), Y_(Y), n_(X.rows()), svd_tolerance_(svd_tolerance) {
    if (X.rows() != static_cast<Eigen::Index>(Y.size())) {
        throw std::invalid_argument(
            "AnovaSvd: X and Y must have the same number of rows");
    }
    if (X.cols() == 0) {
        throw std::invalid_argument("AnovaSvd: X must have at least one column");
    }

    // The first column is expected to contain only ones (intercept). If it
    // does not, log a warning but continue: it is not an error.
    const bool first_col_is_ones = (X.col(0).array() == 1.0).all();
    if (!first_col_is_ones) {
        stoat::LOG_WARN(
            "AnovaSvd: the first column of X is not all ones (intercept); "
            "this is not an error but the model may be misspecified.",
            "anova_svd_intercept_not_ones");
    }
}

SvdFitResult AnovaSvd::compute_rss(const Eigen::MatrixXd& X,
                                   const Eigen::VectorXd& Y,
                                   const IndexList& indices,
                                   double svd_tolerance) {
    const std::vector<std::size_t> cols = indices.get_all();

    SvdFitResult result{0.0, 0, DataInfo{}, static_cast<std::size_t>(Y.size())};

    Eigen::MatrixXd X_sub(X.rows(), cols.size());
    for (std::size_t j = 0; j < cols.size(); ++j) {
        X_sub.col(static_cast<Eigen::Index>(j)) =
            X.col(static_cast<Eigen::Index>(cols[j]));
    }

    // Work in an orthonormal basis of the space spanned by the selected
    // predictors (thin SVD): rank and projection/RSS are computed in that basis.
    const SvdDecomposition svd(X_sub, svd_tolerance);
    result.rss = svd.rss(Y);
    result.rank = svd.rank();
    return result;
}

SvdFitResult AnovaSvd::compute_rss(const IndexList& indices) const {
    return compute_rss(X_, Y_, indices, svd_tolerance_);
}

std::vector<detail::FTest> AnovaSvd::run(const IndexList& reduced,
                                         const std::vector<IndexList>& full_models) const {
    std::vector<detail::FTest> results;
    results.reserve(full_models.size());

    // The reduced model fit is computed once and shared across all full models.
    const SvdFitResult reduced_fit = compute_rss(reduced);
    const double rss_reduced = reduced_fit.rss;
    const std::size_t rank_reduced = reduced_fit.rank;

    for (const IndexList& full : full_models) {
        // The reduced IndexList must be included in the full IndexList.
        if (!full.contains(reduced)) {
            throw std::invalid_argument(
                "AnovaSvd: the reduced IndexList is not included in a full "
                "IndexList");
        }

        const SvdFitResult full_fit = compute_rss(full);
        const double rss_full = full_fit.rss;
        const std::size_t rank_full = full_fit.rank;

        // Compatibility check: DataInfo and nb_sample must match between
        // the reduced and full models.
        if (reduced_fit.data_info != full_fit.data_info) {
            throw DataInfoMismatch(
                "AnovaSvd: DataInfo differs between the reduced and full "
                "models; F-test comparison is not possible.");
        }
        if (reduced_fit.nb_sample != full_fit.nb_sample) {
            throw NbSampleMismatch(
                "AnovaSvd: nb_sample differs between the reduced and full "
                "models; F-test comparison is not possible.");
        }

        // Degrees of freedom use numerical ranks (rank-revealing SVD), not
        // raw column counts.
        const std::size_t df_num = rank_full - rank_reduced;
        const std::size_t df_den =
            (n_ > rank_full) ? (n_ - rank_full) : 0;

        results.emplace_back(rss_full, rss_reduced, df_num, df_den);
    }

    return results;
}

std::size_t AnovaSvd::n_samples() const noexcept {
    return n_;
}

double AnovaSvd::svd_tolerance() const noexcept {
    return svd_tolerance_;
}

// ===========================================================================
// Logistic regression + likelihood ratio test
// ===========================================================================

namespace {

Eigen::VectorXd linear_predictor(const Eigen::MatrixXd& basis,
                                 const Eigen::VectorXd& gamma) {
    if (basis.cols() == 0) {
        return Eigen::VectorXd::Zero(basis.rows());
    }
    return basis * gamma;
}

/// Objective function for logistic regression: negative log-likelihood with
/// closed-form gradient, wrapped for Dlib optimization.
///
/// Optimization is performed in the SVD basis: the design matrix's column
/// space is spanned by the left singular vectors U_r (n_samples x rank)
/// corresponding to significant singular values. We optimize over gamma
/// (size = rank) where the linear predictor is eta = U_r * gamma. This
/// reduces the number of parameters (rank instead of n_cols) and improves
/// numerical stability (columns of U_r are orthonormal).
///
/// Model: logit(P(Y_i = 1)) = (U_r * gamma)_i
///
/// Negative log-likelihood:
///   -l(gamma) = -sum_i [ y_i * log(p_i) + (1 - y_i) * log(1 - p_i) ]
///   where p_i = 1 / (1 + exp(-(U_r * gamma)_i))
///
/// Gradient (closed form):
///   d(-l) / d gamma_j = -sum_i (y_i - p_i) * U_r_ij = sum_i (p_i - y_i) * U_r_ij
///
/// With Firth penalization (Penalize::Firth), the objective and gradient are
/// augmented by the Firth correction:
///   objective_F = objective - 0.5 * log(|I(gamma)|)
///   grad_F = grad - 0.5 * U_r^T * (h .* (1 - 2*p) .* w)
/// where I(gamma) = U_r^T * W * U_r is the Fisher information matrix,
/// W = diag(w_i), w_i = p_i * (1 - p_i), and h_i are the diagonal entries
/// of the hat matrix H = U_r * I(gamma)^{-1} * U_r^T.
class LogisticObjective {
public:
    LogisticObjective(const Eigen::MatrixXd& U_basis,
                      const Eigen::VectorXd& y,
                      Penalize penalize = Penalize::None)
        : U_basis_(U_basis), y_(y), penalize_(penalize) {}

    /// Negative log-likelihood value at gamma (plus Firth penalty if enabled).
    double operator()(const dlib::matrix<double, 0, 1>& gamma) const {
        const Eigen::VectorXd eta = linear_predictor(U_basis_, to_eigen(gamma));
        // Numerically stable sigmoid/log-domain terms (log1p-based, no clamp).
        const SigmoidLogTermsVec t = sigmoid_log_terms(eta);
        double nll = -log_likelihood(y_, t);

        if (penalize_ == Penalize::Firth) {
            // Firth penalty: subtract 0.5 * log(|I|) from the log-likelihood,
            // i.e. add 0.5 * log(|I|) to the negative log-likelihood.
            const Eigen::VectorXd w = (t.p.array() * (1.0 - t.p.array())).matrix();
            const Eigen::MatrixXd I = U_basis_.transpose() *
                                      w.asDiagonal() * U_basis_;
            const double log_det_I = I.ldlt().vectorD().array().log().sum();
            nll -= 0.5 * log_det_I;
        }

        return nll;
    }

    /// Gradient of the negative log-likelihood at gamma (plus Firth penalty
    /// if enabled).
    dlib::matrix<double, 0, 1> gradient(
        const dlib::matrix<double, 0, 1>& gamma) const {
        if (U_basis_.cols() == 0) {
            return to_dlib(Eigen::VectorXd::Zero(0));
        }
        const Eigen::VectorXd eta = linear_predictor(U_basis_, to_eigen(gamma));
        // Use p from stable sigmoid/log-domain terms (shared computation basis).
        const SigmoidLogTermsVec t = sigmoid_log_terms(eta);
        const Eigen::VectorXd residuals = t.p - y_;
        Eigen::VectorXd grad_eigen = U_basis_.transpose() * residuals;

        if (penalize_ == Penalize::Firth) {
            // Firth gradient adjustment:
            //   -0.5 * U_r^T * (h .* (1 - 2*p) .* w)
            // where h_i = diagonal of H = U_r * I^{-1} * U_r^T,
            // w_i = p_i * (1 - p_i).
            const Eigen::VectorXd w = (t.p.array() * (1.0 - t.p.array())).matrix();
            const Eigen::MatrixXd I = U_basis_.transpose() *
                                      w.asDiagonal() * U_basis_;
            const Eigen::MatrixXd I_inv =
                I.ldlt().solve(Eigen::MatrixXd::Identity(I.rows(), I.cols()));
            const Eigen::MatrixXd H = U_basis_ * I_inv * U_basis_.transpose();
            const Eigen::VectorXd h = H.diagonal();
            const Eigen::VectorXd adjustment =
                0.5 * h.array() * (1.0 - 2.0 * t.p.array()).matrix().array() * w.array();
            grad_eigen -= U_basis_.transpose() * adjustment;
        }

        return to_dlib(grad_eigen);
    }

    static Eigen::VectorXd to_eigen(const dlib::matrix<double, 0, 1>& m) {
        Eigen::VectorXd v(m.nr());
        for (long i = 0; i < m.nr(); ++i) {
            v(static_cast<Eigen::Index>(i)) = m(i);
        }
        return v;
    }

    static dlib::matrix<double, 0, 1> to_dlib(const Eigen::VectorXd& v) {
        dlib::matrix<double, 0, 1> m(v.size());
        for (Eigen::Index i = 0; i < v.size(); ++i) {
            m(static_cast<long>(i)) = v(static_cast<Eigen::Index>(i));
        }
        return m;
    }

private:
    const Eigen::MatrixXd& U_basis_;
    const Eigen::VectorXd& y_;
    const Penalize penalize_;
};

} // namespace

LogisticRegressionLrt::LogisticRegressionLrt(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& Y,
    double svd_tolerance, Penalize penalize,
    double convergence_threshold)
    : X_(X), n_(X.rows()), svd_tolerance_(svd_tolerance),
      penalize_(penalize), convergence_threshold_(convergence_threshold) {
    if (X.rows() != static_cast<Eigen::Index>(Y.size())) {
        throw std::invalid_argument(
            "LogisticRegressionLrt: X and Y must have the same number of rows");
    }
    if (X.cols() == 0) {
        throw std::invalid_argument(
            "LogisticRegressionLrt: X must have at least one column");
    }

    // Verify Y has exactly two distinct values and recode to 0/1.
    Eigen::VectorXd sorted_y = Y;
    std::sort(sorted_y.data(), sorted_y.data() + sorted_y.size());
    // Count unique values.
    std::size_t unique_count = 1;
    for (Eigen::Index i = 1; i < sorted_y.size(); ++i) {
        if (sorted_y(i) != sorted_y(i - 1)) {
            ++unique_count;
        }
    }
    if (unique_count != 2) {
        throw std::invalid_argument(
            "LogisticRegressionLrt: Y must contain exactly two distinct values");
    }
    const double y_min = sorted_y(0);
    const double y_max = sorted_y(sorted_y.size() - 1);

    Y_binary_.resize(Y.size());
    for (Eigen::Index i = 0; i < Y.size(); ++i) {
        Y_binary_(static_cast<Eigen::Index>(i)) =
            (Y(static_cast<Eigen::Index>(i)) > (y_min + y_max) / 2.0) ? 1.0 : 0.0;
    }

    // First column expected to be ones (intercept); warning if not.
    const bool first_col_is_ones = (X.col(0).array() == 1.0).all();
    if (!first_col_is_ones) {
        stoat::LOG_WARN(
            "LogisticRegressionLrt: the first column of X is not all ones "
            "(intercept); this is not an error but the model may be "
            "misspecified.",
            "logistic_regression_intercept_not_ones");
    }
}

// Wraps dlib's objective_delta_stop_strategy to count optimizer
// iterations. find_min calls should_continue_search once per iteration,
// so this counter yields the exact number of BFGS iterations performed.
//
// Note: dlib::find_min passes the stop strategy by value, so a plain member
// counter would be incremented on the copy inside find_min and lost on return.
// We use a shared_ptr to a counter so both the original and the copy see the
// same increment.
class IterationCountingStopStrategy {
public:
    explicit IterationCountingStopStrategy(double delta)
        : inner_(delta), counter_(std::make_shared<int>(0)) {}

    bool should_continue_search(
        const dlib::matrix<double, 0, 1>& x,
        double f,
        const dlib::matrix<double, 0, 1>& g) {
        ++(*counter_);
        return inner_.should_continue_search(x, f, g);
    }

    int iterations() const noexcept { return *counter_; }

private:
    dlib::objective_delta_stop_strategy inner_;
    std::shared_ptr<int> counter_;
};

LogisticFitResult LogisticRegressionLrt::fit(const Eigen::MatrixXd& X,
                                           const Eigen::VectorXd& Y,
                                           const IndexList& indices,
                                           double svd_tolerance,
                                           Penalize penalize,
                                           double convergence_threshold) {
    const std::vector<std::size_t> cols = indices.get_all();

    LogisticFitResult fit_result;
    fit_result.log_likelihood = 0.0;
    fit_result.rank = 0;
    fit_result.iterations = 0;
    fit_result.converged = false;
    fit_result.penalize = penalize;
    fit_result.data_info = DataInfo{};
    fit_result.nb_sample = Y.size();

    // Recode Y to 0/1 (verify exactly two modalities).
    Eigen::VectorXd sorted_y = Y;
    std::sort(sorted_y.data(), sorted_y.data() + sorted_y.size());
    const double y_min = sorted_y(0);
    const double y_max = sorted_y(sorted_y.size() - 1);
    if (y_min == y_max) {
        throw std::invalid_argument(
            "LogisticRegressionLrt::fit: Y must contain exactly two distinct "
            "values");
    }
    Eigen::VectorXd y_binary(Y.size());
    for (Eigen::Index i = 0; i < Y.size(); ++i) {
        y_binary(static_cast<Eigen::Index>(i)) =
            (Y(static_cast<Eigen::Index>(i)) > (y_min + y_max) / 2.0) ? 1.0 : 0.0;
    }

    // Build sub-design matrix.
    Eigen::MatrixXd X_sub(X.rows(), cols.size());
    for (std::size_t j = 0; j < cols.size(); ++j) {
        X_sub.col(static_cast<Eigen::Index>(j)) =
            X.col(static_cast<Eigen::Index>(cols[j]));
    }

    // Work in an orthonormal basis of the space spanned by the selected
    // predictors (thin SVD). U_r = basis() has orthonormal columns spanning
    // Im(X_sub); the model is optimized over gamma with eta = U_r * gamma.
    const SvdDecomposition svd(X_sub, svd_tolerance);
    const Eigen::MatrixXd U_r = svd.basis();
    const std::size_t rank = svd.rank();

    // Optimize negative log-likelihood with Dlib in the SVD basis.
    // We optimize over gamma (size = rank) where eta = U_r * gamma.
    LogisticObjective objective(U_r, y_binary, penalize);
    dlib::matrix<double, 0, 1> gamma_dlib(rank);
    gamma_dlib = 0.0;

    const auto nll_fn = [&objective](const dlib::matrix<double, 0, 1>& g) {
        return objective(g);
    };
    const auto nll_grad = [&objective](const dlib::matrix<double, 0, 1>& g) {
        return objective.gradient(g);
    };

    // With rank == 0 the model has no parameter: eta is zero for every sample,
    // so the negative log-likelihood is constant. Skipping the optimizer also
    // avoids a BLAS error from dlib on a zero-length parameter vector;
    // gamma_dlib stays at its zero initialization.
    if (rank > 0) {
        IterationCountingStopStrategy stop(convergence_threshold);
        dlib::find_min(
            dlib::bfgs_search_strategy(),
            stop,
            nll_fn,
            nll_grad,
            gamma_dlib,
            std::numeric_limits<double>::lowest());
        fit_result.iterations = stop.iterations();
    }

    const Eigen::VectorXd gamma = LogisticObjective::to_eigen(gamma_dlib);

    // Compute log-likelihood at optimum: eta = U_r * gamma.
    const Eigen::VectorXd eta = linear_predictor(U_r, gamma);
    const SigmoidLogTermsVec t = sigmoid_log_terms(eta);

    fit_result.log_likelihood = log_likelihood(y_binary, t);
    fit_result.rank = rank;
    fit_result.converged = true;

    return fit_result;
}

LogisticFitResult LogisticRegressionLrt::fit(const IndexList& indices) const {
    return fit(X_, Y_binary_, indices, svd_tolerance_, penalize_,
               convergence_threshold_);
}

std::vector<LrtResult> LogisticRegressionLrt::run(
    const IndexList& reduced,
    const std::vector<IndexList>& full_models) const {
    std::vector<LrtResult> results;
    results.reserve(full_models.size());

    // Fit the reduced model once.
    const LogisticFitResult reduced_fit = fit(reduced);
    const double loglik_reduced = reduced_fit.log_likelihood;
    const std::size_t rank_reduced = reduced_fit.rank;

    for (const IndexList& full : full_models) {
        // The reduced IndexList must be included in the full IndexList.
        if (!full.contains(reduced)) {
            throw std::invalid_argument(
                "LogisticRegressionLrt: the reduced IndexList is not included "
                "in a full IndexList");
        }

        const LogisticFitResult full_fit = fit(full);
        const double loglik_full = full_fit.log_likelihood;
        const std::size_t rank_full = full_fit.rank;

        // Compatibility check: penalize, DataInfo and nb_sample must match
        // between the reduced and full models.
        if (reduced_fit.penalize != full_fit.penalize) {
            throw PenalizeMismatch(
                "LogisticRegressionLrt: penalize differs between the reduced "
                "and full models; likelihood-ratio test is not possible.");
        }
        if (reduced_fit.data_info != full_fit.data_info) {
            throw DataInfoMismatch(
                "LogisticRegressionLrt: DataInfo differs between the reduced "
                "and full models; likelihood-ratio test is not possible.");
        }
        if (reduced_fit.nb_sample != full_fit.nb_sample) {
            throw NbSampleMismatch(
                "LogisticRegressionLrt: nb_sample differs between the reduced "
                "and full models; likelihood-ratio test is not possible.");
        }

        // Degrees of freedom use numerical ranks.
        const std::size_t df_num = rank_full - rank_reduced;
        const std::size_t df_den =
            (n_ > rank_full) ? (n_ - rank_full) : 0;

        // Likelihood-ratio statistic: D = 2 * (loglik_full - loglik_reduced)
        // P-value from chi-squared distribution (upper tail).
        // Using detail::LikelihoodRatioTest (internal to this file) rather than
        // computing inline, so that the test is centralized and reusable.
        const detail::LikelihoodRatioTest lrt(
            loglik_full, loglik_reduced, df_num);
        const double deviance = lrt.statistic();
        double p_value = 1.0;
        if (df_num > 0) {
            p_value = lrt.p_value();
        }

        results.emplace_back(LrtResult{deviance, p_value, df_num, df_den});
    }

    return results;
}

std::size_t LogisticRegressionLrt::n_samples() const noexcept {
    return n_;
}

double LogisticRegressionLrt::svd_tolerance() const noexcept {
    return svd_tolerance_;
}

Penalize LogisticRegressionLrt::penalize() const noexcept {
    return penalize_;
}

double LogisticRegressionLrt::convergence_threshold() const noexcept {
    return convergence_threshold_;
}

} // namespace stoat
