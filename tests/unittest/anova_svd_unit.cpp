#include <catch.hpp>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../../src/anova_svd.hpp"
#include "../../src/stat_utils.hpp"
#include "../../src/stats_test.hpp"

using stoat::AnovaSvd;
using stoat::DataInfo;
using stoat::DataInfoMismatch;
using stoat::detail::FTest;
using stoat::IndexList;
using stoat::LinearRegression;
using stoat::LogisticFitResult;
using stoat::LogisticRegression;
using stoat::LogisticRegressionLrt;
using stoat::LrtResult;
using stoat::NbSampleMismatch;
using stoat::Penalize;
using stoat::PenalizeMismatch;
using stoat::SvdFitResult;

// R commands used to generate the expected values below:
//   X <- matrix(c(1,1,1,1, 1,2,3,4), nrow=4, ncol=2)
//   Y <- c(1.1, 2.9, 5.1, 6.9)
//   fit <- aov(Y ~ X[,2])        # full model (R adds intercept by default)
//   fit0 <- aov(Y ~ 1)           # reduced / intercept-only
//   rss_full  <- sum(residuals(fit)^2)          # 0.032
//   rss_reduced <- sum(residuals(fit0)^2)       # 19.24
//   df_num <- 1; df_den <- 2
//   f_val  <- ((rss_reduced - rss_full) / df_num) / (rss_full / df_den)  # 1200.5
//   p_val  <- pf(f_val, df_num, df_den, lower.tail = FALSE)  # 0.0008319469
TEST_CASE("AnovaSvd computes RSS and FTest against R (aov)", "[anova_svd]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.1, 2.9, 5.1, 6.9;

    AnovaSvd anova(X, Y);

    IndexList reduced;
    reduced.add(0); // intercept only

    IndexList full;
    full.add(0);
    full.add(1); // intercept + predictor

    std::vector<IndexList> full_models{full};
    std::vector<FTest> results = anova.run(reduced, full_models);

    REQUIRE(results.size() == 1);

    const FTest& ft = results.front();
    REQUIRE(ft.f_value() == Approx(1200.5).margin(1e-6));
    REQUIRE(ft.p_value() == Approx(0.0008319469).margin(1e-7));
}

// R commands used to generate the expected values below:
//   X <- cbind(1, 1:4, 2:5)   # col3 = col1 + col2, so rank(full) = 2, not 3
//   Y <- c(2.1, 3.9, 6.2, 7.8)
//   rss_full <- sum(residuals(aov(Y ~ X[,2] + X[,3]))^2)  # 0.082
//   rss_reduced <- sum(residuals(aov(Y ~ 1))^2)           # 18.9
//   f_val <- ((rss_reduced - rss_full) / 1) / (rss_full / 2)  # 458.9756097561
//   pf(f_val, 1, 2, lower.tail = FALSE)  # 0.0021716702
// Using the raw column counts instead of the ranks as degrees of freedom
// would give F = 114.7439024390 and p = 0.0658682347.
TEST_CASE("AnovaSvd uses rank not size for degrees of freedom", "[anova_svd]") {
    // Column 2 = column 0 + column 1, so the column space rank is 2, not 3.
    Eigen::MatrixXd X(4, 3);
    X << 1, 1, 2,
         1, 2, 3,
         1, 3, 4,
         1, 4, 5;
    Eigen::VectorXd Y(4);
    Y << 2.1, 3.9, 6.2, 7.8;

    AnovaSvd anova(X, Y);

    IndexList reduced;
    reduced.add(0); // intercept only, rank = 1

    IndexList full;
    full.add(0);
    full.add(1);
    full.add(2); // rank = 2 (col 2 is collinear)

    std::vector<IndexList> full_models{full};
    std::vector<FTest> results = anova.run(reduced, full_models);

    REQUIRE(results.size() == 1);

    const FTest& ft = results.front();
    // df_num = rank(full) - rank(reduced) = 2 - 1 = 1 (not 3 - 1 = 2)
    // df_den = n_samples - rank(full) = 4 - 2 = 2 (not 4 - 3 = 1)
    REQUIRE(ft.f_value() == Approx(458.9756097561).margin(1e-6));
    REQUIRE(ft.p_value() == Approx(0.0021716702).margin(1e-7));
}

// Verify that SVD tolerance affects the numerical rank: a near-collinear
// column is treated as zero when the tolerance is raised.
TEST_CASE("AnovaSvd svd_tolerance controls numerical rank", "[anova_svd]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.0, 2.0, 3.0, 4.0;

    // Default tolerance: both columns are significant, rank = 2.
    AnovaSvd anova_default(X, Y);
    REQUIRE(anova_default.svd_tolerance() == Approx(1e-10));

    IndexList both;
    both.add(0);
    both.add(1);
    SvdFitResult fit_default = AnovaSvd::compute_rss(X, Y, both);
    REQUIRE(fit_default.rank == 2);
    REQUIRE(fit_default.rss == Approx(0.0).margin(1e-9));

    // R with a relative tolerance of 1.0: no singular value is strictly
    // greater than max(S), so the fit is Y ~ 0 and
    // sum(residuals(lm(Y ~ 0))^2) = sum(Y^2) = 30.
    AnovaSvd anova_high_tol(X, Y, 1.0);
    REQUIRE(anova_high_tol.svd_tolerance() == Approx(1.0));
    SvdFitResult fit_high_tol = AnovaSvd::compute_rss(X, Y, both, 1.0);
    REQUIRE(fit_high_tol.rank == 0);
    REQUIRE(fit_high_tol.rss == Approx(30.0).margin(1e-9));
}

// R commands used to generate the expected values below:
//   X <- cbind(1, 1:5, c(2,1,4,3,5)); Y <- c(2.2,3.8,6.1,7.9,10.3)
//   rss_reduced <- sum(residuals(aov(Y ~ 1))^2)  # 41.372
//   rss1 <- sum(residuals(aov(Y ~ X[,2]))^2)     # 0.163
//   f1 <- ((rss_reduced - rss1) / 1) / (rss1 / 3)
//   pf(f1, 1, 3, lower.tail = FALSE)              # 758.4478527607, 0.0001050811
//   rss2 <- sum(residuals(aov(Y ~ X[,3]))^2)     # 12.811
//   f2 <- ((rss_reduced - rss2) / 1) / (rss2 / 3)
//   pf(f2, 1, 3, lower.tail = FALSE)              # 6.6882366716, 0.0813440044
//   rss3 <- sum(residuals(aov(Y ~ X[,2] + X[,3]))^2)  # 0.042
//   f3 <- ((rss_reduced - rss3) / 2) / (rss3 / 2)
//   pf(f3, 2, 2, lower.tail = FALSE)              # 984.0476190476, 0.0010151793
TEST_CASE("AnovaSvd returns one FTest per full model", "[anova_svd]") {
    Eigen::MatrixXd X(5, 3);
    X << 1, 1, 2,
         1, 2, 1,
         1, 3, 4,
         1, 4, 3,
         1, 5, 5;
    Eigen::VectorXd Y(5);
    Y << 2.2, 3.8, 6.1, 7.9, 10.3;

    AnovaSvd anova(X, Y);

    IndexList reduced;
    reduced.add(0);

    IndexList full1;
    full1.add(0);
    full1.add(1);

    IndexList full2;
    full2.add(0);
    full2.add(2);

    IndexList full3;
    full3.add(0);
    full3.add(1);
    full3.add(2);

    std::vector<IndexList> full_models{full1, full2, full3};
    std::vector<FTest> results = anova.run(reduced, full_models);

    REQUIRE(results.size() == 3);

    REQUIRE(results[0].f_value() == Approx(758.4478527607).margin(1e-6));
    REQUIRE(results[0].p_value() == Approx(0.0001050811).margin(1e-7));
    REQUIRE(results[1].f_value() == Approx(6.6882366716).margin(1e-6));
    REQUIRE(results[1].p_value() == Approx(0.0813440044).margin(1e-7));
    REQUIRE(results[2].f_value() == Approx(984.0476190476).margin(1e-5));
    REQUIRE(results[2].p_value() == Approx(0.0010151793).margin(1e-7));
}

TEST_CASE("AnovaSvd requires reduced to be included in full", "[anova_svd]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.0, 2.0, 3.0, 4.0;

    AnovaSvd anova(X, Y);

    IndexList reduced;
    reduced.add(0);
    reduced.add(1); // includes column 1

    IndexList full;
    full.add(0); // does NOT include column 1 -> not a superset of reduced

    std::vector<IndexList> full_models{full};
    REQUIRE_THROWS_AS(anova.run(reduced, full_models),
                      std::invalid_argument);
}

TEST_CASE("AnovaSvd constructor rejects mismatched X and Y", "[anova_svd]") {
    Eigen::MatrixXd X(3, 2);
    X << 1, 1,
         1, 2,
         1, 3;
    Eigen::VectorXd Y(4);
    Y << 1.0, 2.0, 3.0, 4.0;

    REQUIRE_THROWS_AS(AnovaSvd(X, Y), std::invalid_argument);

    Eigen::MatrixXd X_no_columns(4, 0);
    Eigen::VectorXd Y_correct_size(4);
    Y_correct_size << 1.0, 2.0, 3.0, 4.0;
    REQUIRE_THROWS_AS(AnovaSvd(X_no_columns, Y_correct_size),
                      std::invalid_argument);
}

TEST_CASE("AnovaSvd n_samples returns number of rows", "[anova_svd]") {
    Eigen::MatrixXd X(7, 3);
    X.setOnes();
    Eigen::VectorXd Y(7);
    Y.setOnes();

    AnovaSvd anova(X, Y);
    REQUIRE(anova.n_samples() == 7);
}

TEST_CASE("AnovaSvd compute_rss on intercept-only model", "[anova_svd]") {
    Eigen::VectorXd Y(4);
    Y << 1.0, 2.0, 3.0, 4.0; // mean = 2.5

    // Dummy X with a single all-ones column
    Eigen::MatrixXd X(4, 1);
    X.col(0).setOnes();

    IndexList intercept_only;
    intercept_only.add(0);

    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, intercept_only);
    // RSS = sum((Y - mean(Y))^2) = 2.25 + 0.25 + 0.25 + 2.25 = 5.0
    // rank = 1 (single intercept column)
    REQUIRE(fit.rss == Approx(5.0).margin(1e-9));
    REQUIRE(fit.rank == 1);
}

TEST_CASE("AnovaSvd compute_rss returns 0 for perfect fit", "[anova_svd]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.0, 2.0, 3.0, 4.0; // exactly Y = X_col1

    IndexList perfect;
    perfect.add(0);
    perfect.add(1);

    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, perfect);
    REQUIRE(fit.rss == Approx(0.0).margin(1e-9));
    REQUIRE(fit.rank == 2);
}

// R with no predictors (y ~ 0): y_hat = 0, RSS = sum(Y^2) = 1^2+2^2+3^2+4^2 = 30,
// rank 0, df_residual = n = 4.
TEST_CASE("AnovaSvd compute_rss with empty indices predicts zero (rank 0, y~0)",
          "[anova_svd]") {
    Eigen::VectorXd Y(4);
    Y << 1.0, 2.0, 3.0, 4.0;

    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;

    IndexList empty;
    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, empty);
    REQUIRE(fit.rss == Approx(30.0).margin(1e-9)); // R: sum(Y^2)
    REQUIRE(fit.rank == 0);
}

// R commands used to generate the expected values below:
//   Y <- c(1.1, 2.9, 5.1, 6.9); x <- 1:4
//   rss_reduced <- sum(Y^2)                       # 88.07
//   rss_full <- sum(residuals(aov(Y ~ x))^2)      # 0.032
//   f_val <- ((rss_reduced - rss_full) / 2) / (rss_full / 2)  # 2600.25
//   pf(f_val, 2, 2, lower.tail = FALSE)           # 0.0003844306
TEST_CASE("AnovaSvd::run with an empty reduced model uses Y~0 baseline",
          "[anova_svd]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.1, 2.9, 5.1, 6.9;

    AnovaSvd anova(X, Y);

    IndexList reduced; // empty: y_hat = 0

    IndexList full;
    full.add(0);
    full.add(1);

    std::vector<IndexList> full_models{full};
    std::vector<FTest> results = anova.run(reduced, full_models);

    REQUIRE(results.size() == 1);
    REQUIRE(results[0].f_value() == Approx(2600.25).margin(1e-6));
    REQUIRE(results[0].p_value() == Approx(0.0003844306).margin(1e-7));
}

// ===========================================================================
// Logistic regression + likelihood ratio test
// ===========================================================================

// R commands used to generate the expected values below:
//   df <- data.frame(y = c(0, 0, 1, 0, 1, 1), x = c(0, 0, 0, 1, 1, 1))
//   mod_reduit  <- glm(y ~ 1,  data = df, family = binomial())
//   mod_complet <- glm(y ~ x, data = df, family = binomial())
//   anova(mod_reduit, mod_complet, test = "Chisq")
//   # Deviance = -2 * (logLik_reduit - logLik_complet)
//   #   logLik_reduit = 6 * log(0.5) = -4.158883
//   #   logLik_complet = 4*log(2/3) + 2*log(1/3) = -3.819085
//   #   Deviance = 0.679596, df = 1, p = 0.4096
TEST_CASE("LogisticRegressionLrt matches R glm + anova(Chisq)",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(6, 2);
    X << 1, 0,
         1, 0,
         1, 0,
         1, 1,
         1, 1,
         1, 1;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0;

    IndexList reduced;
    reduced.add(0); // intercept only

    IndexList full;
    full.add(0);
    full.add(1); // intercept + x

    std::vector<IndexList> full_models{full};

    SECTION("unpenalized (glm)") {
        LogisticRegressionLrt lrt(X, Y);

        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);

        const LrtResult& res = results.front();
        // Deviance = -2 * (logLik_reduced - logLik_full) ≈ 0.679596
        REQUIRE(res.deviance == Approx(0.6795961472).margin(1e-5));
        // df_num = rank(full) - rank(reduced) = 2 - 1 = 1
        REQUIRE(res.df_num == 1);
        // df_den = n_samples - rank(full) = 6 - 2 = 4
        REQUIRE(res.df_den == 4);
        // p-value = P(chi2_1 >= 0.6795961472) ≈ 0.4097258241
        REQUIRE(res.p_value == Approx(0.4097258241).margin(1e-6));
        REQUIRE(res.p_value >= 0.0);
        REQUIRE(res.p_value <= 1.0);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf)
    //   df <- data.frame(y=c(0,0,1,0,1,1), x=c(0,0,0,1,1,1))
    //   m0 <- logistf(y~1, data=df); m1 <- logistf(y~x, data=df)
    //   ll <- function(m, y, X){ b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta);
    //     sum(y*log(p)+(1-y)*log(1-p)) }
    //   ll0 <- ll(m0, df$y, model.matrix(~1,df))  # -4.158883083
    //   ll1 <- ll(m1, df$y, model.matrix(~x,df))  # -3.841673023
    //   2*(ll1-ll0)  # 0.6344201207
    //   pchisq(2*(ll1-ll0), 1, lower.tail=FALSE) # 0.4257386049
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt(X, Y, 1e-10, Penalize::Firth);

        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);

        const LrtResult& res = results.front();
        REQUIRE(res.deviance == Approx(0.6344201207).margin(1e-4));
        REQUIRE(res.df_num == 1);
        REQUIRE(res.df_den == 4);
        REQUIRE(res.p_value == Approx(0.4257386049).margin(1e-4));
        REQUIRE(res.p_value >= 0.0);
        REQUIRE(res.p_value <= 1.0);
    }
}

// R commands used to generate the expected values below:
//   x1 <- c(0,0,0,0,1,1,1,1); x2 <- c(0,1,0,1,0,1,0,1)
//   y <- c(0,0,0,1,0,1,1,1); X <- cbind(1, x1, x2)
//   m0 <- glm(y ~ X[,1], family = binomial())
//   m1 <- glm(y ~ X[,1] + X[,2], family = binomial())
//   lr <- 2 * (logLik(m1) - logLik(m0))  # 2.0929925751
//   pchisq(lr, 1, lower.tail = FALSE)    # 0.1479759594
//   # with X[,2] + X[,3]: same lr; with all columns: 5.5451774190, p = 0.0625000008
TEST_CASE("LogisticRegressionLrt returns one LrtResult per full model",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(8, 3);
    X << 1, 0, 0,
         1, 0, 1,
         1, 0, 0,
         1, 0, 1,
         1, 1, 0,
         1, 1, 1,
         1, 1, 0,
         1, 1, 1;
    Eigen::VectorXd Y(8);
    Y << 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0;

    LogisticRegressionLrt lrt(X, Y);

    IndexList reduced;
    reduced.add(0);

    IndexList full1;
    full1.add(0);
    full1.add(1);

    IndexList full2;
    full2.add(0);
    full2.add(2);

    IndexList full3;
    full3.add(0);
    full3.add(1);
    full3.add(2);

    std::vector<IndexList> full_models{full1, full2, full3};

    SECTION("unpenalized (glm)") {
        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 3);

        // R: anova(mod_reduit, mod_full1, test = "Chisq")
        //   Deviance = 2.09299, df = 1, p = 0.147976
        REQUIRE(results[0].deviance == Approx(2.09299).margin(1e-4));
        REQUIRE(results[0].p_value == Approx(0.147976).margin(1e-4));
        REQUIRE(results[0].df_num == 1);
        REQUIRE(results[0].df_den == 6);

        // R: anova(mod_reduit, mod_full2, test = "Chisq")
        //   Deviance = 2.09299, df = 1, p = 0.147976
        REQUIRE(results[1].deviance == Approx(2.09299).margin(1e-4));
        REQUIRE(results[1].p_value == Approx(0.147976).margin(1e-4));
        REQUIRE(results[1].df_num == 1);
        REQUIRE(results[1].df_den == 6);

        // R: anova(mod_reduit, mod_full3, test = "Chisq")
        //   Deviance = 5.54518, df = 2, p = 0.0625
        REQUIRE(results[2].deviance == Approx(5.54518).margin(1e-4));
        REQUIRE(results[2].p_value == Approx(0.0625).margin(1e-4));
        REQUIRE(results[2].df_num == 2);
        REQUIRE(results[2].df_den == 5);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf)
    //   d <- data.frame(y=c(0,0,0,1,0,1,1,1), x1=c(0,0,0,0,1,1,1,1), x2=c(0,1,0,1,0,1,0,1))
    //   m0<-logistf(y~1,data=d); m1<-logistf(y~x1,data=d); m2<-logistf(y~x2,data=d); m3<-logistf(y~x1+x2,data=d)
    //   ll <- function(m,y,X){b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta); sum(y*log(p)+(1-y)*log(1-p))}
    //   ll0<-ll(m0,d$y,model.matrix(~1,d))  # -5.545177444
    //   ll1<-ll(m1,d$y,model.matrix(~x1,d)) # -4.547995272
    //   ll2<-ll(m2,d$y,model.matrix(~x2,d)) # -4.547995272
    //   ll3<-ll(m3,d$y,model.matrix(~x1+x2,d)) # -3.296272187
    //   d1=2*(ll1-ll0)=1.994364344, p1=0.1578852959
    //   d2=2*(ll2-ll0)=1.994364344, p2=0.1578852959
    //   d3=2*(ll3-ll0)=4.497810516, p3=0.1055146727
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt_firth(X, Y, 1e-10, Penalize::Firth);
        std::vector<LrtResult> results = lrt_firth.run(reduced, full_models);

        REQUIRE(results.size() == 3);

        REQUIRE(results[0].deviance == Approx(1.994364344).margin(1e-4));
        REQUIRE(results[0].p_value == Approx(0.1578852959).margin(1e-4));
        REQUIRE(results[0].df_num == 1);
        REQUIRE(results[0].df_den == 6);

        REQUIRE(results[1].deviance == Approx(1.994364344).margin(1e-4));
        REQUIRE(results[1].p_value == Approx(0.1578852959).margin(1e-4));
        REQUIRE(results[1].df_num == 1);
        REQUIRE(results[1].df_den == 6);

        REQUIRE(results[2].deviance == Approx(4.497810516).margin(1e-4));
        REQUIRE(results[2].p_value == Approx(0.1055146727).margin(1e-4));
        REQUIRE(results[2].df_num == 2);
        REQUIRE(results[2].df_den == 5);
    }
}

TEST_CASE("LogisticRegressionLrt requires nested models",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 0.0, 0.0, 1.0, 1.0;

    LogisticRegressionLrt lrt(X, Y);

    IndexList reduced;
    reduced.add(0);
    reduced.add(1); // includes column 1

    IndexList full;
    full.add(0); // does NOT include column 1 -> not a superset of reduced

    std::vector<IndexList> full_models{full};
    REQUIRE_THROWS_AS(lrt.run(reduced, full_models),
                      std::invalid_argument);
}

TEST_CASE("LogisticRegressionLrt constructor validates Y modalities",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;

    // Y with only one distinct value
    Eigen::VectorXd Y_one_modality(4);
    Y_one_modality << 1.0, 1.0, 1.0, 1.0;
    REQUIRE_THROWS_AS(LogisticRegressionLrt(X, Y_one_modality),
                      std::invalid_argument);

    // Y with three distinct values
    Eigen::MatrixXd X3(6, 2);
    X3 << 1, 1,
          1, 2,
          1, 3,
          1, 4,
          1, 5,
          1, 6;
    Eigen::VectorXd Y_three_modalities(6);
    Y_three_modalities << 0.0, 1.0, 2.0, 0.0, 1.0, 2.0;
    REQUIRE_THROWS_AS(LogisticRegressionLrt(X3, Y_three_modalities),
                      std::invalid_argument);

    // Mismatched dimensions
    Eigen::VectorXd Y_wrong_size(3);
    Y_wrong_size << 0.0, 1.0, 0.0;
    REQUIRE_THROWS_AS(LogisticRegressionLrt(X, Y_wrong_size),
                      std::invalid_argument);
}

TEST_CASE("LogisticRegressionLrt recodes Y to 0/1",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    // Y with values 5 and 9, should be recoded to 0 and 1
    Eigen::VectorXd Y(4);
    Y << 5.0, 5.0, 9.0, 9.0;

    IndexList reduced;
    reduced.add(0);

    IndexList full;
    full.add(0);
    full.add(1);

    std::vector<IndexList> full_models{full};

    SECTION("unpenalized (glm)") {
        LogisticRegressionLrt lrt(X, Y);

        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        // R: anova(mod_reduit, mod_complet, test = "Chisq")
        //   Deviance = 5.54518, df = 1, p = 0.0185317
        REQUIRE(res.deviance == Approx(5.54518).margin(1e-4));
        REQUIRE(res.p_value == Approx(0.0185317).margin(1e-4));
        REQUIRE(res.df_num == 1);
        REQUIRE(res.df_den == 2);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf)
    //   df <- data.frame(y=c(0,0,1,1), x=c(1,2,3,4))  # same 0/1 coding as recoded Y
    //   m0<-logistf(y~1,data=df); m1<-logistf(y~x,data=df)
    //   ll <- function(m,y,X){b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta); sum(y*log(p)+(1-y)*log(1-p))}
    //   ll0<-ll(m0,c(0,0,1,1),model.matrix(~1,df)) # -2.772588722
    //   ll1<-ll(m1,c(0,0,1,1),model.matrix(~x,df)) # -1.099085489
    //   2*(ll1-ll0)=3.347006467, pchisq(...,1,lower.tail=FALSE)=0.06732734836
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt(X, Y, 1e-10, Penalize::Firth);

        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        REQUIRE(res.deviance == Approx(3.347006467).margin(1e-4));
        REQUIRE(res.p_value == Approx(0.06732734836).margin(1e-4));
        REQUIRE(res.df_num == 1);
        REQUIRE(res.df_den == 2);
    }
}

TEST_CASE("LogisticRegressionLrt handles rank-deficient design",
          "[anova_svd.logistic]") {
    // Column 2 = column 0 + column 1 (collinear), rank = 2 not 3
    Eigen::MatrixXd X(6, 3);
    X << 1, 1, 2,
         1, 2, 3,
         1, 3, 4,
         1, 4, 5,
         1, 5, 6,
         1, 6, 7;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0;

    IndexList reduced;
    reduced.add(0); // rank = 1

    IndexList full;
    full.add(0);
    full.add(1);
    full.add(2); // rank = 2 (col 2 collinear)

    std::vector<IndexList> full_models{full};

    SECTION("unpenalized (glm)") {
        LogisticRegressionLrt lrt(X, Y);

        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        // R: anova(mod_reduit, mod_complet, test = "Chisq")
        //   Deviance = 8.31777, df = 1, p = 0.00392592
        REQUIRE(res.deviance == Approx(8.31777).margin(1e-4));
        REQUIRE(res.p_value == Approx(0.00392592).margin(1e-4));
        // df_num = rank(full) - rank(reduced) = 2 - 1 = 1 (not 3 - 1 = 2)
        REQUIRE(res.df_num == 1);
        REQUIRE(res.df_den == 4);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf)
    //   df <- data.frame(y=c(0,0,0,1,1,1), x1=c(1,2,3,4,5,6))
    //   # (x2=x1+1 is collinear; rank-deficient full is equivalent to x1-only full)
    //   m0<-logistf(y~1,data=df); m1<-logistf(y~x1,data=df)
    //   ll <- function(m,y,X){b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta); sum(y*log(p)+(1-y)*log(1-p))}
    //   ll0<-ll(m0,df$y,model.matrix(~1,df))  # -4.158883083
    //   ll1<-ll(m1,df$y,model.matrix(~x1,df)) # -1.35362013
    //   2*(ll1-ll0)=5.610525908, pchisq(...,1,lower.tail=FALSE)=0.01785290411
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt(X, Y, 1e-10, Penalize::Firth);

        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        REQUIRE(res.deviance == Approx(5.610525908).margin(1e-4));
        REQUIRE(res.p_value == Approx(0.01785290411).margin(1e-4));
        REQUIRE(res.df_num == 1);
        REQUIRE(res.df_den == 4);
    }
}

TEST_CASE("LogisticRegressionLrt fit returns valid log-likelihood",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(6, 2);
    X << 1, 0,
         1, 0,
         1, 0,
         1, 1,
         1, 1,
         1, 1;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0;

    IndexList full;
    full.add(0);
    full.add(1);

    SECTION("unpenalized (glm)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(X, Y, full);

        // R: glm(y ~ x, family = binomial()) with x = c(0,0,0,1,1,1) and
        // y = c(0,0,1,0,1,1) gives logLik = -3.8190850098.
        REQUIRE(fit.log_likelihood == Approx(-3.8190850098).margin(1e-5));
        REQUIRE(fit.rank == 2);
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::None);
    }

    // R (logistf, Firth penalized fit; reported logLik is penalized, but
    // LogisticFitResult stores the unpenalized log-likelihood at the optimum):
    //   library(logistf)
    //   df <- data.frame(y=c(0,0,1,0,1,1), x=c(0,0,0,1,1,1))
    //   m <- logistf(y~x, data=df)
    //   b<-coef(m); X<-model.matrix(~x,df); eta<-as.vector(X%*%b); p<-plogis(eta)
    //   sum(df$y*log(p)+(1-df$y)*log(1-p))  # -3.841673023 (unpenalized at Firth optimum)
    SECTION("Firth penalized (logistf)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(
            X, Y, full, 1e-10, Penalize::Firth);

        REQUIRE(fit.log_likelihood == Approx(-3.841673023).margin(1e-5));
        REQUIRE(fit.rank == 2);
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::Firth);
    }
}

TEST_CASE("LogisticRegressionLrt fit intercept-only",
          "[anova_svd.logistic]") {
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0; // mean = 0.5

    Eigen::MatrixXd X(6, 1);
    X.col(0).setOnes();

    IndexList intercept_only;
    intercept_only.add(0);

    SECTION("unpenalized (glm)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(X, Y, intercept_only);

        // R: y <- c(0,0,1,0,1,1); as.numeric(logLik(glm(y ~ 1, family=binomial())))
        //     gives -4.1588830834 (mean(y)=0.5 => intercept => p_hat=0.5)
        REQUIRE(fit.log_likelihood == Approx(-4.1588830834).margin(1e-6));
        REQUIRE(fit.rank == 1);
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::None);
    }

    // R (logistf, Firth penalized fit; unpenalized logLik at Firth optimum):
    //   library(logistf); y<-c(0,0,1,0,1,1); m<-logistf(y~1)
    //   b<-coef(m); eta<-rep(b,length(y)); p<-plogis(eta)
    //   sum(y*log(p)+(1-y)*log(1-p))  # -4.158883083 (same as MLE for balanced y)
    SECTION("Firth penalized (logistf)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(
            X, Y, intercept_only, 1e-10, Penalize::Firth);

        REQUIRE(fit.log_likelihood == Approx(-4.1588830834).margin(1e-6));
        REQUIRE(fit.rank == 1);
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::Firth);
    }
}

// R commands used to generate the expected values below:
//   y_bal <- c(0,0,0,0,1,1,1,1)  (n=8, balanced)
//     logLik(glm(y_bal ~ 0, family=binomial())) = -5.545177444479562
//     logLik(glm(y_bal ~ 1, family=binomial())) = -5.545177444479562
//     -n*log(2) = -8*log(2) = -5.545177444479562
//   y_imb <- c(0,0,0,0,0,0,0,1)  (n=8, imbalanced)
//     logLik(glm(y_imb ~ 0, family=binomial())) = -5.545177444479562
//     logLik(glm(y_imb ~ 1, family=binomial())) = -3.014161370303737
TEST_CASE("LogisticRegressionLrt empty vs intercept-only models",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X_bal(8, 1);
    X_bal.col(0).setOnes();
    Eigen::VectorXd y_bal(8);
    y_bal << 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0;

    IndexList none;
    IndexList intercept;
    intercept.add(0);

    SECTION("unpenalized (glm)") {
        // Empty predictors: eta = 0, p = 0.5, logL = -n*log(2) regardless of y.
        LogisticFitResult fit_bal_empty =
            LogisticRegressionLrt::fit(X_bal, y_bal, none);
        REQUIRE(fit_bal_empty.log_likelihood == Approx(-8.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit_bal_empty.rank == 0);
        REQUIRE(fit_bal_empty.penalize == Penalize::None);

        // Balanced y, intercept model: p_hat = 0.5 => logL = -n*log(2).
        LogisticFitResult fit_bal_intercept =
            LogisticRegressionLrt::fit(X_bal, y_bal, intercept);
        REQUIRE(fit_bal_intercept.log_likelihood == Approx(-8.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit_bal_intercept.rank == 1);

        Eigen::MatrixXd X_imb(8, 1);
        X_imb.col(0).setOnes();
        Eigen::VectorXd y_imb(8);
        y_imb << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;

        // Empty predictors: eta = 0, p = 0.5, logL = -n*log(2) even if y is imbalanced.
        LogisticFitResult fit_imb_empty =
            LogisticRegressionLrt::fit(X_imb, y_imb, none);
        REQUIRE(fit_imb_empty.log_likelihood == Approx(-8.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit_imb_empty.rank == 0);

        // Imbalanced y, intercept model: p_hat = 1/8 => logL = 7*log(7/8) + log(1/8).
        LogisticFitResult fit_imb_intercept =
            LogisticRegressionLrt::fit(X_imb, y_imb, intercept);
        REQUIRE(fit_imb_intercept.log_likelihood == Approx(-3.0141613703).margin(1e-6));
        REQUIRE(fit_imb_intercept.rank == 1);
    }

    // R (logistf, Firth penalized fit; unpenalized logLik at Firth optimum):
    //   library(logistf)
    //   y_bal <- c(0,0,0,0,1,1,1,1); m<-logistf(y_bal~1)
    //   b<-coef(m); eta<-rep(b,8); p<-plogis(eta); sum(y_bal*log(p)+(1-y_bal)*log(1-p))
    //   # -5.545177444 (balanced => intercept 0)
    //   y_imb <- c(0,0,0,0,0,0,0,1); m<-logistf(y_imb~1)
    //   b<-coef(m); eta<-rep(b,8); p<-plogis(eta); sum(y_imb*log(p)+(1-y_imb)*log(1-p))
    //   # -3.068010367
    SECTION("Firth penalized (logistf)") {
        LogisticFitResult fit_bal_empty =
            LogisticRegressionLrt::fit(X_bal, y_bal, none, 1e-10, Penalize::Firth);
        REQUIRE(fit_bal_empty.log_likelihood == Approx(-8.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit_bal_empty.rank == 0);
        REQUIRE(fit_bal_empty.penalize == Penalize::Firth);

        LogisticFitResult fit_bal_intercept =
            LogisticRegressionLrt::fit(X_bal, y_bal, intercept, 1e-10, Penalize::Firth);
        REQUIRE(fit_bal_intercept.log_likelihood == Approx(-8.0 * std::log(2.0)).margin(1e-5));
        REQUIRE(fit_bal_intercept.rank == 1);
        REQUIRE(fit_bal_intercept.penalize == Penalize::Firth);

        Eigen::MatrixXd X_imb(8, 1);
        X_imb.col(0).setOnes();
        Eigen::VectorXd y_imb(8);
        y_imb << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;

        LogisticFitResult fit_imb_empty =
            LogisticRegressionLrt::fit(X_imb, y_imb, none, 1e-10, Penalize::Firth);
        REQUIRE(fit_imb_empty.log_likelihood == Approx(-8.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit_imb_empty.rank == 0);

        LogisticFitResult fit_imb_intercept =
            LogisticRegressionLrt::fit(X_imb, y_imb, intercept, 1e-10, Penalize::Firth);
        // Firth shrinks the intercept toward 0: logLik is slightly lower than MLE (-3.01416)
        // and higher than the empty model (-5.54518).
        REQUIRE(fit_imb_intercept.log_likelihood == Approx(-3.068010367).margin(1e-5));
        REQUIRE(fit_imb_intercept.rank == 1);
        REQUIRE(fit_imb_intercept.penalize == Penalize::Firth);
    }
}

// R: y <- c(0,0,0,1,1,1); x <- c(0,0,0,1,1,1); glm(y ~ x, family=binomial())
// gives perfect separation: coefficients diverge, logLik -> 0 from below
// (logLik = -1.286e-10 in R 4.4.2). The stable sigmoid/log implementation must
// keep log-likelihood finite and close to 0.
TEST_CASE("LogisticRegressionLrt handles a perfect predictor (separation)",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(6, 2);
    X << 1, 0,
         1, 0,
         1, 0,
         1, 1,
         1, 1,
         1, 1;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0;

    IndexList full;
    full.add(0);
    full.add(1);

    SECTION("unpenalized (glm)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(X, Y, full);
        REQUIRE(std::isfinite(fit.log_likelihood));
        REQUIRE(fit.log_likelihood <= 0.0);
        REQUIRE(fit.log_likelihood > -1e-4); // R: logLik ≈ 0 (separation)
        REQUIRE(fit.rank == 2);
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::None);
    }

    // R (logistf, Firth penalized fit; Firth gives finite coefficients under separation):
    //   library(logistf)
    //   df <- data.frame(y=c(0,0,0,1,1,1), x=c(0,0,0,1,1,1))
    //   m <- logistf(y~x, data=df)
    //   b<-coef(m)  # (-1.94591, 3.89182) finite
    //   X<-model.matrix(~x,df); eta<-as.vector(X%*%b); p<-plogis(eta)
    //   sum(df$y*log(p)+(1-df$y)*log(1-p))  # -0.8011883557 (unpenalized at Firth optimum)
    SECTION("Firth penalized (logistf)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(
            X, Y, full, 1e-10, Penalize::Firth);
        REQUIRE(std::isfinite(fit.log_likelihood));
        REQUIRE(fit.log_likelihood == Approx(-0.8011883557).margin(1e-4));
        REQUIRE(fit.rank == 2);
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::Firth);
    }
}

TEST_CASE("LogisticRegressionLrt n_samples and svd_tolerance",
          "[anova_svd.logistic]") {
    Eigen::MatrixXd X(7, 3);
    X.setOnes();
    Eigen::VectorXd Y(7);
    Y << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0;

    LogisticRegressionLrt lrt(X, Y);
    REQUIRE(lrt.n_samples() == 7);
    REQUIRE(lrt.svd_tolerance() == Approx(1e-10));
}

// R: y <- c(0,0,0,1,1,1); xz <- c(0,0,0,0,0,0); glm(y ~ xz, family=binomial()) errors
// ("variable lengths differ") in practice if mis-specified, but the meaningful
// null predictor case: no usable signal => rank 0 path => logLik = -n*log(2).
TEST_CASE("LogisticRegressionLrt with an all-zero selected column behaves like empty/rank0",
          "[anova_svd.logistic]") {
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0;

    Eigen::MatrixXd X(6, 2);
    X.col(0).setOnes(); // intercept column present in X
    X.col(1).setZero(); // all-zero predictor

    IndexList zero_pred;
    zero_pred.add(1); // select only the zero column => rank 0

    SECTION("unpenalized (glm)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(X, Y, zero_pred);
        REQUIRE(fit.rank == 0);
        REQUIRE(fit.log_likelihood == Approx(-6.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::None);
    }

    // Firth: rank 0 => no parameter to optimize, same eta=0/logL=-n*log(2) path.
    SECTION("Firth penalized (logistf)") {
        LogisticFitResult fit = LogisticRegressionLrt::fit(
            X, Y, zero_pred, 1e-10, Penalize::Firth);
        REQUIRE(fit.rank == 0);
        REQUIRE(fit.log_likelihood == Approx(-6.0 * std::log(2.0)).margin(1e-6));
        REQUIRE(fit.converged);
        REQUIRE(fit.penalize == Penalize::Firth);
    }
}

// R commands for n=42 test (the C++ predictor columns are deterministic):
//   n <- 42; i <- 0:(n - 1)
//   X <- cbind(1, sin(i * 0.3), cos(i * 0.5), (i %% 5) / 5,
//              sin(i * 0.7) * 0.5, cos(i * 0.9) * 0.5, ((i * 3) %% 7) / 7)
//   beta <- c(0.0, 0.8, -0.5, 0.3, -0.2, 0.1, -0.1)
//   p <- 1 / (1 + exp(-X %*% beta))
//   y <- as.numeric((i / n) < as.vector(p))
//   mod_reduit  <- glm(y ~ X[,1] + X[,2] + X[,3] + X[,4], family = binomial())
//   mod_complet <- glm(y ~ X[,1] + X[,2] + X[,3] + X[,4] + X[,5] + X[,6] + X[,7],
//                      family = binomial())
//   anova(mod_reduit, mod_complet, test = "Chisq")
//   # Expected: LR = 7.7163023297, p = 0.0522535894, df_num = 3, df_den = 35
TEST_CASE("LogisticRegressionLrt n=42 reduced=4cols full=7cols",
          "[anova_svd.logistic]") {
    const std::size_t n = 42;
    Eigen::MatrixXd X(n, 7);
    // Deterministic predictor columns (no random seed needed for C++)
    for (std::size_t i = 0; i < n; ++i) {
        X(i, 0) = 1.0; // intercept
        X(i, 1) = std::sin(static_cast<double>(i) * 0.3);
        X(i, 2) = std::cos(static_cast<double>(i) * 0.5);
        X(i, 3) = static_cast<double>(i % 5) / 5.0;
        X(i, 4) = std::sin(static_cast<double>(i) * 0.7) * 0.5;
        X(i, 5) = std::cos(static_cast<double>(i) * 0.9) * 0.5;
        X(i, 6) = static_cast<double>((i * 3) % 7) / 7.0;
    }
    // Y generated from logistic model with known coefficients
    Eigen::VectorXd Y(n);
    const double beta_true[7] = {0.0, 0.8, -0.5, 0.3, -0.2, 0.1, -0.1};
    for (std::size_t i = 0; i < n; ++i) {
        double eta = 0.0;
        for (int j = 0; j < 7; ++j) {
            eta += beta_true[j] * X(i, j);
        }
        double p = 1.0 / (1.0 + std::exp(-eta));
        Y(i) = (static_cast<double>(i) / static_cast<double>(n) < p) ? 1.0 : 0.0;
    }

    // Verify Y has both modalities
    bool has_zero = false, has_one = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (Y(i) == 0.0) has_zero = true;
        if (Y(i) == 1.0) has_one = true;
    }
    REQUIRE(has_zero);
    REQUIRE(has_one);

    LogisticRegressionLrt lrt(X, Y);

    IndexList reduced;
    reduced.add(0);
    reduced.add(1);
    reduced.add(2);
    reduced.add(3); // 4 columns: intercept + 3 predictors

    IndexList full;
    full.add(0);
    full.add(1);
    full.add(2);
    full.add(3);
    full.add(4);
    full.add(5);
    full.add(6); // 7 columns: intercept + 6 predictors

    std::vector<IndexList> full_models{full};

    SECTION("unpenalized (glm)") {
        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        // R: anova(mod_reduit, mod_complet, test = "Chisq")
        //   Deviance = 7.7163, df = 3, p = 0.0522536
        REQUIRE(res.deviance == Approx(7.7163).margin(1e-4));
        REQUIRE(res.p_value == Approx(0.0522536).margin(1e-4));
        // df_num = rank(full) - rank(reduced) = 7 - 4 = 3
        REQUIRE(res.df_num == 3);
        // df_den = n_samples - rank(full) = 42 - 7 = 35
        REQUIRE(res.df_den == 35);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf); n<-42; i<-0:(n-1)
    //   X <- cbind(1, sin(i*0.3), cos(i*0.5), (i%%5)/5, sin(i*0.7)*0.5, cos(i*0.9)*0.5, ((i*3)%%7)/7)
    //   beta <- c(0.0,0.8,-0.5,0.3,-0.2,0.1,-0.1); p<-1/(1+exp(-(X%*%beta)))
    //   y <- as.numeric((i/n) < as.vector(p))
    //   d<-data.frame(y=y,x1=X[,2],x2=X[,3],x3=X[,4],x4=X[,5],x5=X[,6],x6=X[,7])
    //   m0<-logistf(y~x1+x2+x3,data=d); m1<-logistf(y~x1+x2+x3+x4+x5+x6,data=d)
    //   ll <- function(m,y,X){b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta); sum(y*log(p)+(1-y)*log(1-p))}
    //   ll0<-ll(m0,y,model.matrix(~x1+x2+x3,d))   # -22.87271349
    //   ll1<-ll(m1,y,model.matrix(~x1+x2+x3+x4+x5+x6,d)) # -19.24737814
    //   2*(ll1-ll0)=7.25067069, pchisq(...,3,lower.tail=FALSE)=0.06432302413
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt_firth(X, Y, 1e-10, Penalize::Firth);
        std::vector<LrtResult> results = lrt_firth.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        REQUIRE(res.deviance == Approx(7.25067069).margin(1e-3));
        REQUIRE(res.p_value == Approx(0.06432302413).margin(1e-3));
        REQUIRE(res.df_num == 3);
        REQUIRE(res.df_den == 35);
    }
}

// R commands for n=62 test (the C++ predictor columns are deterministic):
//   n <- 62; i <- 0:(n - 1)
//   X <- cbind(1, sin(i * 0.25), cos(i * 0.4), (i %% 6) / 6,
//              sin(i * 0.6) * 0.4, cos(i * 0.8) * 0.4, ((i * 5) %% 9) / 9)
//   beta <- c(0.0, 0.6, -0.4, 0.2, -0.1, 0.15, -0.05)
//   p <- 1 / (1 + exp(-X %*% beta))
//   y <- as.numeric((i / n) < as.vector(p))
//   mod_reduit  <- glm(y ~ X[,1] + X[,2] + X[,3] + X[,4], family = binomial())
//   mod_complet <- glm(y ~ X[,1] + X[,2] + X[,3] + X[,4] + X[,5] + X[,6] + X[,7],
//                      family = binomial())
//   anova(mod_reduit, mod_complet, test = "Chisq")
//   # Expected: LR = 1.1028474645, p = 0.7763867392, df_num = 3, df_den = 55
TEST_CASE("LogisticRegressionLrt n=62 reduced=4cols full=7cols",
          "[anova_svd.logistic]") {
    const std::size_t n = 62;
    Eigen::MatrixXd X(n, 7);
    for (std::size_t i = 0; i < n; ++i) {
        X(i, 0) = 1.0;
        X(i, 1) = std::sin(static_cast<double>(i) * 0.25);
        X(i, 2) = std::cos(static_cast<double>(i) * 0.4);
        X(i, 3) = static_cast<double>(i % 6) / 6.0;
        X(i, 4) = std::sin(static_cast<double>(i) * 0.6) * 0.4;
        X(i, 5) = std::cos(static_cast<double>(i) * 0.8) * 0.4;
        X(i, 6) = static_cast<double>((i * 5) % 9) / 9.0;
    }
    Eigen::VectorXd Y(n);
    const double beta_true[7] = {0.0, 0.6, -0.4, 0.2, -0.1, 0.15, -0.05};
    for (std::size_t i = 0; i < n; ++i) {
        double eta = 0.0;
        for (int j = 0; j < 7; ++j) {
            eta += beta_true[j] * X(i, j);
        }
        double p = 1.0 / (1.0 + std::exp(-eta));
        Y(i) = (static_cast<double>(i) / static_cast<double>(n) < p) ? 1.0 : 0.0;
    }

    bool has_zero = false, has_one = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (Y(i) == 0.0) has_zero = true;
        if (Y(i) == 1.0) has_one = true;
    }
    REQUIRE(has_zero);
    REQUIRE(has_one);

    LogisticRegressionLrt lrt(X, Y);

    IndexList reduced;
    reduced.add(0);
    reduced.add(1);
    reduced.add(2);
    reduced.add(3);

    IndexList full;
    full.add(0);
    full.add(1);
    full.add(2);
    full.add(3);
    full.add(4);
    full.add(5);
    full.add(6);

    std::vector<IndexList> full_models{full};

    SECTION("unpenalized (glm)") {
        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        // R: anova(mod_reduit, mod_complet, test = "Chisq")
        //   Deviance = 1.10285, df = 3, p = 0.776387
        REQUIRE(res.deviance == Approx(1.10285).margin(1e-4));
        REQUIRE(res.p_value == Approx(0.776387).margin(1e-4));
        REQUIRE(res.df_num == 3);
        REQUIRE(res.df_den == 55);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf); n<-62; i<-0:(n-1)
    //   X <- cbind(1, sin(i*0.25), cos(i*0.4), (i%%6)/6, sin(i*0.6)*0.4, cos(i*0.8)*0.4, ((i*5)%%9)/9)
    //   beta <- c(0.0,0.6,-0.4,0.2,-0.1,0.15,-0.05); p<-1/(1+exp(-(X%*%beta)))
    //   y <- as.numeric((i/n) < as.vector(p))
    //   d<-data.frame(y=y,x1=X[,2],x2=X[,3],x3=X[,4],x4=X[,5],x5=X[,6],x6=X[,7])
    //   m0<-logistf(y~x1+x2+x3,data=d); m1<-logistf(y~x1+x2+x3+x4+x5+x6,data=d)
    //   ll <- function(m,y,X){b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta); sum(y*log(p)+(1-y)*log(1-p))}
    //   ll0<-ll(m0,y,model.matrix(~x1+x2+x3,d))   # -40.40425275
    //   ll1<-ll(m1,y,model.matrix(~x1+x2+x3+x4+x5+x6,d)) # -39.87656075
    //   2*(ll1-ll0)=1.055383989, pchisq(...,3,lower.tail=FALSE)=0.787853986
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt_firth(X, Y, 1e-10, Penalize::Firth);
        std::vector<LrtResult> results = lrt_firth.run(reduced, full_models);

        REQUIRE(results.size() == 1);
        const LrtResult& res = results.front();
        REQUIRE(res.deviance == Approx(1.055383989).margin(1e-3));
        REQUIRE(res.p_value == Approx(0.787853986).margin(1e-3));
        REQUIRE(res.df_num == 3);
        REQUIRE(res.df_den == 55);
    }
}

// R commands for multiple full models test (deterministic C++ columns):
//   n <- 50; i <- 0:(n - 1)
//   X <- cbind(1, sin(i * 0.2), cos(i * 0.3), (i %% 4) / 4,
//              sin(i * 0.5) * 0.3, cos(i * 0.7) * 0.3)
//   p <- 1 / (1 + exp(-X %*% c(0, 0.5, -0.3, 0.2, -0.1, 0.05)))
//   y <- as.numeric((i / n) < as.vector(p))
//   mod_reduit  <- glm(y ~ X[,1] + X[,2], family = binomial())
//   mod_full1   <- glm(y ~ X[,1] + X[,2] + X[,3], family = binomial())
//   mod_full2   <- glm(y ~ X[,1] + X[,2] + X[,3] + X[,4], family = binomial())
//   mod_full3   <- glm(y ~ X[,1] + X[,2] + X[,3] + X[,4] + X[,5] + X[,6],
//                      family = binomial())
//   anova(mod_reduit, mod_full1, test = "Chisq")
//   anova(mod_reduit, mod_full2, test = "Chisq")
//   anova(mod_reduit, mod_full3, test = "Chisq")
TEST_CASE("LogisticRegressionLrt multiple full models n=50",
          "[anova_svd.logistic]") {
    const std::size_t n = 50;
    Eigen::MatrixXd X(n, 6);
    for (std::size_t i = 0; i < n; ++i) {
        X(i, 0) = 1.0;
        X(i, 1) = std::sin(static_cast<double>(i) * 0.2);
        X(i, 2) = std::cos(static_cast<double>(i) * 0.3);
        X(i, 3) = static_cast<double>(i % 4) / 4.0;
        X(i, 4) = std::sin(static_cast<double>(i) * 0.5) * 0.3;
        X(i, 5) = std::cos(static_cast<double>(i) * 0.7) * 0.3;
    }
    Eigen::VectorXd Y(n);
    const double beta_true[6] = {0.0, 0.5, -0.3, 0.2, -0.1, 0.05};
    for (std::size_t i = 0; i < n; ++i) {
        double eta = 0.0;
        for (int j = 0; j < 6; ++j) {
            eta += beta_true[j] * X(i, j);
        }
        double p = 1.0 / (1.0 + std::exp(-eta));
        Y(i) = (static_cast<double>(i) / static_cast<double>(n) < p) ? 1.0 : 0.0;
    }

    bool has_zero = false, has_one = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (Y(i) == 0.0) has_zero = true;
        if (Y(i) == 1.0) has_one = true;
    }
    REQUIRE(has_zero);
    REQUIRE(has_one);

    LogisticRegressionLrt lrt(X, Y);

    IndexList reduced;
    reduced.add(0);
    reduced.add(1); // intercept + 1 predictor = 2 columns

    IndexList full1;
    full1.add(0);
    full1.add(1);
    full1.add(2); // 3 columns

    IndexList full2;
    full2.add(0);
    full2.add(1);
    full2.add(2);
    full2.add(3); // 4 columns

    IndexList full3;
    full3.add(0);
    full3.add(1);
    full3.add(2);
    full3.add(3);
    full3.add(4);
    full3.add(5); // 6 columns

    std::vector<IndexList> full_models{full1, full2, full3};

    SECTION("unpenalized (glm)") {
        std::vector<LrtResult> results = lrt.run(reduced, full_models);

        REQUIRE(results.size() == 3);

        // R: anova(mod_reduit, mod_full1, test = "Chisq")
        //   Deviance = 0.298295, df = 1, p = 0.584953
        REQUIRE(results[0].deviance == Approx(0.298295).margin(1e-4));
        REQUIRE(results[0].p_value == Approx(0.584953).margin(1e-4));
        REQUIRE(results[0].df_num == 1);
        REQUIRE(results[0].df_den == 47);

        // R: anova(mod_reduit, mod_full2, test = "Chisq")
        //   Deviance = 0.320878, df = 2, p = 0.85177
        REQUIRE(results[1].deviance == Approx(0.320878).margin(1e-4));
        REQUIRE(results[1].p_value == Approx(0.85177).margin(1e-4));
        REQUIRE(results[1].df_num == 2);
        REQUIRE(results[1].df_den == 46);

        // R: anova(mod_reduit, mod_full3, test = "Chisq")
        //   Deviance = 6.58556, df = 4, p = 0.159479
        REQUIRE(results[2].deviance == Approx(6.58556).margin(1e-4));
        REQUIRE(results[2].p_value == Approx(0.159479).margin(1e-4));
        REQUIRE(results[2].df_num == 4);
        REQUIRE(results[2].df_den == 44);
    }

    // R (logistf, Firth penalized fit; LRT on unpenalized logLik at Firth optimum):
    //   library(logistf); n<-50; i<-0:(n-1)
    //   X <- cbind(1, sin(i*0.2), cos(i*0.3), (i%%4)/4, sin(i*0.5)*0.3, cos(i*0.7)*0.3)
    //   beta <- c(0.0,0.5,-0.3,0.2,-0.1,0.05); p<-1/(1+exp(-(X%*%beta)))
    //   y <- as.numeric((i/n) < as.vector(p))
    //   d<-data.frame(y=y,x1=X[,2],x2=X[,3],x3=X[,4],x4=X[,5],x5=X[,6])
    //   m0<-logistf(y~x1,data=d); m1<-logistf(y~x1+x2,data=d)
    //   m2<-logistf(y~x1+x2+x3,data=d); m3<-logistf(y~x1+x2+x3+x4+x5,data=d)
    //   ll <- function(m,y,X){b<-coef(m); eta<-as.vector(X%*%b); p<-plogis(eta); sum(y*log(p)+(1-y)*log(1-p))}
    //   ll0<-ll(m0,y,model.matrix(~x1,d))                 # -31.32131548
    //   ll1<-ll(m1,y,model.matrix(~x1+x2,d))              # -31.17929755
    //   ll2<-ll(m2,y,model.matrix(~x1+x2+x3,d))           # -31.17714084
    //   ll3<-ll(m3,y,model.matrix(~x1+x2+x3+x4+x5,d))    # -28.16924251
    //   d1=2*(ll1-ll0)=0.2840358605, p1=0.5940680897
    //   d2=2*(ll2-ll0)=0.2883492855, p2=0.8657365402
    //   d3=2*(ll3-ll0)=6.304145933,  p3=0.1775567067
    SECTION("Firth penalized (logistf)") {
        LogisticRegressionLrt lrt_firth(X, Y, 1e-10, Penalize::Firth);
        std::vector<LrtResult> results = lrt_firth.run(reduced, full_models);

        REQUIRE(results.size() == 3);

        REQUIRE(results[0].deviance == Approx(0.2840358605).margin(1e-3));
        REQUIRE(results[0].p_value == Approx(0.5940680897).margin(1e-3));
        REQUIRE(results[0].df_num == 1);
        REQUIRE(results[0].df_den == 47);

        REQUIRE(results[1].deviance == Approx(0.2883492855).margin(1e-3));
        REQUIRE(results[1].p_value == Approx(0.8657365402).margin(1e-3));
        REQUIRE(results[1].df_num == 2);
        REQUIRE(results[1].df_den == 46);

        REQUIRE(results[2].deviance == Approx(6.304145933).margin(1e-3));
        REQUIRE(results[2].p_value == Approx(0.1775567067).margin(1e-3));
        REQUIRE(results[2].df_num == 4);
        REQUIRE(results[2].df_den == 44);
    }
}

// ===========================================================================
// Non-regression: old LinearRegression::linear_regression vs AnovaSvd::run
// ===========================================================================

TEST_CASE("AnovaSvd::run matches LinearRegression::linear_regression p-value",
          "[anova_svd.non_regression]") {
    // Same data as the AnovaSvd vs R test above.
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.1, 2.9, 5.1, 6.9;

    // Old implementation.
    LinearRegression old_lr;
    double old_pv = old_lr.linear_regression(X, Y, 1);

    // New implementation.
    AnovaSvd anova(X, Y);
    IndexList reduced;
    reduced.add(0); // intercept only
    IndexList full;
    full.add(0);
    full.add(1); // intercept + predictor
    std::vector<IndexList> full_models{full};
    std::vector<FTest> results = anova.run(reduced, full_models);

    REQUIRE(results.size() == 1);
    double new_pv = results.front().p_value();

    // Both should produce a valid p-value in [0, 1] and agree closely.
    REQUIRE(old_pv >= 0.0);
    REQUIRE(old_pv <= 1.0);
    REQUIRE(new_pv >= 0.0);
    REQUIRE(new_pv <= 1.0);
    REQUIRE(old_pv == Approx(new_pv).margin(1e-6));
}

// ===========================================================================
// Non-regression: old LogisticRegression::logistic_regression vs LogisticRegressionLrt::run
// ===========================================================================

TEST_CASE("LogisticRegressionLrt::run matches LogisticRegression::logistic_regression p-value",
          "[anova_svd.non_regression.logistic]") {
    // Same data as the LogisticRegressionLrt vs R test above.
    Eigen::MatrixXd X(6, 2);
    X << 1, 0,
         1, 0,
         1, 0,
         1, 1,
         1, 1,
         1, 1;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0;

    // Old implementation.
    LogisticRegression old_lr;
    double old_pv = old_lr.logistic_regression(X, Y, 1);

    // New implementation.
    LogisticRegressionLrt lrt(X, Y);
    IndexList reduced;
    reduced.add(0); // intercept only
    IndexList full;
    full.add(0);
    full.add(1); // intercept + predictor
    std::vector<IndexList> full_models{full};
    std::vector<LrtResult> results = lrt.run(reduced, full_models);

    REQUIRE(results.size() == 1);
    double new_pv = results.front().p_value;

    // Both should produce a valid p-value in [0, 1] and agree closely.
    REQUIRE(old_pv >= 0.0);
    REQUIRE(old_pv <= 1.0);
    REQUIRE(new_pv >= 0.0);
    REQUIRE(new_pv <= 1.0);
    REQUIRE(old_pv == Approx(new_pv).margin(1e-3));
}

// ===========================================================================
// New fields: DataInfo, nb_sample, Penalize
// ===========================================================================

TEST_CASE("SvdFitResult has nb_sample and data_info fields",
          "[anova_svd.new_fields]") {
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.1, 2.9, 5.1, 6.9;

    IndexList both;
    both.add(0);
    both.add(1);

    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, both);

    REQUIRE(fit.nb_sample == 4);
    REQUIRE(fit.data_info == DataInfo{});
}

TEST_CASE("LogisticFitResult has penalize, data_info, nb_sample fields",
          "[anova_svd.new_fields]") {
    Eigen::MatrixXd X(6, 2);
    X << 1, 0,
         1, 0,
         1, 0,
         1, 1,
         1, 1,
         1, 1;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0;

    IndexList full;
    full.add(0);
    full.add(1);

    LogisticFitResult fit = LogisticRegressionLrt::fit(X, Y, full);

    REQUIRE(fit.nb_sample == 6);
    REQUIRE(fit.penalize == Penalize::None);
    REQUIRE(fit.data_info == DataInfo{});
}

// ===========================================================================
// Compatibility checks (runtime guards)
// ===========================================================================

TEST_CASE("AnovaSvd::run checks DataInfo and nb_sample compatibility",
          "[anova_svd.compatibility]") {
    // Both fits come from the same AnovaSvd instance, so they share the same
    // Y and thus the same nb_sample and DataInfo. This test verifies the
    // happy path: no exception is thrown.
    Eigen::MatrixXd X(4, 2);
    X << 1, 1,
         1, 2,
         1, 3,
         1, 4;
    Eigen::VectorXd Y(4);
    Y << 1.1, 2.9, 5.1, 6.9;

    AnovaSvd anova(X, Y);

    IndexList reduced;
    reduced.add(0);

    IndexList full;
    full.add(0);
    full.add(1);

    std::vector<IndexList> full_models{full};
    REQUIRE_NOTHROW(anova.run(reduced, full_models));
}

TEST_CASE("LogisticRegressionLrt::run checks penalize/DataInfo/nb_sample",
          "[anova_svd.compatibility]") {
    // Both fits come from the same LogisticRegressionLrt instance, so they
    // share the same Y, DataInfo, and Penalize::None. This test verifies the
    // happy path: no exception is thrown.
    Eigen::MatrixXd X(6, 2);
    X << 1, 0,
         1, 0,
         1, 0,
         1, 1,
         1, 1,
         1, 1;
    Eigen::VectorXd Y(6);
    Y << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0;

    LogisticRegressionLrt lrt(X, Y);

    IndexList reduced;
    reduced.add(0);

    IndexList full;
    full.add(0);
    full.add(1);

    std::vector<IndexList> full_models{full};
    REQUIRE_NOTHROW(lrt.run(reduced, full_models));
}

TEST_CASE("AnovaSvd compute_rss matches R for model Y ~ 0 (selected zero column)", "[anova_svd]") {
    // R:
    // Y <- c(1, 2, 3, 4, 5)
    // fit <- lm(Y ~ 0)
    // sum(residuals(fit)^2)  # 55
    // df.residual(fit)       # 5
    Eigen::VectorXd Y(5);
    Y << 1.0, 2.0, 3.0, 4.0, 5.0;

    // Model with a selected predictor column that is identically zero:
    // numerical rank is 0, so the fit is equivalent to Y ~ 0.
    // Note: the IndexList is not empty (it contains column 0); this exercises
    // the SVD rank-0 path, distinct from the empty-IndexList special case.
    Eigen::MatrixXd X = Eigen::MatrixXd::Zero(5, 1);
    IndexList zero_col;
    zero_col.add(0); // selects column 0 (all zeros), not an empty model selection

    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, zero_col);
    REQUIRE(fit.rss == Approx(55.0).margin(1e-9)); // R: sum(Y^2)
    REQUIRE(fit.rank == 0);
    REQUIRE(fit.nb_sample == 5);
}

TEST_CASE("AnovaSvd compute_rss matches R for model Y ~ 1 (intercept only)", "[anova_svd]") {
    // R:
    // Y <- c(1, 2, 3, 4, 5)
    // fit <- lm(Y ~ 1)
    // sum(residuals(fit)^2)  # 10
    // coef(fit)              # (Intercept) = 3
    // df.residual(fit)       # 4
    Eigen::VectorXd Y(5);
    Y << 1.0, 2.0, 3.0, 4.0, 5.0;

    Eigen::MatrixXd X(5, 1);
    X.col(0).setOnes();
    IndexList intercept_only;
    intercept_only.add(0);

    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, intercept_only);
    REQUIRE(fit.rss == Approx(10.0).margin(1e-9)); // R: sum((Y-mean(Y))^2)
    REQUIRE(fit.rank == 1);
    REQUIRE(fit.nb_sample == 5);
}

// R commands used to generate the expected values below:
//   X <- cbind(1, 1:5, 1:5); Y <- c(1.2, 2.8, 3.1, 5.2, 4.7)
//   sum(residuals(lm(Y ~ X[,2]))^2)  # 1.384 (duplicated column adds no rank)
//   sum(residuals(lm(Y ~ 1))^2)      # 10.22
TEST_CASE("AnovaSvd compute_rss ignores a duplicated column", "[anova_svd]") {
    Eigen::MatrixXd X(5, 3);
    X << 1, 1, 1,
         1, 2, 2,
         1, 3, 3,
         1, 4, 4,
         1, 5, 5;
    Eigen::VectorXd Y(5);
    Y << 1.2, 2.8, 3.1, 5.2, 4.7;

    IndexList all_columns;
    all_columns.add({0, 1, 2});

    SvdFitResult fit = AnovaSvd::compute_rss(X, Y, all_columns);
    REQUIRE(fit.rank == 2);
    REQUIRE(fit.rss == Approx(1.384).margin(1e-9));
    REQUIRE(fit.nb_sample == 5);
}
