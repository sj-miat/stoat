# Dlib convergence experiment

Directory: `experiments/dlib_convergence/`

This experiment measures the convergence speed of the Dlib BFGS optimizer used
by `LogisticRegressionLrt::fit` for logistic regression, on a full-factorial
plan of factors. It is kept separate from the unit tests (`tests/unittest/`).

## Files

- `dlib_convergence_plan.cpp`   C++ program generating the data and fitting models.
- `dlib_convergence_analysis.R` R script analyzing the results (base R only).
- `dlib_reference_loglik.R`     R helper computing the reference log-likelihood
- `Makefile`                    build / run / analyze targets.
- `dlib_convergence.csv`        generated results (produced by `make run`).
- `dlib_convergence_out/`       generated plots + summary (produced by `make analyze`).

## Factors (full factorial)

| Factor           | Levels                            |
|------------------|-----------------------------------|
| `Fac_n`          | 10, 50, 100 (individuals)         |
| `Fac_n_pred`     | 3, 6, 10, 15 (predictors, excluding intercept) |
| `Fac_penalize`   | None, Firth                       |
| `Fac_conv_thresh`| 1e-9, 1e-8, 1e-7 (Dlib stop threshold) |

Total: 3 × 4 × 2 × 3 = **72 configurations**.

## Output columns

Factors first (`Fac_*`), then outputs (`Out_*`):

`Fac_n,Fac_n_pred,Fac_penalize,Fac_conv_thresh,Out_iterations,Out_converged,Out_delta_likelihood,Out_rank,Out_nb_sample,Out_status`

- `Out_iterations`: Dlib BFGS iteration count (`int iterations` of `LogisticFitResult`).
- `Out_converged`: whether the optimizer converged.
- `Out_delta_likelihood`: C++ log-likelihood minus R reference log-likelihood.
  The reference depends on `Fac_penalize`:
  - `None`  : `glm(Y ~ ., family = binomial)` (MLE log-likelihood) → delta ≈ 0.
  - `Firth` : `logistf(Y ~ .)`, then the **unpenalized** log-likelihood at the
    logistf coefficients (mirrors the unit tests) → delta ≈ 0.
  R reference is computed by calling the helper `dlib_reference_loglik.R`
  (requires the `logistf` R package for the `Firth` case).
  Rows where the model is inherently unidentifiable (e.g. `Fac_n = 10` with
  `Fac_n_pred ≥ 10`, more parameters than samples) have `Out_delta_likelihood =
  NA` because no reference can be computed.
- `Out_rank`, `Out_nb_sample`, `Out_status`: fit diagnostics.

## Build and run

From this directory:

```bash
make            # build the C++ program (dlib_convergence_plan)
make run        # build (if needed) and write dlib_convergence.csv
make analyze    # run the R analysis script (needs R and Rscript)
make clean      # remove binary, CSV and the output directory (graphs + summary)
make clean-all  # same as clean
```

Requirements for compilation: Eigen, Dlib (headers), a C++17 compiler.
Requirements for `make analyze`: R with `Rscript` on PATH.

## Example usage

```bash
cd experiments/dlib_convergence
make run
make analyze
```

The R analysis script writes one plot per output × factor
(`Out_iterations_by_Fac_*.png` and `Out_delta_likelihood_by_Fac_*.png`) plus a
text summary (`dlib_convergence_summary.txt`) into `dlib_convergence_out/`.

## Notes

- Data is generated deterministically (no random seed) so the experiment is
  reproducible.
