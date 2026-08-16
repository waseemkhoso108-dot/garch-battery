# Methodology

Every non-trivial statistical choice in this package is a named, citable method. This page is the map from "what the code does" to "the paper that says it's right."

## The battery: 20 specifications

5 volatility structures (GARCH, GJR-GARCH, EGARCH, APARCH, FIGARCH) x 4 innovation distributions (normal, Student-*t*, skew-*t*, GED). Each is a thin, declarative wrapper around the [`arch`](https://arch.readthedocs.io/) package's `arch_model` — this package doesn't reimplement GARCH estimation, it orchestrates comparison across specifications.

## Model Confidence Set

Hansen, B.E., Lunde, A. and Nason, J.M. (2011). "The Model Confidence Set." *Econometrica*, 79(2), 453-497.

Both test statistics from the original paper are implemented (`mcs.py`):

- **T_max**: the largest standardized deviation of any single model's average loss from the group average.
- **T_R** (the "range" statistic): the largest standardized *pairwise* loss differential between any two models.

Both share the same elimination rule (the model with the worst standardized average relative performance is dropped first); they differ only in which statistic decides when to stop eliminating. Because T_R checks every pairwise comparison directly rather than each model against the group average, it tends to be the more powerful (stricter, smaller surviving-set) statistic in practice -- on the S&P 500 example in this repository, T_max keeps 14 of 20 specifications while T_R keeps only 5 (see `results/mcs_tr_statistic.csv`).

P-values come from a stationary bootstrap (Politis & Romano, 1994), implemented in `bootstrap.py`.

## Diebold-Mariano test

Diebold, F.X. and Mariano, R.S. (1995). "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics*, 13(3), 253-263.

Implemented with a Newey-West HAC variance estimator on the loss differential's mean, so the test stays valid under the serial correlation one-step-ahead volatility-forecast losses typically exhibit.

## VaR backtesting

- Kupiec, P.H. (1995). "Techniques for Verifying the Accuracy of Risk Measurement Models." *Journal of Derivatives*, 3(2), 73-84. (Unconditional coverage / proportion-of-failures test.)
- Christoffersen, P.F. (1998). "Evaluating Interval Forecasts." *International Economic Review*, 39(4), 841-862. (Independence test, and the combined conditional coverage test.)

## Loss function for forecast evaluation

Patton, A.J. (2011). "Volatility Forecast Comparison Using Imperfect Volatility Proxies." *Journal of Econometrics*, 160(1), 246-256. QLIKE loss (`log(sigma2_hat) + r^2 / sigma2_hat`) is used throughout because it's robust to the noisiness of squared returns as a volatility proxy, unlike naive squared-error loss.

## DCC-GARCH

Engle, R. (2002). "Dynamic Conditional Correlation: A Simple Class of Multivariate GARCH Models." *Journal of Business & Economic Statistics*, 20(3), 339-350.

Two-stage QMLE: univariate GARCH per asset (stage 1, reusing this package's own `Specification` machinery), then dynamic correlation of the standardized residuals (stage 2), with correlation targeting (Engle & Sheppard, 2001) fixing `Qbar` at the sample covariance rather than estimating it as a free parameter.

## Walk-forward backtesting

The package's default forecast-evaluation approach (`forecasting.py`) fits each specification once on the full sample and reuses those parameters for every forecast in the test window -- the standard, fast, practical approximation. `walk_forward.py` is the more expensive, more correct alternative: true expanding-window re-estimation at a configurable interval, using `arch`'s `model.fix()` to forecast with fixed (not re-optimized) parameters between refits.

## Monte Carlo validation

Not a citation so much as a standard practice: `validation.py` simulates many synthetic series from a *known* GARCH process (via `arch`'s own `simulate()`), refits the same specification, and checks that parameter bias and RMSE shrink as the sample size grows -- the textbook definition of a consistent estimator, verified empirically against this package's own fitting code rather than assumed.
