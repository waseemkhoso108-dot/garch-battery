# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - 2026-08-16

Initial public release.

- 20-specification battery: 5 volatility structures (GARCH, GJR-GARCH, EGARCH, APARCH, FIGARCH) x 4 innovation distributions (normal, Student-*t*, skew-*t*, GED).
- AIC/BIC ranking.
- Model Confidence Set (Hansen, Lunde & Nason, 2011) via stationary-bootstrap elimination on out-of-sample QLIKE loss.
- Pairwise Diebold-Mariano tests with Newey-West HAC variance.
- VaR backtesting: Kupiec unconditional coverage + Christoffersen independence tests.
- `run_battery()` single-call pipeline, plus lower-level `fit_battery()` for just the fitting/ranking step.
- Real-data example on S&P 500 daily returns (`examples/sp500_example.py`).
- Full pytest suite (27 tests) on a seeded synthetic GARCH(1,1) fixture -- no network access required to run tests.
