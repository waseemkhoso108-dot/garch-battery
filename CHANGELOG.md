# Changelog

## [0.2.0] - 2026-08-17

Major capability and rigor upgrade.

- **DCC-GARCH** (`dcc_garch.py`): multivariate dynamic conditional correlation (Engle, 2002) across any number of assets, reusing the package's own `Specification` machinery for the per-asset stage-1 fits. Validated on real S&P 500 + EUR/USD data.
- **Walk-forward backtesting** (`walk_forward.py`): true expanding-window re-estimation at a configurable interval, via `arch`'s `model.fix()`, as an alternative to the default fixed-parameter forecast approximation.
- **Monte Carlo parameter-recovery validation** (`validation.py`): simulates known GARCH processes via `arch`'s own `simulate()`, refits, and checks bias/RMSE shrink with sample size -- real statistical validation of this package's own fitting code, not just "it runs."
- **MCS `TR` statistic**: added Hansen, Lunde & Nason's second test statistic (the pairwise "range" statistic) alongside the existing `Tmax`, sharing the same elimination rule. On the S&P 500 example, `TR` turns out to be substantially more selective than `Tmax` (5 vs. 14 surviving specifications) -- documented with the actual numbers, including a docstring correction after the initial (wrong) assumption that `TR` would be the more lenient statistic.
- **Parallelized `fit_battery`** (`n_jobs` parameter, joblib) and parallelized Monte Carlo replications -- with honest documentation of when each actually helps (a single 20-spec battery: rarely; hundreds of Monte Carlo replications: yes, measured ~1.5x).
- **Documentation site** (MkDocs Material + mkdocstrings, deployed to GitHub Pages): methodology page citing every statistical method by name and paper, full API reference generated from docstrings.
- **Packaging polish**: ruff lint + format in CI, pre-commit config, `CONTRIBUTING.md`, expanded classifiers, `docs` extra.
- 47 tests (up from 27), all passing.

## [0.1.0] - 2026-08-16

Initial public release: 20-model GARCH battery, AIC/BIC ranking, Model Confidence Set (`Tmax`), Diebold-Mariano, VaR backtesting.
