# garch-battery

[![CI](https://github.com/waseemkhoso108-dot/garch-battery/actions/workflows/ci.yml/badge.svg)](https://github.com/waseemkhoso108-dot/garch-battery/actions/workflows/ci.yml)
[![Docs](https://github.com/waseemkhoso108-dot/garch-battery/actions/workflows/docs.yml/badge.svg)](https://waseemkhoso108-dot.github.io/garch-battery/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Fit 20 GARCH-family volatility specifications to a return series, rank them, run a Model Confidence Set, test them pairwise with Diebold-Mariano, backtest their Value-at-Risk forecasts, and — for more than one asset — fit DCC-GARCH for dynamic conditional correlation. All from one function call, all validated by a Monte Carlo parameter-recovery study, not just "it runs without an exception."

```python
from garch_battery import run_battery

report = run_battery(returns)          # returns: a pandas Series of returns
print(report.summary())
report.save("results/")
```

**Full documentation: [waseemkhoso108-dot.github.io/garch-battery](https://waseemkhoso108-dot.github.io/garch-battery/)**

## What it does

`run_battery` fits 5 volatility structures (GARCH, GJR-GARCH, EGARCH, APARCH, FIGARCH) crossed with 4 innovation distributions (normal, Student-*t*, skew-*t*, GED) — 20 specifications in total — and then:

1. **Ranks** every specification that converged by AIC and BIC.
2. Builds a **Model Confidence Set** (Hansen, Lunde & Nason, 2011) — both the `Tmax` and `TR` test statistics, via a stationary-bootstrap elimination procedure on out-of-sample QLIKE loss.
3. Runs every **pairwise Diebold-Mariano** test among the fitted models.
4. **Backtests Value-at-Risk** forecasts from the surviving models with the Kupiec unconditional-coverage test and the Christoffersen independence test.

Beyond the core pipeline:

5. **`fit_dcc`** — multivariate DCC-GARCH (Engle, 2002) across any number of assets: dynamic conditional correlation, not just per-asset volatility.
6. **`walk_forward`** — true expanding-window backtesting with periodic re-estimation, for when the default fixed-parameter approximation isn't good enough.
7. **`run_monte_carlo_validation`** — simulates known GARCH processes, refits them, and checks the estimates are actually unbiased and consistent. This package's own correctness, verified statistically, not assumed.

Everything in the core pipeline is computed on the same held-out window, so the ranking, the MCS, the DM tests, and the VaR backtest are directly comparable to each other.

## Install

```bash
git clone https://github.com/waseemkhoso108-dot/garch-battery.git
cd garch-battery
pip install -e ".[dev,plot]"
```

## Example: S&P 500 daily returns

```bash
python examples/sp500_example.py
```

On the most recent 10 years of S&P 500 daily returns:

```
 rank             name vol_model distribution          aic
    1     APARCH-skewt    APARCH        skewt  13578.16
    2     EGARCH-skewt    EGARCH        skewt  13598.44
    3         APARCH-t    APARCH            t  13620.04
    ...
   20     GARCH-normal     GARCH       normal  13926.49
```

The asymmetric, fat-tailed specifications dominate the ranking — the textbook result for equity index returns. More interesting: **the two MCS statistics disagree substantially** — `Tmax` keeps 14 of 20 specifications, `TR` keeps only 5 (`results/mcs_tr_statistic.csv`), because `TR` checks every pairwise comparison directly instead of just each model against the average. And **AIC rank doesn't predict VaR-backtest survival**: `GARCH-skewt` ranks 11th by AIC but *fails* its VaR backtest (`results/var_backtest.csv`), while several lower-ranked FIGARCH specifications pass — exactly the gap this package's four-part comparison exists to catch.

![AIC ranking](figures/ranking_aic.png)
![Model Confidence Set](figures/mcs.png)

## Example: DCC-GARCH across asset classes

```bash
python examples/dcc_multi_asset_example.py
```

Fits DCC-GARCH to S&P 500 (equity) and EUR/USD (FX) simultaneously — real data, real cross-asset correlation dynamics, ranging from -0.14 to +0.31 over the sample and currently elevated around 0.24.

![Dynamic conditional correlation](figures/dcc_sp500_eurusd.png)

## Is the fitting code actually correct?

```bash
python -c "
from garch_battery.specifications import SPEC_REGISTRY
from garch_battery.validation import run_monte_carlo_validation

result = run_monte_carlo_validation(
    SPEC_REGISTRY['GARCH-normal'],
    {'mu': 0.05, 'omega': 0.05, 'alpha[1]': 0.10, 'beta[1]': 0.85},
    sample_sizes=(500, 1000, 2000), n_replications=200,
)
print(result.summary())
"
```

200 replications at each of 3 sample sizes, simulated from known parameters and refit: RMSE shrinks monotonically as the sample size grows for every parameter (`results/monte_carlo_garch_normal.csv`) — the textbook signature of a consistent estimator, checked empirically against this package's own code rather than assumed.

## Why this exists

Comparing GARCH specifications properly means more than eyeballing AIC. A specification with the lowest AIC can still be statistically indistinguishable from a dozen others, and a model that fits well in-sample can still fail a VaR backtest out-of-sample — this package's own S&P 500 example demonstrates both failure modes with real numbers, not hypothetically.

## API

```python
from garch_battery import run_battery, fit_battery, fit_dcc, run_monte_carlo_validation

# Full pipeline: fit + rank + MCS + DM + VaR backtest
report = run_battery(returns, test_size=250, mcs_alpha=0.10, mcs_statistic="TR", var_alpha=0.05)
report.ranking(by="aic")        # DataFrame
report.mcs.surviving_models     # list[str]
report.dm_matrix                # DataFrame, one row per model pair
report.var_backtests["GARCH-t"] # VaRBacktestResult

# Multivariate: dynamic conditional correlation across N assets
dcc = fit_dcc(returns_df)  # returns_df: T x N DataFrame
dcc.pairwise_correlation("AssetA", "AssetB")  # time-varying correlation series

# Expanding-window backtest instead of the default fixed-parameter approximation
from garch_battery.walk_forward import walk_forward_forecast
from garch_battery.specifications import SPEC_REGISTRY
fc = walk_forward_forecast(returns, SPEC_REGISTRY["GARCH-t"], test_size=250, refit_every=20)

# Just fit the battery, no forecast evaluation
result = fit_battery(returns, n_jobs=1)
result.ranking(by="bic")
```

See [`examples/`](examples/) for complete, runnable scripts, and the [full documentation](https://waseemkhoso108-dot.github.io/garch-battery/) for the methodology behind every piece.

## Development

```bash
pip install -e ".[dev]"
pre-commit install   # optional: runs ruff on every commit
ruff check src/ tests/ examples/
pytest
```

47 tests, all passing, covering the battery, MCS (both statistics), DM tests, VaR backtesting, DCC-GARCH, walk-forward backtesting, and Monte Carlo validation — run on a small, seeded, synthetic GARCH(1,1) fixture (no network access required). See [CONTRIBUTING.md](CONTRIBUTING.md).

## Status

Active development. Built alongside — and validated against — the author's own GARCH-comparison research; see [CITATION.cff](CITATION.cff). Not yet on PyPI (packaging is ready; publication is a manual step tied to a maintainer PyPI account).

## License

MIT — see [LICENSE](LICENSE).
