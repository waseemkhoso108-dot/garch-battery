# garch-battery

[![CI](https://github.com/waseemkhoso108-dot/garch-battery/actions/workflows/ci.yml/badge.svg)](https://github.com/waseemkhoso108-dot/garch-battery/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Fit 20 GARCH-family volatility specifications to a return series, rank them, run a Model Confidence Set, test them pairwise with Diebold-Mariano, and backtest their Value-at-Risk forecasts — all in one function call.

```python
from garch_battery import run_battery

report = run_battery(returns)          # returns: a pandas Series of returns
print(report.summary())
report.save("results/")
```

## What it does

`run_battery` fits 5 volatility structures (GARCH, GJR-GARCH, EGARCH, APARCH, FIGARCH) crossed with 4 innovation distributions (normal, Student-*t*, skew-*t*, GED) — 20 specifications in total — and then:

1. **Ranks** every specification that converged by AIC and BIC.
2. Builds a **Model Confidence Set** (Hansen, Lunde & Nason, 2011) at the chosen level, via a stationary-bootstrap elimination procedure on out-of-sample QLIKE loss.
3. Runs every **pairwise Diebold-Mariano** test among the fitted models.
4. **Backtests Value-at-Risk** forecasts from the surviving models with the Kupiec unconditional-coverage test and the Christoffersen independence test.

Everything is computed on the same held-out window, so the ranking, the MCS, the DM tests, and the VaR backtest are directly comparable to each other.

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

This pulls the S&P 500 daily close from FRED (public, no API key), computes log returns, and runs the full battery. On the most recent 10 years of data, the ranking looks like this (see [`results/`](results/) and [`figures/`](figures/) for the full, regenerable output of the last run):

```
 rank             name vol_model distribution          aic
    1     APARCH-skewt    APARCH        skewt  13578.16
    2     EGARCH-skewt    EGARCH        skewt  13598.44
    3         APARCH-t    APARCH            t  13620.04
    ...
   20     GARCH-normal     GARCH       normal  13926.49
```

The asymmetric, fat-tailed specifications (APARCH/EGARCH with a skew-*t* distribution) dominate the ranking — the textbook result for equity index returns, and a decent sanity check that the pipeline is doing the right thing.

![AIC ranking](figures/ranking_aic.png)
![Model Confidence Set](figures/mcs.png)

## Why this exists

Comparing GARCH specifications properly means more than eyeballing AIC. A specification with the lowest AIC can still be statistically indistinguishable from a dozen others (that's what the MCS is for), and a model that fits well in-sample can still fail a VaR backtest out-of-sample. This package exists so that four-part comparison — fit, rank, confidence-set, and stress-test — is one function call instead of a notebook full of boilerplate.

## API

```python
from garch_battery import run_battery, fit_battery, default_specifications

# Full pipeline: fit + rank + MCS + DM + VaR backtest
report = run_battery(returns, test_size=250, mcs_alpha=0.10, var_alpha=0.05)
report.ranking(by="aic")        # DataFrame
report.mcs.surviving_models     # list[str]
report.dm_matrix                # DataFrame, one row per model pair
report.var_backtests["GARCH-t"] # VaRBacktestResult

# Just fit the battery, no forecast evaluation
result = fit_battery(returns)
result.ranking(by="bic")

# Fit a custom subset of specifications
from garch_battery.specifications import SPEC_REGISTRY
report = run_battery(returns, specs=[SPEC_REGISTRY["GJR-GARCH-t"], SPEC_REGISTRY["EGARCH-skewt"]])
```

See [`examples/sp500_example.py`](examples/sp500_example.py) for a complete, runnable script.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests run on a small, seeded, synthetic GARCH(1,1) series (no network access required) and check convergence, ranking order, MCS elimination logic, DM test antisymmetry, and VaR-backtest calibration against known cases.

## Status

Early, active development. The API may still change before v1.0. Built alongside — and validated against — the author's own GARCH-comparison research; see [CITATION.cff](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).
