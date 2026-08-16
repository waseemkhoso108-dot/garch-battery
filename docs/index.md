# garch-battery

Fit 20 GARCH-family volatility specifications to a return series, rank them, run a Model Confidence Set, test them pairwise with Diebold-Mariano, backtest their Value-at-Risk forecasts, and (for more than one series) fit DCC-GARCH — all from a small, composable API.

```python
from garch_battery import run_battery

report = run_battery(returns)  # returns: a pandas Series of returns
print(report.summary())
report.save("results/")
```

## Why this exists

Comparing GARCH specifications properly means more than eyeballing AIC. A specification with the lowest AIC can still be statistically indistinguishable from a dozen others (that's what the Model Confidence Set is for), and a model that fits well in-sample can still fail a VaR backtest out-of-sample. This package exists so that four-part comparison — fit, rank, confidence-set, and stress-test — is one function call instead of a notebook full of boilerplate, and every non-trivial statistical choice inside it is a named, citable method (see [Methodology](methodology.md)), not an ad hoc heuristic.

## Install

```bash
pip install -e ".[dev,plot]"
```

## The five pieces

| Module | What it does |
|---|---|
| `battery` | Fit all 20 (or a custom subset of) specifications, rank by AIC/BIC |
| `mcs` | Model Confidence Set (both `Tmax` and `TR` statistics, Hansen, Lunde & Nason 2011) |
| `dm_test` | Pairwise Diebold-Mariano tests with Newey-West HAC variance |
| `var_backtest` | Kupiec + Christoffersen VaR backtesting |
| `dcc_garch` | Multivariate extension: dynamic conditional correlation across N assets |
| `walk_forward` | Expanding-window backtesting with periodic re-estimation (vs. the default fixed-parameter approximation) |
| `validation` | Monte Carlo parameter-recovery study -- does the fitting code actually recover known parameters? |

See the API reference in the sidebar for full signatures, or [`examples/`](https://github.com/waseemkhoso108-dot/garch-battery/tree/main/examples) in the repository for complete runnable scripts on real data.
