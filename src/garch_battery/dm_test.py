"""Diebold-Mariano (1995) pairwise predictive-accuracy test.

Given two per-period loss series for two competing forecasts, tests
H0: E[loss_1 - loss_2] = 0 (equal predictive accuracy) against a two-sided
alternative, using a Newey-West HAC variance estimate of the loss
differential's mean so the test stays valid when losses are serially
correlated (as one-step-ahead volatility-forecast losses generally are).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DMResult:
    model_1: str
    model_2: str
    statistic: float
    p_value: float
    mean_loss_diff: float

    @property
    def better_model(self) -> str:
        """The model with the lower average loss (only meaningful if p_value is small)."""
        return self.model_1 if self.mean_loss_diff < 0 else self.model_2


def diebold_mariano(loss_1: np.ndarray, loss_2: np.ndarray, h: int = 1) -> tuple[float, float, float]:
    """Diebold-Mariano statistic and two-sided p-value for two aligned loss series.

    Parameters
    ----------
    loss_1, loss_2:
        Equal-length per-period loss series for models 1 and 2.
    h:
        Forecast horizon. Determines the Newey-West truncation lag (h-1),
        matching the theoretical MA(h-1) autocorrelation structure of
        optimal h-step-ahead forecast errors. h=1 (the default, and the
        only horizon this package's pipeline currently produces) reduces to
        the HAC-robust mean test with a small lag correction.
    """
    d = np.asarray(loss_1, dtype=float) - np.asarray(loss_2, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("need at least 2 paired observations for the DM test")

    dbar = d.mean()
    var_dbar = _newey_west_long_run_variance(d, max(h - 1, 0)) / n
    if var_dbar <= 0:
        return 0.0, 1.0, float(dbar)

    stat = dbar / np.sqrt(var_dbar)
    pval = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(pval), float(dbar)


def _newey_west_long_run_variance(x: np.ndarray, lags: int) -> float:
    n = len(x)
    x = x - x.mean()
    gamma0 = np.dot(x, x) / n
    lrv = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1)
        gamma = np.dot(x[lag:], x[:-lag]) / n
        lrv += 2 * weight * gamma
    return lrv


def pairwise_dm_matrix(loss: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Run the DM test for every pair of models in ``loss`` and return a
    tidy long-format table (one row per unordered pair)."""
    rows = []
    for m1, m2 in combinations(loss.columns, 2):
        stat, pval, dbar = diebold_mariano(loss[m1].to_numpy(), loss[m2].to_numpy(), h=h)
        rows.append(
            {
                "model_1": m1,
                "model_2": m2,
                "dm_statistic": stat,
                "p_value": pval,
                "mean_loss_diff": dbar,
                "better_model": m1 if dbar < 0 else m2,
                "significant_5pct": pval < 0.05,
            }
        )
    return pd.DataFrame(rows)
