"""Value-at-Risk backtesting: Kupiec (1995) unconditional coverage and
Christoffersen (1998) independence / conditional coverage tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class VaRBacktestResult:
    model: str
    alpha: float
    n_obs: int
    n_violations: int
    violation_rate: float
    kupiec_statistic: float
    kupiec_p_value: float
    christoffersen_statistic: float
    christoffersen_p_value: float
    conditional_coverage_statistic: float
    conditional_coverage_p_value: float

    @property
    def passes_at_5pct(self) -> bool:
        """True if the model is NOT rejected by the joint (conditional
        coverage) test at the 5% level -- i.e. its VaR forecasts pass."""
        return self.conditional_coverage_p_value >= 0.05


def value_at_risk(mean: np.ndarray, sigma: np.ndarray, alpha: float, dist_quantile: float) -> np.ndarray:
    """VaR_t = mean_t + sigma_t * q_alpha, for a left-tail VaR at level alpha
    (e.g. alpha=0.05 for the 5% VaR). ``dist_quantile`` is the alpha-quantile
    of the model's *standardized* innovation distribution (negative for the
    usual left tail), so this works for normal, Student-t, skew-t or GED
    innovations alike -- just pass the right quantile in.
    """
    return mean + sigma * dist_quantile


def backtest_var(
    returns: pd.Series,
    var_forecast: pd.Series,
    alpha: float,
    model_name: str = "model",
) -> VaRBacktestResult:
    """Backtest one-step-ahead VaR forecasts against realized returns.

    A "violation" is a day the realized return fell below the forecast VaR
    (left-tail VaR, so violations are ``returns < var_forecast``).
    """
    returns, var_forecast = returns.align(var_forecast, join="inner")
    hits = (returns.to_numpy() < var_forecast.to_numpy()).astype(int)
    n = len(hits)
    x = int(hits.sum())
    pi_hat = x / n if n else float("nan")

    kupiec_stat, kupiec_p = _kupiec_pof(hits, alpha)
    cci_stat, cci_p = _christoffersen_independence(hits)
    cc_stat = kupiec_stat + cci_stat
    cc_p = float(1 - stats.chi2.cdf(cc_stat, df=2))

    return VaRBacktestResult(
        model=model_name,
        alpha=alpha,
        n_obs=n,
        n_violations=x,
        violation_rate=pi_hat,
        kupiec_statistic=kupiec_stat,
        kupiec_p_value=kupiec_p,
        christoffersen_statistic=cci_stat,
        christoffersen_p_value=cci_p,
        conditional_coverage_statistic=cc_stat,
        conditional_coverage_p_value=cc_p,
    )


def _kupiec_pof(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test.

    H0: true violation rate equals the nominal VaR level `alpha`.
    """
    n = len(hits)
    x = int(hits.sum())
    if n == 0:
        return 0.0, 1.0
    pi_hat = x / n

    def _loglik(pi: float) -> float:
        pi = min(max(pi, 1e-10), 1 - 1e-10)
        return x * np.log(pi) + (n - x) * np.log(1 - pi)

    lr = -2 * (_loglik(alpha) - _loglik(pi_hat))
    lr = max(lr, 0.0)
    p_value = float(1 - stats.chi2.cdf(lr, df=1))
    return float(lr), p_value


def _christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) test that violations are independent over time
    (i.e. a first-order Markov chain of hits has transition probabilities
    that don't depend on the current state -- violations shouldn't cluster).
    """
    n00 = n01 = n10 = n11 = 0
    for t in range(1, len(hits)):
        prev, cur = hits[t - 1], hits[t]
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1

    n0 = n00 + n01
    n1 = n10 + n11
    if n0 == 0 or n1 == 0:
        return 0.0, 1.0

    pi01 = n01 / n0 if n0 else 0.0
    pi11 = n11 / n1 if n1 else 0.0
    pi = (n01 + n11) / (n0 + n1) if (n0 + n1) else 0.0

    def _safe_log(p: float, k: int) -> float:
        if k == 0:
            return 0.0
        p = min(max(p, 1e-10), 1 - 1e-10)
        return k * np.log(p)

    ll_restricted = _safe_log(pi, n01 + n11) + _safe_log(1 - pi, n00 + n10)
    ll_unrestricted = (
        _safe_log(pi01, n01) + _safe_log(1 - pi01, n00) + _safe_log(pi11, n11) + _safe_log(1 - pi11, n10)
    )

    lr = -2 * (ll_restricted - ll_unrestricted)
    lr = max(lr, 0.0)
    p_value = float(1 - stats.chi2.cdf(lr, df=1))
    return float(lr), p_value
