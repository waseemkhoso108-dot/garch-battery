"""One-step-ahead forecasts, evaluated on a held-out tail of the sample.

Each specification is fit once on the full series (see ``battery.py``); the
already-estimated parameters are then used to produce analytic one-step-ahead
mean/variance forecasts over the last ``test_size`` observations. This is the
standard cheap approximation to a full expanding-window re-estimation
backtest (re-fitting all 20 models at every one of ~250 test points would be
20x too slow for routine use) and is what the QLIKE loss series, the MCS, the
DM tests, and the VaR backtest are all built on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from garch_battery.battery import BatteryResult, SpecFit


@dataclass
class ForecastSeries:
    name: str
    mean: pd.Series
    variance: pd.Series
    dist_quantile_fn: "callable"  # (alpha) -> float, quantile of standardized innovations


def one_step_forecasts(fit: SpecFit, n_total: int, test_size: int) -> ForecastSeries | None:
    """Analytic one-step-ahead forecasts for the last ``test_size`` points."""
    res = fit.result
    start = n_total - test_size
    if start < 1:
        raise ValueError("test_size must be smaller than the sample size")
    try:
        fc = res.forecast(horizon=1, start=start, reindex=False, method="analytic")
    except Exception:
        return None

    mean = fc.mean.iloc[:, 0] / fit.scale
    variance = fc.variance.iloc[:, 0] / (fit.scale**2)

    if mean.isna().any() or variance.isna().any() or (variance <= 0).any():
        return None

    dist = res.model.distribution
    param_names = dist.parameter_names()
    shape_params = [res.params[p] for p in param_names] if param_names else []

    def quantile_fn(alpha: float, _dist=dist, _shape=shape_params) -> float:
        return float(_dist.ppf(alpha, _shape))

    return ForecastSeries(name=fit.name, mean=mean, variance=variance, dist_quantile_fn=quantile_fn)


def qlike_loss(realized: pd.Series, variance_forecast: pd.Series) -> pd.Series:
    """QLIKE loss: log(sigma2_hat) + r^2 / sigma2_hat -- the standard loss
    function for comparing volatility forecasts (Patton, 2011), robust to
    the noisiness of squared returns as a volatility proxy.
    """
    r2 = realized.reindex(variance_forecast.index) ** 2
    return np.log(variance_forecast) + r2 / variance_forecast


def build_loss_matrix(battery: BatteryResult, test_size: int) -> tuple[pd.DataFrame, dict[str, ForecastSeries]]:
    """QLIKE loss matrix (T_test x M) for every specification whose analytic
    one-step forecast succeeded, aligned on the same held-out dates.
    """
    n_total = len(battery.returns)
    forecasts: dict[str, ForecastSeries] = {}
    losses: dict[str, pd.Series] = {}

    for fit in battery.successful():
        fc = one_step_forecasts(fit, n_total, test_size)
        if fc is None:
            continue
        loss = qlike_loss(battery.returns, fc.variance)
        if loss.isna().any() or not np.isfinite(loss.to_numpy()).all():
            continue
        forecasts[fit.name] = fc
        losses[fit.name] = loss

    if not losses:
        raise RuntimeError("no specification produced a usable one-step forecast on the test window")

    loss_df = pd.DataFrame(losses).dropna()
    return loss_df, forecasts
