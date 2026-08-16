"""Expanding-window walk-forward backtesting with periodic re-estimation.

:mod:`forecasting` fits every specification once on the full sample and
reuses those fixed parameters for every forecast in the test window -- fast
(one fit per spec instead of one per test-window observation), and the
standard practical approximation, but the parameters do go stale as the
test window gets further from the estimation sample.

This module is the more expensive, more correct alternative: re-estimate
every ``refit_every`` steps on all data available up to that point (a true
expanding window), and use each re-estimation's parameters -- fixed via
`arch`'s own ``model.fix()``, not re-optimized -- to forecast forward until
the next refit point. Use it to check whether a battery's ranking or MCS
membership is sensitive to parameter staleness; use :mod:`forecasting` (the
default in :func:`garch_battery.pipeline.run_battery`) for routine use.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from garch_battery.forecasting import ForecastSeries, qlike_loss
from garch_battery.specifications import Specification


def _make_quantile_fn(dist, shape_params):
    def quantile_fn(alpha: float) -> float:
        return float(dist.ppf(alpha, shape_params))

    return quantile_fn


def walk_forward_forecast(
    returns: pd.Series,
    spec: Specification,
    test_size: int,
    refit_every: int = 20,
    mean: str = "Constant",
) -> ForecastSeries | None:
    """Expanding-window one-step-ahead forecasts over the last ``test_size``
    observations, re-estimating ``spec`` every ``refit_every`` steps.
    """
    n = len(returns)
    start = n - test_size
    if start < 20:
        raise ValueError("test_size leaves too little data to fit an initial window")

    std = returns.std()
    scale = 5.0 / std if std > 0 else 1.0
    scaled = returns * scale

    mean_fc: list[float] = []
    var_fc: list[float] = []
    dates: list = []
    last_dist_quantile_fn = None

    try:
        for refit_at in range(start, n, refit_every):
            train = scaled.iloc[:refit_at]
            model = spec.build(train, mean=mean)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = model.fit(disp="off", show_warning=False)
            params = res.params

            dist = res.model.distribution
            param_names = dist.parameter_names()
            shape_params = [params[p] for p in param_names] if param_names else []
            last_dist_quantile_fn = _make_quantile_fn(dist, shape_params)

            block_end = min(refit_at + refit_every, n)
            for t in range(refit_at, block_end):
                data_up_to_t = scaled.iloc[:t]
                fc_model = spec.build(data_up_to_t, mean=mean)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fixed = fc_model.fix(params)
                    fc = fixed.forecast(horizon=1, reindex=False)
                mean_fc.append(float(fc.mean.iloc[-1, 0]) / scale)
                var_fc.append(float(fc.variance.iloc[-1, 0]) / (scale**2))
                dates.append(scaled.index[t])
    except Exception:
        return None

    mean_s = pd.Series(mean_fc, index=dates)
    var_s = pd.Series(var_fc, index=dates)
    if mean_s.isna().any() or var_s.isna().any() or (var_s <= 0).any():
        return None

    return ForecastSeries(name=spec.name, mean=mean_s, variance=var_s, dist_quantile_fn=last_dist_quantile_fn)


def build_walk_forward_loss_matrix(
    returns: pd.Series,
    specs: list[Specification],
    test_size: int,
    refit_every: int = 20,
    mean: str = "Constant",
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, dict[str, ForecastSeries]]:
    """Walk-forward analogue of :func:`garch_battery.forecasting.build_loss_matrix`
    -- one full expanding-window backtest per spec, instead of one fixed-
    parameter forecast per spec. Much slower; use a subset of ``specs``
    (e.g. the fixed-parameter MCS survivors) rather than the full battery
    unless you have time to spare.
    """
    if n_jobs == 1:
        results = [walk_forward_forecast(returns, s, test_size, refit_every, mean) for s in specs]
    else:
        results = Parallel(n_jobs=n_jobs)(
            delayed(walk_forward_forecast)(returns, s, test_size, refit_every, mean) for s in specs
        )

    forecasts: dict[str, ForecastSeries] = {}
    losses: dict[str, pd.Series] = {}
    for spec, fc in zip(specs, results, strict=True):
        if fc is None:
            continue
        loss = qlike_loss(returns, fc.variance)
        if loss.isna().any() or not np.isfinite(loss.to_numpy()).all():
            continue
        forecasts[spec.name] = fc
        losses[spec.name] = loss

    if not losses:
        raise RuntimeError("no specification produced a usable walk-forward forecast on the test window")

    loss_df = pd.DataFrame(losses).dropna()
    return loss_df, forecasts
