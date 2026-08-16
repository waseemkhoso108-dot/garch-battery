"""Fit every specification in the battery on one return series."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from garch_battery.specifications import Specification, default_specifications


@dataclass
class SpecFit:
    """The result of fitting one specification."""

    name: str
    vol_model: str
    distribution: str
    converged: bool
    loglikelihood: float
    aic: float
    bic: float
    n_params: int
    params: dict[str, float] = field(default_factory=dict)
    result: Any = None  # the underlying arch.univariate.base.ARCHModelResult
    error: str | None = None
    scale: float = 1.0  # returns were multiplied by this before fitting `result`

    @property
    def ok(self) -> bool:
        return self.converged and self.error is None


@dataclass
class BatteryResult:
    """All 20 fits, plus the series they were fit on."""

    returns: pd.Series
    fits: list[SpecFit]

    def successful(self) -> list[SpecFit]:
        return [f for f in self.fits if f.ok]

    def ranking(self, by: str = "aic") -> pd.DataFrame:
        """Rank the successfully-converged specifications by AIC or BIC."""
        if by not in {"aic", "bic"}:
            raise ValueError("by must be 'aic' or 'bic'")
        rows = [
            {
                "name": f.name,
                "vol_model": f.vol_model,
                "distribution": f.distribution,
                "loglikelihood": f.loglikelihood,
                "aic": f.aic,
                "bic": f.bic,
                "n_params": f.n_params,
            }
            for f in self.successful()
        ]
        df = pd.DataFrame(rows).sort_values(by, ascending=True).reset_index(drop=True)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        return df

    def best(self, by: str = "aic") -> SpecFit:
        name = self.ranking(by=by).iloc[0]["name"]
        return next(f for f in self.fits if f.name == name)

    def summary(self, by: str = "aic") -> str:
        n_ok = len(self.successful())
        n_total = len(self.fits)
        lines = [f"GARCH battery: {n_ok}/{n_total} specifications converged.", ""]
        lines.append(self.ranking(by=by).to_string(index=False))
        return "\n".join(lines)


def fit_battery(
    returns: pd.Series,
    specs: list[Specification] | None = None,
    mean: str = "Constant",
    rescale: bool = True,
    show_warning: bool = False,
    n_jobs: int = 1,
) -> BatteryResult:
    """Fit every specification in ``specs`` (default: the full 20-model battery)
    on ``returns`` and collect AIC/BIC/log-likelihood for each.

    Parameters
    ----------
    returns:
        A return series (NOT prices). Percentage returns (i.e. already
        multiplied by 100) are recommended for numerical stability, matching
        `arch`'s own convention -- set ``rescale=True`` (the default) and this
        is handled automatically regardless of the input scale.
    specs:
        The specifications to fit. Defaults to the full 20-model battery from
        :func:`garch_battery.specifications.default_specifications`.
    mean:
        Mean model passed straight through to ``arch_model`` (default:
        constant mean, the standard choice for a volatility battery).
    rescale:
        If True (default), returns are internally rescaled to have a sample
        standard deviation near 1-10 before fitting (as `arch` recommends),
        and parameters are reported on the *original* scale.
    n_jobs:
        Number of specifications to fit in parallel (joblib, threading
        backend). 1 (default) fits sequentially. For a single battery of
        20 fast fits on a typical-length series, thread/process overhead
        usually exceeds any GIL-release benefit from `arch`'s optimizer --
        measure before relying on this for a single `fit_battery` call.
        Where parallelism actually pays off is fitting *many* batteries at
        once (e.g. :func:`garch_battery.validation.run_monte_carlo_validation`,
        which parallelizes across independent replications instead).
    """
    if specs is None:
        specs = default_specifications()

    returns = pd.Series(returns).dropna()
    scale = 1.0
    if rescale:
        std = returns.std()
        if std > 0:
            # arch_model works best when the sample std is roughly in [1, 10]
            target = 5.0
            scale = target / std
    scaled_returns = returns * scale

    if n_jobs == 1:
        fits = [_fit_one(spec, scaled_returns, mean, scale, show_warning) for spec in specs]
    else:
        fits = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_fit_one)(spec, scaled_returns, mean, scale, show_warning) for spec in specs
        )

    return BatteryResult(returns=returns, fits=fits)


def _fit_one(
    spec: Specification, scaled_returns: pd.Series, mean: str, scale: float, show_warning: bool
) -> SpecFit:
    try:
        model = spec.build(scaled_returns, mean=mean)
        with warnings.catch_warnings():
            if not show_warning:
                warnings.simplefilter("ignore")
            res = model.fit(disp="off", show_warning=show_warning)

        converged = bool(getattr(res.optimization_result, "success", True))
        params = _unscale_params(res.params.to_dict(), spec, scale)

        return SpecFit(
            name=spec.name,
            vol_model=spec.vol_model,
            distribution=spec.distribution,
            converged=converged,
            loglikelihood=float(res.loglikelihood),
            aic=float(res.aic),
            bic=float(res.bic),
            n_params=int(len(res.params)),
            params=params,
            result=res,
            scale=scale,
        )
    except Exception as exc:  # noqa: BLE001 - a single bad spec must not kill the battery
        return SpecFit(
            name=spec.name,
            vol_model=spec.vol_model,
            distribution=spec.distribution,
            converged=False,
            loglikelihood=float("nan"),
            aic=float("nan"),
            bic=float("nan"),
            n_params=0,
            error=str(exc),
        )


def _unscale_params(params: dict[str, float], spec: Specification, scale: float) -> dict[str, float]:
    """Undo the rescaling for parameters whose units depend on the return scale.

    ``mu`` and ``omega`` are expressed in return units (mu ~ scale^1,
    omega ~ scale^2 under a quadratic vol model); persistence/shape
    parameters (alpha, beta, gamma, lambda, nu, eta) are scale-free.
    """
    if scale == 1.0:
        return params
    out = dict(params)
    if "mu" in out:
        out["mu"] = out["mu"] / scale
    if "omega" in out:
        power = spec.vol_kwargs.get("power", 2.0)
        out["omega"] = out["omega"] / (scale**power)
    return out
