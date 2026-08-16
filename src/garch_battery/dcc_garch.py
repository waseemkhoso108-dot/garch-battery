"""Dynamic Conditional Correlation GARCH (Engle, 2002).

The rest of this package is univariate: one return series in, one battery
of volatility models out. DCC-GARCH is the standard extension to N series
at once, answering a question a univariate battery can't: does volatility
*co-move* across assets, and does that co-movement itself change over time
(e.g. correlations spiking during a crisis)? Implemented as Engle's original
two-stage estimator:

1. Fit a univariate GARCH specification to each series independently,
   exactly as the rest of this package already does -- this package's own
   :class:`~garch_battery.specifications.Specification` machinery is reused
   directly, so any of the 20 battery specifications works as the
   per-asset volatility model.
2. Model the dynamic *correlation* of the standardized residuals:
   ``Q_t = (1-a-b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1}``,
   ``R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}``,
   with ``Qbar`` fixed at the sample covariance of the standardized
   residuals ("correlation targeting", the standard practical
   simplification -- Engle & Sheppard, 2001) and ``(a, b)`` estimated by
   maximizing the correlation part of the multivariate Gaussian
   log-likelihood.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from garch_battery.specifications import SPEC_REGISTRY, Specification


@dataclass
class DCCResult:
    asset_names: list[str]
    a: float
    b: float
    Qbar: np.ndarray
    conditional_volatility: pd.DataFrame  # T x N, per-asset sigma_t from stage 1
    standardized_residuals: pd.DataFrame  # T x N, z_t = r_t / sigma_t
    correlation_matrices: np.ndarray  # T x N x N, R_t
    log_likelihood: float
    converged: bool

    @property
    def n_assets(self) -> int:
        return len(self.asset_names)

    def conditional_covariance(self, t: int) -> pd.DataFrame:
        """H_t = D_t R_t D_t at integer position ``t``."""
        d = np.diag(self.conditional_volatility.iloc[t].to_numpy())
        h = d @ self.correlation_matrices[t] @ d
        return pd.DataFrame(h, index=self.asset_names, columns=self.asset_names)

    def pairwise_correlation(self, asset_1: str, asset_2: str) -> pd.Series:
        """The dynamic conditional correlation series between two assets."""
        i = self.asset_names.index(asset_1)
        j = self.asset_names.index(asset_2)
        return pd.Series(
            self.correlation_matrices[:, i, j],
            index=self.conditional_volatility.index,
            name=f"corr({asset_1},{asset_2})",
        )

    def summary(self) -> str:
        lines = [
            f"DCC-GARCH ({self.n_assets} assets: {', '.join(self.asset_names)}):",
            f"  a={self.a:.4f}  b={self.b:.4f}  a+b={self.a + self.b:.4f} (persistence of correlation dynamics)",
            f"  log-likelihood={self.log_likelihood:.3f}  converged={self.converged}",
            "",
            "  Unconditional (Qbar-implied) correlation matrix:",
        ]
        qbar_corr = _cov_to_corr(self.Qbar)
        lines.append(f"    {pd.DataFrame(qbar_corr, index=self.asset_names, columns=self.asset_names).round(3)}")
        return "\n".join(lines)


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def _fit_univariate_stage(returns: pd.Series, spec: Specification) -> tuple[pd.Series, pd.Series]:
    """Returns (conditional_volatility, standardized_residuals) for one series."""
    std = returns.std()
    scale = 5.0 / std if std > 0 else 1.0
    scaled = returns * scale

    model = spec.build(scaled, mean="Constant")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(disp="off", show_warning=False)

    sigma = pd.Series(res.conditional_volatility, index=scaled.index) / scale
    resid = pd.Series(res.resid, index=scaled.index) / scale
    z = resid / sigma
    return sigma, z


def _dcc_correlation_path(z: np.ndarray, a: float, b: float, qbar: np.ndarray) -> np.ndarray:
    """The R_t path implied by (a, b) given standardized residuals z (T x N)."""
    T, N = z.shape
    q = qbar.copy()
    r_path = np.empty((T, N, N))
    for t in range(T):
        r_path[t] = _cov_to_corr(q)
        outer = np.outer(z[t], z[t])
        q = (1 - a - b) * qbar + a * outer + b * q
    return r_path


def _dcc_neg_loglik(params: np.ndarray, z: np.ndarray, qbar: np.ndarray) -> float:
    a, b = params
    if a < 0 or b < 0 or a + b >= 1:
        return 1e10
    r_path = _dcc_correlation_path(z, a, b, qbar)
    T = z.shape[0]
    ll = 0.0
    for t in range(T):
        r_t = r_path[t]
        sign, logdet = np.linalg.slogdet(r_t)
        if sign <= 0:
            return 1e10
        try:
            r_inv = np.linalg.inv(r_t)
        except np.linalg.LinAlgError:
            return 1e10
        zt = z[t]
        ll += -0.5 * (logdet + zt @ r_inv @ zt - zt @ zt)
    return -ll


def fit_dcc(
    returns: pd.DataFrame,
    spec: Specification | None = None,
    a0: float = 0.02,
    b0: float = 0.95,
) -> DCCResult:
    """Fit a DCC-GARCH model to a multi-asset return DataFrame.

    Parameters
    ----------
    returns:
        T x N DataFrame of returns, one column per asset, no missing values.
    spec:
        The univariate volatility specification applied to *every* asset in
        stage 1 (default: ``SPEC_REGISTRY["GARCH-normal"]``). Pass a
        different one to use e.g. GJR-GARCH for all assets; fitting a
        different spec per asset is not supported by this convenience
        function -- call :func:`garch_battery.battery.fit_battery` per
        asset and assemble the standardized residuals manually if needed.
    a0, b0:
        Starting values for the DCC parameters.
    """
    if returns.isna().any().any():
        raise ValueError("returns contains NaNs; align and drop before calling fit_dcc")
    if returns.shape[1] < 2:
        raise ValueError("need at least 2 assets for DCC-GARCH")

    spec = spec or SPEC_REGISTRY["GARCH-normal"]
    asset_names = list(returns.columns)

    sigmas, zs = {}, {}
    for name in asset_names:
        sigma, z = _fit_univariate_stage(returns[name], spec)
        sigmas[name] = sigma
        zs[name] = z

    sigma_df = pd.DataFrame(sigmas)
    z_df = pd.DataFrame(zs)
    z = z_df.to_numpy()
    qbar = np.cov(z, rowvar=False)

    result = minimize(
        _dcc_neg_loglik,
        x0=np.array([a0, b0]),
        args=(z, qbar),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 500},
    )
    a_hat, b_hat = result.x
    r_path = _dcc_correlation_path(z, a_hat, b_hat, qbar)

    return DCCResult(
        asset_names=asset_names,
        a=float(a_hat),
        b=float(b_hat),
        Qbar=qbar,
        conditional_volatility=sigma_df,
        standardized_residuals=z_df,
        correlation_matrices=r_path,
        log_likelihood=float(-result.fun),
        converged=bool(result.success),
    )
