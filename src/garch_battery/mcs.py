"""Model Confidence Set (Hansen, Lunde & Nason, 2011, Econometrica).

Given a loss matrix L (T time points x M models), the MCS procedure
iteratively eliminates the worst-performing model until the null hypothesis
of equal predictive ability can no longer be rejected for the models that
remain. What's left is the "model confidence set": the set of models that
are statistically indistinguishable from the best, at the chosen level.

This module implements both test statistics from the original paper --
``T_max`` (the largest standardized relative-loss deviation of any single
model from the group average) and ``T_R`` (the largest standardized
*pairwise* loss-differential, the "range" statistic) -- with a stationary
bootstrap for each one's null distribution. Both share the same elimination
rule (Hansen, Lunde & Nason, 2011, Definition 2.3 / the e_max criterion):
only the stopping statistic differs. Lower loss is better (e.g. QLIKE,
squared error).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from garch_battery.bootstrap import stationary_bootstrap_indices


@dataclass
class MCSResult:
    """Output of :func:`model_confidence_set`."""

    surviving_models: list[str]
    eliminated_order: list[str] = field(default_factory=list)
    mcs_pvalues: dict[str, float] = field(default_factory=dict)
    alpha: float = 0.10
    statistic: str = "Tmax"

    def summary(self) -> pd.DataFrame:
        rows = []
        for name in self.eliminated_order:
            rows.append({"model": name, "mcs_p_value": self.mcs_pvalues[name], "in_mcs": False})
        for name in self.surviving_models:
            rows.append({"model": name, "mcs_p_value": self.mcs_pvalues.get(name, 1.0), "in_mcs": True})
        df = pd.DataFrame(rows).sort_values("mcs_p_value", ascending=False).reset_index(drop=True)
        return df


def model_confidence_set(
    loss: pd.DataFrame,
    alpha: float = 0.10,
    n_boot: int = 1000,
    mean_block_length: float = 5.0,
    seed: int | None = 0,
    statistic: str = "Tmax",
) -> MCSResult:
    """Compute the Model Confidence Set at level ``alpha``.

    Parameters
    ----------
    loss:
        A (T x M) DataFrame of per-period losses, one column per model
        (e.g. QLIKE loss of each model's one-step-ahead variance forecast).
        Lower is better. No missing values.
    alpha:
        Significance level. The elimination loop stops as soon as the
        bootstrap p-value for equal predictive ability among the remaining
        models is >= alpha.
    n_boot:
        Number of stationary-bootstrap resamples used to build the null
        distribution at each elimination step.
    mean_block_length:
        Expected block length for the stationary bootstrap (in periods).
    seed:
        RNG seed; None for non-reproducible draws.
    statistic:
        ``"Tmax"`` (default) or ``"TR"`` -- which of the two test statistics
        from Hansen, Lunde & Nason (2011) decides when to stop eliminating.
        ``Tmax`` compares each model only to the group average; ``TR`` (the
        "range" statistic) checks every pairwise comparison directly, which
        gives it more chances to detect *some* significant difference even
        when no single model stands out from the average -- in practice
        this usually makes TR the more powerful (stricter, smaller
        surviving-set) statistic of the two, not a more lenient one. Both
        use the same elimination rule, so they only differ in exactly where
        the elimination loop stops.
    """
    if statistic not in {"Tmax", "TR"}:
        raise ValueError("statistic must be 'Tmax' or 'TR'")
    if loss.isna().any().any():
        raise ValueError("loss matrix contains NaNs; drop or impute before calling model_confidence_set")
    if loss.shape[1] < 2:
        raise ValueError("need at least 2 models to run the MCS")

    rng = np.random.default_rng(seed)
    L = loss.to_numpy(dtype=float)
    n, m = L.shape
    names = list(loss.columns)
    alive = list(range(m))

    eliminated_order: list[str] = []
    pvalues: dict[str, float] = {}

    # Bootstrap index matrix is reused across elimination steps (same
    # resampling scheme applied to whichever columns are still alive).
    boot_idx = stationary_bootstrap_indices(n, n_boot, mean_block_length, rng)
    stat_fn = _tmax_statistic if statistic == "Tmax" else _tr_statistic

    while len(alive) > 1:
        sub = L[:, alive]
        t_stat, boot_stats = stat_fn(sub, boot_idx)
        pval = float(np.mean(boot_stats >= t_stat))

        if pval >= alpha:
            for i in alive:
                pvalues.setdefault(names[i], pval)
            break

        worst_local = _worst_model_index(sub)
        worst_global = alive[worst_local]
        pvalues[names[worst_global]] = pval
        eliminated_order.append(names[worst_global])
        alive.pop(worst_local)

    if len(alive) == 1:
        pvalues.setdefault(names[alive[0]], 1.0)

    surviving = [names[i] for i in alive]
    return MCSResult(
        surviving_models=surviving,
        eliminated_order=eliminated_order,
        mcs_pvalues=pvalues,
        alpha=alpha,
        statistic=statistic,
    )


def _relative_loss(L: np.ndarray) -> np.ndarray:
    """d_{i,t} = L_{i,t} - mean_j(L_{j,t}): each model's loss relative to the
    cross-sectional average of the models still in play."""
    return L - L.mean(axis=1, keepdims=True)


def _tmax_statistic(L: np.ndarray, boot_idx: np.ndarray) -> tuple[float, np.ndarray]:
    """T_max = max_i  |dbar_i| / se(dbar_i), with se from the stationary bootstrap."""
    d = _relative_loss(L)  # (n, m)
    dbar = d.mean(axis=0)  # (m,)

    # Bootstrap distribution of dbar for each model.
    n_boot = boot_idx.shape[0]
    boot_dbar = np.empty((n_boot, d.shape[1]))
    for b in range(n_boot):
        boot_dbar[b] = d[boot_idx[b]].mean(axis=0)

    se = boot_dbar.std(axis=0, ddof=1)
    se = np.where(se < 1e-12, 1e-12, se)

    t_i = dbar / se
    t_obs = float(np.max(np.abs(t_i)))

    boot_t = (boot_dbar - dbar) / se  # recentred, i.e. under the null dbar_true=0
    boot_stat = np.max(np.abs(boot_t), axis=1)
    return t_obs, boot_stat


def _tr_statistic(L: np.ndarray, boot_idx: np.ndarray) -> tuple[float, np.ndarray]:
    """T_R = max_{i,j} |dbar_ij| / se(dbar_ij): the largest standardized
    *pairwise* loss differential between any two models still in play
    (as opposed to T_max, which compares each model only to the group
    average)."""
    n, m = L.shape
    # d_ij[t, i, j] = L[t, i] - L[t, j], only need the upper triangle.
    diff = L[:, :, None] - L[:, None, :]  # (n, m, m)
    dbar = diff.mean(axis=0)  # (m, m)

    n_boot = boot_idx.shape[0]
    boot_dbar = np.empty((n_boot, m, m))
    for b in range(n_boot):
        boot_dbar[b] = diff[boot_idx[b]].mean(axis=0)

    se = boot_dbar.std(axis=0, ddof=1)
    se = np.where(se < 1e-12, 1e-12, se)

    iu = np.triu_indices(m, k=1)
    t_ij = dbar[iu] / se[iu]
    t_obs = float(np.max(np.abs(t_ij))) if len(t_ij) else 0.0

    boot_t = (boot_dbar - dbar) / se  # recentred, i.e. under the null dbar_ij=0 for all pairs
    boot_t_pairs = boot_t[:, iu[0], iu[1]]
    boot_stat = np.max(np.abs(boot_t_pairs), axis=1) if boot_t_pairs.size else np.zeros(n_boot)
    return t_obs, boot_stat


def _worst_model_index(L: np.ndarray) -> int:
    """Index (within the currently-alive columns) of the model with the
    largest average relative loss -- the one eliminated next."""
    d = _relative_loss(L)
    return int(np.argmax(d.mean(axis=0)))
