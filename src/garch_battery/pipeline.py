"""The one function call the whole package exists for: :func:`run_battery`.

Takes a return series in, and gives back the AIC/BIC ranking of all 20
specifications, the Model Confidence Set, pairwise Diebold-Mariano results,
and a Value-at-Risk backtest -- computed on a common held-out window so the
four pieces are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from garch_battery.battery import BatteryResult, fit_battery
from garch_battery.dm_test import pairwise_dm_matrix
from garch_battery.forecasting import build_loss_matrix
from garch_battery.mcs import MCSResult, model_confidence_set
from garch_battery.specifications import Specification, default_specifications
from garch_battery.var_backtest import VaRBacktestResult, backtest_var, value_at_risk


@dataclass
class BatteryReport:
    """Everything :func:`run_battery` produces, in one place."""

    battery: BatteryResult
    loss_matrix: pd.DataFrame
    mcs: MCSResult
    dm_matrix: pd.DataFrame
    var_backtests: dict[str, VaRBacktestResult] = field(default_factory=dict)
    test_size: int = 0
    var_alpha: float = 0.05

    def ranking(self, by: str = "aic") -> pd.DataFrame:
        return self.battery.ranking(by=by)

    def summary(self) -> str:
        lines = [self.battery.summary(), ""]
        lines.append(f"Model Confidence Set (alpha={self.mcs.alpha}):")
        lines.append(f"  {', '.join(self.mcs.surviving_models)}")
        lines.append("")
        lines.append(f"VaR backtest (alpha={self.var_alpha}, last {self.test_size} obs):")
        for name, bt in self.var_backtests.items():
            verdict = "PASS" if bt.passes_at_5pct else "FAIL"
            lines.append(
                f"  {name:20s} violations={bt.n_violations:3d}/{bt.n_obs} "
                f"({bt.violation_rate:.3%})  cc_p={bt.conditional_coverage_p_value:.3f}  [{verdict}]"
            )
        return "\n".join(lines)

    def save(self, out_dir: str | Path) -> None:
        """Write every table in this report to ``out_dir`` as CSV."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.ranking(by="aic").to_csv(out_dir / "ranking_aic.csv", index=False)
        self.ranking(by="bic").to_csv(out_dir / "ranking_bic.csv", index=False)
        self.mcs.summary().to_csv(out_dir / "mcs.csv", index=False)
        self.dm_matrix.to_csv(out_dir / "diebold_mariano.csv", index=False)

        if self.var_backtests:
            rows = [vars(bt) for bt in self.var_backtests.values()]
            pd.DataFrame(rows).to_csv(out_dir / "var_backtest.csv", index=False)


def run_battery(
    returns: pd.Series,
    specs: list[Specification] | None = None,
    mean: str = "Constant",
    test_size: int = 250,
    mcs_alpha: float = 0.10,
    mcs_statistic: str = "Tmax",
    var_alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int | None = 0,
    var_backtest_models: str = "mcs",
    n_jobs: int = 1,
) -> BatteryReport:
    """Fit the battery, rank it, and stress-test the survivors.

    Parameters
    ----------
    returns:
        Return series (see :func:`garch_battery.battery.fit_battery`).
    specs:
        Specifications to fit; defaults to the full 20-model battery.
    test_size:
        Number of trailing observations held out for the one-step-ahead
        forecast evaluation (MCS / DM / VaR backtest). Must be smaller than
        ``len(returns)``; needs to be reasonably large (>= ~100) for the
        bootstrap-based MCS p-values to be meaningful.
    mcs_alpha:
        Significance level for the Model Confidence Set.
    mcs_statistic:
        ``"Tmax"`` (default) or ``"TR"`` -- see :func:`garch_battery.mcs.model_confidence_set`.
    var_alpha:
        VaR coverage level (0.05 -> 5% VaR).
    n_boot:
        Bootstrap replications for the MCS.
    var_backtest_models:
        Which models to run the VaR backtest on: ``"mcs"`` (the surviving
        set, default), ``"all"``, or ``"best"`` (lowest-AIC model only).
    n_jobs:
        Number of parallel workers for fitting the battery (joblib). 1
        (default) fits sequentially; -1 uses all available cores.
    """
    if specs is None:
        specs = default_specifications()
    if test_size >= len(returns):
        raise ValueError("test_size must be smaller than the number of observations")

    battery = fit_battery(returns, specs=specs, mean=mean, n_jobs=n_jobs)
    if not battery.successful():
        raise RuntimeError("every specification in the battery failed to converge")

    loss_matrix, forecasts = build_loss_matrix(battery, test_size=test_size)
    mcs = model_confidence_set(loss_matrix, alpha=mcs_alpha, n_boot=n_boot, seed=seed, statistic=mcs_statistic)
    dm_matrix = pairwise_dm_matrix(loss_matrix)

    if var_backtest_models == "mcs":
        target_names = mcs.surviving_models
    elif var_backtest_models == "best":
        target_names = [battery.best(by="aic").name]
    else:
        target_names = list(loss_matrix.columns)

    var_results: dict[str, VaRBacktestResult] = {}
    for name in target_names:
        if name not in forecasts:
            continue
        fc = forecasts[name]
        q = fc.dist_quantile_fn(var_alpha)
        var_fc = value_at_risk(fc.mean.to_numpy(), fc.variance.to_numpy() ** 0.5, var_alpha, q)
        var_series = pd.Series(var_fc, index=fc.mean.index)
        var_results[name] = backtest_var(battery.returns, var_series, alpha=var_alpha, model_name=name)

    return BatteryReport(
        battery=battery,
        loss_matrix=loss_matrix,
        mcs=mcs,
        dm_matrix=dm_matrix,
        var_backtests=var_results,
        test_size=test_size,
        var_alpha=var_alpha,
    )
