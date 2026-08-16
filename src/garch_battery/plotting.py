"""Optional plotting helpers (requires matplotlib -- install with `.[plot]`)."""

from __future__ import annotations

from garch_battery.dcc_garch import DCCResult
from garch_battery.pipeline import BatteryReport


def plot_ranking(report: BatteryReport, by: str = "aic", top_n: int = 20, ax=None):
    import matplotlib.pyplot as plt

    df = report.ranking(by=by).head(top_n).iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(df))))
    ax.barh(df["name"], df[by], color="#4C72B0")
    ax.set_xlabel(by.upper())
    ax.set_title(f"GARCH battery: ranking by {by.upper()}")
    ax.figure.tight_layout()
    return ax


def plot_mcs(report: BatteryReport, ax=None):
    import matplotlib.pyplot as plt

    df = report.mcs.summary().sort_values("mcs_p_value")
    colors = ["#55A868" if v else "#C44E52" for v in df["in_mcs"]]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(df))))
    ax.barh(df["model"], df["mcs_p_value"], color=colors)
    ax.axvline(report.mcs.alpha, color="black", linestyle="--", linewidth=1, label=f"alpha={report.mcs.alpha}")
    ax.set_xlabel("MCS p-value")
    ax.set_title("Model Confidence Set (green = survives)")
    ax.legend()
    ax.figure.tight_layout()
    return ax


def plot_var_backtest(report: BatteryReport, model: str, ax=None):
    import matplotlib.pyplot as plt

    if model not in report.var_backtests:
        raise KeyError(f"no VaR backtest was run for '{model}'")

    n_total = len(report.battery.returns)
    start = n_total - report.test_size
    window = report.battery.returns.iloc[start:]

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    ax.plot(window.index, window.to_numpy(), color="#4C72B0", linewidth=0.8, label="returns")
    bt = report.var_backtests[model]
    ax.set_title(
        f"VaR backtest -- {model} (alpha={bt.alpha}): "
        f"{bt.n_violations}/{bt.n_obs} violations ({bt.violation_rate:.2%})"
    )
    ax.legend()
    ax.figure.tight_layout()
    return ax


def plot_dynamic_correlation(result: DCCResult, asset_1: str, asset_2: str, ax=None):
    import matplotlib.pyplot as plt

    corr = result.pairwise_correlation(asset_1, asset_2)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(corr.index, corr.to_numpy(), color="#4C72B0", linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylim(-1, 1)
    ax.set_title(f"DCC-GARCH: conditional correlation, {asset_1} vs {asset_2}")
    ax.figure.tight_layout()
    return ax
