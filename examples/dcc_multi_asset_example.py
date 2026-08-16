"""Fit DCC-GARCH to two real assets from different asset classes: S&P 500
(equity) and EUR/USD (FX), both from FRED.

Shows the thing a univariate GARCH battery can't: whether volatility
co-moves across assets, and whether that co-movement itself changes over
time (equity/FX correlation famously spikes during risk-off episodes).

Usage
-----
    python examples/dcc_multi_asset_example.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from garch_battery import fit_dcc

FRED_SP500_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
FRED_EURUSD_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSEU"


def _fetch_fred_series(url: str, cache_path: Path) -> pd.Series:
    if not cache_path.exists():
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(resp.text, encoding="utf-8")
    df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()


def load_returns() -> pd.DataFrame:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    sp500 = _fetch_fred_series(FRED_SP500_URL, data_dir / "sp500_raw.csv")
    eurusd = _fetch_fred_series(FRED_EURUSD_URL, data_dir / "eurusd_raw.csv")

    sp500_ret = np.log(sp500).diff().dropna() * 100
    eurusd_ret = np.log(eurusd).diff().dropna() * 100

    returns = pd.DataFrame({"SP500": sp500_ret, "EURUSD": eurusd_ret}).dropna()
    returns.columns.name = None
    return returns


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    returns = load_returns()
    print(f"Loaded {len(returns)} aligned daily observations, {returns.index.min().date()} to {returns.index.max().date()}")

    result = fit_dcc(returns)
    print()
    print(result.summary())

    corr = result.pairwise_correlation("SP500", "EURUSD")
    print(f"\nDynamic conditional correlation: min={corr.min():.3f}  max={corr.max():.3f}  latest={corr.iloc[-1]:.3f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from garch_battery.plotting import plot_dynamic_correlation

        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)
        plot_dynamic_correlation(result, "SP500", "EURUSD")
        plt.savefig(fig_dir / "dcc_sp500_eurusd.png", dpi=150)
        plt.close("all")
        print(f"\nSaved figures to {fig_dir}/")
    except ImportError:
        print("matplotlib not installed -- skipping figure (pip install '.[plot]')")


if __name__ == "__main__":
    main()
