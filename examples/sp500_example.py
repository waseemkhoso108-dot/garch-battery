"""Run the full 20-model GARCH battery on real S&P 500 daily returns.

Downloads the S&P 500 daily close (FRED series ``SP500``, public domain,
no API key required) and runs it through :func:`garch_battery.run_battery`:
AIC/BIC ranking, Model Confidence Set, pairwise Diebold-Mariano tests, and a
5% VaR backtest -- exactly the example quoted in the README.

Usage
-----
    python examples/sp500_example.py

Requires network access to fetch the data; pass ``--csv path/to/file.csv``
(two columns: ``date,close``) to run entirely offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from garch_battery import run_battery

FRED_SP500_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"


def load_sp500_returns(csv_path: str | None = None) -> pd.Series:
    if csv_path:
        prices = pd.read_csv(csv_path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        resp = requests.get(FRED_SP500_URL, timeout=30)
        resp.raise_for_status()
        raw_path = Path(__file__).resolve().parent.parent / "data" / "sp500_raw.csv"
        raw_path.parent.mkdir(exist_ok=True)
        raw_path.write_text(resp.text, encoding="utf-8")
        prices = pd.read_csv(raw_path, index_col=0, parse_dates=True).iloc[:, 0]

    prices = pd.to_numeric(prices, errors="coerce").dropna()
    log_returns = np.log(prices).diff().dropna() * 100  # percent log returns
    log_returns.name = "sp500_log_return_pct"
    return log_returns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=None, help="local CSV of prices instead of fetching from FRED")
    parser.add_argument("--test-size", type=int, default=250)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    returns = load_sp500_returns(args.csv)
    print(f"Loaded {len(returns)} daily log-returns, {returns.index.min().date()} to {returns.index.max().date()}")

    report = run_battery(returns, test_size=args.test_size, n_boot=args.n_boot, seed=0)
    print()
    print(report.summary())

    out_dir = Path(__file__).resolve().parent.parent / args.out
    report.save(out_dir)
    print(f"\nSaved tables to {out_dir}/")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from garch_battery.plotting import plot_mcs, plot_ranking

        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)

        plot_ranking(report, by="aic")
        plt.savefig(fig_dir / "ranking_aic.png", dpi=150)
        plt.close("all")

        plot_mcs(report)
        plt.savefig(fig_dir / "mcs.png", dpi=150)
        plt.close("all")

        print(f"Saved figures to {fig_dir}/")
    except ImportError:
        print("matplotlib not installed -- skipping figures (pip install '.[plot]')")


if __name__ == "__main__":
    main()
