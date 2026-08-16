import numpy as np
import pandas as pd

from garch_battery.var_backtest import backtest_var, value_at_risk


def test_var_backtest_passes_for_well_specified_model():
    rng = np.random.default_rng(21)
    n = 2000
    alpha = 0.05
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    returns = pd.Series(rng.standard_normal(n), index=idx)

    q = -1.6448536269514722  # exact 5% quantile of N(0,1)
    var_forecast = pd.Series(value_at_risk(0.0, 1.0, alpha, q), index=idx)

    result = backtest_var(returns, var_forecast, alpha=alpha, model_name="oracle")
    assert abs(result.violation_rate - alpha) < 0.02
    assert result.passes_at_5pct


def test_var_backtest_fails_for_badly_miscalibrated_model():
    rng = np.random.default_rng(22)
    n = 2000
    alpha = 0.05
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    returns = pd.Series(rng.standard_normal(n), index=idx)

    # VaR set far too loose (only ~0.6% coverage instead of 5%) should be
    # flagged by Kupiec's unconditional coverage test.
    q_too_loose = -2.6
    var_forecast = pd.Series(value_at_risk(0.0, 1.0, alpha, q_too_loose), index=idx)

    result = backtest_var(returns, var_forecast, alpha=alpha, model_name="too_loose")
    assert result.violation_rate < 0.02
    assert result.kupiec_p_value < 0.05


def test_var_backtest_detects_clustered_violations():
    """Christoffersen's independence test should reject when violations
    cluster in time, even if the overall coverage rate is exactly right."""
    n = 400
    alpha = 0.05
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    hits = np.zeros(n)
    # Cluster all 20 violations (5% of 400) into one contiguous block.
    hits[100:120] = 1
    returns = pd.Series(np.where(hits == 1, -10.0, 0.0), index=idx)
    var_forecast = pd.Series(-5.0, index=idx)

    result = backtest_var(returns, var_forecast, alpha=alpha, model_name="clustered")
    assert result.n_violations == 20
    assert result.christoffersen_p_value < 0.05
