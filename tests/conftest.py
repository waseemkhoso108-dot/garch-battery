from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def simulated_garch_returns() -> pd.Series:
    """A deterministic, seeded GARCH(1,1)-generated return series used across
    the test suite -- fast to fit (n=600) and has genuine volatility
    clustering, unlike i.i.d. noise.
    """
    rng = np.random.default_rng(7)
    n = 600
    omega, alpha, beta = 0.02, 0.08, 0.90
    sigma2 = np.empty(n)
    r = np.empty(n)
    sigma2[0] = omega / (1 - alpha - beta)
    r[0] = rng.standard_normal() * np.sqrt(sigma2[0])
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
        r[t] = rng.standard_normal() * np.sqrt(sigma2[t])
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    return pd.Series(r, index=idx, name="returns") * 5
