import numpy as np
import pandas as pd
import pytest

from garch_battery.dcc_garch import fit_dcc


@pytest.fixture(scope="module")
def bivariate_returns() -> pd.DataFrame:
    """Two correlated, seeded GARCH(1,1)-like series -- fast to fit (n=400)."""
    rng = np.random.default_rng(3)
    n = 400
    omega, alpha, beta = 0.02, 0.08, 0.90
    rho = 0.4

    sigma2_1 = np.empty(n)
    sigma2_2 = np.empty(n)
    r1 = np.empty(n)
    r2 = np.empty(n)
    sigma2_1[0] = sigma2_2[0] = omega / (1 - alpha - beta)

    for t in range(n):
        if t > 0:
            sigma2_1[t] = omega + alpha * r1[t - 1] ** 2 + beta * sigma2_1[t - 1]
            sigma2_2[t] = omega + alpha * r2[t - 1] ** 2 + beta * sigma2_2[t - 1]
        z1 = rng.standard_normal()
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal()
        r1[t] = z1 * np.sqrt(sigma2_1[t])
        r2[t] = z2 * np.sqrt(sigma2_2[t])

    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    return pd.DataFrame({"asset_A": r1, "asset_B": r2}, index=idx) * 5


def test_fit_dcc_runs_and_converges(bivariate_returns):
    result = fit_dcc(bivariate_returns)
    assert result.converged
    assert result.n_assets == 2


def test_dcc_parameters_are_in_valid_range(bivariate_returns):
    result = fit_dcc(bivariate_returns)
    assert result.a >= 0
    assert result.b >= 0
    assert result.a + result.b < 1


def test_correlation_matrices_are_valid_correlation_matrices(bivariate_returns):
    result = fit_dcc(bivariate_returns)
    diag = result.correlation_matrices[:, 0, 0]
    assert np.allclose(diag, 1.0, atol=1e-6)
    assert np.all(result.correlation_matrices <= 1.0 + 1e-8)
    assert np.all(result.correlation_matrices >= -1.0 - 1e-8)
    # symmetric at every t
    assert np.allclose(result.correlation_matrices, result.correlation_matrices.transpose(0, 2, 1))


def test_pairwise_correlation_recovers_positive_dependence(bivariate_returns):
    """The two series were simulated with rho=0.4 innovation correlation --
    the recovered dynamic conditional correlation should be positive on
    average, not just noise around zero."""
    result = fit_dcc(bivariate_returns)
    corr = result.pairwise_correlation("asset_A", "asset_B")
    assert corr.mean() > 0.15


def test_conditional_covariance_is_positive_semidefinite(bivariate_returns):
    result = fit_dcc(bivariate_returns)
    h = result.conditional_covariance(100).to_numpy()
    eigvals = np.linalg.eigvalsh(h)
    assert (eigvals >= -1e-8).all()


def test_rejects_series_with_nans():
    df = pd.DataFrame({"a": [1.0, np.nan, 2.0], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        fit_dcc(df)


def test_rejects_single_asset():
    df = pd.DataFrame({"a": np.random.default_rng(0).standard_normal(100)})
    with pytest.raises(ValueError):
        fit_dcc(df)


def test_summary_runs(bivariate_returns):
    result = fit_dcc(bivariate_returns)
    text = result.summary()
    assert "DCC-GARCH" in text
    assert "persistence" in text
