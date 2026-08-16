import pytest

from garch_battery.specifications import SPEC_REGISTRY
from garch_battery.validation import run_monte_carlo_validation


def test_recovers_garch_normal_parameters_reasonably():
    spec = SPEC_REGISTRY["GARCH-normal"]
    true_params = {"mu": 0.05, "omega": 0.05, "alpha[1]": 0.10, "beta[1]": 0.85}

    result = run_monte_carlo_validation(
        spec, true_params, sample_sizes=(800,), n_replications=25, seed=0, n_jobs=1
    )
    table = result.bias_table()
    assert table["convergence_rate"].min() > 0.5

    for _, row in table.iterrows():
        # loose bound: this is a statistical test on a small MC sample, not
        # an exact equality -- just checking bias hasn't gone wildly wrong.
        assert abs(row["bias"]) < 0.5 * max(abs(row["true_value"]), 0.05)


def test_bias_table_has_expected_columns():
    spec = SPEC_REGISTRY["GARCH-normal"]
    true_params = {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.10, "beta[1]": 0.85}
    result = run_monte_carlo_validation(spec, true_params, sample_sizes=(300,), n_replications=5, seed=0, n_jobs=1)
    table = result.bias_table()
    expected = {"sample_size", "param", "true_value", "mean_estimate", "bias", "rmse", "convergence_rate"}
    assert expected.issubset(table.columns)


def test_missing_true_param_raises():
    spec = SPEC_REGISTRY["GARCH-t"]
    incomplete_params = {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.10, "beta[1]": 0.85}  # missing nu
    with pytest.raises(ValueError):
        run_monte_carlo_validation(
            spec, incomplete_params, sample_sizes=(300,), n_replications=2, seed=0, n_jobs=1
        )


def test_multiple_sample_sizes_all_present():
    spec = SPEC_REGISTRY["GARCH-normal"]
    true_params = {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.10, "beta[1]": 0.85}
    result = run_monte_carlo_validation(
        spec, true_params, sample_sizes=(300, 600), n_replications=5, seed=0, n_jobs=1
    )
    assert set(result.raw["sample_size"].unique()) == {300, 600}


def test_summary_runs():
    spec = SPEC_REGISTRY["GARCH-normal"]
    true_params = {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.10, "beta[1]": 0.85}
    result = run_monte_carlo_validation(spec, true_params, sample_sizes=(300,), n_replications=5, seed=0, n_jobs=1)
    text = result.summary()
    assert "Monte Carlo parameter recovery" in text
