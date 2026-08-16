import numpy as np
import pandas as pd
import pytest

from garch_battery.mcs import model_confidence_set


def test_mcs_keeps_only_the_clearly_best_model():
    rng = np.random.default_rng(11)
    n = 400
    good = rng.gamma(2.0, 1.0, size=n)
    loss = pd.DataFrame(
        {
            "good": good,
            "bad_1": good + 3.0 + rng.normal(0, 0.2, size=n),
            "bad_2": good + 4.0 + rng.normal(0, 0.2, size=n),
            "bad_3": good + 5.0 + rng.normal(0, 0.2, size=n),
        }
    )
    result = model_confidence_set(loss, alpha=0.10, n_boot=300, seed=0)
    assert result.surviving_models == ["good"]
    assert set(result.eliminated_order) == {"bad_1", "bad_2", "bad_3"}


def test_mcs_keeps_everything_when_models_are_equivalent():
    rng = np.random.default_rng(12)
    n = 400
    base = rng.gamma(2.0, 1.0, size=n)
    # Same expected loss, just independent noise -- no model is genuinely better.
    loss = pd.DataFrame({f"model_{i}": base + rng.normal(0, 0.01, size=n) for i in range(4)})
    result = model_confidence_set(loss, alpha=0.10, n_boot=300, seed=1)
    assert len(result.surviving_models) == 4


def test_mcs_pvalues_are_between_zero_and_one():
    rng = np.random.default_rng(13)
    loss = pd.DataFrame(rng.gamma(2.0, 1.0, size=(300, 5)), columns=list("ABCDE"))
    result = model_confidence_set(loss, alpha=0.10, n_boot=200, seed=2)
    for p in result.mcs_pvalues.values():
        assert 0.0 <= p <= 1.0


def test_mcs_rejects_nan_loss_matrix():
    loss = pd.DataFrame({"A": [1.0, np.nan], "B": [2.0, 3.0]})
    with pytest.raises(ValueError):
        model_confidence_set(loss)


def test_mcs_requires_at_least_two_models():
    loss = pd.DataFrame({"A": np.random.default_rng(0).normal(size=100)})
    with pytest.raises(ValueError):
        model_confidence_set(loss)


def test_mcs_tr_statistic_keeps_only_the_clearly_best_model():
    rng = np.random.default_rng(11)
    n = 400
    good = rng.gamma(2.0, 1.0, size=n)
    loss = pd.DataFrame(
        {
            "good": good,
            "bad_1": good + 3.0 + rng.normal(0, 0.2, size=n),
            "bad_2": good + 4.0 + rng.normal(0, 0.2, size=n),
            "bad_3": good + 5.0 + rng.normal(0, 0.2, size=n),
        }
    )
    result = model_confidence_set(loss, alpha=0.10, n_boot=300, seed=0, statistic="TR")
    assert result.surviving_models == ["good"]
    assert result.statistic == "TR"


def test_mcs_rejects_invalid_statistic_name():
    rng = np.random.default_rng(0)
    loss = pd.DataFrame(rng.gamma(2.0, 1.0, size=(100, 3)), columns=list("ABC"))
    with pytest.raises(ValueError):
        model_confidence_set(loss, statistic="not_a_real_statistic")


def test_mcs_summary_is_a_dataframe_with_expected_columns():
    rng = np.random.default_rng(14)
    loss = pd.DataFrame(rng.gamma(2.0, 1.0, size=(200, 3)), columns=list("XYZ"))
    result = model_confidence_set(loss, n_boot=100, seed=3)
    summary = result.summary()
    assert set(["model", "mcs_p_value", "in_mcs"]).issubset(summary.columns)
    assert len(summary) == 3
