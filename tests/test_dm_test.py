import numpy as np
import pandas as pd

from garch_battery.dm_test import diebold_mariano, pairwise_dm_matrix


def test_dm_test_is_antisymmetric():
    rng = np.random.default_rng(0)
    loss_1 = rng.gamma(2.0, 1.0, size=300)
    loss_2 = rng.gamma(2.0, 1.2, size=300)

    stat_12, p_12, dbar_12 = diebold_mariano(loss_1, loss_2)
    stat_21, p_21, dbar_21 = diebold_mariano(loss_2, loss_1)

    assert np.isclose(stat_12, -stat_21)
    assert np.isclose(dbar_12, -dbar_21)
    assert np.isclose(p_12, p_21)


def test_dm_test_null_when_losses_identical():
    loss = np.random.default_rng(1).gamma(2.0, 1.0, size=200)
    stat, pval, dbar = diebold_mariano(loss, loss.copy())
    assert dbar == 0.0
    assert pval == 1.0


def test_dm_test_detects_a_clearly_worse_model():
    rng = np.random.default_rng(2)
    n = 1000
    loss_good = rng.gamma(2.0, 1.0, size=n)
    loss_bad = loss_good + 5.0 + rng.normal(0, 0.1, size=n)  # unambiguously worse

    stat, pval, dbar = diebold_mariano(loss_good, loss_bad)
    assert dbar < 0
    assert pval < 0.01


def test_pairwise_matrix_has_all_combinations():
    rng = np.random.default_rng(3)
    loss = pd.DataFrame(rng.gamma(2.0, 1.0, size=(200, 4)), columns=["A", "B", "C", "D"])
    dm = pairwise_dm_matrix(loss)
    assert len(dm) == 4 * 3 // 2
    pairs = set(zip(dm["model_1"], dm["model_2"], strict=True))
    assert ("A", "B") in pairs
    assert ("C", "D") in pairs
