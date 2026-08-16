import numpy as np

from garch_battery import fit_battery
from garch_battery.specifications import SPEC_REGISTRY


def test_fit_battery_converges_on_simulated_data(simulated_garch_returns):
    result = fit_battery(simulated_garch_returns)
    assert len(result.fits) == 20
    n_ok = len(result.successful())
    assert n_ok >= 15, f"expected most of the 20 specs to converge, got {n_ok}/20"


def test_ranking_is_sorted_ascending(simulated_garch_returns):
    result = fit_battery(simulated_garch_returns)
    ranking = result.ranking(by="aic")
    aics = ranking["aic"].to_numpy()
    assert np.all(np.diff(aics) >= -1e-8)
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))


def test_ranking_rejects_bad_criterion(simulated_garch_returns):
    result = fit_battery(simulated_garch_returns)
    try:
        result.ranking(by="not_a_real_criterion")
        assert False, "expected a ValueError"
    except ValueError:
        pass


def test_best_model_matches_top_of_ranking(simulated_garch_returns):
    result = fit_battery(simulated_garch_returns)
    best = result.best(by="bic")
    top_name = result.ranking(by="bic").iloc[0]["name"]
    assert best.name == top_name


def test_single_specification_subset(simulated_garch_returns):
    spec = SPEC_REGISTRY["GARCH-t"]
    result = fit_battery(simulated_garch_returns, specs=[spec])
    assert len(result.fits) == 1
    assert result.fits[0].name == "GARCH-t"


def test_garch_normal_recovers_reasonable_persistence(simulated_garch_returns):
    """Sanity check: fitting the *true* DGP family (GARCH-normal) on data
    simulated from omega=0.02, alpha=0.08, beta=0.90 should recover alpha+beta
    reasonably close to the true persistence of 0.98."""
    result = fit_battery(simulated_garch_returns, specs=[SPEC_REGISTRY["GARCH-normal"]])
    fit = result.fits[0]
    assert fit.ok
    persistence = fit.params["alpha[1]"] + fit.params["beta[1]"]
    assert 0.80 < persistence < 1.0
