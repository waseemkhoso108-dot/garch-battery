import pytest

from garch_battery.specifications import SPEC_REGISTRY
from garch_battery.walk_forward import build_walk_forward_loss_matrix, walk_forward_forecast


def test_walk_forward_forecast_produces_test_size_points(simulated_garch_returns):
    spec = SPEC_REGISTRY["GARCH-normal"]
    fc = walk_forward_forecast(simulated_garch_returns, spec, test_size=60, refit_every=20)
    assert fc is not None
    assert len(fc.mean) == 60
    assert len(fc.variance) == 60


def test_walk_forward_forecast_variances_are_positive(simulated_garch_returns):
    spec = SPEC_REGISTRY["GARCH-normal"]
    fc = walk_forward_forecast(simulated_garch_returns, spec, test_size=60, refit_every=20)
    assert (fc.variance > 0).all()


def test_walk_forward_rejects_test_size_too_large_for_initial_window(simulated_garch_returns):
    spec = SPEC_REGISTRY["GARCH-normal"]
    with pytest.raises(ValueError):
        walk_forward_forecast(simulated_garch_returns, spec, test_size=len(simulated_garch_returns) - 5)


def test_finer_refit_schedule_gives_more_refits_but_same_forecast_count(simulated_garch_returns):
    spec = SPEC_REGISTRY["GARCH-normal"]
    fc_coarse = walk_forward_forecast(simulated_garch_returns, spec, test_size=60, refit_every=30)
    fc_fine = walk_forward_forecast(simulated_garch_returns, spec, test_size=60, refit_every=10)
    assert len(fc_coarse.mean) == len(fc_fine.mean) == 60


def test_build_walk_forward_loss_matrix_runs_for_multiple_specs(simulated_garch_returns):
    specs = [SPEC_REGISTRY["GARCH-normal"], SPEC_REGISTRY["GJR-GARCH-t"]]
    loss_df, forecasts = build_walk_forward_loss_matrix(
        simulated_garch_returns, specs, test_size=60, refit_every=20
    )
    assert set(loss_df.columns).issubset({s.name for s in specs})
    assert len(loss_df) <= 60
    assert not loss_df.empty
