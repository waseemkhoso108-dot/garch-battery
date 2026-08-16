from garch_battery.specifications import SPEC_REGISTRY, default_specifications


def test_battery_has_twenty_specifications():
    specs = default_specifications()
    assert len(specs) == 20


def test_specification_names_are_unique():
    specs = default_specifications()
    names = [s.name for s in specs]
    assert len(names) == len(set(names))


def test_five_vol_structures_times_four_distributions():
    specs = default_specifications()
    vol_models = {s.vol_model for s in specs}
    distributions = {s.distribution for s in specs}
    assert len(vol_models) == 5
    assert len(distributions) == 4
    assert len(specs) == len(vol_models) * len(distributions)


def test_registry_matches_default_specifications():
    assert set(SPEC_REGISTRY) == {s.name for s in default_specifications()}


def test_build_returns_an_arch_model(simulated_garch_returns):
    spec = SPEC_REGISTRY["GARCH-normal"]
    model = spec.build(simulated_garch_returns)
    assert model is not None
