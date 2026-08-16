from garch_battery import run_battery


def test_run_battery_end_to_end(simulated_garch_returns):
    report = run_battery(simulated_garch_returns, test_size=150, n_boot=200, seed=0)

    ranking = report.ranking(by="aic")
    assert len(ranking) >= 15

    assert len(report.mcs.surviving_models) >= 1
    assert set(report.mcs.surviving_models).issubset(set(ranking["name"]))

    assert not report.dm_matrix.empty
    assert {"model_1", "model_2", "p_value"}.issubset(report.dm_matrix.columns)

    assert len(report.var_backtests) >= 1
    for bt in report.var_backtests.values():
        assert bt.n_obs == report.test_size
        assert 0 <= bt.n_violations <= bt.n_obs

    text = report.summary()
    assert "Model Confidence Set" in text
    assert "VaR backtest" in text


def test_run_battery_rejects_test_size_too_large(simulated_garch_returns):
    try:
        run_battery(simulated_garch_returns, test_size=len(simulated_garch_returns) + 1)
        assert False, "expected a ValueError"
    except ValueError:
        pass


def test_report_save_writes_csv_files(tmp_path, simulated_garch_returns):
    report = run_battery(simulated_garch_returns, test_size=150, n_boot=100, seed=0)
    report.save(tmp_path)

    written = {p.name for p in tmp_path.iterdir()}
    assert "ranking_aic.csv" in written
    assert "ranking_bic.csv" in written
    assert "mcs.csv" in written
    assert "diebold_mariano.csv" in written
