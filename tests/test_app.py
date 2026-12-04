from streamlit.testing.v1 import AppTest

import src.contracts


def test_app_runs_on_mock_data_and_says_so(monkeypatch, tmp_path):
    """With no data files, the app must run, and it must show the MOCK warning."""
    monkeypatch.setattr(src.contracts, "GRID_PATH", tmp_path / "grid.parquet")
    monkeypatch.setattr(src.contracts, "FORECAST_PATH", tmp_path / "forecast.parquet")

    app = AppTest.from_file(str(src.contracts.ROOT / "app.py"), default_timeout=120).run()

    assert not app.exception
    assert any("MOCK DATA" in box.value for box in app.error)
    assert app.subheader[0].value.startswith("Run the job in ")

    # A weight of zero for all three factors is not a valid input: the app must ask, not crash.
    for slider in app.sidebar.slider[2:5]:
        slider.set_value(0)
    app.run()
    assert not app.exception
    assert any("Set one weight" in box.value for box in app.warning)


def test_a_site_that_is_almost_full_cannot_take_the_job(monkeypatch, tmp_path):
    """Make every site 95 % full, but not Warsaw. The 50 kW job then fits only in Warsaw."""
    monkeypatch.setattr(src.contracts, "GRID_PATH", tmp_path / "grid.parquet")
    monkeypatch.setattr(src.contracts, "FORECAST_PATH", tmp_path / "forecast.parquet")
    app = AppTest.from_file(str(src.contracts.ROOT / "app.py"), default_timeout=120).run()

    for slider in app.sidebar.slider:
        if slider.label in {"Stockholm", "Oslo", "Paris", "Frankfurt"}:
            slider.set_value(95)
    app.run()

    assert not app.exception
    assert app.subheader[0].value.startswith("Run the job in Warsaw")
