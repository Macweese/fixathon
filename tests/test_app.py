import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.contracts
from src import replay

APP = str(src.contracts.ROOT / "app.py")


@pytest.fixture(autouse=True)
def forget_loaded_data():
    """The app keeps the data that it loaded. Each test must load its own data."""
    st.cache_data.clear()


@pytest.fixture
def no_data(monkeypatch, tmp_path):
    """No data files at all. The app must use mock data."""
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(src.contracts, "SAVED_DIR", tmp_path / "saved_data")


@pytest.fixture
def saved_copy_only(monkeypatch, tmp_path):
    """No own build in data/. The app must use the saved copy of real data that is in Git."""
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path / "data")


def test_app_runs_on_mock_data_and_says_so(no_data):
    """With no data files, the app must run, and it must show the MOCK warning."""
    app = AppTest.from_file(APP, default_timeout=120).run()

    assert not app.exception
    assert any("MOCK DATA" in box.value for box in app.error)
    assert app.subheader[0].value.startswith("Run the job in ")

    # A weight of zero for all three factors is not a valid input: the app must ask, not crash.
    for slider in app.sidebar.slider[2:5]:
        slider.set_value(0)
    app.run()
    assert not app.exception
    assert any("Set one weight" in box.value for box in app.warning)


def test_a_site_that_is_almost_full_cannot_take_the_job(no_data):
    """Make every site 95 % full, but not Warsaw. The 50 kW job then fits only in Warsaw."""
    app = AppTest.from_file(APP, default_timeout=120).run()

    for slider in app.sidebar.slider:
        if slider.label in {"Stockholm", "Oslo", "Paris", "Frankfurt"}:
            slider.set_value(95)
    app.run()

    assert not app.exception
    assert app.subheader[0].value.startswith("Run the job in Warsaw")


def test_data_folder_is_your_own_build_then_the_saved_copy_then_nothing(no_data):
    data, saved = src.contracts.DATA_DIR, src.contracts.SAVED_DIR
    assert src.contracts.data_folder() is None

    saved.mkdir()
    (saved / "grid.parquet").touch()
    assert src.contracts.data_folder() is None  # the forecast file is not there yet
    (saved / "forecast.parquet").touch()
    assert src.contracts.data_folder() == saved

    data.mkdir()
    (data / "grid.parquet").touch()
    assert src.contracts.data_folder() == saved  # your own build is not complete yet
    (data / "forecast.parquet").touch()
    assert src.contracts.data_folder() == data   # your own build wins


def test_app_starts_with_the_saved_copy_of_real_data(saved_copy_only):
    app = AppTest.from_file(APP, default_timeout=120).run()

    assert not app.exception
    assert not app.error  # no MOCK warning
    assert any("saved copy" in caption.value for caption in app.caption)


def test_the_video_script_gives_the_same_answers_as_the_app(saved_copy_only):
    """The video script in docs/PITCH.md says: Sun 22 Nov gives Stockholm, and Paris when wear is not important.

    If you save newer data (python -m src.save_data), this test can fail. Then find a new example
    day, and change the script and this test together.
    """
    app = AppTest.from_file(APP, default_timeout=120).run()
    day = app.sidebar.selectbox[0]
    day.select_index(next(i for i, label in enumerate(day.options) if label.endswith("22 Nov"))).run()
    assert app.subheader[0].value == "Run the job in Stockholm, start Sun 22 Nov, 03:00"

    next(slider for slider in app.sidebar.slider if slider.label == "Low hardware wear").set_value(0).run()
    assert app.subheader[0].value == "Run the job in Paris, start Sun 22 Nov, 05:00"


def test_the_saved_replay_is_what_the_code_gives_and_what_the_pitch_says():
    """The replay file in saved_data/ must be the result of the code of today, on the saved grid data.

    The numbers below are in docs/PITCH.md, docs/research/L4.md and in the deck.
    If this test fails after a change of the code: run `python -m src.replay`, then
    `python -m src.save_data`, and change the numbers in the docs and here together.
    """
    saved = src.contracts.SAVED_DIR
    grid = src.contracts.load_grid(saved / "grid.parquet")
    forecast = src.contracts.load_forecast(saved / "forecast.parquet")
    sites = src.contracts.load_sites()
    jobs = replay.make_jobs(forecast, replay.complete_days(forecast)[-30:], seed=0)

    from_code = replay.summary(replay.replay(grid, forecast, sites, jobs))
    from_file = replay.summary(pd.read_parquet(saved / "replay.parquet"))
    pd.testing.assert_frame_equal(from_code, from_file, rtol=1e-6)

    change = from_file.loc[replay.OURS, ["cost_eur_vs_ref_pct", "co2_kg_vs_ref_pct", "wear_eur_vs_ref_pct"]]
    assert list(change.round().astype(int)) == [-33, -80, -81]
    assert int(from_file["jobs"].iloc[0]) == 211
