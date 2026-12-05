import sys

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


@pytest.fixture
def own_build(monkeypatch, tmp_path):
    """An empty folder data/ for one test. The test puts its own files there."""
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setattr(src.contracts, "DATA_DIR", folder)
    return folder


def copy_saved_data(folder, mock_file=None):
    """Copy the saved real data to `folder`. The file `mock_file` gets is_mock = True."""
    for name in ("grid", "forecast", "replay"):
        table = pd.read_parquet(src.contracts.SAVED_DIR / f"{name}.parquet")
        if name == mock_file:
            table["is_mock"] = True
        table.to_parquet(folder / f"{name}.parquet", index=False)


def test_app_runs_on_mock_data_and_says_so(no_data):
    """With no data files, the app must run, and it must show the MOCK warning."""
    app = AppTest.from_file(APP, default_timeout=120).run()

    assert not app.exception
    assert any("MOCK DATA" in box.value for box in app.error)
    assert app.subheader[0].value.startswith("Run the job in ")
    assert any("invented jobs" in caption.value and "with MOCK grid data" in caption.value for caption in app.caption)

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

    # Warsaw has 500 kW. At 90 % it has exactly 50 kW free: the job fills the site, and it must still fit.
    next(slider for slider in app.sidebar.slider if slider.label == "Warsaw").set_value(90).run()
    assert not app.exception
    assert app.subheader[0].value.startswith("Run the job in Warsaw")


def test_the_files_of_the_mock_command_run_in_the_app(own_build, monkeypatch, tmp_path):
    """`python -m src.mock` writes a grid file and a forecast file. The app and the replay must read them."""
    import src.mock

    monkeypatch.setattr(src.contracts, "SAVED_DIR", tmp_path / "saved_data")
    monkeypatch.setattr(src.mock, "DATA_DIR", own_build)
    monkeypatch.setattr(src.mock, "GRID_PATH", own_build / "grid.parquet")
    monkeypatch.setattr(src.mock, "FORECAST_PATH", own_build / "forecast.parquet")
    src.mock.main()
    assert src.contracts.data_folder() == own_build
    assert len(replay.complete_days(src.contracts.load_forecast(own_build / "forecast.parquet"))) >= 7

    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert any(box.value.startswith("MOCK DATA") for box in app.error)
    assert app.subheader[0].value.startswith("Run the job in ")


def test_a_mock_forecast_with_a_real_grid_shows_the_mock_warning(own_build):
    copy_saved_data(own_build, mock_file="forecast")
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert any(box.value.startswith("MOCK DATA. The prices") for box in app.error)
    assert any("with MOCK grid data" in subheader.value for subheader in app.subheader)


def test_a_mock_replay_file_with_real_data_shows_a_warning(own_build):
    copy_saved_data(own_build, mock_file="replay")
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert [box.value for box in app.error if "replay file" in box.value]
    assert any("with MOCK grid data" in subheader.value for subheader in app.subheader)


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


def test_the_job_queue_is_in_the_app_and_says_what_is_invented(saved_copy_only):
    app = AppTest.from_file(APP, default_timeout=120).run()

    assert not app.exception
    assert "Live job queue" in [tab.label for tab in app.tabs]
    assert len(app.get("bidi_component")) == 1  # the animated queue
    assert any("232 invented jobs over 29 days, with real grid data" in caption.value for caption in app.caption)


def test_app_shows_the_saved_data_on_a_computer_where_lightgbm_does_not_load(saved_copy_only, monkeypatch):
    """The saved copy has the forecast in it, so the app trains no model. It must not need LightGBM."""
    monkeypatch.setitem(sys.modules, "lightgbm", None)  # "import lightgbm" now fails
    app = AppTest.from_file(APP, default_timeout=120).run()

    assert not app.exception
    assert not app.error
    assert app.subheader[0].value.startswith("Run the job in ")


def test_the_video_script_gives_the_same_answers_as_the_app(saved_copy_only):
    """The video script in docs/PITCH.md says: Sun 22 Nov gives Stockholm, and Paris when wear is not important.

    If you save newer data (python -m src.save_data), this test can fail. Then find a new example
    day, and change the script and this test together.
    """
    def slider(label):
        return next(slider for slider in app.sidebar.slider if slider.label == label)

    app = AppTest.from_file(APP, default_timeout=120).run()
    day = app.sidebar.selectbox[0]
    day.select_index(next(i for i, label in enumerate(day.options) if label.endswith("22 Nov"))).run()
    assert app.subheader[0].value == "Run the job in Stockholm, start Sun 22 Nov, 03:00"
    assert app.markdown[0].value == ("Compared with Frankfurt at the earliest start, this choice has "
                                     "76 % less electricity cost, 92 % less CO2, 97 % less hardware wear.")

    slider("Low hardware wear").set_value(0).run()
    assert app.subheader[0].value == "Run the job in Paris, start Sun 22 Nov, 05:00"

    # The live demo: wear is important again, and Stockholm is full. The tool goes to Oslo.
    slider("Low hardware wear").set_value(5).run()
    slider("Stockholm").set_value(95).run()
    assert app.subheader[0].value == "Run the job in Oslo, start Sun 22 Nov, 02:00"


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

    change = from_file[["cost_eur_vs_ref_pct", "co2_kg_vs_ref_pct", "wear_eur_vs_ref_pct"]].round().astype(int)
    assert list(change.loc[replay.OURS]) == [-30, -76, -45]
    assert list(change.loc["Lowest price"]) == [-36, -72, 121]
    assert list(change.loc["Lowest carbon"]) == [-24, -87, 80]
    assert round(from_file.at[replay.OURS, "total_eur_vs_ref_pct"]) == -35
    assert (from_file["jobs"] == 232).all()                        # every strategy placed every job
    assert pd.read_parquet(saved / "replay.parquet")["made_at"].nunique() == 29
