"""Tests of the app (app.py). They run the real page on the real result files in data/ or saved_data/."""

import json
import shutil

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.contracts
from src import views

APP = str(src.contracts.ROOT / "app.py")
TABS = ["Savings", "Timeline", "Cross-zone replay", "One job", "What is real, what is assumed"]
ROUTER_FILES = ("slots.parquet", "jobs.parquet", "placements.parquet", "results.json")


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=180).run()


def shown_number(text: str) -> tuple[float, float]:
    """Return (the number at the start of a text like '1,421 EUR', the largest error that its rounding allows)."""
    number = text.split()[0].replace(",", "")
    decimals = len(number.split(".")[1]) if "." in number else 0
    return float(number), 0.5 * 10 ** -decimals + 1e-9


@pytest.fixture(scope="module")
def folder():
    """The folder with the real result files. Skip the tests of the page if it is not there."""
    found = src.contracts.router_folder()
    if found is None:
        pytest.skip("No result files. Run: python -m src.build_grid --slots  and  python -m src.schedule")
    return found


@pytest.fixture(scope="module")
def results(folder) -> dict:
    return json.loads((folder / "results.json").read_text())


@pytest.fixture(scope="module")
def page(folder) -> AppTest:
    """The page as it opens, on the real files. One run for all the tests that only read it."""
    st.cache_data.clear()
    return run_app()


# --- The page on the real files ----------------------------------------------------------------
def test_page_runs_without_an_exception(page):
    assert not page.exception
    assert not page.error
    assert [tab.label for tab in page.tabs] == TABS
    assert len(page.get("plotly_chart")) >= 7  # savings 4, timeline 1, replay 2


def test_headline_numbers_equal_results_json(page, results):
    summary, capacity = results["summary"], results["capacity"]
    expected = {
        "Cost saved in the week": summary["operational"]["total_eur"] - summary["ours"]["total_eur"],
        "CO2 avoided (electricity)": summary["operational"]["co2_kg"] - summary["ours"]["co2_kg"],
    }
    if "gpus_not_bought_pooling_only" in capacity:  # the careful number is the headline
        expected["New GPUs not bought (pooling)"] = capacity["gpus_not_bought_pooling_only"]
        expected["Manufacturing CO2 of those GPUs"] = capacity["embodied_kg_avoided_pooling_only"]
    else:
        expected["New GPUs not bought"] = capacity["gpus_not_bought"]
        expected["Manufacturing CO2 of those GPUs"] = capacity["embodied_kg_avoided"]
    shown = {metric.label: metric.value for metric in page.metric}
    assert list(shown) == list(expected)
    for label, value in expected.items():
        number, allowed_error = shown_number(shown[label])
        assert number == pytest.approx(value, abs=allowed_error), label
    # Each number has its unit, and CO2 is never inside EUR.
    assert shown["Cost saved in the week"].endswith(" EUR")
    assert shown["CO2 avoided (electricity)"].endswith(" kg CO2e")
    assert shown["Manufacturing CO2 of those GPUs"].endswith(" kg CO2e")


def test_headline_also_says_the_larger_capacity_number(page, results):
    capacity = results["capacity"]
    if "gpus_not_bought_pooling_only" not in capacity:
        pytest.skip("results.json has no pooling-only number.")
    text = " ".join(caption.value for caption in page.tabs[0].caption)
    assert (f"Both sides may wait. Against owners that run every job at once the number is {capacity['gpus_not_bought']:,} "
            f"({views.fmt_number(capacity['embodied_kg_avoided'], 'kg CO2e')}).") in text
    section = " ".join(block.value for block in page.tabs[0].markdown)
    assert "Read these numbers as an illustration, not as a forecast." in section


def test_strategy_table_equals_results_json(page, results):
    table = page.tabs[0].dataframe[0].value
    assert table.index.tolist() == [views.STRATEGY_LABELS[s] for s in src.contracts.STRATEGIES]
    for strategy, row in results["summary"].items():
        label = views.STRATEGY_LABELS[strategy]
        assert table.at[label, "Total (EUR)"] == pytest.approx(row["total_eur"])
        assert table.at[label, "CO2 (kg CO2e)"] == pytest.approx(row["co2_kg"])
        assert table.at[label, "Energy (kWh)"] == pytest.approx(row["energy_kwh"])
        assert table.at[label, "Missed deadline rule (jobs)"] == row["fallbacks"]


def test_upper_bound_with_hindsight_is_shown(page, results):
    text = " ".join(block.value for block in page.tabs[0].markdown)
    assert "Upper bound (perfect hindsight)" in text
    assert views.fmt_eur(results["ours_with_hindsight"]["total_eur"]) in text


def test_page_says_where_another_strategy_wins(page, results):
    text = " ".join(block.value for block in page.tabs[0].markdown)
    assert "Our router is not the best at everything" in text
    for note in views.honest_notes(views.summary_table(results["summary"])):
        assert note in text


def test_every_screen_says_what_is_assumed(page):
    for tab in page.tabs[:4]:
        assert any(caption.value.startswith("Assumed:") for caption in tab.caption), tab.label
    facts = page.tabs[4].table[0].value
    assert {"Real", "Assumed"} <= set(facts["Status"])
    assert facts.at["The fleet: cards, servers, ages", "Status"] == "Assumed"
    assert facts.at["Day-ahead prices for each 15 minutes", "Status"] == "Real"
    not_modelled = " ".join(block.value for block in page.tabs[4].markdown)
    for word in ("Rebound effect", "Imports", "Network energy", "idle time", "one block", "No language model", "No map"):
        assert word in not_modelled


def test_carbon_price_is_shown_with_its_date(page, results):
    facts = page.tabs[4].table[0].value
    note = facts.at["Carbon price", "Note"]
    assert f"{results['carbon_price']['eur_t']:,.2f} EUR/t" in note
    assert results["carbon_price"]["date"] in note
    assert (facts.at["Carbon price", "Status"] == "FALLBACK") == bool(results["carbon_price"]["is_fallback"])


def test_no_mock_warning_on_real_data(page, results):
    if results["slots_are_mock"] or results["jobs_are_mock"]:
        pytest.skip("The result files are mock data.")
    assert not any("MOCK" in block.value for block in page.error)


def test_cross_zone_default_day_has_a_change_of_winner(page):
    replay_tab = page.tabs[2]
    text = " ".join(block.value for block in replay_tab.markdown)
    no_day = any("does not change on any day" in block.value for block in replay_tab.info)
    assert "The cheaper card changes" in text
    assert no_day or "The cheaper card changes 0 times" not in text


def test_job_sentence_uses_the_numbers_of_the_placement_table(page, folder):
    job_id = page.selectbox(key="job_pick").value
    placements = pd.read_parquet(folder / "placements.parquet")
    ours = placements[(placements["job"] == job_id) & (placements["strategy"] == "ours")].iloc[0]
    sentence = page.tabs[3].info[0].value
    assert sentence.startswith(f"Job {job_id} (")
    if ours["site"] != "":
        assert views.fmt_eur(ours["total_eur"]) in sentence


def test_carbon_price_step_swaps_the_summary_table(folder, results):
    steps = results.get("carbon_price_steps", [])
    if len(steps) < 2:
        pytest.skip("results.json has no carbon price steps.")
    at = run_app()
    radio = at.radio(key="carbon_step")
    assert len(radio.options) == len(steps)
    radio.set_value(radio.options[-1]).run()
    assert not at.exception
    table = at.tabs[0].dataframe[0].value
    for strategy, row in steps[-1]["summary"].items():
        assert table.at[views.STRATEGY_LABELS[strategy], "Total (EUR)"] == pytest.approx(row["total_eur"])
        assert table.at[views.STRATEGY_LABELS[strategy], "Carbon price (EUR)"] == pytest.approx(row["carbon_eur"])
    assert [metric.value for metric in at.metric] == [metric.value for metric in run_app().metric]  # the headline stays


def test_timeline_works_for_every_strategy(folder):
    at = run_app()
    for strategy in src.contracts.STRATEGIES[1:]:
        at.selectbox(key="tl_strategy").set_value(strategy).run()
        assert not at.exception, strategy


# --- Other data situations ---------------------------------------------------------------------
def test_mock_data_gets_a_clear_warning(folder, monkeypatch, tmp_path):
    for name in ROUTER_FILES:
        shutil.copy(folder / name, tmp_path / name)
    results = json.loads((tmp_path / "results.json").read_text())
    results["slots_are_mock"] = True
    (tmp_path / "results.json").write_text(json.dumps(results))
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path)
    at = run_app()
    assert not at.exception
    assert any("MOCK" in block.value and "prices" in block.value for block in at.error)


def test_no_files_gives_one_clear_message_and_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(src.contracts, "SAVED_DIR", tmp_path / "saved_data")
    at = run_app()
    assert not at.exception
    assert len(at.error) == 1
    assert "python -m src.build_grid --slots" in at.error[0].value
    assert "python -m src.schedule" in at.error[0].value
    assert not at.tabs
    assert not at.metric
