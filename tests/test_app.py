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
TABS = ["Savings", "Live job queue", "Timeline", "Cross-zone replay", "One job", "What is real, what is assumed"]
SAVINGS, QUEUE, TIMELINE, REPLAY, JOB, FACTS = range(6)  # the place of each tab
ROUTER_FILES = ("slots.parquet", "jobs.parquet", "placements.parquet", "results.json")


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=180).run()


def find_table(tab, column: str) -> pd.DataFrame:
    """Return the first table of a tab that has this column."""
    return next(frame.value for frame in tab.dataframe if column in frame.value.columns)


def tab_text(tab) -> str:
    """Return the normal text and the small text of a tab as one string."""
    return " ".join(block.value for block in list(tab.markdown) + list(tab.caption))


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
    assert len(page.get("bidi_component")) == 1  # the film of the live job queue


def test_the_job_queue_says_that_it_plays_the_result_files(page, results):
    text = tab_text(page.tabs[QUEUE])
    assert "The film plays the result files again. It does not run the scheduler and it invents nothing." in text
    assert "At the end of the film they are the totals of the tab 'Savings'." in text
    cards = views.cards_at_each_site(src.contracts.load_fleet())
    if cards:  # the film has one row for each of these cards, at every site
        assert f"every site has the same cards: {cards}" in text
    if "scale" in results:
        assert f"The saving times {results['scale']['factor']:.1f} is an estimate" in text
    assert not page.tabs[QUEUE].info  # the job table, the placement table and the fleet fit together


def test_page_has_no_weight_sliders(page):
    """The cost model gives one cost in EUR for each job. So the page does not ask how important each part is."""
    assert not page.slider
    assert not page.sidebar.children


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
    assert list(shown)[:4] == list(expected)  # the four tiles at the top. The scaled tiles come after them.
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
    assert "read these numbers as an illustration, not as a forecast." in section
    assert f"the sum of {len(capacity['gpus_alone_by_site'])} peaks at different times" in section


def test_strategy_table_equals_results_json(page, results):
    table = find_table(page.tabs[0], "Electricity (EUR)")
    assert table.index.tolist() == [views.STRATEGY_LABELS[s] for s in src.contracts.STRATEGIES]
    for strategy, row in results["summary"].items():
        label = views.STRATEGY_LABELS[strategy]
        assert table.at[label, "Total (EUR)"] == pytest.approx(row["total_eur"])
        assert table.at[label, "CO2 (kg CO2e)"] == pytest.approx(row["co2_kg"])
        assert table.at[label, "Energy (kWh)"] == pytest.approx(row["energy_kwh"])
        assert table.at[label, "Missed deadline rule (jobs)"] == row["fallbacks"]


def test_hindsight_is_shown_without_calling_it_a_bound(page, results):
    text = tab_text(page.tabs[0])
    assert views.hindsight_sentence(results["summary"]["ours"]["total_eur"], results["ours_with_hindsight"]["total_eur"]) in text
    assert views.fmt_eur(results["ours_with_hindsight"]["total_eur"]) in text
    assert "pper bound" not in text
    assert "at most" not in text


def test_small_text_under_the_tiles_is_right_about_the_cost(page, results):
    text = tab_text(page.tabs[0])
    assert "not inside it" not in text  # the total cost DOES include the carbon price of the CO2
    assert f"({views.fmt_eur(results['summary']['ours']['carbon_eur'])} of our cost)" in text
    assert "Counted for the jobs that arrive in the week. Some of them run in the days after it." in text
    assert "It then takes the placement that finishes first." in text
    assert "first come, first served" in text
    assert "fastest free cards" not in text
    assert "In this run it misses the deadline rule" in text


def test_new_result_keys_are_shown_when_the_file_has_them(page, results):
    """The keys waiting, seed_steps, levers and move_cost_steps come with the newest scheduler run."""
    keys = [key for key in ("waiting", "seed_steps", "levers", "move_cost_steps") if key in results]
    if not keys:
        pytest.skip("results.json is from a run without the new keys.")
    text = tab_text(page.tabs[0])
    titles = [block.value for block in page.tabs[0].subheader]
    if "waiting" in keys:
        assert views.waiting_sentence(results["waiting"]) in text
    if "seed_steps" in keys:
        assert views.seed_sentence(results["seed_steps"]) in text
        assert views.late_jobs_sentence(results["seed_steps"]) in text
    if "levers" in keys:
        assert "What each part of the router does" in titles
        table = find_table(page.tabs[0], "Missed deadline rule (jobs)")
        assert table.index.tolist() == ["Baseline", *[lever["name"] for lever in results["levers"]], views.OURS_ROW]
        assert table.at["Baseline", "Total (EUR)"] == pytest.approx(results["summary"]["operational"]["total_eur"])
        assert table.at[views.OURS_ROW, "CO2 (kg CO2e)"] == pytest.approx(results["summary"]["ours"]["co2_kg"])
        assert views.lever_sentence(views.lever_table(results["summary"], results["levers"])) in text
    if "move_cost_steps" in keys:
        assert "What if moving a job costs more?" in titles
        moves = views.move_cost_table(results["move_cost_steps"])
        assert views.move_cost_sentence(moves, results["params"]["move_eur"]) in text
        shown = find_table(page.tabs[0], "Jobs moved")
        assert shown["Our router (EUR)"].tolist() == pytest.approx(moves["ours_eur"].tolist())


def test_scaled_tiles_are_the_week_times_the_scale_factor(page, results):
    """The key scale comes with the fleet that has the same cards at every site."""
    if "scale" not in results:
        pytest.skip("results.json is from a run without the key scale.")
    summary, factor = results["summary"], results["scale"]["factor"]
    assert factor == pytest.approx(results["scale"]["real_cluster_gpus"] / results["scale"]["fleet_cards"])
    shown = {metric.label: metric.value for metric in page.metric}
    assert list(shown)[4:] == ["Cost saved in the week, scaled", "CO2 avoided in the week, scaled"]
    eur = (summary["operational"]["total_eur"] - summary["ours"]["total_eur"]) * factor
    kg = (summary["operational"]["co2_kg"] - summary["ours"]["co2_kg"]) * factor
    number, allowed_error = shown_number(shown["Cost saved in the week, scaled"])
    assert number == pytest.approx(eur, abs=allowed_error)
    assert shown["Cost saved in the week, scaled"].endswith(" EUR")
    number, allowed_error = shown_number(shown["CO2 avoided in the week, scaled"])
    if abs(kg) >= 1000:  # tonnes
        assert shown["CO2 avoided in the week, scaled"].endswith(" t CO2e")
        assert number == pytest.approx(kg / 1000, abs=allowed_error)
    else:
        assert shown["CO2 avoided in the week, scaled"].endswith(" kg CO2e")
        assert number == pytest.approx(kg, abs=allowed_error)
    # The estimate is said in normal text, not only in small text.
    assert any(block.value.startswith("This is an estimate. We did not simulate a fleet of this size.") for block in page.tabs[0].info)
    text = tab_text(page.tabs[0])
    assert views.scale_sentence(results["scale"]) in text
    assert "The two GPU numbers above are not scaled." in text


def test_large_owner_table_equals_results_json(page, results):
    if "home_steps" not in results:
        pytest.skip("results.json is from a run without the key home_steps.")
    steps = results["home_steps"]
    table = find_table(page.tabs[0], "Busiest owner site")
    assert len(table) == len(steps)
    assert table["Choice"].tolist() == [step["first_site"] + 1 for step in steps]
    cost = [(step["summary"]["ours"]["total_eur"] / step["summary"]["operational"]["total_eur"] - 1) * 100 for step in steps]
    co2 = [(step["summary"]["ours"]["co2_kg"] / step["summary"]["operational"]["co2_kg"] - 1) * 100 for step in steps]
    assert table["Cost against the baseline (%)"].tolist() == pytest.approx(cost)
    assert table["CO2 against the baseline (%)"].tolist() == pytest.approx(co2)
    marked = [number for number, mark in enumerate(table["Shown on this page"]) if mark]
    assert marked == [results["home_shown"]]
    assert not table["Busiest owner site"].str.endswith("-dc").any()  # city names, not site ids
    # The page shows the run of the marked row: its numbers are the numbers of the summary.
    shown_step = steps[results["home_shown"]]["summary"]
    assert shown_step["ours"]["total_eur"] == pytest.approx(results["summary"]["ours"]["total_eur"])
    assert shown_step["operational"]["co2_kg"] == pytest.approx(results["summary"]["operational"]["co2_kg"])
    text = tab_text(page.tabs[0])
    assert views.home_sentence(views.home_table(steps, results["home_shown"])) in text
    assert f"we tried all {len(steps)} ways to place them" in text
    assert "closest to the mean" in text


def test_fleet_text_and_mix_table_follow_the_fleet_files(page):
    from src.fleet import CARD_GROUP, mix_shares

    fleet = src.contracts.load_fleet()
    sentence = views.fleet_sentence(fleet)
    if sentence is None:
        pytest.skip("The sites of this fleet do not have the same cards.")
    assert sentence in " ".join(block.value for block in page.markdown)  # in the page intro and in the last tab
    assert sentence in tab_text(page.tabs[FACTS])
    facts = page.tabs[FACTS].table[0].value
    n_sites = fleet["site"].nunique()
    assert f"{len(fleet):,} cards: the same {len(fleet) // n_sites} at each of {n_sites} sites" in facts.at["The fleet: cards, servers, ages", "Note"]
    assert facts.at["The fleet: cards, servers, ages", "Status"] == "Assumed"
    assert facts.at["Share of each group of cards in a real cluster", "Status"] == "Real"
    assert facts.at["Which card of today stands for each group", "Status"] == "Assumed"
    assert "The sites differ only in grid and weather." in facts.at["The sites: type, place in a zone", "Note"]
    mix = find_table(page.tabs[FACTS], "Share in the real cluster (%)")
    shares = mix_shares()
    assert mix["Group of cards"].tolist() == shares.index.tolist()
    assert mix["Share in the real cluster (%)"].tolist() == pytest.approx(shares["real_cluster_pct"].tolist())
    assert mix["Share at each of our sites (%)"].tolist() == pytest.approx(shares["our_site_pct"].tolist())
    assert sorted(", ".join(mix["Cards of today in our fleet"]).split(", ")) == sorted(CARD_GROUP)
    # Our share of each group is what the fleet file has at one site.
    one_site = fleet[fleet["site"] == fleet["site"].iloc[0]]
    in_file = one_site["card_type"].map(CARD_GROUP).value_counts(normalize=True) * 100
    assert mix.set_index("Group of cards")["Share at each of our sites (%)"].to_dict() == pytest.approx(in_file.to_dict())


def test_page_has_no_words_of_the_old_fleet(page):
    text = " ".join(tab_text(tab) for tab in page.tabs) + " ".join(block.value for block in page.markdown)
    facts = page.tabs[FACTS].table[0].value
    text = (text + " " + " ".join(facts["Note"]) + " " + " ".join(facts["Source"])).lower()
    for word in ("rigs", "university", "old cards in the north", "few cards"):
        assert word not in text, word


def test_page_says_where_another_strategy_wins(page, results):
    text = " ".join(block.value for block in page.tabs[0].markdown)
    assert "Our router is not the best at everything" in text
    for note in views.honest_notes(views.summary_table(results["summary"])):
        assert note in text


def test_every_screen_says_what_is_assumed(page):
    for tab in page.tabs[:FACTS]:
        assert any(caption.value.startswith("Assumed:") for caption in tab.caption), tab.label
    facts = page.tabs[FACTS].table[0].value
    assert {"Real", "Assumed"} <= set(facts["Status"])
    assert facts.at["The fleet: cards, servers, ages", "Status"] == "Assumed"
    assert facts.at["Day-ahead prices for each 15 minutes", "Status"] == "Real"
    not_modelled = " ".join(block.value for block in page.tabs[FACTS].markdown)
    for word in ("Rebound effect", "Imports", "Network energy", "idle time", "one block", "No language model", "No map",
                 "A queue from the week before", "The cost of waiting"):
        assert word in not_modelled
    assert facts.at["Runtime of each job", "Status"] == "Assumed"
    assert facts.at["Queue of the baseline", "Status"] == "Assumed"
    assert "CC BY 4.0" in facts.at["Job sizes, lengths and arrival times", "Source"]
    assert "cannot wait" not in " ".join(facts["Note"])


def test_carbon_price_is_shown_with_its_date(page, results):
    facts = page.tabs[FACTS].table[0].value
    note = facts.at["Carbon price", "Note"]
    assert f"{results['carbon_price']['eur_t']:,.2f} EUR/t" in note
    assert results["carbon_price"]["date"] in note
    assert (facts.at["Carbon price", "Status"] == "FALLBACK") == bool(results["carbon_price"]["is_fallback"])


def test_no_mock_warning_on_real_data(page, results):
    if results["slots_are_mock"] or results["jobs_are_mock"]:
        pytest.skip("The result files are mock data.")
    assert not any("MOCK" in block.value for block in page.error)


def test_cross_zone_default_day_has_a_change_of_winner(page):
    replay_tab = page.tabs[REPLAY]
    text = " ".join(block.value for block in replay_tab.markdown)
    no_day = any("does not change on any day" in block.value for block in replay_tab.info)
    assert "The cheaper card changes" in text
    assert no_day or "The cheaper card changes 0 times" not in text


def test_job_sentence_uses_the_numbers_of_the_placement_table(page, folder):
    job_id = page.selectbox(key="job_pick").value
    placements = pd.read_parquet(folder / "placements.parquet")
    ours = placements[(placements["job"] == job_id) & (placements["strategy"] == "ours")].iloc[0]
    sentence = page.tabs[JOB].info[0].value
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
    table = find_table(at.tabs[0], "Electricity (EUR)")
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


NEW_KEYS = ("waiting", "seed_steps", "levers", "move_cost_steps", "scale", "sites", "cards_by_type", "home_steps", "home_shown")


def run_on_changed_results(folder, monkeypatch, tmp_path, change) -> AppTest:
    """Copy the result files, let `change` edit the results dict, and run the app on the copy."""
    for name in ROUTER_FILES:
        shutil.copy(folder / name, tmp_path / name)
    changed = json.loads((tmp_path / "results.json").read_text())
    change(changed)
    (tmp_path / "results.json").write_text(json.dumps(changed))
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path)
    return run_app()


def test_page_runs_when_the_new_result_keys_are_missing(folder, monkeypatch, tmp_path):
    def drop_new_keys(changed: dict) -> None:
        for key in NEW_KEYS:
            changed.pop(key, None)

    at = run_on_changed_results(folder, monkeypatch, tmp_path, drop_new_keys)
    assert not at.exception
    assert not at.error
    titles = [block.value for block in at.tabs[0].subheader]
    assert "What each part of the router does" not in titles
    assert "What if moving a job costs more?" not in titles
    assert "The four strategies" in titles
    text = tab_text(at.tabs[0])
    assert "The price of the saving is waiting" not in text
    assert "Scaled to a real cluster" not in text
    assert "Where the large owners sit" not in text
    assert not at.tabs[0].info
    assert len(at.metric) == 4


def test_page_shows_hand_made_new_result_keys(folder, results, monkeypatch, tmp_path):
    def row(total: float, co2: float, fallbacks: int, moved: int = 0) -> dict:
        return {"total_eur": total, "elec_eur": total, "carbon_eur": 0.0, "wear_eur": 0.0, "move_eur": 0.0, "co2_kg": co2,
                "energy_kwh": 1.0, "fallbacks": fallbacks, "moved": moved, "jobs": 10, "not_placed": 0}

    made = {
        "waiting": {"ours": {"median_h": 2.0, "median_flexible_h": 3.5, "share_over_12h": 0.25},
                    "operational": {"median_h": 0.0, "median_flexible_h": 0.5, "share_over_12h": 0.1}},
        "seed_steps": [{"seed": 0, "summary": {"ours": row(80, 60, 5), "operational": row(100, 100, 50)}},
                       {"seed": 1, "summary": {"ours": row(90, 70, 9), "operational": row(100, 100, 30)}}],
        "levers": [{"key": "home_only", "name": "Only wait", "summary": row(90, 99.5, 7)},
                   {"key": "no_wait", "name": "Only move", "summary": row(105, 70, 8)}],
        "move_cost_steps": [{"move_eur": 0.02, "summary": {"ours": row(80, 60, 5, 40), "operational": row(100, 100, 50)}},
                            {"move_eur": 0.5, "summary": {"ours": row(110, 65, 5, 20), "operational": row(100, 100, 50)}}],
    }
    made["scale"] = {"real_cluster_gpus": 1000, "fleet_cards": 40, "factor": 25.0}
    made["home_steps"] = [
        {"first_site": 0, "busiest_home_site": "lulea-dc", "summary": {"ours": row(80, 90, 0), "operational": row(100, 100, 0)}},
        {"first_site": 1, "busiest_home_site": "nowhere-dc", "summary": {"ours": row(85, 70, 0), "operational": row(100, 100, 0)}},
        {"first_site": 2, "busiest_home_site": "frankfurt-dc", "summary": {"ours": row(78, 60, 0), "operational": row(100, 100, 0)}}]
    made["home_shown"] = 1
    at = run_on_changed_results(folder, monkeypatch, tmp_path, lambda changed: changed.update(made))
    assert not at.exception
    text = tab_text(at.tabs[0])
    # Scaled to a real cluster: the saving of the week times 25.
    summary = results["summary"]
    shown = {metric.label: metric.value for metric in at.metric}
    assert len(shown) == 6
    number, allowed_error = shown_number(shown["Cost saved in the week, scaled"])
    assert number == pytest.approx((summary["operational"]["total_eur"] - summary["ours"]["total_eur"]) * 25, abs=allowed_error)
    assert "has 1,000 GPUs (real). That is about 25 times our fleet of 40 cards." in text
    assert "This is an estimate. We did not simulate a fleet of this size." in at.tabs[0].info[0].value
    # Where the large owners sit.
    assert "we tried all 3 ways to place them. The cost falls by 15.0 to 22.0 % (mean 19.0 %)" in text
    assert "and the CO2 falls by 10.0 to 40.0 % (mean 26.7 %). This page shows the choice that is closest to the mean (choice 2)" in text
    homes = find_table(at.tabs[0], "Busiest owner site")
    assert homes["Choice"].tolist() == [1, 2, 3]
    assert homes["Busiest owner site"].tolist()[1] == "nowhere-dc"  # a site that the site table does not know
    assert homes["Busiest owner site"].tolist()[0] != "lulea-dc"    # a city name
    assert [bool(mark) for mark in homes["Shown on this page"]] == [False, True, False]
    assert "starts a median of 3.5 hours after it arrives (baseline: 0.5 hours)" in text
    assert "25 % of all jobs start more than 12 hours after they arrive (baseline: 10 %)" in text
    assert "Over 2 draws the cost falls by 10.0 to 20.0 % and the CO2 falls by 30.0 to 40.0 %. This page shows draw 0." in text
    assert "Over 2 draws our router is late for 5 to 9 jobs and the baseline for 30 to 50 jobs." in text
    levers = find_table(at.tabs[0], "Missed deadline rule (jobs)")
    assert levers.index.tolist()[1:3] == ["Only wait", "Only move"]
    assert levers.loc["Only move", "Total (EUR)"] == 105
    assert views.lever_sentence(views.lever_table(results["summary"], made["levers"])) in text
    moves = find_table(at.tabs[0], "Jobs moved")
    assert moves["Jobs moved"].tolist() == [40, 20]
    assert "it is gone when a move costs about 0.02 to 0.50 EUR" in text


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
