"""Tests of the app (app.py). They run the real page on the real result files in data/ or saved_data/.

The page shows one screen at a time. The buttons at the top choose it (the key "screen").
Our own parts of the page are HTML (src/style.py), so the tests read the HTML text of the page.
"""

import html
import json
import re
import shutil

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.contracts
from src import job_queue, views
from src.fleet import mix_shares

APP = str(src.contracts.ROOT / "app.py")
SCREENS = ["Live", "Savings", "Batching", "Checks", "Fleet", "Timeline", "Replay", "Job", "Data"]
ROUTER_FILES = ("slots.parquet", "jobs.parquet", "placements.parquet", "results.json")
TILE = re.compile(r'<div class="dash-tile-label">(.*?)</div><div class="dash-tile-value">(.*?)<small>(.*?)</small></div>'
                  r'<div class="dash-tile-note[^"]*" title="[^"]*">(.*?)</div>')
BAR = re.compile(r'<span class="dash-bar-label[^"]*" title="[^"]*">(.*?)</span><span class="dash-bar-track">.*?</span>'
                 r'<span class="dash-bar-value">(.*?)</span>')


def run_app(screen: str | None = None, **state) -> AppTest:
    """Run the page on one screen. `state` presses other buttons before the run, for example carbon_step=2."""
    at = AppTest.from_file(APP, default_timeout=180)
    if screen is not None:
        at.session_state["screen"] = screen
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def page_html(at: AppTest) -> str:
    """Return the HTML of our own parts of the page, without the CSS."""
    bodies = " ".join(block.proto.body for block in at.get("html"))
    return re.sub(r"<style.*?</style>", "", bodies, flags=re.DOTALL)


def page_text(at: AppTest) -> str:
    """Return the words of our own parts of the page: no HTML marks, one space between the words."""
    words = re.sub(r"<[^>]+>", " ", page_html(at))
    return " ".join(html.unescape(words).split())


def tiles(at: AppTest) -> dict:
    """Return the number tiles of the page: {label: {"value", "unit", "note"}}."""
    return {html.unescape(label): {"value": value, "unit": unit, "note": html.unescape(note).replace("\xa0", "")}
            for label, value, unit, note in TILE.findall(page_html(at))}


def bar_rows(at: AppTest) -> list[tuple[str, str]]:
    """Return every bar of the page, from top to bottom: (label, the number at its right)."""
    return [(html.unescape(label), html.unescape(value)) for label, value in BAR.findall(page_html(at))]


def control(at: AppTest, key: str):
    """Return the row of buttons with this key."""
    return next(group for group in at.button_group if group.key == key)


def number(text: str) -> float:
    """Read a number that the page shows: '1,421' gives 1421.0."""
    return float(text.replace(",", ""))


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
def pages(folder) -> dict:
    """Every screen as it opens, on the real files. One run of each for all the tests that only read it."""
    st.cache_data.clear()
    return {screen: run_app(screen) for screen in SCREENS}


# --- The page on the real files ----------------------------------------------------------------
@pytest.mark.parametrize("screen", SCREENS)
def test_every_screen_runs_without_an_exception(pages, screen):
    page = pages[screen]
    assert not page.exception
    assert not page.error
    assert control(page, "screen").value == screen
    assert len(page.get("bidi_component")) == (1 if screen == "Live" else 0)  # the film of the live job queue
    assert len(page.get("plotly_chart")) == (1 if screen in ("Timeline", "Replay") else 0)


def test_the_page_opens_on_the_live_job_queue(folder):
    page = run_app()
    assert not page.exception
    assert control(page, "screen").value == "Live"
    assert control(page, "screen").options == SCREENS
    assert len(page.get("bidi_component")) == 1
    assert "Idle-GPU router" in page_text(page)


@pytest.mark.parametrize("screen", SCREENS)
def test_page_has_no_weight_sliders(pages, screen):
    """The cost model gives one cost in EUR for each job. So the page does not ask how important each part is."""
    assert not pages[screen].slider
    assert not pages[screen].sidebar.children


@pytest.mark.parametrize("screen", SCREENS[1:])
def test_every_screen_has_the_layout_of_the_live_job_queue(pages, screen):
    """A bar with buttons, quiet lines of text, and a row of number tiles."""
    page = pages[screen]
    shown = page_html(page)
    assert len(page.button_group) >= 1 or page.selectbox  # the buttons of the top, and the controls of the bar
    assert 'class="dash-quiet"' in shown
    assert 2 <= len(tiles(page)) <= 4
    assert not page.markdown and not page.caption  # no long text: every part comes from src/style.py
    assert not page.get("dataframe") and not page.get("metric")


def test_every_screen_says_what_is_assumed(pages):
    for screen in SCREENS[1:]:
        assert "ssumed" in page_text(pages[screen]), screen  # "Assumed: ..." or "assumed"
    assert "Assumed fleet" in job_queue.page_parts()["js"]  # the film writes its own line


def test_headline_numbers_equal_results_json(pages, results):
    summary = results["summary"]
    shown = tiles(pages["Savings"])
    saved = summary["operational"]["total_eur"] - summary["ours"]["total_eur"]
    avoided = summary["operational"]["co2_kg"] - summary["ours"]["co2_kg"]
    assert number(shown["Cost saved in the week"]["value"]) == pytest.approx(saved, abs=0.5)
    assert number(shown["CO2 avoided (electricity)"]["value"]) == pytest.approx(avoided, abs=0.5)
    # Each number has its unit, and CO2 is never inside EUR.
    assert shown["Cost saved in the week"]["unit"] == "EUR"
    assert shown["CO2 avoided (electricity)"]["unit"] == "kg CO2e"
    assert f"{saved / summary['operational']['total_eur'] * 100:.1f} % less than the baseline" in shown["Cost saved in the week"]["note"]
    assert f"{avoided / summary['operational']['co2_kg'] * 100:.1f} % less than the baseline" in shown["CO2 avoided (electricity)"]["note"]
    late = shown["Missed the deadline rule"]
    assert number(late["value"]) == summary["ours"]["fallbacks"]
    assert late["note"] == f"baseline: {summary['operational']['fallbacks']:,.0f} jobs"


def test_scaled_tile_is_the_week_times_the_scale_factor(pages, results):
    if "scale" not in results:
        pytest.skip("results.json has no scale.")
    summary, scale = results["summary"], results["scale"]
    tile = tiles(pages["Savings"])["Saved at the size of the real cluster"]
    saved = summary["operational"]["total_eur"] - summary["ours"]["total_eur"]
    avoided = summary["operational"]["co2_kg"] - summary["ours"]["co2_kg"]
    assert number(tile["value"]) == pytest.approx(saved * scale["factor"], abs=0.5)
    assert tile["unit"] == "EUR"
    assert f"x {scale['factor']:.1f} = {scale['real_cluster_gpus']:,} GPUs" in tile["note"]
    assert views.fmt_co2_large(avoided * scale["factor"]) in tile["note"]
    assert "estimate" in tile["note"]  # nobody simulated a fleet of that size


def test_strategy_bars_equal_results_json(pages, results):
    summary = results["summary"]
    strategies = [s for s in src.contracts.STRATEGIES if s in summary]
    rows = bar_rows(pages["Savings"])
    assert len(rows) == 4 * len(strategies)  # four panels: cost, CO2, energy, missed deadline rule
    for panel, column in enumerate(["total_eur", "co2_kg", "energy_kwh", "fallbacks"]):
        for place, strategy in enumerate(strategies):
            label, value = rows[panel * len(strategies) + place]
            assert label == views.STRATEGY_LABELS[strategy]
            assert number(value) == pytest.approx(summary[strategy][column], abs=0.5), (column, strategy)


def test_page_says_where_another_strategy_wins(pages, results):
    table = views.summary_table(results["summary"])
    shown = page_text(pages["Savings"])
    for column in ("total_eur", "co2_kg", "energy_kwh", "fallbacks"):
        names = " and ".join(views.STRATEGY_LABELS[s] for s in views.best_strategy(table, column))
        assert f"lowest: {names}" in shown, column


def test_carbon_price_step_swaps_the_numbers(folder, results):
    steps = results.get("carbon_price_steps", [])
    if len(steps) < 2:
        pytest.skip("results.json has no carbon price steps.")
    at = run_app("Savings")
    buttons = control(at, "carbon_step")
    assert len(buttons.options) == len(steps)
    buttons.set_value(len(steps) - 1).run()
    assert not at.exception
    summary = steps[-1]["summary"]
    shown = tiles(at)
    assert number(shown["Cost saved in the week"]["value"]) == pytest.approx(
        summary["operational"]["total_eur"] - summary["ours"]["total_eur"], abs=0.5)
    assert f"{steps[-1]['carbon_price_eur_t']:,.2f}" in page_text(at)
    assert number(bar_rows(at)[0][1]) == pytest.approx(summary["ours"]["total_eur"], abs=0.5)


def test_one_button_of_a_row_is_always_pressed(folder, results):
    if len(results.get("carbon_price_steps", [])) < 2:
        pytest.skip("results.json has no carbon price steps.")
    at = run_app("Savings")
    control(at, "carbon_step").set_value(1).run()
    control(at, "carbon_step").set_value(None).run()  # a click on the pressed button
    assert control(at, "carbon_step").value == 1
    control(at, "screen").set_value("Fleet").run()
    control(at, "screen").set_value("Savings").run()
    assert not at.exception
    assert control(at, "carbon_step").value == 1  # the choice is still there when you come back


def test_checks_screen_equals_results_json(pages, results):
    page = pages["Checks"]
    shown, rows = tiles(page), dict(bar_rows(page))
    summary = results["summary"]
    if "waiting" in results:
        tile = shown["Median wait of a job that can wait"]
        assert tile["value"] == f"{results['waiting']['ours']['median_flexible_h']:.1f}"
        assert f"baseline {results['waiting']['operational']['median_flexible_h']:.1f} h" in tile["note"]
    if results.get("ours_with_hindsight"):
        tile = shown["With perfect knowledge of the prices"]
        assert number(tile["value"]) == pytest.approx(results["ours_with_hindsight"]["total_eur"], abs=0.5)
        assert "bound" not in tile["note"]  # it is a comparison, not a bound
    if results.get("seed_steps"):
        changes = [views.pct_change(s["summary"]["ours"]["total_eur"], s["summary"]["operational"]["total_eur"])
                   for s in results["seed_steps"]]
        tile = shown[f"Cost over {len(changes)} draws of the job classes"]
        assert tile["value"] == f"{min(changes):+.1f} to {max(changes):+.1f}"
    if results.get("levers"):
        change = views.pct_change(summary["ours"]["total_eur"], summary["operational"]["total_eur"])
        assert rows[views.OURS_ROW] == f"{change:+.1f} %"
        assert rows["Baseline"] == "+0.0 %"
        for lever in results["levers"]:
            change = views.pct_change(lever["summary"]["total_eur"], summary["operational"]["total_eur"])
            assert rows[lever["name"]] == f"{change:+.1f} %"
    for step in results.get("move_cost_steps", []):
        change = views.pct_change(step["summary"]["ours"]["total_eur"], step["summary"]["operational"]["total_eur"])
        assert rows[f"{step['move_eur']:.2f} EUR for each move"] == f"{change:+.1f} %"


def test_checks_screen_can_show_the_co2(folder, results):
    at = run_app("Checks", check_measure="CO2")
    assert not at.exception
    summary = results["summary"]
    change = views.pct_change(summary["ours"]["co2_kg"], summary["operational"]["co2_kg"])
    assert f"CO2 of our router {change:+.1f} % against the baseline" in page_text(at)
    if results.get("levers"):
        assert dict(bar_rows(at))[views.OURS_ROW] == f"{change:+.1f} %"


def test_fleet_screen_shows_the_cards_of_every_site(pages, results):
    page = pages["Fleet"]
    shown, text = page_html(page), page_text(page)
    fleet, sites = src.contracts.load_fleet(), src.contracts.load_router_sites()
    strips = re.findall(r'<div class="dash-squares">(.*?)</div>', shown)
    assert len(strips) == len(sites)  # one strip of squares for each site
    for site, strip in zip(sites.itertuples(), strips, strict=True):
        cards = fleet.loc[fleet["site"] == site.site, "card_type"].tolist()
        assert re.findall(r'title="(.*?)"', strip) == cards  # one square for each card, in the order of the fleet file
        assert site.city in text and site.zone in text
    assert number(tiles(page)["GPUs in our fleet (assumed)"]["value"]) == len(fleet)
    same_cards = views.cards_at_each_site(fleet)
    if same_cards:  # the rail shows the cards of one site
        for part in same_cards.split(", "):
            count, card_type = part.split(" ")
            assert f"{card_type} {count}" in text


def test_fleet_screen_shows_the_scale_and_the_gpus_not_bought(pages, results):
    shown = tiles(pages["Fleet"])
    if "scale" in results:
        tile = shown["GPUs in the real cluster of the jobs"]
        assert number(tile["value"]) == results["scale"]["real_cluster_gpus"]
        assert f"x {results['scale']['factor']:.1f} our fleet" in tile["note"]
    capacity = results["capacity"]
    if "gpus_not_bought_pooling_only" in capacity:  # the careful number is the headline, the larger number is in the note
        tile = shown["New GPUs not bought (pooling)"]
        assert number(tile["value"]) == capacity["gpus_not_bought_pooling_only"]
        assert f"{capacity['gpus_not_bought']:,} if the owners run every job at once" == tile["note"]
        made = shown["Manufacturing CO2 of those GPUs"]
        assert f"{made['value']} {made['unit']}" == views.fmt_co2_large(capacity["embodied_kg_avoided_pooling_only"])
    assert "Read them as an illustration, not as a forecast." in page_text(pages["Fleet"])


def test_fleet_site_numbers_follow_the_placement_table(pages, folder, results):
    placements, jobs = pd.read_parquet(folder / "placements.parquet"), pd.read_parquet(folder / "jobs.parquet")
    ours = placements[(placements["strategy"] == "ours") & (placements["site"] != "")]
    home = ours["job"].map(jobs.set_index("job")["home_site"])
    text = page_text(pages["Fleet"])
    for site in src.contracts.load_router_sites().itertuples():
        here = ours["site"] == site.site
        assert f"{site.city} {site.zone} {here.sum():,} jobs · {(here & (home != site.site)).sum():,} moved in" in text
    if "ours" in results.get("busy_share", {}):
        assert f"Cards are busy {results['busy_share']['ours'] * 100:.0f} % of the week" in text


def test_fleet_mix_table_follows_the_fleet_files(pages):
    text = page_text(pages["Fleet"])
    for group, row in mix_shares().iterrows():
        assert f"{group} " in text
        assert f"{row['real_cluster_pct']:.1f} {row['our_site_pct']:.1f}" in text


def test_page_has_no_words_of_the_old_fleet(pages):
    text = " ".join(page_text(page) for page in pages.values()).lower()
    for word in ("gaming rig", "workstation", "office pc"):
        assert word not in text


def test_timeline_follows_the_placement_table(folder):
    placements, jobs = pd.read_parquet(folder / "placements.parquet"), pd.read_parquet(folder / "jobs.parquet")
    sites = src.contracts.load_router_sites()
    at = run_app("Timeline")
    for strategy in src.contracts.STRATEGIES[1:]:
        control(at, "tl_strategy").set_value(strategy).run()
        assert not at.exception, strategy
    site = sites["site"].iloc[-1]
    control(at, "tl_site").set_value(site).run()
    control(at, "tl_colour").set_value("job_class").run()
    control(at, "tl_signal").set_value("ci_g_kwh").run()
    assert not at.exception
    bars = views.card_bars(placements, jobs, src.contracts.STRATEGIES[-1], site)
    shown = tiles(at)
    assert number(shown["Jobs on these cards"]["value"]) == bars["job"].nunique()
    assert number(shown["Moved here from another site"]["value"]) == bars.loc[bars["origin"] != "Job of this site", "job"].nunique()


def test_replay_default_day_has_a_change_of_winner(pages):
    tile = tiles(pages["Replay"])["The cheaper card changes"]
    assert tile["value"] != "0" or "pick another" in tile["note"]
    assert len(pages["Replay"].get("select_slider")) == 1  # the start time, below the chart


def test_replay_works_for_another_job(folder):
    at = run_app("Replay", cz_class="batch_inference", cz_work=4.0)
    assert not at.exception
    assert "4 H100-hours of batch inference on one GPU" in page_text(at)


def test_job_sentence_uses_the_numbers_of_the_placement_table(pages, folder):
    page = pages["Job"]
    job_id = page.selectbox(key="job_pick").value
    placements = pd.read_parquet(folder / "placements.parquet")
    ours = placements[(placements["job"] == job_id) & (placements["strategy"] == "ours")].iloc[0]
    text = page_text(page)
    assert f"Job {job_id} (" in text
    assert "No language model writes it." in text
    if ours["site"] != "":
        assert views.fmt_eur(ours["total_eur"]) in text
        assert tiles(page)[views.STRATEGY_LABELS["ours"]]["value"] == f"{ours['total_eur']:.3f}"


def test_data_screen_shows_what_is_real_and_what_is_assumed(folder, results):
    at = run_app("Data")
    text = page_text(at)
    assert "Alibaba GPU cluster trace 2020" in text
    assert "config/fleet.csv" in text
    carbon = results.get("carbon_price", {})
    if carbon.get("date"):
        assert f"read on {carbon['date']}" in text
        assert ("FALLBACK" in text) == bool(carbon.get("is_fallback"))
    control(at, "data_table").set_value("Model numbers").run()
    assert not at.exception
    for name in results["params"]:
        assert name in page_text(at)
    control(at, "data_table").set_value("Not modelled").run()
    assert "Rebound effect." in page_text(at)
    for name in ("Sites", "Card types", "Fleet"):
        control(at, "data_table").set_value(name).run()
        assert not at.exception, name


def test_no_mock_warning_on_real_data(pages, results):
    if results["slots_are_mock"] or results["jobs_are_mock"]:
        pytest.skip("The result files are mock data.")
    for page in pages.values():
        assert not any("MOCK" in block.value for block in page.error)
    assert tiles(pages["Data"])["Mock data"]["value"] == "no"


# --- Other data situations ---------------------------------------------------------------------
def run_on_changed_results(folder, monkeypatch, tmp_path, change, screen: str) -> AppTest:
    """Copy the result files, let `change` edit the results dict, and run one screen of the app on the copy."""
    for name in ROUTER_FILES:
        shutil.copy(folder / name, tmp_path / name)
    changed = json.loads((tmp_path / "results.json").read_text())
    change(changed)
    (tmp_path / "results.json").write_text(json.dumps(changed))
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path)
    return run_app(screen)


@pytest.mark.parametrize("screen", ["Live", "Savings", "Data"])
def test_mock_data_gets_a_clear_warning(folder, monkeypatch, tmp_path, screen):
    at = run_on_changed_results(folder, monkeypatch, tmp_path, lambda changed: changed.update(slots_are_mock=True), screen)
    assert not at.exception
    assert any("MOCK" in block.value and "prices" in block.value for block in at.error)


NEW_KEYS = ("waiting", "seed_steps", "levers", "move_cost_steps", "scale", "sites", "cards_by_type", "home_steps", "home_shown")


@pytest.mark.parametrize("screen", SCREENS)
def test_page_runs_when_the_new_result_keys_are_missing(folder, monkeypatch, tmp_path, screen):
    def drop_new_keys(changed: dict) -> None:
        for key in NEW_KEYS:
            changed.pop(key, None)

    at = run_on_changed_results(folder, monkeypatch, tmp_path, drop_new_keys, screen)
    assert not at.exception
    assert not at.error
    if screen == "Savings":
        assert "Saved at the size of the real cluster" not in tiles(at)
        assert len(tiles(at)) == 3
    if screen == "Checks":
        shown = page_text(at)
        assert "What each part of the router does" not in shown
        assert "If a move costs more" not in shown
        assert "Where the two large owners sit" not in shown
        assert "If the carbon price is higher" in shown


def hand_made_results() -> dict:
    """New result keys with small round numbers, so that a test can say what the page must show."""
    def row(total: float, co2: float, fallbacks: int, moved: int = 0) -> dict:
        return {"total_eur": total, "elec_eur": total, "carbon_eur": 0.0, "wear_eur": 0.0, "move_eur": 0.0, "co2_kg": co2,
                "energy_kwh": 1.0, "fallbacks": fallbacks, "moved": moved, "jobs": 10, "not_placed": 0}

    return {
        "waiting": {"ours": {"median_h": 2.0, "median_flexible_h": 3.5, "share_over_12h": 0.25},
                    "operational": {"median_h": 0.0, "median_flexible_h": 0.5, "share_over_12h": 0.1}},
        "seed_steps": [{"seed": 0, "summary": {"ours": row(80, 60, 5), "operational": row(100, 100, 50)}},
                       {"seed": 1, "summary": {"ours": row(90, 70, 9), "operational": row(100, 100, 30)}}],
        "levers": [{"key": "home_only", "name": "Only wait", "summary": row(90, 99.5, 7)},
                   {"key": "no_wait", "name": "Only move", "summary": row(105, 70, 8)}],
        "move_cost_steps": [{"move_eur": 0.02, "summary": {"ours": row(80, 60, 5, 40), "operational": row(100, 100, 50)}},
                            {"move_eur": 0.5, "summary": {"ours": row(110, 65, 5, 20), "operational": row(100, 100, 50)}}],
        "scale": {"real_cluster_gpus": 1000, "fleet_cards": 40, "factor": 25.0},
        "home_steps": [
            {"first_site": 0, "busiest_home_site": "lulea-dc", "summary": {"ours": row(80, 90, 0), "operational": row(100, 100, 0)}},
            {"first_site": 1, "busiest_home_site": "nowhere-dc", "summary": {"ours": row(85, 70, 0), "operational": row(100, 100, 0)}},
            {"first_site": 2, "busiest_home_site": "frankfurt-dc", "summary": {"ours": row(78, 60, 0), "operational": row(100, 100, 0)}}],
        "home_shown": 1,
    }


def test_savings_screen_shows_a_hand_made_scale(folder, results, monkeypatch, tmp_path):
    at = run_on_changed_results(folder, monkeypatch, tmp_path, lambda changed: changed.update(hand_made_results()), "Savings")
    assert not at.exception
    summary = results["summary"]
    tile = tiles(at)["Saved at the size of the real cluster"]
    assert number(tile["value"]) == pytest.approx((summary["operational"]["total_eur"] - summary["ours"]["total_eur"]) * 25, abs=0.5)
    assert "x 25.0 = 1,000 GPUs" in tile["note"]


def test_checks_screen_shows_hand_made_result_keys(folder, results, monkeypatch, tmp_path):
    at = run_on_changed_results(folder, monkeypatch, tmp_path, lambda changed: changed.update(hand_made_results()), "Checks")
    assert not at.exception
    shown, rows, text = tiles(at), dict(bar_rows(at)), page_text(at)
    # The waiting.
    assert shown["Median wait of a job that can wait"] == {"value": "3.5", "unit": "h", "note": "baseline 0.5 h · 25 % of all jobs wait over 12 h"}
    # The draws of the job classes: the cost falls by 10 to 20 %, the CO2 by 30 to 40 %.
    assert shown["Cost over 2 draws of the job classes"] == {"value": "-20.0 to -10.0", "unit": "%", "note": "CO2 -40.0 to -30.0 %"}
    assert rows["Draw 0"] == "-20.0 %" and rows["Draw 1"] == "-10.0 %"
    assert "5 late · baseline 50" in text and "9 late · baseline 30" in text
    # Where the large owners sit: three ways, and the page shows the second.
    assert shown["Cost over 3 places of the large owners"] == {"value": "-22.0 to -15.0", "unit": "%", "note": "CO2 -40.0 to -10.0 %"}
    assert rows["2 · nowhere-dc"] == "-15.0 %"  # a site that the site table does not know keeps its id
    assert "1 · lulea-dc" not in rows            # a site that it knows gets its city name
    assert re.search(r'class="dash-bar-label is-strong" title="2 · nowhere-dc"', page_html(at))
    # One lever at a time. A lever that costs more than the baseline gets a plus.
    summary = results["summary"]
    assert rows["Only wait"] == f"{views.pct_change(90, summary['operational']['total_eur']):+.1f} %"
    assert rows["Only move"] == f"{views.pct_change(105, summary['operational']['total_eur']):+.1f} %"
    # The cost of a move: the saving is gone in the second row.
    assert rows["0.02 EUR for each move"] == "-20.0 %" and rows["0.50 EUR for each move"] == "+10.0 %"
    assert "40 moved" in text and "20 moved" in text


def test_no_files_gives_one_clear_message_and_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(src.contracts, "SAVED_DIR", tmp_path / "saved_data")
    at = run_app()
    assert not at.exception
    assert len(at.error) == 1
    assert "python -m src.build_grid --slots" in at.error[0].value
    assert "python -m src.schedule" in at.error[0].value
    assert not at.button_group
    assert not tiles(at)


# --- The batching screen (src/batch_model.py writes batching.json) ---------------------------------
def hand_made_batching() -> dict:
    """A batching.json with small round numbers, so that a test can say what the page must show."""
    def row(total: float, co2: float, wait: float, units: int, batch: float = 1.0) -> dict:
        return {"jobs": 100, "not_accepted": 0, "late": 0, "cost_eur": total, "co2_kg": co2, "total_eur": total,
                "eur_per_gpu_hour": 0.5, "server_hours": 10, "units": units, "mean_batch": batch, "mean_wait_h": wait,
                "paused_h": 0, "vs_first_pct": 0.0}

    return {
        "made_at": "2026-12-05T10:00:00+00:00", "grid_is_mock": False, "jobs_are_mock": True,
        "train": {"first": "2026-10-05T00:00:00+00:00", "last": "2026-11-03T23:00:00+00:00", "days": 30},
        "test": {"first": "2026-11-04T00:00:00+00:00", "last": "2026-12-03T23:00:00+00:00", "days": 30},
        "jobs": 100, "servers": 12, "gpus_per_server": 8, "zones": ["SE-SE3", "DE-LU"], "carbon_eur_per_kg": 0.1,
        "baseline": "At once, no batches", "rule": "Best hour, cheapest batch (ours)",
        "model": "Best hour, the model picks the batch", "hindsight": "The same with a perfect forecast",
        "policies": {"At once, no batches": row(1000, 4000, 0.0, 100),
                     "Best hour, cheapest batch (ours)": row(900, 4200, 3.0, 40, 2.5),
                     "Best hour, the model picks the batch": row(910, 4100, 3.1, 41, 2.4),
                     "The same with a perfect forecast": row(880, 4300, 3.0, 40, 2.5)},
        "batch_sizes": {"Best hour, cheapest batch (ours)": {str(size): 12.5 for size in range(1, 9)}},
        "agreement": {"decisions": 500.0, "rule_pct": 96.0, "model_pct": 95.0},
        "importance": {"cost_8": 50.0, "slack": 30.0, "hour": 20.0},
    }


def run_on_batching(folder, monkeypatch, tmp_path, batching: dict | None) -> AppTest:
    """Run the screen 'Batching' on the real router files and a hand-made batching.json (or none)."""
    for name in ROUTER_FILES:
        shutil.copy(folder / name, tmp_path / name)
    if batching is not None:
        (tmp_path / "batching.json").write_text(json.dumps(batching))
    monkeypatch.setattr(src.contracts, "DATA_DIR", tmp_path)
    monkeypatch.setattr(src.contracts, "SAVED_DIR", tmp_path / "no saved copy")
    return run_app("Batching")


def test_batching_screen_shows_the_numbers_of_batching_json(folder, monkeypatch, tmp_path):
    at = run_on_batching(folder, monkeypatch, tmp_path, hand_made_batching())
    assert not at.exception and not at.error
    shown = tiles(at)
    assert shown["Saved by the batch model"]["value"] == "90"  # the model is the headline: 1,000 - 910
    assert shown["Saved by the batch model"]["note"] == "▼ 9.0 % less than the baseline"
    assert shown["CO2 from electricity"]["value"] == "4.1"
    assert shown["CO2 from electricity"]["note"] == "▲ 2.5 % more than the baseline"  # an honest worse number stays red
    assert shown["The model against the simple rule"]["value"] == "+1.11"
    assert shown["The model against the simple rule"]["note"] == "not cheaper than the rule"
    assert shown["The rule with a perfect forecast"]["value"] == "12.0"
    assert "3.0 points" in shown["The rule with a perfect forecast"]["note"]
    rows = bar_rows(at)
    assert ("At once, one by one (baseline)", "1,000") in rows
    assert ("Best hour, cheapest batch (simple rule)", "900") in rows
    assert ("Best hour, the model picks the batch", "910") in rows
    assert ("cost of a batch of 8", "50 %") in rows
    text = page_text(at)
    assert "do not add this saving to the router's saving" in text
    assert "ssumed" in text


def test_batching_screen_without_a_result_file_says_how_to_make_it(folder, monkeypatch, tmp_path):
    at = run_on_batching(folder, monkeypatch, tmp_path, None)
    assert not at.exception and not at.error
    assert "python -m src.batch_model" in page_text(at)
    assert not tiles(at)


def test_batching_screen_warns_on_mock_grid_data(folder, monkeypatch, tmp_path):
    at = run_on_batching(folder, monkeypatch, tmp_path, {**hand_made_batching(), "grid_is_mock": True})
    assert not at.exception
    assert any("MOCK" in block.value for block in at.error)


def test_batching_tiles_equal_the_real_batching_json(pages):
    path = src.contracts.batching_file()
    if path is None:
        pytest.skip("No batching.json. Run: python -m src.batch_model")
    found = json.loads(path.read_text())
    base, model = found["policies"][found["baseline"]], found["policies"][found["model"]]
    shown = tiles(pages["Batching"])
    assert number(shown["Saved by the batch model"]["value"]) == round(base["total_eur"] - model["total_eur"])
    assert f"{(1 - model['total_eur'] / base['total_eur']) * 100:.1f} %" in shown["Saved by the batch model"]["note"]
