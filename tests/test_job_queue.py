"""Tests of the live job queue (src/job_queue.py): the data that the film of the app plays."""

import json

import numpy as np
import pandas as pd
import pytest

import src.contracts
from src import job_queue
from src.views import STRATEGY_LABELS

COLOURS = {"home": "#257de0", "moved": "#f47230"}
T0 = pd.Timestamp("2026-11-23 00:00", tz="UTC")


@pytest.fixture(scope="module")
def saved():
    """The real result files (data/ or saved_data/), and the film that is made from them."""
    folder = src.contracts.router_folder()
    if folder is None:
        pytest.skip("No result files. Run: python -m src.build_grid --slots  and  python -m src.schedule")
    jobs, placements, slots = (pd.read_parquet(folder / f"{name}.parquet") for name in ("jobs", "placements", "slots"))
    results = json.loads((folder / "results.json").read_text())
    film = job_queue.queue_data(jobs, placements, src.contracts.load_fleet(), src.contracts.load_router_sites(),
                                slots, results, COLOURS)
    return jobs, results, film


def bars_of(film: dict, strategy: dict) -> pd.DataFrame:
    """Return one row for each job and card of a strategy: site, row, start and end in minutes."""
    gpus = np.array(film["jobs"]["gpus"])
    job = np.repeat(np.arange(len(gpus)), gpus)
    start = np.array(strategy["start"], dtype=float)[job]
    return pd.DataFrame({"job": job, "site": np.array(strategy["site"])[job], "row": strategy["rows"], "start": start,
                         "end": start + np.array(strategy["seconds"])[job] / 60})


# --- The film of the real result files ---------------------------------------------------------
def test_every_list_has_one_value_for_each_job(saved):
    jobs, results, film = saved
    assert [strategy["key"] for strategy in film["strategies"]] == [s for s in src.contracts.STRATEGIES if s in results["summary"]]
    assert film["strategies"][film["baseline"]]["key"] == job_queue.BASELINE
    for name, values in film["jobs"].items():
        assert len(values) == len(jobs), name
    for strategy in film["strategies"]:
        for name in ("site", "start", "seconds", "eur", "co2_g"):
            assert len(strategy[name]) == len(jobs), name
        assert len(strategy["rows"]) == jobs["k_gpus"].sum()  # one row for each card of each job
    json.dumps(film, allow_nan=False)  # the browser gets the data as JSON: every value is a plain number, text or list


def test_the_totals_of_the_film_are_the_totals_of_results_json(saved):
    """At its end the film must show the numbers of the tab 'Savings'. The film rounds each job, so allow half a EUR."""
    _, results, film = saved
    home = np.array(film["jobs"]["home"])
    for strategy in film["strategies"]:
        summary = results["summary"][strategy["key"]]
        assert sum(strategy["eur"]) * film["eur_step"] == pytest.approx(summary["total_eur"], abs=0.5)
        assert sum(strategy["co2_g"]) / 1000 == pytest.approx(summary["co2_kg"], abs=0.5)
        assert int((np.array(strategy["site"]) != home).sum()) == summary["moved"]
        assert len(strategy["late"]) == summary["fallbacks"]


def test_the_scale_factor_is_the_one_of_results_json(saved):
    _, results, film = saved
    if "scale" not in results:
        pytest.skip("results.json is from a run without the key scale.")
    assert film["scale"] == {"factor": results["scale"]["factor"], "gpus": results["scale"]["real_cluster_gpus"]}


def test_jobs_arrive_in_order_and_never_start_before_they_arrive(saved):
    _, _, film = saved
    arrive = np.array(film["jobs"]["arrive"])
    assert arrive[0] == 0
    assert (np.diff(arrive) >= 0).all()
    for strategy in film["strategies"]:
        placed = np.array(strategy["site"]) >= 0
        assert (np.array(strategy["start"])[placed] >= arrive[placed]).all(), strategy["key"]
        assert max(np.array(strategy["start"]) + np.array(strategy["seconds"]) / 60) <= film["end_min"]


def test_a_card_never_runs_two_jobs_at_the_same_time(saved):
    """The rows of the film are the cards of the placement table. So two bars in one row must not overlap."""
    _, _, film = saved
    cards_of_site = [sum(count for _, count in lane["groups"]) for lane in film["lanes"]]
    for strategy in film["strategies"]:
        bars = bars_of(film, strategy)
        bars = bars[bars["site"] >= 0].sort_values(["site", "row", "start"])
        assert (bars["row"] < bars["site"].map(lambda site: cards_of_site[site])).all()
        end_of_bar_before = bars.groupby(["site", "row"])["end"].shift()
        assert not (bars["start"] < end_of_bar_before - 1 / 60).any(), strategy["key"]  # the film rounds to whole seconds


def test_the_lanes_are_the_sites_and_the_cards_of_the_fleet(saved):
    jobs, results, film = saved
    assert film["jobs_are_mock"] == bool(jobs["is_mock"].any() or results.get("jobs_are_mock"))
    fleet, sites = src.contracts.load_fleet(), src.contracts.load_router_sites()
    assert [lane["site"] for lane in film["lanes"]] == sites["site"].tolist()
    for lane in film["lanes"]:
        cards = fleet.loc[fleet["site"] == lane["site"], "card_type"]
        assert [name for name, count in lane["groups"] for _ in range(count)] == cards.tolist()
        assert len(lane["price"]) == len(lane["carbon"]) > film["end_min"] / film["slot_min"]


# --- Small hand-made tables ----------------------------------------------------------------------
def small_fleet() -> pd.DataFrame:
    """Two sites. Site a has two H100 and one V100. Site b has one H100."""
    rows = [("a-g1", "a", "H100"), ("a-g2", "a", "H100"), ("a-g3", "a", "V100"), ("b-g1", "b", "H100")]
    return pd.DataFrame(rows, columns=["card", "site", "card_type"])


def small_sites() -> pd.DataFrame:
    return pd.DataFrame({"site": ["a", "b"], "city": ["Aby", "Bro"], "zone": ["ZA", "ZB"]})


def small_jobs() -> pd.DataFrame:
    """Three jobs. They are NOT in the order in which they arrive: the film must sort them."""
    return pd.DataFrame({
        "job": ["late", "first", "second"], "job_class": ["training", "batch_inference", "training"], "k_gpus": [1, 2, 1],
        "submit_ts": [T0 + pd.Timedelta(minutes=30), T0, T0 + pd.Timedelta(minutes=15)], "home_site": ["b", "a", "a"],
        "is_mock": [False, False, False]})


def small_placements(strategies=("ours", "operational")) -> pd.DataFrame:
    """Every strategy runs 'first' on two cards of site a, moves 'second' to site b, and does not place 'late'."""
    rows = []
    for strategy in strategies:
        rows += [
            {"job": "first", "site": "a", "cards": ("a-g2", "a-g1"), "start_ts": T0, "end_ts": T0 + pd.Timedelta(minutes=90),
             "total_eur": 1.23456, "co2_kg": 0.5004, "fallback": False},
            {"job": "second", "site": "b", "cards": ("b-g1",), "start_ts": T0 + pd.Timedelta(minutes=45),
             "end_ts": T0 + pd.Timedelta(minutes=45, seconds=30), "total_eur": 0.5, "co2_kg": 0.1, "fallback": True},
            {"job": "late", "site": "", "cards": (), "start_ts": pd.NaT, "end_ts": pd.NaT,
             "total_eur": np.nan, "co2_kg": np.nan, "fallback": False}]
        for row in rows[-3:]:
            row["strategy"] = strategy
    return pd.DataFrame(rows)


def small_slots() -> pd.DataFrame:
    """Two slots for zone ZA and one slot for zone ZB."""
    return pd.DataFrame({"ts": [T0, T0 + pd.Timedelta(minutes=15), T0], "zone": ["ZA", "ZA", "ZB"],
                         "spot_eur_mwh": [40.4, 41.6, 90.0], "ci_g_kwh": [20.2, 21.0, 500.0], "is_mock": [False, False, False]})


def small_film(**changes) -> dict | None:
    tables = {"jobs": small_jobs(), "placements": small_placements(), "fleet": small_fleet(), "sites": small_sites(),
              "slots": small_slots(), "results": {"scale": {"factor": 2.5, "real_cluster_gpus": 10, "fleet_cards": 4}}}
    tables.update(changes)
    return job_queue.queue_data(colours=COLOURS, **tables)


def test_a_small_film_has_the_numbers_of_its_tables():
    film = small_film()
    assert film["t0"] == T0.isoformat()
    assert film["jobs"] == {"arrive": [0, 15, 30], "gpus": [2, 1, 1], "class": [0, 1, 1], "home": [0, 0, 1]}
    assert film["classes"] == ["batch inference", "training"]
    assert [lane["groups"] for lane in film["lanes"]] == [[["H100", 2], ["V100", 1]], [["H100", 1]]]
    assert [strategy["name"] for strategy in film["strategies"]] == [STRATEGY_LABELS["ours"], STRATEGY_LABELS["operational"]]
    assert film["baseline"] == 1
    ours = film["strategies"][0]
    assert ours["site"] == [0, 1, -1]             # the job 'late' was not placed
    assert ours["start"] == [0, 45, 0]
    assert ours["seconds"] == [5400, 30, 0]
    assert ours["rows"] == [1, 0, 0, 0]           # 'first' on the cards a-g2 and a-g1, 'second' on b-g1, nothing for 'late'
    assert ours["eur"] == [12346, 5000, 0]        # steps of 1/10,000 EUR
    assert ours["co2_g"] == [500, 100, 0]
    assert ours["late"] == [1]
    assert film["end_min"] == 90
    assert film["scale"] == {"factor": 2.5, "gpus": 10}
    assert film["jobs_are_mock"] is False and film["grid_is_mock"] is False


def test_a_slot_with_no_grid_data_is_empty_and_not_invented():
    film = small_film()
    price, carbon = film["lanes"][0]["price"], film["lanes"][0]["carbon"]
    assert len(price) == 90 // 15 + 1
    assert price[:3] == [40, 42, None]
    assert carbon[:3] == [20, 21, None]
    assert film["lanes"][1]["price"][:2] == [90, None]


def test_mock_data_is_marked_in_the_film():
    jobs = small_jobs().assign(is_mock=True)
    assert small_film(jobs=jobs)["jobs_are_mock"] is True
    assert small_film(slots=small_slots().assign(is_mock=True))["grid_is_mock"] is True
    # The flags of results.json count too.
    film = small_film(results={"jobs_are_mock": True, "slots_are_mock": True})
    assert film["jobs_are_mock"] is True and film["grid_is_mock"] is True
    assert film["scale"] is None  # a result file of an older run has no scale


def test_tables_that_do_not_fit_together_give_no_film():
    assert small_film(placements=small_placements(strategies=("ours",))) is None  # no baseline to compare with
    assert small_film(jobs=small_jobs().iloc[:0]) is None                        # no jobs
    unknown_card = small_placements()
    unknown_card.at[1, "cards"] = ("b-g9",)
    assert small_film(placements=unknown_card) is None                           # a card that the fleet does not have
    one_card_short = small_placements()
    one_card_short.at[0, "cards"] = ("a-g1",)
    assert small_film(placements=one_card_short) is None                         # the job needs two cards


def test_card_groups_keeps_the_order_of_the_fleet_file():
    cards = pd.Series(["H100", "H100", "V100", "H100"])
    assert job_queue.card_groups(cards) == [["H100", 2], ["V100", 1], ["H100", 1]]


def test_the_page_parts_are_there():
    parts = job_queue.page_parts()
    assert set(parts) == {"html", "css", "js"}
    assert "export default function" in parts["js"]
    assert "innerHTML" not in parts["js"]  # a name from the data is never read as HTML


# --- Batching ----------------------------------------------------------------------------------------
def hand_made_batching(model_total: float = 980.0, mock: bool = False) -> dict:
    """A batching.json where the model is 2 % cheaper than the policy that picks good hours but never batches."""
    return {"grid_is_mock": mock, "test": {"days": 30}, "model": "M", "rule": "R",
            "policies": {"Best hour, no batches": {"total_eur": 1000.0}, "M": {"total_eur": model_total}, "R": {"total_eur": 990.0}}}


def test_batching_gain_is_the_share_the_batch_model_saved_on_top_of_good_hours():
    assert job_queue.batching_gain(hand_made_batching()) == pytest.approx(0.02)
    assert job_queue.batching_gain({**hand_made_batching(), "model": "not there"}) == pytest.approx(0.01)  # then the rule
    assert job_queue.batching_gain(hand_made_batching(model_total=1100.0)) == 0.0  # never a negative saving
    assert job_queue.batching_gain(hand_made_batching(mock=True)) is None          # mock data is never shown as a saving
    assert job_queue.batching_gain(None) is None


def batch_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Four small jobs on one server of site a with four cards. 'j1' and 'j2' start together on cards next to each
    other, 'j3' starts with them but two rows away, 'j4' starts later. And 'big' needs two cards."""
    fleet = pd.DataFrame({"card": [f"a-g{i}" for i in range(1, 6)], "site": "a", "card_type": "H100"})
    row_of_card = pd.Series(range(5), index=fleet["card"])
    start = [T0, T0, T0, T0 + pd.Timedelta(hours=1), T0]
    rows = pd.DataFrame({"site": "a", "server": "a-s1", "start_ts": start,
                         "cards": [("a-g2",), ("a-g1",), ("a-g4",), ("a-g3",), ("a-g5", "a-g3")],
                         "total_eur": [1.0, 3.0, 2.0, 2.0, 5.0], "co2_kg": [0.4, 0.6, 0.2, 0.2, 1.0]},
                        index=["j1", "j2", "j3", "j4", "big"])
    return rows, np.array([1, 1, 1, 1, 2]), row_of_card


def test_a_batch_is_small_jobs_that_start_together_on_cards_next_to_each_other():
    rows, k_gpus, row_of_card = batch_tables()
    size, last = job_queue.batch_blocks(rows, k_gpus, row_of_card)
    assert size.tolist() == [2, 2, 0, 0, 0]       # j3 is not next to them, j4 starts later, 'big' is not small
    assert last.tolist() == [True, False, False, False, False]  # j1 is on row 1, below j2 on row 0: the last row


def test_the_batch_saving_is_the_gain_spread_over_the_jobs_in_batches():
    rows, k_gpus, row_of_card = batch_tables()
    size, _ = job_queue.batch_blocks(rows, k_gpus, row_of_card)
    eur, co2 = rows["total_eur"].to_numpy(), rows["co2_kg"].to_numpy()
    cut, co2_cut = job_queue.batch_cuts(eur, co2, size, gain=0.1)
    assert cut.sum() == pytest.approx(0.1 * eur.sum())           # 10 % of all 13 EUR, from the two jobs in the batch
    assert cut[2:].tolist() == [0.0, 0.0, 0.0]
    assert cut[1] / cut[0] == pytest.approx(3.0)                 # in proportion to their cost
    assert (co2_cut / co2)[:2] == pytest.approx(cut[:2] / eur[:2])  # the CO2 falls by the same share as the cost
    capped, _ = job_queue.batch_cuts(eur, co2, size, gain=0.9)
    assert (capped <= job_queue.MAX_BATCH_CUT * eur + 1e-12).all()  # a job never saves more than half its cost


def test_with_batching_every_strategy_but_the_baseline_can_batch():
    placements = small_placements()
    placements.loc[placements["job"] == "second", ["site", "cards"]] = ["a", ("a-g3",)]  # 'second' and 'late' are small
    film = small_film(placements=placements, batching=hand_made_batching())
    assert film["batching"] == {"gain": pytest.approx(0.02), "test_days": 30}
    ours, base = film["strategies"]
    assert "batch" not in base
    assert set(ours["batch"]) == {"size", "last", "eur", "co2_g"} and len(ours["batch"]["size"]) == 3
    json.dumps(film, allow_nan=False)
    assert small_film()["batching"] is None and "batch" not in small_film()["strategies"][0]  # no batching.json: no button


def test_the_real_film_batches_with_the_saved_batch_result(saved):
    jobs, results, _ = saved
    path = src.contracts.batching_file()
    if path is None:
        pytest.skip("No batching.json. Run: python -m src.batch_model")
    batching = json.loads(path.read_text())
    folder = src.contracts.router_folder()
    film = job_queue.queue_data(jobs, pd.read_parquet(folder / "placements.parquet"), src.contracts.load_fleet(),
                                src.contracts.load_router_sites(), pd.read_parquet(folder / "slots.parquet"), results, COLOURS, batching)
    gain = job_queue.batching_gain(batching)
    for strategy in film["strategies"]:
        if strategy["key"] == job_queue.BASELINE:
            assert "batch" not in strategy
            continue
        size = np.array(strategy["batch"]["size"])
        assert size.max() <= 8 and (size[size > 0] >= 2).all()       # a batch fits one server and has two jobs or more
        assert (np.array(film["jobs"]["gpus"])[size > 0] == 1).all()  # only small jobs
        saved_eur = sum(strategy["batch"]["eur"]) * film["eur_step"]
        assert 0 < saved_eur <= gain * sum(strategy["eur"]) * film["eur_step"] + 0.5
