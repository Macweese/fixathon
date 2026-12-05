import json

import pandas as pd
import pytest

import src.contracts
from src import job_queue, replay
from src.forecast import MARKET_TZ
from src.style import SITE_COLOURS

COLOURS = SITE_COLOURS["light"]


@pytest.fixture(scope="module")
def saved():
    """The replay in saved_data/ (real grid data, invented jobs), and the queue data that is made from it."""
    placements = pd.read_parquet(src.contracts.SAVED_DIR / "replay.parquet")
    return placements, job_queue.queue_data(placements, src.contracts.load_sites(), COLOURS)


def small_replay(strategies=(replay.REFERENCE, replay.OURS)) -> pd.DataFrame:
    """Three INVENTED jobs on one day. Every strategy puts them in Stockholm, one hour after the other."""
    made_at = pd.Timestamp("2026-11-03 16:00", tz="UTC")
    rows = [{"job_id": job, "made_at": made_at, "strategy": name, "power_kw": 50.0, "duration_h": 4, "zone": "SE-SE3",
             "start_ts": made_at + pd.Timedelta(hours=7 + job), "cost_eur": 10.0, "co2_kg": 5.0, "wear_eur": 1.0,
             "wear_kg_co2e": 0.1, "is_mock": True}
            for job in range(3) for name in strategies]
    return pd.DataFrame(rows)


def test_every_list_has_one_value_for_each_job(saved):
    placements, data = saved
    n_jobs = replay.compared_jobs(placements)["job_id"].nunique()
    assert [router["name"] for router in data["routers"]] == job_queue.ROUTERS
    for name, values in data["jobs"].items():
        assert len(values) == n_jobs, name
    for router in data["routers"]:
        for name in ("site", "start", "row", "cost", "co2", "wear"):
            assert len(router[name]) == n_jobs, name
        assert len(router["rows"]) == len(data["sites"])
    assert data["is_mock"] is False
    json.dumps(data)  # the browser gets the data as JSON: every value must be a plain number, text or list


def test_the_totals_of_the_queue_are_the_totals_of_the_replay(saved):
    """At the end of the film, the queue must show the numbers of the replay page and of the pitch."""
    placements, data = saved
    totals = replay.summary(placements)
    for router in data["routers"]:
        for key, column in (("cost", "cost_eur"), ("co2", "co2_kg"), ("wear", "wear_eur")):
            assert sum(router[key]) == pytest.approx(totals.at[router["name"], column], abs=0.05)
            change = 100 * (sum(router[key]) / sum(data["reference"][key]) - 1)
            assert change == pytest.approx(totals.at[router["name"], column + "_vs_ref_pct"], abs=0.01)


def test_jobs_in_one_row_of_a_site_never_overlap(saved):
    _, data = saved
    for router in data["routers"]:
        board = pd.DataFrame({"site": router["site"], "row": router["row"], "start": router["start"]})
        board["end"] = board["start"] + data["jobs"]["duration"]
        board = board.sort_values(["site", "row", "start"])
        end_of_job_before = board.groupby(["site", "row"])["end"].shift()
        assert not (board["start"] < end_of_job_before).any()
        # The lane of each site is as high as its fullest moment needs.
        assert (board.groupby("site")["row"].max() + 1).to_dict() == {
            site: rows for site, rows in enumerate(router["rows"]) if rows}


def test_a_job_arrives_then_it_is_placed_then_it_starts(saved):
    _, data = saved
    jobs = pd.DataFrame(data["jobs"])
    assert (jobs["arrive"] < jobs["dispatch"]).all()
    assert jobs["dispatch"].is_monotonic_increasing  # the film places the jobs in the order of the replay
    for router in data["routers"]:
        assert (jobs["dispatch"] <= router["start"]).all()
        assert max(router["start"] + jobs["duration"]) <= data["end_h"]


def test_lane_rows_takes_the_first_free_row():
    zones = pd.Series(["A", "A", "A", "B", "A"])
    start = pd.Series([0, 2, 4, 0, 1])
    end = pd.Series([4, 6, 8, 4, 2])
    # Job 1 overlaps job 0. Job 2 starts when job 0 ends, so it fits in row 0. Job 3 is at a different site.
    # Job 4 overlaps job 0 in row 0, and it ends when job 1 starts, so it fits in row 1.
    assert job_queue.lane_rows(zones, start, end) == [0, 1, 0, 0, 1]


def test_the_time_axis_uses_market_time():
    t0 = pd.Timestamp("2026-11-03 16:00", tz="UTC")  # 17:00 in Central European time
    ticks = job_queue.axis_ticks(t0, 30)
    assert ticks[:3] == [[1.0, "18:00", False], [7.0, "Wed 04 Nov", True], [13.0, "06:00", False]]
    assert (t0 + pd.Timedelta(hours=7)).tz_convert(MARKET_TZ).hour == 0


def test_a_small_replay_gives_a_small_queue():
    data = job_queue.queue_data(small_replay(), src.contracts.load_sites(), COLOURS)
    assert data["is_mock"] is True  # the queue must say that the grid data is invented
    assert [router["name"] for router in data["routers"]] == [replay.OURS]
    assert data["jobs"]["arrive"] == [0.0, 0.0, 0.0]
    assert data["routers"][0]["start"] == [7.0, 8.0, 9.0]
    assert data["routers"][0]["row"] == [0, 1, 2]        # the three jobs overlap
    assert data["routers"][0]["rows"] == [3, 0, 0, 0, 0]  # Stockholm is the first site
    assert data["end_h"] == 13.0


def test_no_reference_or_no_router_gives_no_queue():
    sites = src.contracts.load_sites()
    assert job_queue.queue_data(small_replay(strategies=(replay.OURS,)), sites, COLOURS) is None
    assert job_queue.queue_data(small_replay(strategies=(replay.REFERENCE,)), sites, COLOURS) is None


def test_the_page_parts_are_there():
    parts = job_queue.page_parts()
    assert set(parts) == {"html", "css", "js"}
    assert "export default function" in parts["js"]
    assert "innerHTML" not in parts["js"]  # a name from the data is never read as HTML
