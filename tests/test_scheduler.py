import numpy as np
import pandas as pd
import pytest

from src import scheduler as S
from src.cluster import GPUS_PER_SERVER
from src.forecast import decision_time

FIRST_HOUR = "2026-01-05 00:00"  # a Monday, UTC


def tiny_world(cost, servers=(1,), real_cost=None, publish=False) -> S.World:
    """Return a small world. `cost` is the cost of 1 kWh for each site and hour (EUR). Carbon is 0, PUE is 1.

    real_cost: what happens in the end, if it is not what the planner sees.
    publish=False: the planner knows every hour. publish=True: the prices come one day before, at 16:00 UTC.
    """
    def padded(table):
        table = np.atleast_2d(np.asarray(table, dtype=float))
        return np.concatenate([table, np.repeat(table[:, -1:], S.HORIZON_H, axis=1)], axis=1)

    seen = padded(cost)
    real = seen if real_cost is None else padded(real_cost)
    n_hours = seen.shape[1] - S.HORIZON_H
    hours = pd.date_range(FIRST_HOUR, periods=n_hours, freq="h", tz="UTC")
    all_hours = pd.date_range(FIRST_HOUR, periods=n_hours + S.HORIZON_H, freq="h", tz="UTC")
    known_until = np.full(n_hours, n_hours + S.HORIZON_H - 1)
    if publish:
        known_until = decision_time(all_hours).searchsorted(hours, side="right") - 1
    return S.World(hours=hours, zones=[f"Z{i}" for i in range(len(seen))], servers=np.array(servers),
                   price=1000 * real, ci=np.zeros_like(real), pue=np.ones_like(real), cost=real, seen_cost=seen,
                   known_until=known_until, is_mock=True)


def job_list(world: S.World, rows) -> pd.DataFrame:
    """Return a job table. Each row is (arrival hour, GPUs, expected runtime, hours that the job can wait)."""
    jobs = pd.DataFrame(rows, columns=["arrival_h", "gpus", "runtime_h", "slack_h"])
    jobs["arrival"] = world.hours[jobs["arrival_h"]]
    wait_and_run = jobs["slack_h"] + jobs["runtime_h"] + S.safety_margin(jobs["runtime_h"])
    jobs["deadline"] = jobs["arrival"] + pd.to_timedelta(wait_and_run, unit="h")
    jobs["actual_h"] = jobs["runtime_h"]
    jobs["job_id"], jobs["is_mock"] = np.arange(len(jobs)), True
    return jobs


def hour_of(world: S.World, ts: pd.Series) -> np.ndarray:
    """Return timestamps as hours from the start of the world."""
    return ((ts - world.hours[0]) / pd.Timedelta(hours=1)).to_numpy()


def check_hard_rules(world: S.World, table: pd.DataFrame) -> None:
    """Stop if a run breaks a hard rule: deadline, one server for each unit, no GPU used twice, no move."""
    ran = table[table["status"] == "done"]
    start, end = hour_of(world, ran["start"]).astype(int), hour_of(world, ran["end"]).astype(int)
    arrival, deadline = hour_of(world, ran["arrival"]), hour_of(world, ran["deadline"])
    assert not table["late"].any()
    assert (start >= arrival).all()
    assert (start <= S.latest_safe_start(deadline, ran["runtime_h"].to_numpy())).all()
    assert (end <= deadline).all()
    assert (end - start == ran["actual_h"] + ran["paused_h"]).all()  # one row = one place: the job did not move

    used = np.zeros((len(world.zones), world.servers.max(), GPUS_PER_SERVER, len(world.hours) + S.HORIZON_H), dtype=int)
    site = pd.Index(world.zones).get_indexer(ran["zone"])
    for s, server, gpu, gpus, a, b in zip(site, ran["server"], ran["gpu"], ran["gpus"], start, end):
        assert server < world.servers[s] and gpu + gpus <= GPUS_PER_SERVER
        used[s, server, gpu:gpu + gpus, a:b] += 1
    assert used.max() <= 1  # no GPU has two jobs in the same hour

    last_gpu = ran["gpu"] + ran["gpus"]
    units = ran.assign(last_gpu=last_gpu).groupby("unit").agg(
        zones=("zone", "nunique"), servers=("server", "nunique"), starts=("start", "nunique"),
        first=("gpu", "min"), last=("last_gpu", "max"), gpus=("gpus", "sum"), unit_gpus=("unit_gpus", "first"))
    assert (units[["zones", "servers", "starts"]] == 1).all().all()  # one site, one server, one start hour
    assert (units["last"] - units["first"] == units["gpus"]).all()   # GPUs next to each other, with no gap
    assert (units["gpus"] == units["unit_gpus"]).all() and (units["gpus"] <= GPUS_PER_SERVER).all()


# --- The hard rules ------------------------------------------------------------------------------
def test_the_safety_margin_is_10_percent_and_at_least_one_hour():
    assert list(S.safety_margin([1, 10, 11, 24])) == [1, 1, 2, 3]


def test_latest_safe_start_is_deadline_minus_runtime_minus_margin():
    assert S.latest_safe_start(30, 10) == 19
    assert S.latest_safe_start(30, 24) == 3


def test_a_pause_is_safe_only_if_the_job_still_ends_before_its_deadline():
    assert S.pause_is_safe(expected_end=10, runtime_h=4, deadline=12)      # 10 + 1 hour pause + 1 margin = 12
    assert not S.pause_is_safe(expected_end=10, runtime_h=4, deadline=11)


def test_invented_jobs_are_marked_as_mock_and_have_a_deadline_that_they_can_meet():
    hours = pd.date_range(FIRST_HOUR, periods=120, freq="h", tz="UTC")
    jobs = S.make_jobs(hours, seed=3)
    assert jobs["is_mock"].all() and len(jobs) > 100
    assert jobs["arrival"].min() >= hours[24] and jobs["arrival"].max() < hours[120 - S.HORIZON_H]
    room = (jobs["deadline"] - jobs["arrival"]) / pd.Timedelta(hours=1)
    assert (room >= jobs["runtime_h"] + S.safety_margin(jobs["runtime_h"])).all()
    assert (jobs["actual_h"] <= jobs["runtime_h"] + S.safety_margin(jobs["runtime_h"])).all()  # never longer than the margin


# --- Where and when a unit runs ------------------------------------------------------------------
def test_a_job_waits_for_the_cheap_hours_only_if_its_deadline_allows_it():
    cost = np.ones(40)
    cost[6:8] = 0.1
    world = tiny_world(cost)
    jobs = job_list(world, [(1, 1, 2, 8), (1, 1, 2, 0), (1, 1, 2, 3)])  # much slack, no slack, too little slack
    table, _ = S.simulate(world, jobs, policy=S.one_by_one, can_join=False)
    start = hour_of(world, table["start"])
    assert start[0] == 6           # the cheap hours
    assert start[1] == 1           # must start at once
    assert start[2] <= 1 + 3       # the cheap hours are too late for this job
    check_hard_rules(world, table)


def test_a_unit_goes_to_the_cheaper_site():
    world = tiny_world([np.ones(30), np.full(30, 0.5)], servers=(1, 1))
    table, _ = S.simulate(world, job_list(world, [(0, 4, 3, 0), (0, 1, 3, 0)]))
    assert list(table["zone"]) == ["Z1", "Z1"]


def test_small_jobs_fill_a_server_that_is_on_and_leave_the_empty_server_for_a_large_job():
    world = tiny_world(np.ones(40), servers=(2,))
    jobs = job_list(world, [(0, 2, 8, 0), (1, 1, 2, 0), (1, 1, 2, 0), (2, 8, 4, 0)])
    table, _ = S.simulate(world, jobs)
    assert (table["status"] == "done").all()
    assert table["server"][1] == table["server"][0] and table["server"][2] == table["server"][0]
    assert table["server"][3] != table["server"][0]  # the job with 8 GPUs still finds a whole server
    check_hard_rules(world, table)


def test_small_jobs_take_a_gap_of_two_gpus_and_do_not_wait_for_a_whole_server():
    world = tiny_world(np.ones(40), servers=(1,))
    jobs = job_list(world, [(0, 4, 8, 0), (0, 2, 8, 0), (1, 1, 2, 6), (1, 1, 2, 6)])
    table, _ = S.simulate(world, jobs)
    assert list(hour_of(world, table["start"])[2:]) == [1, 1]  # the gap is free now: no reason to wait
    assert set(table["gpu"][2:]) == {6, 7}
    check_hard_rules(world, table)


def test_each_gpu_of_a_batch_is_free_when_its_own_job_ends():
    world = tiny_world(np.ones(40), servers=(1,))
    jobs = job_list(world, [(0, 1, 1, 0)] + [(0, 1, 6, 0)] * 7 + [(1, 1, 2, 0)])
    table, _ = S.simulate(world, jobs, policy=S.largest_batch)
    assert (table["unit_gpus"][:8] == 8).all()   # one batch on the whole server
    assert table["status"][8] == "done"          # the short job ended: its GPU is free for the next job
    assert table["gpu"][8] == table["gpu"][0] and hour_of(world, table["start"])[8] == 1
    check_hard_rules(world, table)


def test_a_job_with_no_safe_place_is_not_accepted_and_never_late():
    world = tiny_world(np.ones(40), servers=(1,))
    table, _ = S.simulate(world, job_list(world, [(0, 8, 10, 0), (1, 8, 2, 3), (1, 1, 2, 30)]))
    assert list(table["status"]) == ["done", "not accepted", "done"]
    assert hour_of(world, table["start"])[2] >= 10  # this job can wait until the server is free
    assert not table["late"].any()


def test_a_job_with_a_deadline_that_is_too_near_is_not_accepted():
    world = tiny_world(np.ones(40))
    jobs = job_list(world, [(0, 1, 4, 0), (0, 1, 4, 0)])
    jobs.loc[1, "deadline"] = jobs.loc[1, "arrival"] + pd.Timedelta(hours=3)  # 4 hours of work, 3 hours of time
    table, _ = S.simulate(world, jobs)
    assert list(table["status"]) == ["done", "not accepted"]


def test_a_job_that_is_too_large_or_too_long_gives_a_clear_error():
    world = tiny_world(np.ones(40))
    for row in [(0, 9, 4, 0), (0, 1, S.MAX_RUNTIME_H + 1, 0)]:
        with pytest.raises(ValueError):
            S.simulate(world, job_list(world, [row]))


# --- The batch size ------------------------------------------------------------------------------
def test_the_simple_policies_pick_the_expected_size():
    cost = np.array([1.0, 0.8, 0.8, np.nan])
    assert S.BATCH_SIZES[S.cheapest_batch(cost)] == 4   # equal cost: the larger batch
    assert S.BATCH_SIZES[S.largest_batch(cost)] == 4    # 8 is not possible
    assert S.BATCH_SIZES[S.one_by_one(cost)] == 1


def test_jobs_with_slack_form_one_large_batch_in_the_cheap_hours():
    cost = np.ones(40)
    cost[10:12] = 0.1
    world = tiny_world(cost, servers=(2,))
    jobs = job_list(world, [(hour, 1, 2, 12) for hour in (0, 0, 1, 1, 2, 2, 3, 3)])
    table, _ = S.simulate(world, jobs)
    assert (hour_of(world, table["start"]) == 10).all()
    assert table["unit"].nunique() == 1 and (table["unit_gpus"] == 8).all()  # the batch grew while it waited
    check_hard_rules(world, table)


def test_jobs_with_a_tight_deadline_form_small_batches_and_start_at_once():
    cost = np.ones(40)
    cost[10:12] = 0.1
    world = tiny_world(cost, servers=(2,))
    jobs = job_list(world, [(hour, 1, 2, 0) for hour in (0, 0, 1, 1, 2, 2, 3, 3)])
    table, _ = S.simulate(world, jobs)
    assert (table["start"] == table["arrival"]).all()
    assert (table["unit_gpus"] <= 2).all()
    check_hard_rules(world, table)


def test_a_policy_cannot_pick_a_batch_size_that_is_not_possible():
    world = tiny_world(np.ones(40), servers=(1,))
    table, _ = S.simulate(world, job_list(world, [(0, 1, 2, 0)] * 3), policy=lambda cost, facts: 3)  # always asks for 8
    assert (table["status"] == "done").all() and (table["unit_gpus"] <= 3).all()


# --- Pause and move ------------------------------------------------------------------------------
@pytest.mark.parametrize("slack_h, paused_h", [(1, 1), (0, 0)])
def test_a_job_pauses_in_a_very_expensive_hour_only_if_its_deadline_is_safe(slack_h, paused_h):
    cost = np.ones(40)
    cost[2] = 10.0
    world = tiny_world(cost)
    table, hourly = S.simulate(world, job_list(world, [(0, 1, 4, slack_h)]))
    assert table["paused_h"][0] == paused_h and not table["late"][0]
    assert hourly["gpus_working"][2] == 1 - paused_h
    check_hard_rules(world, table)


def test_a_unit_that_waits_moves_when_new_prices_show_a_cheaper_hour():
    cost = np.ones(72)
    cost[22] = 0.5   # known from the start
    cost[27] = 0.1   # 03:00 on the next day: published at 16:00
    world = tiny_world(cost, publish=True)
    jobs = job_list(world, [(10, 1, 1, 20)])
    stays, _ = S.simulate(world, jobs, can_move=False)
    moves, _ = S.simulate(world, jobs)
    assert hour_of(world, stays["start"])[0] == 22
    assert hour_of(world, moves["start"])[0] == 27
    check_hard_rules(world, moves)


# --- Many jobs -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def busy_week():
    """A small cluster with more jobs than it can take in some hours, and prices that come one day before."""
    rng = np.random.default_rng(5)
    seen = rng.uniform(0.05, 0.4, (2, 150))
    world = tiny_world(seen, servers=(3, 2), real_cost=seen * rng.uniform(0.7, 1.3, seen.shape), publish=True)
    return world, S.make_jobs(world.hours, seed=2, small_per_hour=5, large_per_hour=0.6)


@pytest.mark.parametrize("name", list(S.POLICIES))
def test_every_policy_keeps_the_hard_rules(busy_week, name):
    world, jobs = busy_week
    table, hourly = S.simulate(world, jobs, **S.POLICIES[name])
    check_hard_rules(world, table)
    assert (table["status"] == "done").sum() > 100
    assert len(hourly) == len(world.zones) * len(world.hours) and hourly["is_mock"].all()
    if not S.POLICIES[name].get("can_wait", True):
        assert (table["start"].dropna() == table["arrival"][table["start"].notna()]).all()


def test_the_cost_is_the_energy_of_gpus_server_and_start_up_at_the_real_price():
    world = tiny_world(np.full(30, 0.2), real_cost=np.full(30, 0.1))  # the planner sees 0.2, the bill is 0.1
    table, hourly = S.simulate(world, job_list(world, [(0, 1, 3, 0)]))
    kwh = 3 * (S.SERVER_BASE_KW + S.GPU_ACTIVE_KW) + S.UNIT_START_KWH
    assert hourly["kwh"].sum() == pytest.approx(kwh)
    assert hourly["cost_eur"].sum() == pytest.approx(0.1 * kwh)
    assert S.summary(table, hourly)["units"] == 1


def test_the_facts_for_the_model_do_not_use_the_real_future(busy_week):
    world, jobs = busy_week

    class Recorder:
        needs_facts = True

        def __init__(self):
            self.rows = []

        def __call__(self, cost, facts):
            self.rows.append(facts.copy())
            return S.cheapest_batch(cost)

    other = tiny_world(world.seen_cost[:, :len(world.hours)], servers=world.servers,
                       real_cost=3 * world.cost[:, :len(world.hours)], publish=True)
    first, second = Recorder(), Recorder()
    S.simulate(world, jobs, policy=first, pause=False)
    S.simulate(other, jobs, policy=second, pause=False)
    assert len(first.rows) > 100
    np.testing.assert_array_equal(np.array(first.rows), np.array(second.rows))  # a different future, the same facts
    assert np.array(first.rows).shape[1] == len(S.FEATURES)


def test_a_policy_that_needs_facts_cannot_run_with_the_real_future(busy_week):
    world, jobs = busy_week
    policy = S.cheapest_batch
    with pytest.raises(ValueError):
        S.simulate(world, jobs, policy=type("Model", (), {"needs_facts": True, "__call__": policy})(), see_future=True)
