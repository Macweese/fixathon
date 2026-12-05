"""Batch scheduler for GPU jobs: how many small jobs to group, and where and when to run each group.

Run:  python -m src.scheduler

Words:
- A small job needs 1 GPU. A large job needs 2, 4 or 8 GPUs.
- A unit is what we place: a batch of 1, 2, 4 or 8 small jobs, or one large job.
- A unit runs at ONE site, on ONE server, on GPUs that are next to each other. It is never split.

WHY BATCHES. Each unit has a start-up: the server loads the program and the data one time for the
whole batch. A batch of 8 pays one start-up. Eight single jobs pay eight. But a batch needs GPUs next
to each other, and all its jobs start in the same hour. So the best batch size changes from hour to hour.

HOW IT WORKS. Each hour, the jobs that arrived are planned (jobs with the same runtime together,
the most urgent first):
1. For each batch size we look for the cheapest safe place: a site, a server and a start hour.
   The start hour can be now, or a later hour that is cheaper and cleaner (`best_place`).
2. A policy picks the batch size (`cheapest_batch`, or the model in src/batch_model.py).
3. The place is reserved at once, for the whole expected runtime plus a safety margin.
   The unit starts at its reserved hour. Nobody can take its GPUs.
4. A batch that did not start yet can grow: a later job joins it if it fits directly next to it.
   So a batch that waits for a cheap hour gets larger while it waits. (It can end with 3, 5, 6 or 7 jobs.)
5. When the prices of the next day are published, each unit that still waits looks again for its
   cheapest place. If a cheap, green hour is there now, the unit moves to it. A unit that runs never moves.

HARD RULES. They do not depend on a forecast or on a model:
1. latest safe start = deadline - expected runtime - safety margin. No unit is planned to start later
   than the latest safe start of its most urgent job. If no such place is free, we do not accept the job.
2. A job that started is never moved. It can pause for an hour, but only if it still ends before
   its deadline and its GPUs are free for one more hour.
3. Each GPU of a batch is free again when its own job ends.

REAL DATA: prices, carbon intensity and temperature.
INVENTED: the jobs (`make_jobs`), the servers and their power (the assumptions below).
"""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.cluster import GPUS_PER_SERVER, new_calendar, release, reserve, server_places
from src.contracts import (
    FORECAST_PATH,
    GRID_PATH,
    check_columns,
    data_folder,
    load_forecast,
    load_grid,
    load_sites,
)
from src.forecast import MARKET_TZ, decision_time
from src.pue import pue
from src.wear import BASE_UTILISATION, GPU_KW

BATCH_SIZES = (1, 2, 4, 8)

# --- Assumptions and settings ------------------------------------------------------------------
SERVER_BASE_KW = 1.6      # ASSUMPTION: a server that is on uses this much, also when only one GPU works
UNIT_START_KWH = 0.3      # ASSUMPTION: energy to start one unit (load the program and the data). A batch pays it one time.
GPU_ACTIVE_KW = GPU_KW - SERVER_BASE_KW / GPUS_PER_SERVER  # so that a full server uses 8 x GPU_KW
CARBON_EUR_PER_KG = 0.10  # SETTING: what 1 kg of CO2 is worth to us. It joins price and carbon in one number.
SAFETY_SHARE = 0.10       # SETTING: the safety margin is 10 % of the expected runtime, and at least 1 hour
MAX_RUNTIME_H = 24        # no job is longer than this
MAX_SLACK_H = 24          # no job can wait longer than this
HORIZON_H = MAX_SLACK_H + MAX_RUNTIME_H + 4  # how many hours the planner looks ahead
UNKNOWN_COST = 1e6        # EUR/kWh for an hour with no data: so high that we plan nothing there
PAUSE_FACTOR = 1 + SERVER_BASE_KW / GPU_ACTIVE_KW  # pause only if this hour costs so many times the later hour
MAX_TESTS = 8             # SETTING: how many places `best_place` tests after it found the first free place
WORKING, PAUSED = 2, 1    # what a GPU does in an hour (0 = nothing)

# --- The INVENTED workload. Change these numbers to test a different customer. -------------------
SMALL_PER_HOUR = 45       # mean number of small jobs that arrive in one hour
LARGE_PER_HOUR = 3
DAY_FACTOR, NIGHT_FACTOR = 1.5, 0.5  # more jobs arrive from 08:00 to 20:00 local time
SMALL_RUNTIME_H = [1, 2, 3, 4, 6, 8, 12]
SMALL_SLACK_H = [0, 2, 4, 8, 12, 24]  # how many hours a job can wait
LARGE_GPUS = [2, 4, 8]
LARGE_RUNTIME_H = [4, 8, 12, 24]
LARGE_SLACK_H = [0, 4, 12, 24]
RUNS_SHORTEST, RUNS_LONGEST = 0.6, 1.1  # the real runtime is between 60 % and 110 % of the expected runtime

# What the model sees at each decision (see `batch_facts`). One value for each batch size 1, 2, 4, 8:
FEATURES = (
    [f"cost_{k}" for k in BATCH_SIZES]      # cost for each GPU-hour, divided by the cost of the cheapest batch size
    + [f"wait_{k}" for k in BATCH_SIZES]    # hours until the batch would start
    + [f"extra_{k}" for k in BATCH_SIZES]   # share of the cost that is not GPU power: server base power and start-up
    + ["slack",          # hours that the most urgent job can wait
       "to_plan",        # small jobs that arrived this hour and have no place yet
       "arrivals_4h",    # small jobs that we expect in the next 4 hours
       "free_share",     # share of all GPUs that are free now
       "cheap_now",      # cost of this hour / mean cost of the next 24 hours, at the cheapest site
       "hours_known",    # for how many hours the prices are published
       "hour", "weekday"]
)


# --- The hard rules ------------------------------------------------------------------------------
def safety_margin(runtime_h):
    """Return the hours that we keep free before the deadline, for a job with this expected runtime."""
    return np.maximum(1, np.ceil(SAFETY_SHARE * np.asarray(runtime_h))).astype(int)


def latest_safe_start(deadline, runtime_h):
    """Return the last hour at which a job can start and still end before its deadline, with the margin."""
    return deadline - runtime_h - safety_margin(runtime_h)


def pause_is_safe(expected_end, runtime_h, deadline):
    """Return True if a job can pause for one hour and still end before its deadline, with the margin."""
    return expected_end + 1 + safety_margin(runtime_h) <= deadline


# --- The invented jobs ---------------------------------------------------------------------------
def make_jobs(hours: pd.DatetimeIndex, seed: int = 0, small_per_hour: float = SMALL_PER_HOUR,
              large_per_hour: float = LARGE_PER_HOUR) -> pd.DataFrame:
    """Return an INVENTED list of GPU jobs for the hours of a period. Every row has is_mock = True.

    The first day gets no jobs: the planner needs one known day for its simple forecast.
    The last HORIZON_H hours get no new jobs, so that every job can end inside the period.
    """
    rng = np.random.default_rng(seed)
    open_hours = hours[24:max(len(hours) - HORIZON_H, 24)]
    local_hour = open_hours.tz_convert(MARKET_TZ).hour
    factor = np.where((local_hour >= 8) & (local_hour < 20), DAY_FACTOR, NIGHT_FACTOR)
    parts = []
    for per_hour, gpus, runtimes, slacks in [(small_per_hour, [1], SMALL_RUNTIME_H, SMALL_SLACK_H),
                                             (large_per_hour, LARGE_GPUS, LARGE_RUNTIME_H, LARGE_SLACK_H)]:
        arrival = np.repeat(np.arange(len(open_hours)), rng.poisson(per_hour * factor))
        runtime = rng.choice(runtimes, len(arrival))
        parts.append(pd.DataFrame({
            "arrival": open_hours[arrival],
            "gpus": rng.choice(gpus, len(arrival)),
            "runtime_h": runtime,                                    # what the customer expects
            "actual_h": np.maximum(1, np.ceil(runtime * rng.uniform(RUNS_SHORTEST, RUNS_LONGEST, len(arrival)))).astype(int),
            "slack_h": rng.choice(slacks, len(arrival)),
        }))
    jobs = pd.concat(parts).sort_values("arrival", kind="stable").reset_index(drop=True)
    wait_and_run = jobs["slack_h"] + jobs["runtime_h"] + safety_margin(jobs["runtime_h"])
    jobs["deadline"] = jobs["arrival"] + pd.to_timedelta(wait_and_run, unit="h")
    jobs.insert(0, "job_id", np.arange(len(jobs)))
    jobs["is_mock"] = True
    return jobs.drop(columns="slack_h")


# --- The sites and the grid ----------------------------------------------------------------------
@dataclass
class World:
    """The sites and the grid for one period. Each table is [site, hour], with HORIZON_H extra hours at the end."""

    hours: pd.DatetimeIndex  # the hours of the period, UTC
    zones: list
    servers: np.ndarray      # number of servers at each site
    price: np.ndarray        # REAL day-ahead price, EUR/MWh
    ci: np.ndarray           # REAL carbon intensity, g CO2e/kWh
    pue: np.ndarray          # PUE from the real temperature (the PUE model is an assumption)
    cost: np.ndarray         # real cost of 1 kWh of IT load, price and carbon together, EUR
    seen_cost: np.ndarray    # the same as the planner knows it one day before: real price, FORECAST carbon
    known_until: np.ndarray  # for each hour: the last hour for which the prices are published at that time
    is_mock: bool
    carbon_eur_per_kg: float = CARBON_EUR_PER_KG


def cost_per_kwh(price, ci, site_pue, carbon_eur_per_kg: float = CARBON_EUR_PER_KG):
    """Return the cost in EUR of 1 kWh of IT load: electricity price plus carbon, with the cooling."""
    return site_pue * (price + carbon_eur_per_kg * ci) / 1000  # EUR/MWh and g/kWh -> per kWh


def build_world(grid: pd.DataFrame, forecast: pd.DataFrame, sites: pd.DataFrame, start=None, end=None,
                carbon_eur_per_kg: float = CARBON_EUR_PER_KG) -> World:
    """Make the tables for the hours of the forecast table from `start` up to `end` (the default is all hours)."""
    check_columns(forecast, ["temp_c"], "forecast table (make it with `python -m src.forecast`)")
    hours = pd.date_range(forecast["ts"].min(), forecast["ts"].max(), freq="h")
    if start is not None:
        hours = hours[hours >= start]
    if end is not None:
        hours = hours[hours < end]
    all_hours = pd.date_range(hours[0], periods=len(hours) + HORIZON_H, freq="h")
    zones = list(sites["zone"])

    def table(frame, column):
        wide = frame.pivot(index="ts", columns="zone", values=column)
        return wide.reindex(index=all_hours, columns=zones).to_numpy(float).T

    base_pue = sites["base_pue"].to_numpy(float)[:, None]
    real_pue = pue(base_pue, np.nan_to_num(table(grid, "temp_c"), nan=-99.0))  # no temperature: base PUE
    seen_pue = pue(base_pue, np.nan_to_num(table(forecast, "temp_c"), nan=-99.0))
    price, ci = table(grid, "price_eur_mwh"), table(grid, "ci_g_kwh")
    free_kw = sites["capacity_kw"].to_numpy(float) * (1 - BASE_UTILISATION)  # other customers use the rest
    return World(
        hours=hours, zones=zones, servers=(free_kw / (GPUS_PER_SERVER * GPU_KW)).astype(int),
        price=price, ci=ci, pue=real_pue, cost=cost_per_kwh(price, ci, real_pue, carbon_eur_per_kg),
        seen_cost=cost_per_kwh(table(forecast, "price_eur_mwh"), table(forecast, "ci_g_kwh"), seen_pue, carbon_eur_per_kg),
        # An hour is known when its plan was made (the prices are published at the decision time).
        known_until=decision_time(all_hours).searchsorted(hours, side="right") - 1,
        is_mock=bool(grid["is_mock"].any() or forecast["is_mock"].any()), carbon_eur_per_kg=carbon_eur_per_kg,
    )


def what_we_know(world: World, t: int, see_future: bool = False) -> np.ndarray:
    """Return the cost [site, hour] that the planner expects for the next HORIZON_H hours, from hour `t`.

    Up to `known_until` we have the published prices and the carbon forecast. For later hours we use the
    simple rule: the same as at this hour on the last known day. `see_future=True` returns the real values.
    """
    ahead = t + np.arange(HORIZON_H)
    if see_future:
        return np.nan_to_num(world.cost[:, ahead], nan=UNKNOWN_COST)
    days_back = np.ceil(np.clip(ahead - world.known_until[t], 0, None) / 24).astype(int)
    source = ahead - 24 * days_back
    costs = np.where(source >= 0, world.seen_cost[:, np.clip(source, 0, None)], np.nan)
    return np.nan_to_num(costs, nan=UNKNOWN_COST)


def run_costs(costs: np.ndarray) -> np.ndarray:
    """Return cost[site, r, s]: the sum of the hourly cost for a run of r hours that starts s hours from now."""
    total = np.concatenate([np.zeros((len(costs), 1)), costs.cumsum(axis=1)], axis=1)
    length, first = np.arange(MAX_RUNTIME_H + 1)[:, None], np.arange(MAX_SLACK_H + 1)[None, :]
    return total[:, first + length] - total[:, first]


def arrival_rate(counts: np.ndarray) -> np.ndarray:
    """Return, for each hour, the mean number of arrivals at the same hour of the day in the 7 days before.

    This is a simple forecast of the traffic. It reads only hours that are at least 24 hours old.
    """
    padded = np.concatenate([np.full(7 * 24, np.nan), counts.astype(float)])
    past = np.stack([padded[(7 - days) * 24:(7 - days) * 24 + len(counts)] for days in range(1, 8)])
    known = ~np.isnan(past)
    return np.nansum(past, axis=0) / np.maximum(known.sum(axis=0), 1)


# --- The decision --------------------------------------------------------------------------------
def best_place(busy: np.ndarray, free_gpus: np.ndarray, t: int, costs: np.ndarray, window: np.ndarray,
               runtimes: np.ndarray, reserve_h: int, slack: int, joiners: np.ndarray, batches: dict | None = None,
               start_kwh: float = UNIT_START_KWH):
    """Find the cheapest safe place for one unit: a site, a server, the first GPU and a start hour.

    runtimes     expected runtime for each GPU of the unit
    reserve_h    hours that we reserve: the longest runtime plus its safety margin
    slack        the unit can start now or up to `slack` hours later (its latest safe start)
    joiners[s]   small jobs that we expect to arrive before a start s hours from now
    batches      the batches of small jobs that did not start yet (see `simulate`). None: the unit cannot join one.

    cost = GPU power x (price and carbon of the run hours)
         + base power of the server, for the hours in which no other job keeps it on
         + the start-up of the unit (nothing, if it joins a batch)
    We test the sites and start hours from the cheapest to the most expensive GPU cost. We stop when
    no later place can be cheaper, or after MAX_TESTS tests.

    Best-Fit at the site: the server where the unit adds the least cost. That is a server that is on
    anyway, or a batch that it can join. If two servers are equal: the server with the fewest free GPUs.
    So small units fill the gaps of busy servers, and the empty servers stay free for large jobs.

    Return (cost in EUR, site, server, first_gpu, start hour, batch that it joins or -1), or None.
    """
    size, longest = len(runtimes), int(runtimes.max())
    energy = GPU_ACTIVE_KW * window[:, runtimes, :slack + 1].sum(axis=1)                 # [site, start]
    energy = np.where(free_gpus[:, t:t + slack + 1] >= size, energy, np.inf)             # a full site is no place
    best, tests = None, 0
    for place in np.argsort(energy, axis=None, kind="stable"):
        site, wait = divmod(int(place), slack + 1)
        if energy[site, wait] == np.inf or (best is not None and (energy[site, wait] >= best[0] or tests >= MAX_TESTS)):
            break
        tests += 1
        here = None if batches is None else batches["at"][site, :, t + wait]            # the batch that starts here, or -1
        first, end = (None, None) if here is None else (batches["first"][here], batches["end"][here])
        ok, first_gpu, joins, server_on, free = server_places(busy[site], t + wait, reserve_h, longest, size, first, end)
        if not ok.any():
            continue
        # Jobs that arrive before the start can share the server and the start-up with a batch.
        share = size / min(GPUS_PER_SERVER, size + joiners[wait])
        base = SERVER_BASE_KW * (~server_on @ costs[site, wait:wait + longest]) * share
        start_up = np.where(joins, 0.0, start_kwh * costs[site, wait] * (share if batches is not None else 1.0))
        added = np.where(ok, base + start_up, np.inf)
        server = int((added + 1e-9 * free).argmin())
        if best is None or energy[site, wait] + added[server] < best[0]:
            joined = int(here[server]) if joins[server] else -1
            best = (energy[site, wait] + added[server], site, server, int(first_gpu[server]), t + wait, joined)
    return best


def cheapest_batch(cost: np.ndarray, facts=None) -> int:
    """OUR RULE: take the batch size with the lowest cost for each GPU-hour. Return its place in BATCH_SIZES.

    `cost[i]` is for the batch size BATCH_SIZES[i]. An empty value (NaN) means that the size is not possible.
    If two sizes cost the same, the larger batch wins.
    """
    return int(np.flatnonzero(cost <= np.nanmin(cost) + 1e-12)[-1])


def one_by_one(cost: np.ndarray, facts=None) -> int:
    """REFERENCE: never group. Every small job is its own unit."""
    return 0


def largest_batch(cost: np.ndarray, facts=None) -> int:
    """REFERENCE: always the largest batch that is possible (8, if 8 jobs wait and a place for 8 is free)."""
    return int(np.flatnonzero(~np.isnan(cost))[-1])


def batch_facts(options: list, slack: int, to_plan: int, arrivals_4h: float, free_share: float, cheap_now: float,
                hours_known: int, hour: int, weekday: int, t: int) -> np.ndarray:
    """Return the numbers that the model sees for one decision, in the order of FEATURES.

    `options[i]` is for the batch size BATCH_SIZES[i]: (cost, cost that is not GPU power, start hour, GPU-hours),
    or None if the size is not possible. Every number is known at the time of the decision.
    """
    cost, wait, extra = (np.full(len(BATCH_SIZES), np.nan) for _ in range(3))
    for i, option in enumerate(options):
        if option is not None:
            cost[i], wait[i], extra[i] = option[0] / option[3], option[2] - t, option[1] / max(option[0], 1e-9)
    cost = cost / max(np.nanmin(cost), 1e-9)
    return np.concatenate([cost, wait, extra, [slack, to_plan, arrivals_4h, free_share, cheap_now, hours_known, hour, weekday]])


# --- The hourly loop -----------------------------------------------------------------------------
def simulate(world: World, jobs: pd.DataFrame, policy=cheapest_batch, see_future: bool = False, can_wait: bool = True,
             can_join: bool = True, can_move: bool = True, pause: bool = True, log: list | None = None,
             start_kwh: float = UNIT_START_KWH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the scheduler hour by hour. Return (one row for each job, one row for each site and hour).

    policy(cost, facts) picks the batch size: its place in BATCH_SIZES.
    see_future=True gives the planner the real future values. Nobody has them: it shows the best possible result.
    can_wait=False: every unit starts in the hour in which its jobs arrive (a reference).
    can_join=False: a job never joins a batch that waits (a reference).
    can_move=False: a unit that waits keeps its place when new prices are published (a reference).
    log: if it is a list, we add (facts, batch size that the planner with the real future picks) for each decision.
    start_kwh: the start-up energy of one unit. Change it to test this assumption.
    """
    n_sites, n_hours = len(world.zones), len(world.hours)
    n_gpus = world.servers.sum() * GPUS_PER_SERVER
    busy = new_calendar(world.servers, n_hours + HORIZON_H)
    no_data = np.nonzero(np.isnan(world.cost) | np.isnan(world.seen_cost))
    busy[no_data[0], :, :, no_data[1]] = True  # an hour with no data: we do not run anything there
    free_gpus = (~busy).sum(axis=(1, 2))        # [site, hour]: GPUs that nobody has reserved
    power = np.zeros(busy.shape, dtype=np.int8)

    # One value for each job. Times are hours from the start of the period.
    n = len(jobs)
    arrival = world.hours.get_indexer(jobs["arrival"])
    if (arrival < 0).any():
        raise ValueError("A job arrives outside the hours of the period.")
    deadline = arrival + ((jobs["deadline"] - jobs["arrival"]) / pd.Timedelta(hours=1)).to_numpy(int)
    size, runtime, actual = (jobs[c].to_numpy(int) for c in ["gpus", "runtime_h", "actual_h"])
    if n and (size.max() > GPUS_PER_SERVER or runtime.max() > MAX_RUNTIME_H or min(size.min(), runtime.min()) < 1):
        raise ValueError(f"A job needs 1 to {GPUS_PER_SERVER} GPUs and runs 1 to {MAX_RUNTIME_H} hours.")
    need = runtime + safety_margin(runtime)     # hours that we reserve
    last_start = latest_safe_start(deadline, runtime)
    place = np.full((n, 3), -1)                 # site, server and first GPU where the job runs
    start, end, unit, unit_gpus = (np.full(n, -1) for _ in range(4))
    paused = np.zeros(n, dtype=int)

    by_arrival = np.lexsort((last_start, runtime, arrival))  # for each hour: the same runtime together, urgent first
    first_of_hour = np.searchsorted(arrival[by_arrival], np.arange(n_hours + 1))
    rate = arrival_rate(np.bincount(arrival[size == 1], minlength=n_hours + HORIZON_H))
    arrivals_until = np.concatenate([[0.0], rate.cumsum()])  # expected small jobs before each hour
    local = world.hours.tz_convert(MARKET_TZ)
    hour_of_day, weekday = local.hour.to_numpy(), local.day_of_week.to_numpy()
    wants_facts = log is not None or getattr(policy, "needs_facts", False)
    if wants_facts and see_future and log is None:
        raise ValueError("A policy that needs facts cannot see the future.")
    ending = {}  # hour -> jobs that end at this hour
    n_units = 0
    unit_starts = np.zeros((n_sites, n_hours + HORIZON_H), dtype=int)  # start-ups for each site and hour
    # The batches of small jobs. "at" says which batch starts on a server in an hour (-1 = none).
    # "first" and "end" are its GPUs. The last value of "first" and "end" is for "no batch".
    batches = {"at": np.full((n_sites, busy.shape[1], n_hours + HORIZON_H), -1, dtype=np.int32),
               "first": np.full(n + 1, -1), "end": np.full(n + 1, -1)}

    def put(j, site, server, gpu, begin, number):
        """Reserve the GPUs of one job from the hour `begin`, for its expected runtime and its safety margin."""
        reserve(busy, site, server, gpu, size[j], begin, begin + need[j])
        free_gpus[site, begin:begin + need[j]] -= size[j]
        place[j], start[j], end[j], unit[j] = (site, server, gpu), begin, begin + actual[j], number
        power[site, server, gpu:gpu + size[j], begin:end[j]] = WORKING
        ending.setdefault(end[j], []).append(j)

    def book(ids, site, server, first_gpu, begin, joined=-1, number=-1):
        """Reserve the place for the jobs `ids` as one unit: GPUs next to each other on one server.

        joined: the batch that the jobs join (-1 = none). number: the number of the unit, if it had a place before.
        """
        nonlocal n_units
        if joined >= 0:
            number = joined
        elif number < 0:
            number, n_units = n_units, n_units + 1
        gpu = first_gpu
        for j in ids[np.argsort(-runtime[ids], kind="stable")]:  # the longest job first: short jobs free GPUs side by side
            put(j, site, server, gpu, begin, number)
            gpu += size[j]
        if joined >= 0:  # the batch grows to the left or to the right
            batches["first"][joined] = min(batches["first"][joined], first_gpu)
            batches["end"][joined] = max(batches["end"][joined], gpu)
            return
        unit_starts[site, begin] += 1
        if size[ids[0]] == 1:
            batches["at"][site, server, begin], batches["first"][number], batches["end"][number] = number, first_gpu, gpu

    def unbook(ids):
        """Give back the place of the unit with the jobs `ids`. Only for a unit that did not start yet."""
        (site, server, _), begin = place[ids[0]], start[ids[0]]
        for j in ids:
            release(busy, site, server, place[j, 2], size[j], begin, begin + need[j])
            free_gpus[site, begin:begin + need[j]] += size[j]
            power[site, server, place[j, 2]:place[j, 2] + size[j], begin:end[j]] = 0
            ending[end[j]].remove(j)
        unit_starts[site, begin] -= 1
        if size[ids[0]] == 1:
            batches["at"][site, server, begin] = -1

    used = "real" if see_future else "seen"  # the costs that the policy decides with

    def cheapest(ids, name=used):
        """Return the best place for the jobs `ids` as one unit, in the hour `t`, with the costs `name`.

        It reads `t`, `costs`, `windows` and `joiners`: the loop below sets them new in each hour.
        """
        slack = min(last_start[ids].min() - t, MAX_SLACK_H) if can_wait else 0  # we plan at most MAX_SLACK_H ahead
        if last_start[ids].min() < t:
            return None  # the deadline is too near, also for a start now
        runtimes = np.repeat(runtime[ids], size[ids])
        join = batches if can_join and size[ids[0]] == 1 else None
        return best_place(busy, free_gpus, t, costs[name], windows[name], runtimes, need[ids].max(), slack,
                          joiners, join, start_kwh)

    for t in range(n_hours):
        # 1. Jobs that end now give back their GPUs. Each GPU of a batch is free when its own job ends.
        for j in ending.pop(t, ()):
            if end[j] == t:  # a job that paused ends later: it is in a later list too
                reserved_end = start[j] + need[j] + paused[j]
                release(busy, *place[j], size[j], t, reserved_end)
                free_gpus[place[j, 0], t:reserved_end] += size[j]

        # What the planner knows this hour, and (for the teacher only) the real future.
        costs = {"seen": what_we_know(world, t)} if log is not None or not see_future else {}
        if log is not None or see_future:
            costs["real"] = what_we_know(world, t, see_future=True)

        # 2. Pause a running job for this hour if the hour is very expensive. It stays on its GPUs.
        ids = np.flatnonzero((start >= 0) & (start < t) & (end > t)) if pause else []
        if len(ids):
            expected_end = start[ids] + runtime[ids] + paused[ids]
            at, hours_to_end = place[ids, 0], np.clip(expected_end - t, 0, HORIZON_H - 1)
            spike = (expected_end > t) & (costs[used][at, 0] > PAUSE_FACTOR * costs[used][at, hours_to_end])
            for j in ids[spike & pause_is_safe(expected_end, runtime[ids], deadline[ids])]:
                (site, server, gpu), extra_hour = place[j], start[j] + need[j] + paused[j]
                gpus = slice(gpu, gpu + size[j])
                if busy[site, server, gpus, extra_hour].any():
                    continue  # another job has reserved that hour: no pause
                busy[site, server, gpus, extra_hour] = True
                free_gpus[site, extra_hour] -= size[j]
                power[site, server, gpus, t], power[site, server, gpus, end[j]] = PAUSED, WORKING
                paused[j] += 1
                end[j] += 1
                ending.setdefault(end[j], []).append(j)

        new = by_arrival[first_of_hour[t]:first_of_hour[t + 1]]
        new_prices = can_wait and can_move and t > 0 and world.known_until[t] > world.known_until[t - 1]
        if not len(new) and not new_prices:
            continue
        windows = {name: run_costs(hourly) for name, hourly in costs.items()}
        joiners = arrivals_until[t + 1:t + MAX_SLACK_H + 2] - arrivals_until[t + 1]
        if wants_facts:
            next_day = costs["seen"][:, :24].min(axis=0)  # the cheapest site in each of the next 24 hours
            cheap_now = next_day[0] / max(next_day.mean(), 1e-9)

        # 3. New prices are published: each unit that still waits looks again for its cheapest place.
        #    A unit that runs never moves. A unit that finds no new place keeps its old place: it is never lost.
        waiting = np.flatnonzero(start > t) if new_prices else []
        for number in np.unique(unit[waiting]):
            ids = waiting[unit[waiting] == number]  # with the jobs of a batch that joined this unit a moment ago
            if not len(ids):
                continue
            (site, server, _), begin, old_gpus = place[ids[0]], start[ids[0]], place[ids, 2].copy()
            unbook(ids)
            found = cheapest(ids)
            if found is not None:
                book(ids, *found[1:], number=number)
                continue
            for j, gpu in zip(ids, old_gpus):
                put(j, site, server, gpu, begin, number)
            unit_starts[site, begin] += 1
            if size[ids[0]] == 1:
                batches["at"][site, server, begin] = number

        # 4. Large jobs: one job is one unit.
        for j in new[size[new] > 1]:
            found = cheapest(np.array([j]))
            if found is not None:  # None: no safe place, the job is not accepted
                book(np.array([j]), *found[1:])

        # 5. Small jobs: pick a batch size for the most urgent jobs, book the batch, and go on with the next jobs.
        pool = new[size[new] == 1]
        done = 0
        while done < len(pool):
            head = pool[done:done + GPUS_PER_SERVER]
            sizes = [k for k in BATCH_SIZES if k <= len(head)]
            found = [cheapest(head[:k]) for k in sizes]
            if found[0] is None:  # no safe place for the most urgent job: it is not accepted
                done += 1
                continue
            gpu_hours = np.array([runtime[head[:k]].sum() for k in sizes])
            cost = np.full(len(BATCH_SIZES), np.nan)
            cost[:len(sizes)] = [np.nan if f is None else f[0] / h for f, h in zip(found, gpu_hours)]

            facts = None
            if wants_facts:  # the model sees only what is known now: never the real future
                seen = found if used == "seen" else [cheapest(head[:k], "seen") for k in sizes]
                options = []
                for f, k, h in zip(seen, sizes, gpu_hours):
                    gpu_cost = None if f is None else GPU_ACTIVE_KW * windows["seen"][f[1], runtime[head[:k]], f[4] - t].sum()
                    options.append(None if f is None else (f[0], f[0] - gpu_cost, f[4], h))
                facts = batch_facts(options, last_start[head[0]] - t, len(pool) - done,
                                    arrivals_until[t + 5] - arrivals_until[t + 1], free_gpus[:, t].sum() / n_gpus,
                                    cheap_now, world.known_until[t] - t, hour_of_day[t], weekday[t], t)
            if log is not None:  # what the planner with the real future picks here: the model learns this
                real = found if used == "real" else [cheapest(head[:k], "real") for k in sizes]
                real_cost = np.full(len(BATCH_SIZES), np.nan)
                real_cost[:len(sizes)] = [np.nan if f is None else f[0] / h for f, h in zip(real, gpu_hours)]
                log.append((facts, BATCH_SIZES[cheapest_batch(real_cost)]))
            i = policy(cost, facts)
            if np.isnan(cost[i]):
                i = cheapest_batch(cost)  # the policy picked a size that is not possible
            book(head[:BATCH_SIZES[i]], *found[i][1:])
            done += BATCH_SIZES[i]

    ran = start >= 0
    unit_gpus[ran] = np.bincount(unit[ran], weights=size[ran]).astype(int)[unit[ran]]  # the final size of each unit
    return (_job_table(world, jobs, place, start, end, deadline, unit, unit_gpus, paused),
            account(world, power, unit_starts, start_kwh))


def _job_table(world, jobs, place, start, end, deadline, unit, unit_gpus, paused) -> pd.DataFrame:
    """Return the job list with the result for each job: where and when it ran."""
    ran = start >= 0
    t0 = world.hours[0]
    out = jobs.copy()
    out["status"] = np.where(ran, "done", "not accepted")  # not accepted: no safe place before the deadline
    out["zone"] = np.array(world.zones + [None], dtype=object)[place[:, 0]]
    out["server"], out["gpu"] = place[:, 1], place[:, 2]
    out["start"] = (t0 + pd.to_timedelta(start, unit="h")).where(ran)
    out["end"] = (t0 + pd.to_timedelta(end, unit="h")).where(ran)
    out["unit"], out["unit_gpus"], out["paused_h"] = unit, unit_gpus, paused
    out["late"] = ran & (end > deadline)
    return out


def account(world: World, power: np.ndarray, unit_starts: np.ndarray, start_kwh: float = UNIT_START_KWH) -> pd.DataFrame:
    """Return, for each site and hour, the GPUs that worked, the servers that were on, and the real cost and CO2."""
    n_hours = len(world.hours)
    working = (power[..., :n_hours] == WORKING).sum(axis=(1, 2))
    servers_on = (power[..., :n_hours] > 0).any(axis=2).sum(axis=1)  # a paused job keeps its server on
    it_kwh = SERVER_BASE_KW * servers_on + GPU_ACTIVE_KW * working + start_kwh * unit_starts[:, :n_hours]
    kwh = it_kwh * world.pue[:, :n_hours]
    used = kwh > 0  # an hour with no data has no load: do not multiply by an empty value
    cost = np.where(used, kwh * np.nan_to_num(world.price[:, :n_hours]) / 1000, 0.0)
    co2 = np.where(used, kwh * np.nan_to_num(world.ci[:, :n_hours]) / 1000, 0.0)
    return pd.DataFrame({
        "ts": np.tile(world.hours, len(world.zones)), "zone": np.repeat(world.zones, n_hours),
        "gpus_working": working.ravel(), "servers_on": servers_on.ravel(),
        "unit_starts": unit_starts[:, :n_hours].ravel(), "kwh": kwh.ravel(),
        "cost_eur": cost.ravel(), "co2_kg": co2.ravel(), "is_mock": world.is_mock,
    })


def summary(job_table: pd.DataFrame, hourly: pd.DataFrame, carbon_eur_per_kg: float = CARBON_EUR_PER_KG) -> dict:
    """Return the totals of one run. total_eur = electricity + carbon."""
    ran = job_table[job_table["status"] == "done"]
    small = ran[ran["gpus"] == 1]
    gpu_hours = float((ran["gpus"] * ran["actual_h"]).sum())
    cost, co2 = hourly["cost_eur"].sum(), hourly["co2_kg"].sum()
    return {
        "jobs": len(ran), "not_accepted": len(job_table) - len(ran), "late": int(ran["late"].sum()),
        "cost_eur": cost, "co2_kg": co2, "total_eur": cost + carbon_eur_per_kg * co2,
        "eur_per_gpu_hour": (cost + carbon_eur_per_kg * co2) / max(gpu_hours, 1.0),
        "server_hours": int(hourly["servers_on"].sum()), "units": int(hourly["unit_starts"].sum()),
        "mean_batch": small.groupby("unit").size().mean(),
        "mean_wait_h": ((ran["start"] - ran["arrival"]) / pd.Timedelta(hours=1)).mean(),
        "paused_h": int(ran["paused_h"].sum()),
    }


def batch_sizes(job_table: pd.DataFrame) -> pd.Series:
    """Return the share of the small jobs that ran in a batch of each size (1 to 8), in percent."""
    small = job_table[(job_table["status"] == "done") & (job_table["gpus"] == 1)]
    share = 100 * small["unit_gpus"].value_counts(normalize=True)
    return share.reindex(range(1, GPUS_PER_SERVER + 1), fill_value=0.0)


# The policies that need no model. name -> the settings of `simulate`
POLICIES = {
    "At once, no batches": {"policy": one_by_one, "can_wait": False, "can_join": False, "pause": False},
    "Best hour, no batches": {"policy": one_by_one, "can_join": False},
    "Best hour, largest batch": {"policy": largest_batch},
    "Best hour, cheapest batch (ours)": {"policy": cheapest_batch},
    "The same with a perfect forecast": {"policy": cheapest_batch, "see_future": True},
}


def compare(world: World, jobs: pd.DataFrame, policies: dict = POLICIES, **for_all) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run each policy on the same jobs. Return (the totals, the batch sizes in percent), one row for each policy.

    `for_all` are settings of `simulate` for every policy, for example start_kwh=0.
    """
    totals, sizes = {}, {}
    for name, settings in policies.items():
        job_table, hourly = simulate(world, jobs, **settings, **for_all)
        totals[name] = summary(job_table, hourly, world.carbon_eur_per_kg)
        sizes[name] = batch_sizes(job_table)
    table = pd.DataFrame(totals).T
    table["vs_first_pct"] = 100 * (table["total_eur"] / table["total_eur"].iloc[0] - 1)
    return table, pd.DataFrame(sizes).T


def load_world(days: int | None = None, before_days: int = 0, carbon_eur_per_kg: float = CARBON_EUR_PER_KG) -> World:
    """Read the grid and the forecast (data/, or the saved copy) for the newest `days` days.

    `before_days` leaves out the newest days: load_world(60, 30) is the 60 days before the newest 30 days.
    """
    folder = data_folder()
    if folder is None:
        raise SystemExit("No data. Run `python -m src.mock` for MOCK data, or see the README for real data.")
    grid, forecast = load_grid(folder / GRID_PATH.name), load_forecast(folder / FORECAST_PATH.name)
    last = forecast["ts"].max() + pd.Timedelta(hours=1) - pd.Timedelta(days=before_days)
    first = last - pd.Timedelta(days=days) if days else None
    return build_world(grid, forecast, load_sites(), first, last, carbon_eur_per_kg)


def print_result(world: World, jobs: pd.DataFrame, totals: pd.DataFrame, sizes: pd.DataFrame) -> None:
    """Print the tables of `compare`, and say which numbers are real."""
    kind = "MOCK" if world.is_mock else "REAL"
    print(f"{kind} grid data from {world.hours[0]} to {world.hours[-1]}. {len(jobs):,} INVENTED jobs "
          f"on {world.servers.sum()} servers with {GPUS_PER_SERVER} GPUs.")
    pd.set_option("display.width", 250)
    print(f"\nTotals (total_eur = electricity + carbon at {1000 * world.carbon_eur_per_kg:.0f} EUR for each tonne of CO2).")
    print("vs_first_pct compares total_eur with the first row:")
    print(totals.round(2).to_string())
    print("\nShare of the small jobs in a batch of each size, in percent:")
    print(sizes.round(0).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30, help="number of newest days")
    parser.add_argument("--seed", type=int, default=0, help="seed of the invented jobs")
    parser.add_argument("--carbon-price", type=float, default=CARBON_EUR_PER_KG, help="EUR for 1 kg of CO2")
    parser.add_argument("--start-kwh", type=float, default=UNIT_START_KWH, help="start-up energy of one unit")
    args = parser.parse_args()

    world = load_world(args.days, carbon_eur_per_kg=args.carbon_price)
    jobs = make_jobs(world.hours, args.seed)
    print_result(world, jobs, *compare(world, jobs, start_kwh=args.start_kwh))


if __name__ == "__main__":
    main()
