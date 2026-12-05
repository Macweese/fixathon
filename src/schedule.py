"""The scheduler: give each job a site, a server, k cards and a start slot.

Run:  python -m src.schedule

How it works (a merit order for compute, see docs/DESIGN.md):
1. Take the jobs in the order in which they arrive.
2. For one job, look at EVERY server and EVERY start slot that obeys the hard rules, and compute the
   cost J of each. This is fast because the cost of a window of slots is a difference of two
   cumulative sums:  energy cost = power x (C[start + length] - C[start]).
3. Take the cheapest one. Mark its cards as busy. Go to the next job.

The hard rules: the memory and the number format fit the card type, k free cards on ONE server,
the deadline (start + 1.5 x runtime <= deadline), one block, one site, and `stay_local`.
If no placement meets the deadline, the job runs where it finishes first and gets `fallback = True`.

What the scheduler knows when a job arrives (`hindsight=False`, the honest test):
- Prices: the published day-ahead prices. After the last published day, it expects the prices of that day again.
- Carbon intensity: it expects the values of the last 24 hours that it knows (2 hours old) again.
- Temperature: the real values. ASSUMPTION: a weather forecast for a few days is good enough.
The cost that we REPORT for a placement always uses the real values.

The strategies differ only in what they minimise:
    ours          electricity + carbon + wear + move (J)
    price_only    electricity cost
    carbon_only   kg CO2
    operational   the baseline: each job runs as soon as possible at its home site, on the owner's cards
Only "ours" looks at the age of the cards. The other three take the first free cards of a server.
"""

import numpy as np
import pandas as pd

from src.contracts import (
    DEFAULT_PARAMS,
    G_TO_KG,
    KG_TO_T,
    MWH_TO_KWH,
    PLACEMENT_COLUMNS,
    REAL_CLUSTER_GPUS,
    SLOT_H,
    SPEED_COLUMN,
    STRATEGIES,
    Params,
)
from src.cost import SLOT, job_power_kw, site_slot_rates, weibull
from src.wear_cost import added_hazard, wear_eur

SLOTS_PER_DAY = round(24 / SLOT_H)
MARKET_OFFSET_SLOTS = round(1 / SLOT_H)   # the market day is in Central European Time: UTC + 1 h in winter
PRICES_KNOWN_HOUR_UTC = 16                # measured: the API has the prices of the next day at this time (docs/research/L3.md)
CI_LATENCY_SLOTS = round(2 / SLOT_H)      # the newest carbon intensity that we know is 2 hours old
MOVE_COST_STEPS = [0.02, 0.05, 0.10, 0.20, 0.50]  # EUR for moving one job. The first one is the default in Params.
SEEDS = [0, 1, 2, 3, 4]                   # random draws of the job classes. The app shows seed 0.
EARLIER_IS_BETTER = 1e-9                  # between two equal placements, take the earlier start
RATE_NAMES = ["pue", "elec", "co2", "af"]


# --- Prepare: turn the tables into arrays, one time ---------------------------------------------
def _cumulative(rate: np.ndarray) -> np.ndarray:
    """Cumulative sum along the slots, with a zero in front: C[:, i] = sum of the first i slots."""
    return np.concatenate([np.zeros((rate.shape[0], 1)), np.cumsum(rate, axis=1)], axis=1)


def _padded(rate: np.ndarray) -> np.ndarray:
    """Add one zero slot at the end, so that we can read "the slot after the last one"."""
    return np.concatenate([rate, np.zeros((rate.shape[0], 1))], axis=1)


def _window(cum: np.ndarray, padded: np.ndarray, starts, n_full: int, part: float):
    """Sum of a rate over a run that starts at each of `starts`: `n_full` whole slots and `part` of the next one."""
    return cum[:, starts + n_full] - cum[:, starts] + part * padded[:, starts + n_full]


def prepare(fleet: pd.DataFrame, sites: pd.DataFrame, specs: pd.DataFrame, slots: pd.DataFrame,
            params: Params = DEFAULT_PARAMS) -> dict:
    """Return the "world": every number that the scheduler needs, as numpy arrays."""
    rates = site_slot_rates(sites, slots, params)
    site_index = {site: i for i, site in enumerate(sites["site"])}
    fleet = fleet.reset_index(drop=True)
    spec = specs.set_index("card_type")
    if not (fleet.groupby("server")["card"].size() == fleet.groupby("server")["n_gpus"].first()).all():
        raise ValueError("A server in the fleet table does not have n_gpus rows.")

    # One group for each card type and server size. In a group, `cards` is a matrix [server, position].
    groups = []
    for (card_type, n_gpus), part in fleet.groupby(["card_type", "n_gpus"], sort=True):
        part = part.sort_values(["server", "card"])
        first = part.iloc[::n_gpus]  # the first card of each server
        s = spec.loc[card_type]
        groups.append({
            "card_type": card_type,
            "n": int(n_gpus),
            "cards": part.index.to_numpy().reshape(-1, n_gpus),
            "server": first["server"].to_numpy(),
            "site": first["site"].map(site_index).to_numpy(),
            "host_idle": first["host_idle_kw"].to_numpy(float),
            "host_active": first["host_active_kw"].to_numpy(float),
            "active_kw": float(s["active_kw"]),
            "idle_kw": float(s["idle_kw"]),
            "mem_gb": float(s["mem_gb"]),
            "speed_training": float(s["speed_training"]),
            "speed_inference": float(s["speed_inference"]),
            "precisions": set(s["precisions"].split()),
        })
    return {
        "params": params,
        "rates": rates,
        "ts0": rates["ts0"],
        "n_slots": rates["spot"].shape[1],
        "site_ids": sites["site"].to_numpy(),
        "site_zone_names": sites["zone"].to_numpy(),
        "site_index": site_index,
        "stays_on": sites["stays_on"].to_numpy(bool),
        "card_ids": fleet["card"].to_numpy(),
        "card_age": fleet["age_flh"].to_numpy(float),
        "card_value": fleet["value_eur"].to_numpy(float),
        "card_embodied": fleet["card_type"].map(spec["embodied_kg"]).to_numpy(float),
        "groups": groups,
        "cum": {name: _cumulative(rates[name]) for name in RATE_NAMES},
        "pad": {name: _padded(rates[name]) for name in RATE_NAMES},
    }


def new_state(world: dict) -> dict:
    """The state that changes while we schedule: which card is busy in which slot, and the age of each card.

    `busy_cum[card, i]` = number of busy slots of the card before slot i. So a card is free in the
    slots a .. b-1 if busy_cum[card, b] - busy_cum[card, a] == 0.
    """
    n_cards = len(world["card_ids"])
    return {"busy_cum": np.zeros((n_cards, world["n_slots"] + 1), dtype=np.int32), "age": world["card_age"].copy()}


# --- What the scheduler knows at the time a job arrives -----------------------------------------
def known_price_end(submit_slot: int) -> int:
    """Return the first slot whose day-ahead price is NOT published when a job arrives.

    The market day runs from 00:00 to 24:00 Central European Time. The prices of the next market
    day are in the API from 16:00 UTC. Slot 0 must be 00:00 UTC.
    """
    market_slot = submit_slot + MARKET_OFFSET_SLOTS
    market_day = market_slot // SLOTS_PER_DAY
    next_day_is_known = market_slot % SLOTS_PER_DAY >= PRICES_KNOWN_HOUR_UTC / SLOT_H + MARKET_OFFSET_SLOTS
    return (market_day + (2 if next_day_is_known else 1)) * SLOTS_PER_DAY - MARKET_OFFSET_SLOTS


def planning_rates(world: dict, submit_slot: int, first: int, last: int, hindsight: bool):
    """Return (elec, co2) for the slots first .. last-1 as the scheduler expects them when the job arrives.

    Arrays are [site, slot]: EUR and kg CO2 for 1 kWh of IT load. With `hindsight`, these are the real values.
    """
    rates = world["rates"]
    if hindsight:
        return rates["elec"][:, first:last], rates["co2"][:, first:last]
    slot = np.arange(first, last)
    known_end = known_price_end(submit_slot)
    price_from = np.where(slot < known_end, slot, known_end - SLOTS_PER_DAY + (slot - known_end) % SLOTS_PER_DAY)
    newest = submit_slot - CI_LATENCY_SLOTS  # carbon intensity before this slot is known
    ci_from = slot - SLOTS_PER_DAY * ((slot - newest) // SLOTS_PER_DAY + 1)
    price_from, ci_from = np.clip(price_from, 0, None), np.where(ci_from < 0, ci_from % SLOTS_PER_DAY, ci_from)

    zone = rates["site_zone"]
    pue = rates["pue"][:, first:last]
    elec = pue * (rates["spot"][zone][:, price_from] + rates["adder"][:, None]) / MWH_TO_KWH
    co2 = pue * rates["ci"][zone][:, ci_from] * G_TO_KG
    return elec, co2


# --- Find the best placement of one job ---------------------------------------------------------
def _run_length(job, group: dict) -> tuple[float, int, float, int]:
    """Return (hours, whole slots, part of the last slot, slots touched) of the job on this card type."""
    hours = job.work_h100_h / group[SPEED_COLUMN[job.job_class]]
    slots_exact = hours / SLOT_H
    n_full = int(np.floor(slots_exact + 1e-9))
    part = slots_exact - n_full if slots_exact - n_full > 1e-9 else 0.0
    return hours, n_full, part, n_full + (part > 0)


def best_placement(world: dict, state: dict, job, strategy: str, hindsight: bool = False,
                   home_only: bool = False, any_deadline: bool = False, start_now: bool = False) -> dict | None:
    """Return the best placement of one job as a dict, or None if there is none.

    home_only     look only at the home site of the job
    any_deadline  ignore the deadline and take the placement that finishes first (the fallback)
    start_now     look only at the first start slot (no time shifting)
    """
    p = world["params"]
    n_slots = world["n_slots"]
    submit = int((job.submit_ts - world["ts0"]) / SLOT)
    deadline = (job.deadline_ts - world["ts0"]) / SLOT  # in slots, can be a fraction
    home = world["site_index"].get(job.home_site, -1)
    last_slot = n_slots if any_deadline else min(n_slots, int(np.ceil(deadline)))
    if submit < 0 or last_slot <= submit:
        return None

    # Rates for the slots submit .. last_slot-1. Local slot 0 is the slot in which the job arrives.
    elec, co2 = planning_rates(world, submit, submit, last_slot, hindsight)
    aging = world["rates"]["af"][:, submit:last_slot]
    cum = {"elec": _cumulative(elec), "co2": _cumulative(co2), "af": _cumulative(aging)}
    pad = {"elec": _padded(elec), "co2": _padded(co2), "af": _padded(aging)}
    move_delay = int(np.ceil(p.move_delay_h / SLOT_H))
    eta, beta = weibull(p)
    by_finish = any_deadline or strategy == "operational"
    best = None

    for group in world["groups"]:
        if job.mem_gb > group["mem_gb"] or job.precision not in group["precisions"] or job.k_gpus > group["n"]:
            continue
        servers = np.flatnonzero(group["site"] == home) if (home_only or job.stay_local) else np.arange(len(group["site"]))
        if len(servers) == 0:
            continue
        hours, n_full, part, n_touched = _run_length(job, group)
        last_start = last_slot - submit - n_touched
        if not any_deadline:
            last_start = min(last_start, int(np.floor(deadline - submit - p.runtime_buffer * hours / SLOT_H + 1e-9)))
        if start_now:
            last_start = min(last_start, 0)
        if last_start < 0:
            continue
        starts = np.arange(last_start + 1)
        site = group["site"][servers]
        cards = group["cards"][servers]  # [server, position]

        # Which cards are busy at some time in the run, for each start? [server, position, start]
        busy_cum = state["busy_cum"]
        busy = (busy_cum[cards[:, :, None], submit + starts + n_touched] - busy_cum[cards[:, :, None], submit + starts]) > 0
        can_run = (~busy).sum(axis=1) >= job.k_gpus  # [server, start]
        moved = site != home
        can_run &= ~(moved[:, None] & (starts < move_delay)[None, :])  # the data must arrive first
        if not can_run.any():
            continue

        # Wear of each card for each start. A hot run ages the card by more hours.
        aged_hours = SLOT_H * _window(cum["af"], pad["af"], starts, n_full, part)[site]  # [server, start]
        hazard = added_hazard(state["age"][cards][:, :, None], aged_hours[:, None, :], eta, beta)
        card_wear = wear_eur(hazard, world["card_value"][cards][:, :, None], world["card_embodied"][cards][:, :, None], p)

        # Pick k free cards on each server: the ones with the least wear ("ours"), or the first ones.
        rank = card_wear if strategy == "ours" else np.broadcast_to(np.arange(group["n"], dtype=float)[None, :, None], busy.shape)
        picked = np.argsort(np.where(busy, np.inf, rank), axis=1, kind="stable")[:, : job.k_gpus, :]  # [server, k, start]
        wear = np.take_along_axis(card_wear, picked, axis=1).sum(axis=1) + p.cycle_eur  # one start for each job

        # Energy. A server that sleeps (stays_on = False) and has no other job in the run must wake up.
        was_off = ~world["stays_on"][site][:, None] & ~busy.any(axis=1)
        power = job_power_kw(job.k_gpus, group["n"], group["active_kw"], group["idle_kw"],
                             group["host_idle"][servers][:, None], group["host_active"][servers][:, None], was_off)
        elec_eur = power * SLOT_H * _window(cum["elec"], pad["elec"], starts, n_full, part)[site]
        co2_kg = power * SLOT_H * _window(cum["co2"], pad["co2"], starts, n_full, part)[site]

        if by_finish:
            target = np.broadcast_to(starts + hours / SLOT_H, can_run.shape).astype(float)
        elif strategy == "ours":
            target = elec_eur + co2_kg * KG_TO_T * p.carbon_price_eur_t + wear + p.move_eur * moved[:, None]
        elif strategy == "price_only":
            target = elec_eur
        elif strategy == "carbon_only":
            target = co2_kg
        else:
            raise ValueError(f"Unknown strategy {strategy!r}. Use one of {STRATEGIES}.")
        target = np.where(can_run, target + EARLIER_IS_BETTER * starts, np.inf)

        row, column = np.unravel_index(np.argmin(target), target.shape)
        if best is None or target[row, column] < best["target"]:
            best = {
                "target": float(target[row, column]),
                "group": group,
                "server": int(servers[row]),
                "cards": cards[row, picked[row, :, column]],
                "start": submit + int(column),
                "hours": hours,
                "was_off": bool(was_off[row, column]),
            }
    return best


# --- Book a placement and compute what it really cost -------------------------------------------
def commit(world: dict, state: dict, job, choice: dict, strategy: str, fallback: bool) -> dict:
    """Mark the cards as busy, age them, and return one row of the placement table with the REAL cost."""
    p = world["params"]
    group, start, cards = choice["group"], choice["start"], choice["cards"]
    site = int(group["site"][choice["server"]])
    _, n_full, part, n_touched = _run_length(job, group)

    def real(name: str) -> float:
        """Sum of a real rate over the run, in (unit of the rate) x hours."""
        return float(SLOT_H * _window(world["cum"][name][[site]], world["pad"][name][[site]], start, n_full, part)[0])

    power = float(job_power_kw(job.k_gpus, group["n"], group["active_kw"], group["idle_kw"],
                               group["host_idle"][choice["server"]], group["host_active"][choice["server"]], choice["was_off"]))
    elec_eur, co2_kg = power * real("elec"), power * real("co2")
    carbon_eur = co2_kg * KG_TO_T * p.carbon_price_eur_t
    aged_hours = real("af")
    eta, beta = weibull(p)
    wear = float(wear_eur(added_hazard(state["age"][cards], aged_hours, eta, beta),
                          world["card_value"][cards], world["card_embodied"][cards], p).sum()) + p.cycle_eur
    move_eur = p.move_eur if world["site_ids"][site] != job.home_site else 0.0

    # Book the cards: the busy count rises by 1 in each slot of the run.
    rise = np.clip(np.arange(world["n_slots"] + 1) - start, 0, n_touched).astype(np.int32)
    state["busy_cum"][cards] += rise
    state["age"][cards] += aged_hours

    return {
        "job": job.job, "strategy": strategy, "site": world["site_ids"][site], "zone": world["site_zone_names"][site],
        "server": group["server"][choice["server"]], "card_type": group["card_type"],
        "cards": tuple(world["card_ids"][cards]),
        "start_ts": world["ts0"] + start * SLOT, "end_ts": world["ts0"] + start * SLOT + pd.Timedelta(hours=choice["hours"]),
        "energy_kwh": power * real("pue"), "co2_kg": co2_kg, "elec_eur": elec_eur, "carbon_eur": carbon_eur,
        "wear_eur": wear, "move_eur": move_eur, "total_eur": elec_eur + carbon_eur + wear + move_eur,
        "fallback": fallback,
    }


def _empty_row(job, strategy: str) -> dict:
    """A job that fits on no card of the fleet: no site, no cost, fallback = True."""
    row = dict.fromkeys(PLACEMENT_COLUMNS, np.nan)
    row.update({"job": job.job, "strategy": strategy, "site": "", "zone": "", "server": "", "card_type": "",
                "cards": (), "start_ts": pd.NaT, "end_ts": pd.NaT, "fallback": True})
    return row


def arrival_order(jobs: pd.DataFrame) -> pd.DataFrame:
    """Jobs in the order in which the scheduler takes them: by arrival, then the most urgent first."""
    return jobs.sort_values(["submit_ts", "deadline_ts", "job"], kind="stable")


def schedule(jobs: pd.DataFrame, fleet: pd.DataFrame, sites: pd.DataFrame, specs: pd.DataFrame, slots: pd.DataFrame,
             params: Params = DEFAULT_PARAMS, strategy: str = "ours", hindsight: bool = False,
             world: dict | None = None, home_only: bool = False, start_now: bool = False) -> pd.DataFrame:
    """Place every job. Return the placement table (PLACEMENT_COLUMNS), one row for each job.

    Give `world` (from `prepare`) if you call this many times with the same tables.
    `home_only` and `start_now` turn one lever of the router off, to see what each lever does:
    home_only = no job leaves its home site, start_now = no job waits for a better hour.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Use one of {STRATEGIES}.")
    world = world or prepare(fleet, sites, specs, slots, params)
    state = new_state(world)
    home_first = strategy == "operational" or home_only
    rows = []
    for job in arrival_order(jobs).itertuples(index=False):
        choice = best_placement(world, state, job, strategy, hindsight, home_only=home_first, start_now=start_now)
        fallback = choice is None
        if fallback and home_first:  # the baseline waits at home, also when it is then late
            choice = best_placement(world, state, job, strategy, hindsight, home_only=True, any_deadline=True)
        if choice is None:  # run where the job finishes first
            choice = best_placement(world, state, job, strategy, hindsight, any_deadline=True)
        rows.append(commit(world, state, job, choice, strategy, fallback) if choice else _empty_row(job, strategy))
    return pd.DataFrame(rows, columns=PLACEMENT_COLUMNS)


# --- Add up the results -------------------------------------------------------------------------
def summary(placements: pd.DataFrame) -> pd.DataFrame:
    """Return one row for each strategy: number of jobs, EUR by part, kg CO2, kWh and the number of fallbacks."""
    placed = placements[placements["site"] != ""]
    table = placed.groupby("strategy", sort=False).agg(
        jobs=("job", "size"),
        total_eur=("total_eur", "sum"),
        elec_eur=("elec_eur", "sum"),
        carbon_eur=("carbon_eur", "sum"),
        wear_eur=("wear_eur", "sum"),
        move_eur=("move_eur", "sum"),
        co2_kg=("co2_kg", "sum"),
        energy_kwh=("energy_kwh", "sum"),
        fallbacks=("fallback", "sum"),
        moved=("move_eur", lambda eur: int((eur > 0).sum())),
    )
    table["not_placed"] = placements[placements["site"] == ""].groupby("strategy").size().reindex(table.index).fillna(0).astype(int)
    return table


def waiting(placements: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """Return one row for each strategy: how long the jobs wait from arrival to start, in hours.

    median_h           all jobs
    median_flexible_h  all jobs but online inference (the jobs that have room to wait)
    share_over_12h     share of all jobs that start more than 12 hours after they arrive
    """
    placed = placements[placements["site"] != ""].merge(jobs[["job", "submit_ts", "job_class"]], on="job")
    placed["wait_h"] = (placed["start_ts"] - placed["submit_ts"]) / pd.Timedelta(hours=1)
    flexible = placed[placed["job_class"] != "online_inference"]
    return pd.DataFrame({
        "median_h": placed.groupby("strategy", sort=False)["wait_h"].median(),
        "median_flexible_h": flexible.groupby("strategy", sort=False)["wait_h"].median(),
        "share_over_12h": (placed["wait_h"] > 12).groupby(placed["strategy"], sort=False).mean(),
    })


def busy_share(placements: pd.DataFrame, n_cards: int, first_ts: pd.Timestamp, last_ts: pd.Timestamp) -> pd.Series:
    """Return, for each strategy, the share of all card-hours between two times in which a card runs a job."""
    start, end = placements["start_ts"].clip(lower=first_ts), placements["end_ts"].clip(upper=last_ts)
    hours = (end - start).clip(lower=pd.Timedelta(0)) / pd.Timedelta(hours=1) * placements["cards"].map(len)
    return hours.groupby(placements["strategy"], sort=False).sum() / (n_cards * (last_ts - first_ts) / pd.Timedelta(hours=1))


def work_by_card_type(placements: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """Return the work (H100-equivalent GPU-hours) that each card type did, one column for each strategy."""
    work = placements["job"].map(jobs.set_index("job").eval("k_gpus * work_h100_h"))
    return work.groupby([placements["card_type"], placements["strategy"]], sort=False).sum().unstack(fill_value=0.0).drop(index="", errors="ignore")


# --- Run everything and write the files that the app reads --------------------------------------
CARBON_PRICE_STEPS = [1, 2, 4]  # DESIGN.md: show the results for the ETS price and up to 4 x ETS


def run_all(jobs: pd.DataFrame, fleet: pd.DataFrame, sites: pd.DataFrame, specs: pd.DataFrame, slots: pd.DataFrame,
            params: Params = DEFAULT_PARAMS, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Run the four strategies, the capacity impact and the carbon price steps. Return (placements, results)."""
    import dataclasses

    from src.capacity import capacity_impact
    from src.contracts import DEMO_END, DEMO_START
    from src.owners import load_share
    from src.wear_cost import HARSH_ETA_FLH

    def say(text: str) -> None:
        if verbose:
            print(text, flush=True)

    world = prepare(fleet, sites, specs, slots, params)
    parts = []
    for strategy in STRATEGIES:
        say(f"Scheduling {len(jobs):,} jobs with the strategy {strategy} ...")
        parts.append(schedule(jobs, fleet, sites, specs, slots, params, strategy, world=world))
    placements = pd.concat(parts, ignore_index=True)

    say("The same with perfect hindsight (the upper bound) ...")
    hindsight = summary(schedule(jobs, fleet, sites, specs, slots, params, "ours", hindsight=True, world=world))
    say("Capacity impact ...")
    capacity = capacity_impact(jobs, fleet, sites, specs, slots, params, world=world)

    steps = []
    for factor in CARBON_PRICE_STEPS:
        step_params = dataclasses.replace(params, carbon_price_eur_t=params.carbon_price_eur_t * factor)
        if factor == 1:
            table = summary(placements)
        else:
            say(f"Carbon price x {factor} ...")
            step_world = prepare(fleet, sites, specs, slots, step_params)
            table = summary(pd.concat([schedule(jobs, fleet, sites, specs, slots, step_params, s, world=step_world)
                                       for s in STRATEGIES], ignore_index=True))
        steps.append({"factor": factor, "carbon_price_eur_t": step_params.carbon_price_eur_t, "summary": table.to_dict("index")})

    # What if wear is much larger? The harsher Weibull scale gives 5 times the hazard (src/wear_cost.py).
    say("Harsher wear ...")
    harsh = dataclasses.replace(params, weibull_eta_flh=HARSH_ETA_FLH)
    harsh_world = prepare(fleet, sites, specs, slots, harsh)
    harsh_table = summary(pd.concat([schedule(jobs, fleet, sites, specs, slots, harsh, s, world=harsh_world)
                                     for s in STRATEGIES], ignore_index=True))
    wear_steps = [
        {"name": "Titan fit (default)", "weibull_eta_flh": weibull(params)[0], "summary": summary(placements).to_dict("index")},
        {"name": "harsher: 1e-6 failures per hour at 10,000 hours", "weibull_eta_flh": HARSH_ETA_FLH, "summary": harsh_table.to_dict("index")},
    ]

    # What does each lever do? Turn one off: no moving (home_only), or no waiting (start_now, no transfer time).
    say("One lever at a time ...")
    no_wait = dataclasses.replace(params, move_delay_h=0.0)
    levers = [
        {"key": "home_only", "name": "Wait for good hours, but never leave the home site",
         "summary": summary(schedule(jobs, fleet, sites, specs, slots, params, "ours", world=world, home_only=True)).loc["ours"].to_dict()},
        {"key": "no_wait", "name": "Move to the best site, but never wait",
         "summary": summary(schedule(jobs, fleet, sites, specs, slots, no_wait, "ours", start_now=True,
                                     world=prepare(fleet, sites, specs, slots, no_wait))).loc["ours"].to_dict()},
    ]

    # What if moving a job costs more? The baseline never moves a job, so its cost stays the same.
    move_steps = []
    for move_eur in MOVE_COST_STEPS:
        if move_eur == params.move_eur:
            table = summary(placements).loc["ours"].to_dict()
        else:
            say(f"Move cost {move_eur} EUR ...")
            step_params = dataclasses.replace(params, move_eur=move_eur)
            table = summary(schedule(jobs, fleet, sites, specs, slots, step_params, "ours",
                                     world=prepare(fleet, sites, specs, slots, step_params))).loc["ours"].to_dict()
        move_steps.append({"move_eur": move_eur, "summary": {"ours": table, "operational": summary(placements).loc["operational"].to_dict()}})

    results = {
        "jobs": len(jobs),
        "cards": len(fleet),
        "sites": int(fleet["site"].nunique()),
        "cards_by_type": fleet["card_type"].value_counts().to_dict(),
        # The real cluster of the job trace, and how many of our fleets fit into it. The app scales the saving with it.
        "scale": {"real_cluster_gpus": REAL_CLUSTER_GPUS, "fleet_cards": len(fleet), "factor": REAL_CLUSTER_GPUS / len(fleet)},
        "jobs_are_mock": bool(jobs["is_mock"].any()),
        "slots_are_mock": bool(slots["is_mock"].any()),
        "params": dataclasses.asdict(params),
        "weibull_eta_flh": weibull(params)[0],
        "weibull_beta": weibull(params)[1],
        "summary": summary(placements).to_dict("index"),
        "ours_with_hindsight": hindsight.loc["ours"].to_dict(),
        "capacity": capacity,
        "busy_share": busy_share(placements, len(fleet), DEMO_START, DEMO_END).to_dict(),
        "work_h100_gpu_hours_by_card_type": work_by_card_type(placements, jobs).to_dict("index"),
        "carbon_price_steps": steps,
        "wear_steps": wear_steps,
        "waiting": waiting(placements, jobs).to_dict("index"),
        "levers": levers,
        "move_cost_steps": move_steps,
        "work_share_of_fleet_capacity": float(load_share(jobs.assign(home_site="all"), fleet.assign(site="all"), specs,
                                                         (DEMO_END - DEMO_START) / pd.Timedelta(hours=1)).iloc[0]),
        "work_share_of_site_capacity": load_share(jobs, fleet, specs, (DEMO_END - DEMO_START) / pd.Timedelta(hours=1)).to_dict(),
    }
    return placements, results


def main() -> None:
    import dataclasses
    import json

    from src.carbon_price import carbon_price
    from src.contracts import (
        DEMO_END,
        DEMO_START,
        JOBS_PATH,
        PLACEMENTS_PATH,
        RESULTS_PATH,
        SAVED_DIR,
        SLOTS_PATH,
        load_fleet,
        load_gpu_specs,
        load_router_sites,
        load_slots,
    )
    from src.jobs import read_trace_week, to_jobs
    from src.owners import balanced_homes, load_share

    fleet, sites, specs = load_fleet(), load_router_sites(), load_gpu_specs()
    slots = load_slots(SLOTS_PATH if SLOTS_PATH.exists() else SAVED_DIR / SLOTS_PATH.name)
    trace = read_trace_week()

    def demo_jobs(seed: int, first_site: int) -> pd.DataFrame:
        """The job week with one random draw of the assumed job classes, and a home site for each user."""
        table = to_jobs(trace, specs, fleet, seed=seed)
        users = table["job"].map(trace.set_index("job")["user"])
        table["home_site"] = balanced_homes(table, users, fleet, specs, first_site)  # see src/owners.py
        return table

    def ours_and_baseline(table: pd.DataFrame) -> dict:
        parts = [schedule(table, fleet, sites, specs, slots, params, strategy=s) for s in ("ours", "operational")]
        return summary(pd.concat(parts, ignore_index=True)).to_dict("index")

    price = carbon_price()
    params = dataclasses.replace(DEFAULT_PARAMS, carbon_price_eur_t=price["eur_t"])
    print(f"Carbon price: {price['eur_t']} EUR/t ({price['date']}{', FALLBACK' if price['is_fallback'] else ''})")

    # Where do the large owners sit? The sites are equal, so the home rule cannot say it (src/owners.py).
    # We run every choice. Then we show the run that is closest to the mean of all runs: a typical run, not the best.
    week_hours = (DEMO_END - DEMO_START) / pd.Timedelta(hours=1)
    home_steps = []
    for first_site in range(fleet["site"].nunique()):
        table = demo_jobs(SEEDS[0], first_site)
        load = load_share(table, fleet, specs, week_hours)
        print(f"Home sites, choice {first_site + 1}: the busiest owner site is {load.idxmax()} ...")
        home_steps.append({"first_site": first_site, "busiest_home_site": load.idxmax(), "home_load_share": load.to_dict(),
                           "summary": ours_and_baseline(table)})
    change = pd.DataFrame([{key: step["summary"]["ours"][key] / step["summary"]["operational"][key] - 1
                            for key in ("total_eur", "co2_kg")} for step in home_steps])
    shown = int((change - change.mean()).abs().sum(axis=1).idxmin())
    print(f"We show choice {shown + 1} (busiest owner site: {home_steps[shown]['busiest_home_site']}).")
    jobs = demo_jobs(SEEDS[0], shown)

    placements, results = run_all(jobs, fleet, sites, specs, slots, params)
    results["carbon_price"] = price
    results["home_steps"] = home_steps
    results["home_shown"] = shown

    # The job classes are drawn at random. Does the result hold for other draws?
    world = prepare(fleet, sites, specs, slots, params)
    seed_steps = [{"seed": SEEDS[0], "summary": {s: results["summary"][s] for s in ("ours", "operational")}}]
    for seed in SEEDS[1:]:
        print(f"Other draw of the job classes: seed {seed} ...", flush=True)
        other = demo_jobs(seed, shown)
        seed_steps.append({"seed": seed, "summary": {
            s: summary(schedule(other, fleet, sites, specs, slots, params, s, world=world)).loc[s].to_dict()
            for s in ("ours", "operational")}})
    results["seed_steps"] = seed_steps
    results["made_at"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")

    PLACEMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_parquet(JOBS_PATH, index=False)
    placements.assign(cards=placements["cards"].map(list)).to_parquet(PLACEMENTS_PATH, index=False)
    RESULTS_PATH.write_text(json.dumps(results, indent=1, default=float))
    print(summary(placements).round(2).to_string())
    print("Share of card-hours that are busy in the demo week:", {k: round(v, 3) for k, v in results["busy_share"].items()})
    print("Capacity impact:", results["capacity"])


if __name__ == "__main__":
    main()
