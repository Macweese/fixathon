"""Tests for the cost engine (src/cost.py) and the scheduler (src/schedule.py) on a tiny invented world."""

import numpy as np
import pandas as pd
import pytest

from src.capacity import capacity_impact
from src.contracts import DEFAULT_PARAMS, PLACEMENT_COLUMNS, SLOT_H, STRATEGIES, Params, deadline_for
from src.cost import cost, job_power_kw, site_slot_rates
from src.crosszone import cross_zone_replay, winner
from src.schedule import known_price_end, planning_rates, prepare, schedule, summary

T0 = pd.Timestamp("2026-11-23 00:00", tz="UTC")
DAYS = 4
N = DAYS * 96


def make_slots() -> pd.DataFrame:
    """Two zones. CHEAP is cheap and clean. DEAR is dear and dirty, but cheap in the first 6 hours of each day."""
    ts = pd.date_range(T0, periods=N, freq="15min")
    hour = ts.hour.to_numpy()
    wave = 5 * np.sin(np.arange(N) / 7.0)  # so that no two slots have the same price
    cheap = pd.DataFrame({"ts": ts, "zone": "CHEAP", "spot_eur_mwh": 10 + wave, "ci_g_kwh": 20 + wave, "temp_c": 2.0})
    dear = pd.DataFrame({"ts": ts, "zone": "DEAR", "spot_eur_mwh": np.where(hour < 6, 30, 120) + wave,
                         "ci_g_kwh": 400 + 10 * wave, "temp_c": 12.0})
    return pd.concat([cheap, dear], ignore_index=True).assign(filled=False, is_mock=True)


SITES = pd.DataFrame({
    "site": ["north", "south", "rig"], "zone": ["CHEAP", "DEAR", "DEAR"], "city": ["A", "B", "B"], "lat": 0.0, "lon": 0.0,
    "site_type": ["datacenter", "datacenter", "rig"], "pue_free": [1.1, 1.1, 1.0], "pue_mech": [1.4, 1.4, 1.0],
    "adder_eur_mwh": [15.0, 15.0, 75.0], "stays_on": [True, True, False], "is_mock": True,
})
SPECS = pd.DataFrame({
    "card_type": ["H100", "V100", "RTX3090"], "active_kw": [0.7, 0.3, 0.35], "idle_kw": [0.07, 0.03, 0.035],
    "mem_gb": [80, 16, 24], "speed_training": [1.0, 0.2, 0.25], "speed_inference": [1.0, 0.4, 0.3],
    "precisions": ["fp32 fp16 bf16", "fp32 fp16", "fp32 fp16 bf16"], "embodied_kg": [164, 130, 120], "source": "test", "is_mock": True,
})


def make_fleet() -> pd.DataFrame:
    rows = []
    for server, site, zone, card_type, n, host, ages, value in [
        ("north-1", "north", "CHEAP", "V100", 4, (0.4, 0.75), [30000, 20000, 10000, 5000], 600),
        ("south-1", "south", "DEAR", "H100", 4, (0.4, 0.75), [4000, 3000, 2000, 1000], 25000),
        ("rig-1", "rig", "DEAR", "RTX3090", 1, (0.05, 0.15), [8000], 700),
    ]:
        rows += [{"card": f"{server}-g{i}", "server": server, "site": site, "zone": zone, "card_type": card_type, "n_gpus": n,
                  "host_idle_kw": host[0], "host_active_kw": host[1], "age_flh": age, "value_eur": value, "is_mock": True}
                 for i, age in enumerate(ages)]
    return pd.DataFrame(rows)


def make_jobs(n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    job_class = rng.choice(["training", "fine_tuning", "batch_inference", "online_inference"], n)
    submit = T0 + pd.to_timedelta(rng.integers(0, 2 * 96, n) * 15, unit="min")
    trace_h = rng.choice([0.4, 1.0, 2.5, 6.0], n)
    return pd.DataFrame({
        "job": [f"j{i}" for i in range(n)], "job_class": job_class, "work_h100_h": trace_h * 0.2, "k_gpus": rng.choice([1, 1, 2, 4], n),
        "mem_gb": rng.choice([8, 16, 40], n), "precision": rng.choice(["fp32", "fp16", "bf16"], n), "submit_ts": submit,
        "deadline_ts": [deadline_for(c, s, h) for c, s, h in zip(job_class, submit, trace_h)],
        "home_site": rng.choice(["north", "south", "rig"], n), "stay_local": rng.random(n) < 0.2, "is_mock": True,
    })


def one_job(**changes) -> pd.DataFrame:
    job = {"job": "j", "job_class": "training", "work_h100_h": 1.0, "k_gpus": 1, "mem_gb": 8, "precision": "fp16",
           "submit_ts": T0 + pd.Timedelta(hours=8), "deadline_ts": T0 + pd.Timedelta(hours=56), "home_site": "south",
           "stay_local": False, "is_mock": True}
    return pd.DataFrame([{**job, **changes}])


SLOTS, FLEET, JOBS = make_slots(), make_fleet(), make_jobs()


@pytest.fixture(scope="module")
def placements() -> dict:
    return {s: schedule(JOBS, FLEET, SITES, SPECS, SLOTS, strategy=s) for s in STRATEGIES}


# --- The cost model ---------------------------------------------------------------------------
def test_job_power_matches_a_hand_computation():
    # 2 of 8 cards: 2 x (0.7 - 0.07) + 2/8 x (1.5 - 0.8) = 1.26 + 0.175 = 1.435 kW
    assert job_power_kw(2, 8, 0.7, 0.07, 0.8, 1.5) == pytest.approx(1.435)
    # A server that was off also pays its idle power: 0.8 + 8 x 0.07 = 1.36 kW
    assert job_power_kw(2, 8, 0.7, 0.07, 0.8, 1.5, server_was_off=True) == pytest.approx(1.435 + 1.36)


def test_rates_match_a_hand_computation_with_every_unit_conversion():
    slots = SLOTS.assign(spot_eur_mwh=100.0, ci_g_kwh=500.0, temp_c=13.0)
    rates = site_slot_rates(SITES, slots, Params(carbon_price_eur_t=80.0))
    # Site "north" at 13 C: PUE = 1.1 + 0.5 x (1.4 - 1.1) = 1.25
    assert rates["pue"][0, 0] == pytest.approx(1.25)
    assert rates["elec"][0, 0] == pytest.approx(1.25 * (100 + 15) / 1000)       # EUR per kWh of IT load
    assert rates["co2"][0, 0] == pytest.approx(1.25 * 500 / 1000)               # kg per kWh
    assert rates["carbon"][0, 0] == pytest.approx(1.25 * 80 * 500 * 1e-6)       # EUR per kWh
    assert rates["elec"][2, 0] == pytest.approx(1.0 * (100 + 75) / 1000)        # the rig: PUE 1.0, adder 75


def test_cost_of_one_placement_by_hand():
    # 1 H100-hour of training on one V100 (speed 0.2) takes 5 hours. Flat prices make the sum easy.
    slots = SLOTS.assign(spot_eur_mwh=10.0, ci_g_kwh=20.0, temp_c=2.0)
    job = one_job(home_site="north").iloc[0]
    result = cost(job, FLEET[FLEET["card"] == "north-1-g3"], T0, SITES, SPECS, slots)
    power = 1 * (0.3 - 0.03) + 1 / 4 * (0.75 - 0.4)  # 0.3575 kW
    energy = power * 1.1 * 5                          # PUE 1.1 below 8 C
    assert result["end_ts"] == T0 + pd.Timedelta(hours=5)
    assert result["energy_kwh"] == pytest.approx(energy)
    assert result["elec_eur"] == pytest.approx(energy * (10 + 15) / 1000)
    assert result["co2_kg"] == pytest.approx(energy * 20 / 1000)
    assert result["carbon_eur"] == pytest.approx(energy * 20 * 1e-6 * DEFAULT_PARAMS.carbon_price_eur_t)
    assert result["move_eur"] == 0 and result["wear_eur"] > 0
    assert result["total_eur"] == pytest.approx(sum(result[c] for c in ("elec_eur", "carbon_eur", "wear_eur", "move_eur")))


# --- The scheduler gives the same numbers as the slow cost function ----------------------------
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_scheduler_costs_equal_the_slow_cost_function(placements, strategy):
    """Replay the placements in the order of the scheduler, with the same card ages, and compare every cost."""
    fleet = FLEET.set_index("card").astype({"age_flh": float})
    jobs = JOBS.set_index("job")
    placed = placements[strategy].set_index("job")
    order = JOBS.sort_values(["submit_ts", "deadline_ts", "job"], kind="stable")["job"]
    assert list(placed.index) == list(order)
    busy_until = {}  # server -> list of (start, end)
    for name in order:
        row, job = placed.loc[name], jobs.loc[name].copy()
        if row["site"] == "":  # the job fits on no card that it may use
            continue
        job["job"] = name
        cards = fleet.loc[list(row["cards"])].reset_index()
        site = SITES.set_index("site").loc[row["site"]]
        overlaps = any(s < row["end_ts"] and row["start_ts"] < e for s, e in busy_until.get(row["server"], []))
        was_off = (not site["stays_on"]) and not overlaps
        slow = cost(job, cards, row["start_ts"], SITES, SPECS, SLOTS, server_was_off=was_off)
        assert abs(row["end_ts"] - slow.pop("end_ts")) < pd.Timedelta(seconds=1)
        for column, value in slow.items():
            assert row[column] == pytest.approx(value, rel=1e-9), (name, column)
        busy_until.setdefault(row["server"], []).append((row["start_ts"], row["end_ts"]))
        # The scheduler ages the cards after each job. Do the same here.
        from src.contracts import gpu_temp_c, has_free_cooling
        from src.wear_cost import aging_factor
        zone = SLOTS[SLOTS["zone"] == site["zone"]].set_index("ts")["temp_c"]
        hours_total = (row["end_ts"] - row["start_ts"]) / pd.Timedelta(hours=1)
        n = int(np.ceil(hours_total / SLOT_H - 1e-9))
        hours = np.full(n, SLOT_H)
        hours[-1] = hours_total - SLOT_H * (n - 1)
        temps = zone.loc[row["start_ts"]:].to_numpy()[:n]
        aged = float(np.sum(aging_factor(gpu_temp_c(temps, has_free_cooling(site["pue_free"], site["pue_mech"]))) * hours))
        fleet.loc[list(row["cards"]), "age_flh"] += aged


# --- Hard rules ---------------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_hard_rules_hold_for_every_strategy(placements, strategy):
    table = placements[strategy].merge(JOBS, on="job")
    assert list(placements[strategy].columns) == PLACEMENT_COLUMNS and len(table) == len(JOBS)
    # A job with no row can run nowhere: its data must stay at a home site that has no card for it.
    cannot_run = table["site"] == ""
    assert (table.loc[cannot_run, "stay_local"] | (table.loc[cannot_run, "mem_gb"] > 80)).all() and cannot_run.sum() < 10
    table = table[~cannot_run]
    spec = SPECS.set_index("card_type")
    fleet = FLEET.set_index("card")
    assert (table["start_ts"] >= table["submit_ts"]).all()
    assert (table["cards"].map(len) == table["k_gpus"]).all()
    assert (table["mem_gb"] <= table["card_type"].map(spec["mem_gb"])).all()
    assert all(precision in spec.at[card_type, "precisions"].split() for precision, card_type in zip(table["precision"], table["card_type"]))
    for row in table.itertuples():
        assert set(fleet.loc[list(row.cards), "server"]) == {row.server}        # k cards on ONE server
        assert len(set(row.cards)) == row.k_gpus
    on_time = table[~table["fallback"]]
    run = on_time["end_ts"] - on_time["start_ts"]
    assert (on_time["start_ts"] + 1.5 * run <= on_time["deadline_ts"] + pd.Timedelta(seconds=1)).all()
    moved = table["site"] != table["home_site"]
    if strategy != "operational":
        assert not (moved & table["stay_local"]).any()
        assert (table.loc[moved, "start_ts"] >= table.loc[moved, "submit_ts"] + pd.Timedelta(minutes=30)).all()
    assert (table["move_eur"] > 0).equals(moved)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_card_runs_two_jobs_at_the_same_time(placements, strategy):
    runs = placements[strategy].explode("cards").dropna(subset="cards").sort_values(["cards", "start_ts"])
    # A run blocks whole slots, so the next run on the card starts at or after the end of the last slot.
    blocked_until = runs["end_ts"].dt.ceil("15min").groupby(runs["cards"]).shift()
    assert (runs["start_ts"] >= blocked_until.fillna(runs["start_ts"])).all()


def test_operational_baseline_stays_at_home_when_the_home_site_has_a_card_that_fits(placements):
    table = placements["operational"].merge(JOBS, on="job")
    table = table[table["site"] != ""].reset_index(drop=True)
    spec, home_type = SPECS.set_index("card_type"), FLEET.groupby("site")["card_type"].first()
    home_spec = spec.loc[table["home_site"].map(home_type)].reset_index()
    home_size = table["home_site"].map(FLEET.groupby("site")["n_gpus"].first())
    fits = ((table["mem_gb"] <= home_spec["mem_gb"]) & (table["k_gpus"] <= home_size)
            & np.array([p in s.split() for p, s in zip(table["precision"], home_spec["precisions"])]))
    assert fits.any() and (~fits).any()
    assert (table.loc[fits, "site"] == table.loc[fits, "home_site"]).all()
    assert table.loc[~fits, "fallback"].all()  # no card at home: the job runs somewhere else and is flagged


# --- The strategies do what their names say -----------------------------------------------------
def test_one_job_goes_to_the_cheapest_hours_and_each_strategy_wins_its_own_measure():
    result = {s: schedule(one_job(), FLEET, SITES, SPECS, SLOTS, strategy=s, hindsight=True).iloc[0] for s in STRATEGIES}
    assert result["operational"]["site"] == "south" and result["operational"]["start_ts"] == T0 + pd.Timedelta(hours=8)
    assert result["price_only"]["elec_eur"] == min(r["elec_eur"] for r in result.values())
    assert result["carbon_only"]["co2_kg"] == min(r["co2_kg"] for r in result.values())
    assert result["ours"]["total_eur"] == min(r["total_eur"] for r in result.values())
    assert result["ours"]["total_eur"] < result["operational"]["total_eur"]


def test_ours_is_the_cheapest_of_all_candidates_by_brute_force():
    job = one_job(k_gpus=2, work_h100_h=0.33)  # 0.33 h on an H100: the last slot is partial
    best = schedule(job, FLEET, SITES, SPECS, SLOTS, hindsight=True).iloc[0]
    cheapest = np.inf
    for server, cards in FLEET.groupby("server"):
        if len(cards) < 2:
            continue
        youngest = cards.sort_values("age_flh").head(2)
        moved = cards["site"].iloc[0] != "south"
        hours = 0.33 / SPECS.set_index("card_type").at[cards["card_type"].iloc[0], "speed_training"]
        start = job["submit_ts"].iloc[0] + pd.Timedelta(minutes=30 if moved else 0)
        while start + pd.Timedelta(hours=1.5 * hours) <= job["deadline_ts"].iloc[0]:
            cheapest = min(cheapest, cost(job.iloc[0], youngest, start, SITES, SPECS, SLOTS)["total_eur"])
            start += pd.Timedelta(minutes=15)
    assert best["total_eur"] == pytest.approx(cheapest, rel=1e-9)


def test_ours_gives_the_work_to_the_youngest_cards_and_the_others_do_not_look():
    job = one_job(k_gpus=2, stay_local=True)
    ours = schedule(job, FLEET, SITES, SPECS, SLOTS, strategy="ours").iloc[0]
    price = schedule(job, FLEET, SITES, SPECS, SLOTS, strategy="price_only").iloc[0]
    assert set(ours["cards"]) == {"south-1-g2", "south-1-g3"}   # ages 2000 and 1000
    assert set(price["cards"]) == {"south-1-g0", "south-1-g1"}  # the first two cards
    assert ours["wear_eur"] < price["wear_eur"]


def test_a_sleeping_rig_pays_its_wake_up_power():
    job = one_job(home_site="rig", stay_local=True, work_h100_h=0.25)  # 1 hour on the RTX 3090
    row = schedule(job, FLEET, SITES, SPECS, SLOTS, hindsight=True).iloc[0]
    hours = (row["end_ts"] - row["start_ts"]) / pd.Timedelta(hours=1)
    power = (0.35 - 0.035) + (0.15 - 0.05) + (0.05 + 0.035)  # card + host + wake-up
    assert row["site"] == "rig" and row["energy_kwh"] == pytest.approx(power * 1.0 * hours)


def test_a_job_with_no_time_left_is_flagged_and_runs_where_it_ends_first():
    job = one_job(deadline_ts=T0 + pd.Timedelta(hours=8, minutes=30))  # 1 h of work, 30 minutes left
    row = schedule(job, FLEET, SITES, SPECS, SLOTS).iloc[0]
    assert row["fallback"] and row["card_type"] == "H100" and row["start_ts"] == T0 + pd.Timedelta(hours=8)


def test_a_job_that_fits_on_no_card_gets_an_empty_row():
    row = schedule(one_job(mem_gb=500), FLEET, SITES, SPECS, SLOTS).iloc[0]
    assert row["site"] == "" and row["fallback"] and np.isnan(row["total_eur"])
    assert summary(pd.DataFrame([row]))["jobs"].sum() == 0


# --- What the scheduler knows -------------------------------------------------------------------
def test_published_prices_end_at_the_end_of_the_market_day():
    assert known_price_end(40) == 92             # 10:00 UTC: prices are known until 23:00 UTC (24:00 CET) today
    assert known_price_end(64) == 92 + 96        # 16:00 UTC: the prices of tomorrow are published
    assert known_price_end(94) == 92 + 96        # 23:30 UTC: tomorrow's market day has started, the day after is not published
    assert known_price_end(96 + 63) == 92 + 96   # 15:45 UTC on the next day


def test_planning_uses_only_what_is_known_when_the_job_arrives():
    world = prepare(FLEET, SITES, SPECS, SLOTS)
    submit = 96 + 40  # day 2, 10:00 UTC
    elec, co2 = planning_rates(world, submit, submit, submit + 200, hindsight=False)
    real_elec, real_co2 = planning_rates(world, submit, submit, submit + 200, hindsight=True)
    known = known_price_end(submit) - submit
    assert np.allclose(elec[:, :known], real_elec[:, :known])          # published prices are the real prices
    assert not np.allclose(elec[:, known:], real_elec[:, known:])      # after that, the scheduler must guess
    assert not np.allclose(co2, real_co2)                              # the carbon intensity is always a guess
    # Change every value that is NOT known at submit time. The plan must not change.
    future = SLOTS.copy()
    late = future["ts"] >= T0 + pd.Timedelta(minutes=15) * (submit - 8)
    future.loc[late, "ci_g_kwh"] *= 3
    future.loc[future["ts"] >= T0 + pd.Timedelta(minutes=15) * known_price_end(submit), "spot_eur_mwh"] += 500
    elec2, co22 = planning_rates(prepare(FLEET, SITES, SPECS, future), submit, submit, submit + 200, hindsight=False)
    assert np.allclose(elec, elec2) and np.allclose(co2, co22)


def test_summary_adds_up(placements):
    table = summary(pd.concat(placements.values()))
    assert list(table.index) == STRATEGIES and (table["jobs"] + table["not_placed"] == len(JOBS)).all()
    parts = table[["elec_eur", "carbon_eur", "wear_eur", "move_eur"]].sum(axis=1)
    assert np.allclose(parts, table["total_eur"])


# --- Capacity impact ----------------------------------------------------------------------------
def test_capacity_impact_counts_the_peak_of_bought_cards():
    # Three jobs arrive at the same time at "rig" (one RTX 3090). Each needs one card and must start at once.
    jobs = pd.concat([one_job(job=f"j{i}", home_site="rig", job_class="online_inference", work_h100_h=0.3,
                              deadline_ts=T0 + pd.Timedelta(hours=9, minutes=30)) for i in range(3)], ignore_index=True)
    result = capacity_impact(jobs, FLEET, SITES, SPECS, SLOTS)
    # Alone: one job runs on the rig (0.3 / 0.3 = 1 h, deadline 1.5 h later). The other two need a new card each.
    assert result["gpus_alone"] == 2 and result["gpus_alone_by_site"] == {"north": 0, "south": 0, "rig": 2}
    # Pooled: the idle H100 cards at "south" take them (30 minutes to move, then 0.3 h of work).
    assert result["gpus_pooled"] == 0 and result["gpus_not_bought"] == 2
    assert result["embodied_kg_avoided"] == 2 * 164


def test_capacity_impact_reuses_a_bought_card_for_a_later_job():
    later = one_job(job="late", home_site="rig", job_class="online_inference", work_h100_h=0.3,
                    submit_ts=T0 + pd.Timedelta(hours=30), deadline_ts=T0 + pd.Timedelta(hours=31, minutes=30), stay_local=True)
    jobs = pd.concat([one_job(job=f"j{i}", home_site="rig", job_class="online_inference", work_h100_h=0.3, stay_local=True,
                              deadline_ts=T0 + pd.Timedelta(hours=9, minutes=30)) for i in range(2)] + [later, later.assign(job="late2")],
                     ignore_index=True)
    result = capacity_impact(jobs, FLEET, SITES, SPECS, SLOTS)
    assert result["gpus_alone"] == 1   # two times, one job too many: the same new card serves both
    assert result["gpus_pooled"] == 1  # the data cannot leave the rig, so pooling does not help
    assert result["gpus_not_bought"] == 0


# --- Cross-zone replay --------------------------------------------------------------------------
def test_cross_zone_replay_the_old_card_wins_only_when_the_other_zone_is_dear():
    slots = SLOTS.copy()  # make the night in the dear zone very cheap, so that the result is clear
    slots.loc[(slots["zone"] == "DEAR") & (slots["ts"].dt.hour < 6), "spot_eur_mwh"] = -10.0
    replay = cross_zone_replay(("north", "V100"), ("south", "H100"), T0, T0 + pd.Timedelta(hours=47, minutes=45),
                               FLEET, SITES, SPECS, slots, work_h100_h=0.2)
    assert len(replay) == 2 * 192 and np.allclose(replay[["elec_eur", "carbon_eur", "wear_eur"]].sum(axis=1), replay["total_eur"])
    old, new = (replay[replay["option"] == o].set_index("ts") for o in ("old card", "new card"))
    assert (old["hours"] == 1.0).all() and np.allclose(new["hours"], 0.2)
    assert (old["energy_kwh"] > new["energy_kwh"]).all()  # the old card always needs more energy for the same work
    wins = winner(replay)
    night, day = wins[wins.index.hour < 5], wins[(wins.index.hour >= 7) & (wins.index.hour < 23)]
    assert (night == "new card").all()  # the dear zone is cheap at night: the new card wins
    assert (day == "old card").all()    # in the day the price gap opens: the old card wins


# --- One lever at a time, and the waiting numbers ---------------------------------------------------
def test_home_only_keeps_a_job_at_home_if_a_card_at_home_fits_it():
    jobs, fleet, sites, specs, slots = JOBS, FLEET, SITES, SPECS, SLOTS
    placed = schedule(jobs, fleet, sites, specs, slots, strategy="ours", home_only=True)
    placed = placed[placed["site"] != ""].merge(jobs[["job", "home_site"]], on="job")
    at_home = placed["site"] == placed["home_site"]
    assert at_home.mean() > 0.5
    assert placed.loc[~at_home, "fallback"].all()  # a job leaves home only if no card at home fits it
    assert (placed.loc[at_home, "move_eur"] == 0).all()


def test_start_now_starts_every_job_that_keeps_its_deadline_when_it_arrives():
    jobs, fleet, sites, specs, slots = JOBS, FLEET, SITES, SPECS, SLOTS
    no_transfer = Params(move_delay_h=0.0)
    placed = schedule(jobs, fleet, sites, specs, slots, no_transfer, strategy="ours", start_now=True)
    on_time = placed[~placed["fallback"]].merge(jobs[["job", "submit_ts"]], on="job")
    assert len(on_time) > 0
    assert (on_time["start_ts"] == on_time["submit_ts"]).all()


def test_waiting_is_the_time_from_arrival_to_start():
    from src.schedule import waiting

    jobs, fleet, sites, specs, slots = JOBS, FLEET, SITES, SPECS, SLOTS
    placed = pd.concat([schedule(jobs, fleet, sites, specs, slots, strategy=s) for s in ("ours", "operational")])
    table = waiting(placed, jobs)
    by_hand = placed[placed["site"] != ""].merge(jobs[["job", "submit_ts"]], on="job")
    hours = (by_hand["start_ts"] - by_hand["submit_ts"]) / pd.Timedelta(hours=1)
    assert table.loc["ours", "median_h"] == pytest.approx(hours[by_hand["strategy"] == "ours"].median())
    assert table.loc["operational", "share_over_12h"] == pytest.approx((hours[by_hand["strategy"] == "operational"] > 12).mean())
    assert (table["median_h"] >= 0).all()
