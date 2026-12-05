"""Tests of src/views.py on small hand-made tables."""

import pandas as pd
import pytest

from src import views

SLOT = pd.Timedelta(minutes=15)
SUMMARY = {
    "operational": {"total_eur": 200.0, "elec_eur": 150.0, "carbon_eur": 20.0, "wear_eur": 30.0, "move_eur": 0.0,
                    "co2_kg": 100.0, "energy_kwh": 1000.0, "fallbacks": 50},
    "ours": {"total_eur": 150.0, "elec_eur": 100.0, "carbon_eur": 15.0, "wear_eur": 25.0, "move_eur": 10.0,
             "co2_kg": 80.0, "energy_kwh": 900.0, "fallbacks": 5},
    "carbon_only": {"total_eur": 220.0, "elec_eur": 140.0, "carbon_eur": 10.0, "wear_eur": 50.0, "move_eur": 20.0,
                    "co2_kg": 60.0, "energy_kwh": 1200.0, "fallbacks": 5},
}


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# --- Numbers as text -------------------------------------------------------------------------
def test_numbers_get_fewer_digits_when_they_are_large():
    assert views.fmt_number(1421.4, "EUR") == "1,421 EUR"
    assert views.fmt_number(71.64, "EUR") == "71.6 EUR"
    assert views.fmt_number(5.5, "kWh") == "5.50 kWh"
    assert views.fmt_eur(0.0123) == "0.012 EUR"
    assert views.fmt_number(5, "jobs") == "5 jobs"


def test_co2_is_in_grams_below_one_kilogram():
    assert views.fmt_co2(0.034) == "34 g CO2e"
    assert views.fmt_co2(12.34) == "12.3 kg CO2e"


def test_a_difference_shows_its_sign():
    assert views.signed(views.fmt_eur, 0.002) == "+0.002 EUR"
    assert views.signed(views.fmt_co2, -0.012) == "-12 g CO2e"
    assert views.signed(views.fmt_eur, -0.0000001) == views.signed(views.fmt_eur, 0.0)  # no "-0.000 EUR"


# --- Savings screen --------------------------------------------------------------------------
def test_summary_table_puts_the_strategies_in_the_shared_order():
    table = views.summary_table(SUMMARY)
    assert table.index.tolist() == ["ours", "operational", "carbon_only"]
    assert table.at["ours", "total_eur"] == 150.0


def test_savings_are_baseline_minus_ours():
    saved = views.savings(views.summary_table(SUMMARY))
    assert saved["eur_saved"] == pytest.approx(50.0)
    assert saved["eur_saved_share"] == pytest.approx(0.25)
    assert saved["co2_kg_avoided"] == pytest.approx(20.0)
    assert saved["co2_avoided_share"] == pytest.approx(0.2)
    assert saved["energy_kwh_saved"] == pytest.approx(100.0)
    assert saved["fewer_fallbacks"] == 45


def test_best_strategy_returns_every_strategy_of_a_tie():
    table = views.summary_table(SUMMARY)
    assert views.best_strategy(table, "co2_kg") == ["carbon_only"]
    assert views.best_strategy(table, "fallbacks") == ["ours", "carbon_only"]


def test_notes_say_where_another_strategy_wins():
    notes = views.honest_notes(views.summary_table(SUMMARY))
    co2 = next(note for note in notes if "CO2" in note)
    assert co2 == ("Lowest CO2 from electricity: Lowest carbon only (60.0 kg CO2e). "
                   "Our router has 80.0 kg CO2e: 20.0 kg CO2e more.")
    total = next(note for note in notes if "total cost" in note)
    assert total == "Lowest total cost: Our router (150 EUR)."  # no "more" when our router is the best


def test_cost_parts_add_up_to_the_total():
    table = views.summary_table(SUMMARY)
    long = views.cost_parts_long(table)
    assert len(long) == 3 * 4
    assert set(long["part"]) == {"Electricity", "Carbon price", "Wear", "Moving data"}
    assert long.groupby("strategy")["eur"].sum().loc["ours"] == pytest.approx(table.at["ours", "total_eur"])


def test_work_share_adds_up_to_one_for_each_strategy():
    share = views.work_share({"A100": {"ours": 1.0, "operational": 1.0}, "H100": {"ours": 3.0, "operational": 1.0}})
    assert share.index.tolist() == ["H100", "A100"]  # most work first
    assert share["ours"].tolist() == [0.75, 0.25]
    assert share.sum(axis=0).tolist() == [1.0, 1.0]


# --- Savings screen: sentences and small tables built from the numbers ---------------------------
def row(total: float, co2: float, fallbacks: int = 0, moved: int = 0) -> dict:
    return {"total_eur": total, "co2_kg": co2, "fallbacks": fallbacks, "moved": moved}


def test_words_for_a_change_come_from_the_number():
    assert views.pct_change(80.0, 100.0) == pytest.approx(-20.0)
    assert views.describe_change("the cost", -12.34) == "cuts the cost by 12.3 %"
    assert views.describe_change("the cost", 3.0) == "raises the cost by 3.0 %"
    assert views.describe_change("the CO2", -0.4) == "changes the CO2 by only -0.4 %"
    assert views.change_range("the cost", [-20.0, -10.0]) == "the cost falls by 10.0 to 20.0 %"
    assert views.change_range("the cost", [5.0, 10.0]) == "the cost rises by 5.0 to 10.0 %"
    assert views.change_range("the cost", [-5.0, 10.0]) == "the cost changes by -5.0 to +10.0 %"


def test_waiting_sentence_has_the_numbers_of_both_sides():
    waiting = {"ours": {"median_h": 2.0, "median_flexible_h": 3.5, "share_over_12h": 0.25},
               "operational": {"median_h": 0.0, "median_flexible_h": 0.5, "share_over_12h": 0.1}}
    assert views.waiting_sentence(waiting) == (
        "The price of the saving is waiting. With our router a job that can wait starts a median of 3.5 hours "
        "after it arrives (baseline: 0.5 hours). 25 % of all jobs start more than 12 hours after they arrive "
        "(baseline: 10 %). Every job that is not counted as late starts in time for our deadline rule.")


def test_waiting_sentence_does_not_blame_waiting_when_we_wait_less():
    waiting = {"ours": {"median_h": 0.0, "median_flexible_h": 0.5, "share_over_12h": 0.0},
               "operational": {"median_h": 0.0, "median_flexible_h": 2.0, "share_over_12h": 0.1}}
    assert views.waiting_sentence(waiting).startswith("With our router a job that can wait starts a median of 0.5 hours")


def test_sentences_are_left_out_when_the_key_is_missing():
    assert views.waiting_sentence(None) is None
    assert views.waiting_sentence({"ours": {}}) is None
    assert views.seed_sentence(None) is None
    assert views.seed_sentence([]) is None
    assert views.late_jobs_sentence(None) is None
    assert views.lever_table(SUMMARY, None) is None
    assert views.lever_table(SUMMARY, []) is None
    assert views.move_cost_table(None) is None
    assert views.move_cost_table([{"move_eur": 0.02, "summary": {"ours": row(1, 1)}}]) is None  # no baseline


def test_seed_sentence_gives_the_smallest_and_the_largest_change():
    steps = [{"seed": 0, "summary": {"ours": row(80, 60, 5), "operational": row(100, 100, 50)}},
             {"seed": 1, "summary": {"ours": row(90, 70, 9), "operational": row(100, 100, 30)}},
             {"seed": 2, "summary": {"ours": row(85, 65, 7), "operational": row(100, 100, 40)}}]
    assert views.seed_sentence(steps) == ("The job classes are drawn at random. Over 3 draws the cost falls by 10.0 to 20.0 % "
                                          "and the CO2 falls by 30.0 to 40.0 %. This page shows draw 0.")
    assert views.late_jobs_sentence(steps) == "Over 3 draws our router is late for 5 to 9 jobs and the baseline for 30 to 50 jobs."


def test_hindsight_sentence_says_less_or_more():
    assert views.hindsight_sentence(100.0, 95.0) == (
        "The same scheduler with perfect knowledge of the week would pay 95.0 EUR (5.0 % less).")
    assert views.hindsight_sentence(100.0, 102.0).endswith("(2.0 % more).")


LEVERS = [{"key": "home_only", "name": "Only wait", "summary": row(170.0, 99.5, 20)},
          {"key": "no_wait", "name": "Only move", "summary": row(202.0, 70.0, 30)}]


def test_lever_table_has_four_rows_and_changes_against_the_baseline():
    table = views.lever_table(SUMMARY, LEVERS)
    assert table.index.tolist() == ["Baseline", "Only wait", "Only move", "Our router: move and wait"]
    assert table["total_eur"].tolist() == [200.0, 170.0, 202.0, 150.0]
    assert table["eur_change_pct"].tolist() == pytest.approx([0.0, -15.0, 1.0, -25.0])
    assert table["co2_change_pct"].tolist() == pytest.approx([0.0, -0.5, -30.0, -20.0])
    assert table["fallbacks"].tolist() == [50, 20, 30, 5]


def test_lever_sentence_states_only_what_the_numbers_show():
    sentence = views.lever_sentence(views.lever_table(SUMMARY, LEVERS))
    assert "Only wait: this cuts the cost by 15.0 % and changes the CO2 by only -0.5 %." in sentence
    assert "Only move: this raises the cost by 1.0 % and cuts the CO2 by 30.0 %." in sentence
    # Our router has the lowest cost here, but "Only move" has the lowest CO2: no claim that the full router wins both.
    assert "The saving needs both" not in sentence
    assert sentence.endswith("The lowest cost is in the row 'Our router: move and wait'. The lowest CO2 is in the row 'Only move'.")


def test_lever_sentence_says_the_saving_needs_both_when_the_full_router_wins_both():
    levers = [{"key": "home_only", "name": "Only wait", "summary": row(170.0, 99.5)},
              {"key": "no_wait", "name": "Only move", "summary": row(202.0, 90.0)}]
    sentence = views.lever_sentence(views.lever_table(SUMMARY, levers))
    assert sentence.endswith("The saving needs both: the full router has the lowest cost and the lowest CO2 of these rows.")


def move_steps(ours_totals: list) -> list:
    costs = [0.02, 0.05, 0.10, 0.20, 0.50]
    return [{"move_eur": cost, "summary": {"ours": row(total, 80.0 + i, 5, 100 - 10 * i), "operational": row(200.0, 100.0)}}
            for i, (cost, total) in enumerate(zip(costs, ours_totals, strict=True))]


def test_move_cost_table_has_one_row_for_each_step():
    table = views.move_cost_table(move_steps([150.0, 160.0, 175.0, 190.0, 210.0])[::-1])  # any order in the file
    assert table["move_eur"].tolist() == [0.02, 0.05, 0.10, 0.20, 0.50]
    assert table["eur_change_pct"].tolist() == pytest.approx([-25.0, -20.0, -12.5, -5.0, 5.0])
    assert table["co2_change_pct"].tolist() == pytest.approx([-20.0, -19.0, -18.0, -17.0, -16.0])
    assert table["moved"].tolist() == [100, 90, 80, 70, 60]


def test_move_cost_sentence_finds_the_break_even_in_the_table():
    table = views.move_cost_table(move_steps([150.0, 160.0, 175.0, 190.0, 210.0]))
    assert views.move_cost_sentence(table, 0.02) == (
        "The cost of moving a job (0.02 EUR) is a placeholder. We have no source for it. "
        "The CO2 saving is robust: 16.0 to 20.0 % less in every row. "
        "The cost saving is not: it is gone when a move costs about 0.20 to 0.50 EUR.")


def test_move_cost_sentence_when_the_cost_saving_stays_or_never_was():
    stays = views.move_cost_sentence(views.move_cost_table(move_steps([150.0, 160.0, 175.0, 190.0, 199.0])), 0.02)
    assert stays.endswith("The cost saving stays in every row, up to 0.50 EUR for each move.")
    never = views.move_cost_sentence(views.move_cost_table(move_steps([201.0, 210.0, 220.0, 230.0, 240.0])), 0.02)
    assert never.endswith("There is no cost saving, even when a move costs 0.02 EUR.")


# --- Timeline screen ---------------------------------------------------------------------------
def test_card_bars_have_one_row_for_each_job_and_card():
    placements = pd.DataFrame({
        "job": ["a", "b", "c", "a"],
        "strategy": ["ours", "ours", "ours", "operational"],
        "site": ["north", "north", "south", "south"],
        "card_type": ["A100", "A100", "H100", "H100"],
        "cards": [["n1", "n2"], ["n1"], ["s1"], ["s1"]],
        "start_ts": [ts("2026-11-23 01:00"), ts("2026-11-23 00:00"), ts("2026-11-23 00:00"), ts("2026-11-23 00:00")],
        "end_ts": [ts("2026-11-23 02:00"), ts("2026-11-23 00:30"), ts("2026-11-23 00:30"), ts("2026-11-23 00:30")],
        "fallback": [False, False, False, False],
    })
    jobs = pd.DataFrame({"job": ["a", "b", "c"], "job_class": ["training"] * 3, "home_site": ["south", "north", "south"]})
    bars = views.card_bars(placements, jobs, "ours", "north")
    assert bars[["card", "job"]].values.tolist() == [["n1", "b"], ["n1", "a"], ["n2", "a"]]  # by card, then by start
    assert bars["origin"].tolist() == ["Job of this site", "Moved here from another site", "Moved here from another site"]


# --- Cross-zone replay screen ------------------------------------------------------------------
def make_replay(old: list, new: list) -> pd.DataFrame:
    times = pd.date_range("2026-11-24", periods=len(old), freq=SLOT, tz="UTC")
    return pd.concat([pd.DataFrame({"ts": times, "option": "old card", "total_eur": old}),
                      pd.DataFrame({"ts": times, "option": "new card", "total_eur": new})], ignore_index=True)


def test_winner_runs_are_the_blocks_with_the_same_cheaper_card():
    replay = make_replay(old=[1.0, 1.0, 3.0, 3.0, 1.0], new=[2.0, 2.0, 2.0, 2.0, 2.0])
    runs = views.winner_runs(replay, SLOT)
    assert runs["winner"].tolist() == ["old card", "new card", "old card"]
    assert runs["start"].tolist() == [ts("2026-11-24 00:00"), ts("2026-11-24 00:30"), ts("2026-11-24 01:00")]
    assert runs["end"].tolist() == [ts("2026-11-24 00:30"), ts("2026-11-24 01:00"), ts("2026-11-24 01:15")]
    assert views.winner_changes(replay, SLOT) == 2


def test_no_change_when_one_card_is_always_cheaper():
    assert views.winner_changes(make_replay(old=[3.0, 3.0], new=[2.0, 2.0]), SLOT) == 0


def test_biggest_lead_is_the_slot_where_the_old_card_wins_by_most():
    replay = make_replay(old=[1.9, 1.0, 3.0], new=[2.0, 2.0, 2.0])
    assert views.biggest_lead(replay, "old card") == ts("2026-11-24 00:15")


# --- One job -----------------------------------------------------------------------------------
CITY = {"malmo-dc": "Malmo", "lulea-dc": "Lulea"}
JOB = pd.Series({"job": "j1", "job_class": "training", "k_gpus": 2, "home_site": "malmo-dc",
                 "submit_ts": ts("2026-11-24 01:00")})


def placement(site: str, card_type: str, start: str, total: float, elec: float, co2: float, wear: float,
              cards=("c1", "c2"), fallback: bool = False) -> pd.Series:
    return pd.Series({"site": site, "card_type": card_type, "cards": list(cards), "start_ts": ts(start),
                      "total_eur": total, "elec_eur": elec, "co2_kg": co2, "wear_eur": wear, "fallback": fallback})


def test_sentence_for_a_job_that_was_moved_and_got_cheaper():
    ours = placement("lulea-dc", "A100", "2026-11-24 03:15", total=0.012, elec=0.006, co2=0.010, wear=0.004)
    base = placement("malmo-dc", "H100", "2026-11-24 01:00", total=0.031, elec=0.020, co2=0.022, wear=0.002)
    assert views.job_sentence(JOB, ours, base, CITY) == (
        "Job j1 (training, 2 GPUs, home Malmo) ran in Lulea on 2 A100 cards from Tue 24 Nov 03:15 UTC: "
        "0.012 EUR instead of 0.031 EUR at home at once; electricity -70 %, CO2 -12 g CO2e, wear +0.002 EUR, "
        "start 2.25 h after it arrived.")


def test_sentence_does_not_say_at_home_when_the_baseline_ran_elsewhere():
    ours = placement("lulea-dc", "A100", "2026-11-24 01:00", total=0.040, elec=0.030, co2=0.010, wear=0.004)
    base = placement("lulea-dc", "V100", "2026-11-24 01:00", total=0.031, elec=0.020, co2=0.022, wear=0.002, cards=("c9", "c8"))
    sentence = views.job_sentence(JOB, ours, base, CITY)
    assert "at home at once" not in sentence
    assert "which is more than the 0.031 EUR in the baseline (Lulea, V100, from Tue 24 Nov 01:00 UTC)" in sentence
    assert "after it arrived" not in sentence  # the job did not wait


def test_sentence_when_both_made_the_same_choice():
    same = placement("malmo-dc", "H100", "2026-11-24 01:00", total=0.031, elec=0.020, co2=0.022, wear=0.002)
    assert views.job_sentence(JOB, same, same, CITY).endswith("0.031 EUR. The baseline made the same choice.")


def test_sentence_for_a_job_that_fits_nowhere_claims_no_cost():
    nowhere = placement("", "", "2026-11-24 01:00", total=float("nan"), elec=float("nan"), co2=float("nan"),
                        wear=float("nan"), cards=(), fallback=True)
    sentence = views.job_sentence(JOB, nowhere, nowhere, CITY)
    assert sentence == "Job j1 (training, 2 GPUs, home Malmo) fits on no card of the fleet, so our router did not place it."


def test_sentence_says_when_the_job_missed_the_deadline_rule():
    ours = placement("lulea-dc", "A100", "2026-11-24 01:00", total=0.012, elec=0.006, co2=0.010, wear=0.004, fallback=True)
    base = placement("malmo-dc", "H100", "2026-11-24 01:00", total=0.031, elec=0.020, co2=0.022, wear=0.002)
    assert views.job_sentence(JOB, ours, base, CITY).endswith("It missed the deadline rule and ran as a fallback.")


# --- Savings screen: the week scaled to the real cluster -------------------------------------------
SCALE = {"real_cluster_gpus": 1000, "fleet_cards": 40, "factor": 25.0}


def test_large_co2_is_in_tonnes_from_1000_kg():
    assert views.fmt_co2_large(999.4) == "999 kg CO2e"
    assert views.fmt_co2_large(1000.0) == "1.00 t CO2e"
    assert views.fmt_co2_large(11400.0) == "11.4 t CO2e"
    assert views.fmt_co2_large(0.5) == "500 g CO2e"


def test_scaled_savings_are_the_week_times_the_factor():
    saved = views.savings(views.summary_table(SUMMARY))  # 50 EUR and 20 kg in the week
    assert views.scaled_savings(saved, SCALE) == {"eur_saved": 1250.0, "co2_kg_avoided": 500.0}


def test_scaled_savings_are_skipped_without_a_full_scale():
    saved = views.savings(views.summary_table(SUMMARY))
    assert views.scaled_savings(saved, None) is None
    assert views.scaled_savings(saved, {"factor": 25.0}) is None
    assert views.scale_sentence(None) is None
    assert views.scale_sentence({}) is None


def test_scale_sentence_is_made_from_the_numbers():
    text = views.scale_sentence(SCALE)
    assert "has 1,000 GPUs (real)" in text
    assert "about 25 times our fleet of 40 cards" in text
    assert "About 25 copies of our fleet and its jobs would save this much in the week." in text
    assert "year" not in text


# --- Savings screen: where the large owners sit ----------------------------------------------------
def home_steps() -> list:
    """Three ways to place the large owners. The baseline is 100 EUR and 100 kg, so the change is easy to read."""
    places = [("north-dc", 80.0, 90.0), ("south-dc", 85.0, 70.0), ("east-dc", 78.0, 60.0)]
    return [{"first_site": number, "busiest_home_site": site, "home_load_share": {site: 0.9},
             "summary": {"ours": row(eur, co2), "operational": row(100.0, 100.0)}}
            for number, (site, eur, co2) in enumerate(places)]


def test_change_range_can_add_the_mean():
    assert views.change_range("the cost", [-10.0, -20.0, -15.0], with_mean=True) == "the cost falls by 10.0 to 20.0 % (mean 15.0 %)"
    assert views.change_range("the CO2", [1.0, 3.0], with_mean=True) == "the CO2 rises by 1.0 to 3.0 % (mean 2.0 %)"
    assert views.change_range("the CO2", [-1.0, 3.0], with_mean=True) == "the CO2 changes by -1.0 to +3.0 % (mean +1.0 %)"


def test_home_table_has_one_row_for_each_choice():
    table = views.home_table(home_steps(), 1, {"north-dc": "Northtown"})
    assert table["choice"].tolist() == [1, 2, 3]
    assert table["busiest_site"].tolist() == ["Northtown", "south-dc", "east-dc"]  # the city name where we know it
    assert table["eur_change_pct"].tolist() == pytest.approx([-20.0, -15.0, -22.0])
    assert table["co2_change_pct"].tolist() == pytest.approx([-10.0, -30.0, -40.0])
    assert table["shown"].tolist() == [False, True, False]


def test_home_table_is_skipped_without_the_key():
    assert views.home_table(None) is None
    assert views.home_table([]) is None
    assert views.home_table([{"first_site": 0, "summary": {"ours": row(1.0, 1.0)}}]) is None  # no baseline
    assert views.home_sentence(None) is None


def test_closest_to_mean_uses_cost_and_co2():
    # Means: -19 % and -26.7 %. The gaps are 17.7, 7.3 and 16.3 percent points.
    assert views.closest_to_mean(views.home_table(home_steps())) == 1


def test_home_sentence_gives_the_range_and_the_mean():
    text = views.home_sentence(views.home_table(home_steps(), 1))
    assert text.startswith("Two owners of the trace are very large. The sites are equal, so we tried all 3 ways to place them.")
    assert "The cost falls by 15.0 to 22.0 % (mean 19.0 %) and the CO2 falls by 10.0 to 40.0 % (mean 26.7 %)." in text
    assert "This page shows the choice that is closest to the mean (choice 2)" in text


def test_home_sentence_says_closest_to_the_mean_only_if_it_is_true():
    text = views.home_sentence(views.home_table(home_steps(), 0))
    assert "closest to the mean" not in text
    assert text.endswith("This page shows choice 1.")
    assert views.home_sentence(views.home_table(home_steps())).endswith("(mean 26.7 %).")  # no choice is marked


# --- Last screen: the fleet --------------------------------------------------------------------------
def small_fleet(extra: list | None = None) -> pd.DataFrame:
    one_site = ["H100", "H100", "V100", "V100", "V100"]
    rows = [("a-dc", card) for card in one_site] + [("b-dc", card) for card in one_site] + (extra or [])
    return pd.DataFrame(rows, columns=["site", "card_type"])


def test_cards_at_each_site_when_all_sites_are_the_same():
    assert views.cards_at_each_site(small_fleet()) == "2 H100, 3 V100"
    assert views.fleet_sentence(small_fleet()).startswith("Each of the 2 sites has the same 5 cards (2 H100, 3 V100).")
    assert "assumed" in views.fleet_sentence(small_fleet())


def test_cards_at_each_site_is_none_when_the_sites_differ():
    different = small_fleet([("b-dc", "V100")])
    assert views.cards_at_each_site(different) is None
    assert views.fleet_sentence(different) is None


def test_mix_table_lists_the_cards_of_each_group():
    shares = pd.DataFrame({"real_cluster_pct": [60.0, 40.0], "our_site_pct": [50.0, 50.0]}, index=["new", "small"])
    card_group = {"H100": "new", "RTX4090": "small", "RTX3090": "small"}
    table = views.mix_table(shares, card_group, {"V100": "new", "T4": "small"})
    assert table["group"].tolist() == ["new", "small"]
    assert table["cards_in_real_cluster"].tolist() == ["V100", "T4"]
    assert table["cards_of_today"].tolist() == ["H100", "RTX4090, RTX3090"]
    assert table["real_cluster_pct"].tolist() == [60.0, 40.0]
    assert table["our_site_pct"].tolist() == [50.0, 50.0]
    assert "cards_in_real_cluster" not in views.mix_table(shares, card_group).columns
