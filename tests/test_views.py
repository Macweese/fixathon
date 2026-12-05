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
