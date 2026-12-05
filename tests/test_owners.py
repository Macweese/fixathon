"""Tests for the rule that gives each trace user a home site (src/owners.py)."""

import pandas as pd
import pytest

from src.owners import balanced_homes, jobs_fit_site, load_share, site_capacity

SPECS = pd.DataFrame({
    "card_type": ["H100", "V100"], "mem_gb": [80, 16], "speed_training": [1.0, 0.25], "speed_inference": [1.0, 0.5],
    "precisions": ["fp32 fp16 bf16", "fp32 fp16"],
})
# "big": one server with 4 H100. "small": two servers with 2 V100 each.
FLEET = pd.DataFrame({
    "card": [f"c{i}" for i in range(8)], "server": ["b1"] * 4 + ["s1"] * 2 + ["s2"] * 2,
    "site": ["big"] * 4 + ["small"] * 4, "card_type": ["H100"] * 4 + ["V100"] * 4, "n_gpus": [4] * 4 + [2] * 4,
})


def make_jobs(rows) -> tuple[pd.DataFrame, pd.Series]:
    jobs = pd.DataFrame(rows, columns=["user", "k_gpus", "work_h100_h", "mem_gb", "precision"])
    return jobs.drop(columns="user"), jobs["user"]


def test_capacity_counts_the_speed_of_the_cards():
    assert site_capacity(FLEET, SPECS).to_dict() == {"big": 4.0, "small": 1.0}


def test_a_job_fits_a_site_only_with_enough_cards_memory_and_the_right_format():
    jobs, _ = make_jobs([("u", 2, 1.0, 8, "fp16"), ("u", 3, 1.0, 8, "fp16"), ("u", 1, 1.0, 40, "fp16"), ("u", 1, 1.0, 8, "bf16")])
    fits = jobs_fit_site(jobs, FLEET, SPECS)
    assert fits["big"].tolist() == [True, True, True, True]
    assert fits["small"].tolist() == [True, False, False, False]  # 3 cards, 40 GB and bf16 do not fit


def test_all_jobs_of_a_user_get_one_site_where_they_all_fit():
    jobs, users = make_jobs([("a", 1, 1.0, 8, "fp16"), ("a", 4, 1.0, 8, "fp16"), ("b", 1, 0.2, 8, "fp16"), ("b", 2, 0.2, 8, "fp32")])
    home = balanced_homes(jobs, users, FLEET, SPECS)
    assert home.tolist() == ["big", "big", "small", "small"]  # user a needs 4 cards: only "big" has them


def test_work_is_spread_in_proportion_to_what_each_site_can_do():
    # Ten users with the same work. "big" can do 4 times as much as "small", so it gets 8 of the 10.
    jobs, users = make_jobs([(f"u{i}", 1, 1.0, 8, "fp16") for i in range(10)])
    jobs["home_site"] = balanced_homes(jobs, users, FLEET, SPECS)
    assert jobs["home_site"].value_counts().to_dict() == {"big": 8, "small": 2}
    share = load_share(jobs, FLEET, SPECS, hours=10)
    assert share.to_dict() == pytest.approx({"big": 8 / 40, "small": 2 / 10})


def test_a_user_whose_jobs_fit_nowhere_together_goes_where_most_of_its_work_fits():
    fleet = FLEET[FLEET["site"] == "small"]
    jobs, users = make_jobs([("a", 1, 1.0, 8, "fp16"), ("a", 4, 0.1, 8, "fp16")])
    assert balanced_homes(jobs, users, fleet, SPECS).tolist() == ["small", "small"]


def test_first_site_says_which_of_two_equal_sites_gets_the_largest_user():
    # Two sites with the same cards. The rule cannot choose, so `first_site` does.
    fleet = pd.DataFrame({
        "card": ["a1", "a2", "b1", "b2"], "server": ["a", "a", "b", "b"], "site": ["east", "east", "west", "west"],
        "card_type": ["H100"] * 4, "n_gpus": [2] * 4,
    })
    jobs, users = make_jobs([("large", 1, 5.0, 8, "fp16"), ("small", 1, 1.0, 8, "fp16")])
    assert balanced_homes(jobs, users, fleet, SPECS).tolist() == ["east", "west"]
    assert balanced_homes(jobs, users, fleet, SPECS, first_site=1).tolist() == ["west", "east"]
