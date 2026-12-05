"""Tests for src/fleet.py and the three files that it writes. They need no network."""

import numpy as np
import pandas as pd
import pytest

from src import contracts as c
from src import fleet as fl

CARD_TYPES = {"H100", "A100", "V100", "RTX4090", "RTX3090"}


@pytest.fixture(scope="module")
def specs():
    return c.load_gpu_specs()


@pytest.fixture(scope="module")
def sites():
    return c.load_router_sites()


@pytest.fixture(scope="module")
def fleet():
    return c.load_fleet()


def small_epoch_table() -> pd.DataFrame:
    """A hand-made Epoch table with easy numbers. T4 and P100 have no tensor value, the RTX 3090 neither."""
    rows = [
        # name, TDP W, memory bytes, bandwidth, tensor FP16, FP16, FP32
        (fl.EPOCH_NAME["H100"], 700, 80e9, 4000e9, 1000e12, 100e12, 50e12),
        (fl.EPOCH_NAME["A100"], 400, 40e9, 2000e9, 250e12, 80e12, 20e12),
        (fl.EPOCH_NAME["V100"], 300, 32e9, 1000e9, 125e12, 30e12, 15e12),
        (fl.EPOCH_NAME["RTX3090"], 350, 24e9, 800e9, np.nan, 35e12, 35e12),
        (fl.EPOCH_NAME["RTX4090"], 450, 24e9, 1200e9, 500e12, 80e12, 80e12),
        (fl.EPOCH_NAME["T4"], 70, 16e9, 400e9, np.nan, 50e12, 8e12),
        (fl.EPOCH_NAME["P100"], 250, 16e9, 600e9, np.nan, 20e12, 10e12),
        ("Some other card", 100, 8e9, 100e9, 900e12, 900e12, 900e12),
    ]
    columns = [fl.COL_NAME, fl.COL_TDP_W, fl.COL_MEMORY_BYTES, fl.COL_BANDWIDTH, fl.COL_TENSOR_FP16, fl.COL_FP16,
               fl.COL_FP32]
    return pd.DataFrame(rows, columns=columns)


# --- The files have the agreed columns ---------------------------------------------------------

def test_files_have_exactly_the_columns_of_the_contract(specs, sites, fleet):
    assert list(specs.columns) == c.GPU_SPEC_COLUMNS
    assert list(sites.columns) == c.SITE_COLUMNS
    assert list(fleet.columns) == c.FLEET_COLUMNS


def test_files_start_with_comment_lines_that_say_what_is_real():
    for path in (c.GPU_SPECS_PATH, c.ROUTER_SITES_PATH, c.FLEET_PATH):
        text = path.read_text()
        assert text.startswith("# ")
        assert "ASSUMPTION" in text and "REAL" in text


def test_files_have_no_empty_values(specs, sites, fleet):
    for table in (specs, sites, fleet):
        assert not table.isna().any().any()


# --- GPU specs ---------------------------------------------------------------------------------

def test_spec_table_has_the_fleet_cards_and_the_cards_of_the_job_trace(specs, fleet):
    assert list(specs["card_type"]) == ["H100", "A100", "V100", "RTX3090", "RTX4090", "T4", "P100"]
    assert specs["card_type"].is_unique
    assert set(fleet["card_type"]) <= set(specs["card_type"])
    assert {"T4", "P100", "V100"} <= set(specs["card_type"])


def test_h100_is_the_reference_card_with_speed_one(specs):
    h100 = specs.set_index("card_type").loc[c.REFERENCE_CARD]
    assert h100["speed_training"] == 1.0
    assert h100["speed_inference"] == 1.0
    assert h100["embodied_kg"] == 164  # 1312 kg / 8 GPUs
    assert h100["active_kw"] == 0.7 and h100["mem_gb"] == 80


def test_spec_numbers_are_positive_and_idle_power_is_ten_percent(specs):
    numbers = specs[["active_kw", "idle_kw", "mem_gb", "speed_training", "speed_inference", "embodied_kg"]]
    assert (numbers > 0).all().all()
    assert np.allclose(specs["idle_kw"], 0.1 * specs["active_kw"])
    others = specs[specs["card_type"] != c.REFERENCE_CARD]
    assert (others["speed_training"] < 1).all() and (others["speed_inference"] < 1).all()


def test_precisions_use_the_agreed_words_and_bf16_only_on_new_cards(specs):
    by_card = specs.set_index("card_type")["precisions"]
    assert all(set(text.split()) <= {"fp32", "fp16", "bf16"} for text in by_card)
    assert all(c.supports_precision(text, "fp32") and c.supports_precision(text, "fp16") for text in by_card)
    has_bf16 = {card for card, text in by_card.items() if c.supports_precision(text, "bf16")}
    assert has_bf16 == {"H100", "A100", "RTX3090", "RTX4090"}


def test_a_row_with_an_assumed_value_is_marked_as_mock(specs):
    assumed = specs["source"].str.contains("assumed")
    assert (specs["is_mock"] == assumed).all()
    is_mock = specs.set_index("card_type")["is_mock"]
    assert not is_mock[["H100", "A100", "V100", "RTX4090"]].any()  # every value has a source
    assert is_mock[["RTX3090", "T4", "P100"]].all()  # the CO2 to make the card is assumed
    embodied = specs.set_index("card_type")["embodied_kg"]
    assert embodied[["A100", "V100", "RTX4090"]].tolist() == [150, 130, 120]


def test_build_gpu_specs_follows_the_speed_rules_on_a_small_table():
    specs = fl.build_gpu_specs(small_epoch_table()).set_index("card_type")
    assert list(specs.reset_index().columns) == c.GPU_SPEC_COLUMNS
    # training: tensor FP16 FLOP/s of the card / of the H100
    assert specs.loc["A100", "speed_training"] == pytest.approx(0.25)
    assert specs.loc["V100", "speed_training"] == pytest.approx(0.125)
    assert specs.loc["RTX4090", "speed_training"] == pytest.approx(0.5)
    # no tensor value in the table: the plain FP16 value is used
    assert specs.loc["T4", "speed_training"] == pytest.approx(0.05)
    assert specs.loc["P100", "speed_training"] == pytest.approx(0.02)
    # the RTX 3090 has no tensor value in Epoch: the value of the manufacturer (142e12) is used
    assert specs.loc["RTX3090", "speed_training"] == pytest.approx(0.142)
    # inference: memory bandwidth of the card / of the H100
    assert specs.loc["A100", "speed_inference"] == pytest.approx(0.5)
    assert specs.loc["T4", "speed_inference"] == pytest.approx(0.1)
    # power and memory
    assert specs.loc["T4", "active_kw"] == pytest.approx(0.07)
    assert specs.loc["T4", "idle_kw"] == pytest.approx(0.007)
    assert specs.loc["A100", "mem_gb"] == 40
    assert specs.loc["V100", "precisions"] == "fp32 fp16"
    assert specs.loc["A100", "precisions"] == "fp32 fp16 bf16"


def test_build_gpu_specs_stops_if_a_card_is_missing_or_has_an_empty_value():
    table = small_epoch_table()
    with pytest.raises(KeyError):
        fl.build_gpu_specs(table[table[fl.COL_NAME] != fl.EPOCH_NAME["T4"]])
    table.loc[table[fl.COL_NAME] == fl.EPOCH_NAME["V100"], fl.COL_BANDWIDTH] = np.nan
    with pytest.raises(ValueError):
        fl.build_gpu_specs(table)


# --- Sites -------------------------------------------------------------------------------------

def test_sites_are_in_the_zones_and_cities_of_the_contract(sites):
    assert 6 <= len(sites) <= 10
    assert sites["site"].is_unique
    assert set(sites["zone"]) <= set(c.ROUTER_ZONES)
    for row in sites.itertuples():  # 8 rows
        assert (row.city, row.lat, row.lon) == c.ZONE_PLACES[row.zone]
    assert sites["is_mock"].all()


def test_every_site_is_a_data_center_with_the_defaults_of_the_design(sites):
    assert (sites["site_type"] == "datacenter").all()  # the sites differ only in their grid and their weather
    assert (sites["pue_free"] == 1.10).all() and (sites["pue_mech"] == 1.40).all()
    assert sites["stays_on"].all()
    assert sites["adder_eur_mwh"].between(10, 20).all()
    assert c.has_free_cooling(sites["pue_free"], sites["pue_mech"]).all()
    same = sites[["site_type", "pue_free", "pue_mech", "adder_eur_mwh", "stays_on"]].drop_duplicates()
    assert len(same) == 1


# --- Fleet -------------------------------------------------------------------------------------

def test_fleet_size_and_ids(fleet):
    assert 100 <= len(fleet) <= 300
    assert fleet["card"].is_unique
    assert fleet["is_mock"].all()


def test_every_server_has_n_gpus_cards_of_one_type_at_one_site(fleet):
    servers = fleet.groupby("server").agg(
        cards=("card", "size"), n_gpus=("n_gpus", "first"), sizes=("n_gpus", "nunique"),
        types=("card_type", "nunique"), sites=("site", "nunique"), zones=("zone", "nunique"),
        host_idle=("host_idle_kw", "nunique"), host_active=("host_active_kw", "nunique"))
    assert (servers["cards"] == servers["n_gpus"]).all()
    assert (servers[["sizes", "types", "sites", "zones", "host_idle", "host_active"]] == 1).all().all()


def test_fleet_matches_the_site_table(fleet, sites):
    assert set(fleet["site"]) == set(sites["site"])  # no empty site and no unknown site
    assert set(fleet["zone"]) <= set(c.ROUTER_ZONES)
    zone_of_site = sites.set_index("site")["zone"]
    assert (fleet["site"].map(zone_of_site) == fleet["zone"]).all()


def test_host_power_follows_the_kind_of_machine(fleet):
    in_pc = fleet["card_type"].isin(fl.CONSUMER_CARDS)
    pcs, servers = fleet[in_pc], fleet[~in_pc]
    assert len(pcs) > 0 and len(servers) > 0
    assert (pcs["n_gpus"] <= 2).all()
    assert servers["n_gpus"].isin([4, 8]).all()
    assert (pcs["host_idle_kw"] == 0.05).all() and (pcs["host_active_kw"] == 0.15).all()
    assert (servers["host_idle_kw"] == 0.8 * servers["n_gpus"] / 8).all()
    assert (servers["host_active_kw"] == 1.5 * servers["n_gpus"] / 8).all()


def test_fleet_numbers_are_positive(fleet):
    numbers = fleet[["n_gpus", "host_idle_kw", "host_active_kw", "age_flh", "value_eur"]]
    assert (numbers > 0).all().all()
    assert (fleet["host_active_kw"] > fleet["host_idle_kw"]).all()


def test_every_site_has_the_same_cards_with_the_same_ages(fleet):
    assert set(fleet["card_type"]) == CARD_TYPES
    columns = ["card_type", "n_gpus", "host_idle_kw", "host_active_kw", "age_flh", "value_eur"]
    first = fleet[fleet["site"] == fleet["site"].iloc[0]][columns].reset_index(drop=True)
    for _, cards in fleet.groupby("site"):  # 8 sites
        pd.testing.assert_frame_equal(cards[columns].reset_index(drop=True), first)


def test_every_site_can_run_the_largest_job_of_the_trace(fleet, specs):
    """A job needs up to 8 GPUs in one server and up to 32 GB on each card."""
    mem_gb = fleet["card_type"].map(specs.set_index("card_type")["mem_gb"])
    big = fleet[(fleet["n_gpus"] == 8) & (mem_gb >= 32)]
    assert set(big["site"]) == set(fleet["site"])


def test_the_card_mix_follows_the_real_cluster_of_the_job_trace(fleet):
    shares = fl.mix_shares()
    assert shares["real_cluster_pct"].sum() == pytest.approx(100) and shares["our_site_pct"].sum() == pytest.approx(100)
    assert (shares["real_cluster_pct"] - shares["our_site_pct"]).abs().max() < 5  # at most 5 percentage points away
    assert sum(fl.TRACE_CLUSTER_GPUS.values()) == c.REAL_CLUSTER_GPUS == 6742
    # the fleet file has the shares of SITE_SET
    in_file = fleet["card_type"].map(fl.CARD_GROUP).value_counts(normalize=True) * 100
    assert in_file.to_dict() == pytest.approx(shares["our_site_pct"].to_dict())


def test_older_card_types_are_older_and_ages_differ_inside_a_site(fleet):
    mean_age = fleet.groupby("card_type")["age_flh"].mean()
    assert mean_age["V100"] > mean_age["A100"] > mean_age["H100"]
    assert mean_age["RTX3090"] > mean_age["RTX4090"]
    assert (fleet.groupby("site")["age_flh"].nunique() > 1).all()  # wear-aware routing has a choice


def test_value_falls_with_age_inside_a_card_type(fleet):
    for _, cards in fleet.groupby("card_type"):  # 5 card types
        by_age = cards.sort_values("age_flh")
        assert by_age["value_eur"].is_monotonic_decreasing
        assert by_age["value_eur"].iloc[0] > by_age["value_eur"].iloc[-1]


def test_card_value_halves_after_one_half_life():
    new_eur = 1000 * fl.EUR_PER_USD
    assert fl.card_value_eur(1000, 0) == pytest.approx(new_eur)
    assert fl.card_value_eur(1000, fl.VALUE_HALF_LIFE_FLH) == pytest.approx(new_eur / 2)
    assert fl.VALUE_HALF_LIFE_FLH == 13140


def test_build_fleet_gives_the_same_table_for_the_same_seed():
    first, second = fl.build_fleet(seed=0), fl.build_fleet(seed=0)
    pd.testing.assert_frame_equal(first, second)
    other = fl.build_fleet(seed=1)
    assert not first["age_flh"].equals(other["age_flh"])  # the seed is really used
    assert first[["card", "server", "site", "card_type"]].equals(other[["card", "server", "site", "card_type"]])


def test_files_in_config_are_the_tables_that_the_code_builds(sites, fleet):
    pd.testing.assert_frame_equal(fleet, fl.build_fleet(seed=0), check_dtype=False)
    pd.testing.assert_frame_equal(sites, fl.build_sites(), check_dtype=False)
