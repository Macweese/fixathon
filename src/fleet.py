"""Write the three small tables of the idle-GPU router: GPU specs, sites and the fleet.

Run:  python -m src.fleet
It writes config/gpu_specs.csv, config/router_sites.csv and config/fleet.csv.

What is real and what is not:
- GPU specs: REAL numbers from the Epoch AI hardware CSV. The power model and some CO2 values are assumptions.
- Sites and fleet: INVENTED (is_mock = True on every row). The zones and cities are real.
  Every site has the same cards. The share of each kind of card follows a REAL cluster (see part 3).
The formats are in src/contracts.py. The design is in docs/DESIGN.md.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src.contracts import (
    CACHE_DIR,
    FLEET_COLUMNS,
    FLEET_PATH,
    GPU_SPEC_COLUMNS,
    GPU_SPECS_PATH,
    REAL_CLUSTER_GPUS,
    REFERENCE_CARD,
    ROUTER_SITES_PATH,
    SITE_COLUMNS,
    ZONE_PLACES,
)

# =============================================================================================
# Part 1: GPU specs (from the Epoch AI hardware CSV)
# =============================================================================================

EPOCH_URL = "https://epoch.ai/data/ml_hardware.csv"  # the link on https://epoch.ai/data/machine-learning-hardware
EPOCH_CACHE_FILE = CACHE_DIR / "epoch" / "ml_hardware.csv"

# The Epoch row that we use for each card type. Epoch has several rows for some cards (PCIe, SXM, 16 or 32 GB).
# Our choice: the server module (SXM) for datacenter cards, and a row that has every value that we need.
EPOCH_NAME = {
    "H100": "NVIDIA H100 SXM5 80GB",
    "A100": "NVIDIA A100 SXM4 40 GB",
    "V100": "NVIDIA Tesla V100 SXM2 32 GB",
    "RTX3090": "NVIDIA GeForce RTX 3090",
    "RTX4090": "NVIDIA GeForce RTX 4090",
    "T4": "NVIDIA Tesla T4",
    "P100": "NVIDIA P100 PCIe 16GB",
}

# Column names in the Epoch CSV.
COL_NAME = "Hardware name"
COL_TDP_W = "TDP (W)"
COL_MEMORY_BYTES = "Memory (bytes)"
COL_BANDWIDTH = "Memory bandwidth (byte/s)"
COL_TENSOR_FP16 = "Tensor-FP16/BF16 performance (FLOP/s)"
COL_FP16 = "FP16 (half precision) performance (FLOP/s)"
COL_FP32 = "FP32 (single precision) performance (FLOP/s)"
COL_PRICE_USD = "Release price (USD)"

# A value that Epoch does not have. We take it from the manufacturer.
# RTX 3090: "Peak FP16 Tensor TFLOPS with FP16 Accumulate" = 142 (dense), table 9 of NVIDIA's GA102 whitepaper:
# https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf
MANUFACTURER_VALUES = {("RTX3090", COL_TENSOR_FP16): 142e12}

# bf16 needs the Ampere generation or newer. The GA102 whitepaper says that BF16 is new in Ampere
# (its table 9 shows "NA" for the older Turing card). H100 (Hopper) and RTX 4090 (Ada) are newer than Ampere.
BF16_CARDS = ["A100", "RTX3090", "H100", "RTX4090"]

IDLE_SHARE_OF_TDP = 0.10  # ASSUMPTION (DESIGN.md default): an idle card draws 10 % of its TDP

# CO2e to make one card, kg: (value, where it comes from, True if we could check the source).
# H100: REAL. NVIDIA's product carbon footprint gives 1,312 kg for one HGX H100 board with 8 GPUs. 1312 / 8 = 164.
# A100, V100, RTX4090: REAL source, but the values are ESTIMATES of the authors. Table 2 of arXiv 2605.14624,
# VERSION 1 (https://arxiv.org/pdf/2605.14624v1). The newest version of that paper does not have the table.
# RTX3090, T4, P100: ASSUMPTION. The table has no row for them, so we copy the value of the nearest card.
# The T4 is a small 70 W card, so 130 kg is probably too high for it. No fleet card is a T4 or a P100.
EMBODIED_KG = {
    "H100": (164, "NVIDIA HGX H100 PCF summary (1312 kg for a board with 8 GPUs)", True),
    "A100": (150, "estimate in arXiv 2605.14624 v1 table 2", True),
    "V100": (130, "estimate in arXiv 2605.14624 v1 table 2", True),
    "RTX4090": (120, "estimate in arXiv 2605.14624 v1 table 2", True),
    "RTX3090": (120, "assumed (no number found; same as RTX4090)", False),
    "T4": (130, "assumed (no number found; same as V100)", False),
    "P100": (130, "assumed (no number found; same as V100)", False),
}


def read_epoch() -> pd.DataFrame:
    """Return the Epoch AI hardware table. Download it once and read the saved copy after that."""
    if not EPOCH_CACHE_FILE.exists():
        response = requests.get(EPOCH_URL, timeout=60)
        response.raise_for_status()
        EPOCH_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        EPOCH_CACHE_FILE.write_bytes(response.content)
    return pd.read_csv(EPOCH_CACHE_FILE)


def build_gpu_specs(epoch: pd.DataFrame) -> pd.DataFrame:
    """Return the GPU spec table (GPU_SPEC_COLUMNS), one row for each card type in EPOCH_NAME.

    `epoch` is the Epoch AI hardware table. The speed rules:
    - training:  FLOP/s of the card / FLOP/s of the H100. We use the 16-bit FLOP/s: the tensor core value
                 if Epoch has one, else the plain FP16 value.
    - inference: memory bandwidth of the card / memory bandwidth of the H100.
    """
    rows = epoch.set_index(COL_NAME).loc[list(EPOCH_NAME.values())].copy()  # stops if Epoch has no such row
    rows.index = list(EPOCH_NAME)  # the index is now our card type

    used_manufacturer = pd.Series(False, index=rows.index)
    for (card_type, column), value in MANUFACTURER_VALUES.items():
        if pd.isna(rows.loc[card_type, column]):  # a value in Epoch always wins
            rows.loc[card_type, column] = value
            used_manufacturer[card_type] = True

    flops_16bit = rows[COL_TENSOR_FP16].fillna(rows[COL_FP16])
    has_fp32 = rows[COL_FP32].notna().to_numpy()
    has_fp16 = flops_16bit.notna().to_numpy()
    has_bf16 = rows.index.isin(BF16_CARDS)
    precisions = np.where(has_fp32, "fp32", "") + np.where(has_fp16, " fp16", "") + np.where(has_bf16, " bf16", "")

    embodied = pd.DataFrame(EMBODIED_KG, index=["kg", "source", "checked"]).T.loc[rows.index]
    source = (
        "Epoch AI ML hardware CSV, row '" + pd.Series(EPOCH_NAME) + "'"
        + np.where(used_manufacturer, "; tensor FP16 FLOP/s: NVIDIA GA102 whitepaper table 9", "")
        + "; embodied CO2: " + embodied["source"]
    )

    specs = pd.DataFrame({
        "card_type": rows.index,
        "active_kw": (rows[COL_TDP_W] / 1000).round(4),  # ASSUMPTION: a busy card draws its TDP
        "idle_kw": (rows[COL_TDP_W] / 1000 * IDLE_SHARE_OF_TDP).round(4),
        "mem_gb": (rows[COL_MEMORY_BYTES] / 1e9).round(1),
        "speed_training": (flops_16bit / flops_16bit[REFERENCE_CARD]).round(4),
        "speed_inference": (rows[COL_BANDWIDTH] / rows.loc[REFERENCE_CARD, COL_BANDWIDTH]).round(4),
        "precisions": pd.Series(precisions, index=rows.index).str.strip(),
        "embodied_kg": embodied["kg"].astype(float),
        "source": source,
        "is_mock": ~embodied["checked"].astype(bool),
    }).reset_index(drop=True)

    numbers = specs[["active_kw", "idle_kw", "mem_gb", "speed_training", "speed_inference", "embodied_kg"]]
    if numbers.isna().any().any():
        raise ValueError(f"The Epoch table has an empty value for a card that we need:\n{numbers}")
    return specs[GPU_SPEC_COLUMNS]


# =============================================================================================
# Part 2: sites (invented; the defaults are the table "Demo site defaults" in docs/DESIGN.md)
# =============================================================================================

# ASSUMPTIONS for each site type. The adder is one value inside the range of DESIGN.md:
# 10 to 20 EUR/MWh for a datacenter and a university, 50 to 100 EUR/MWh for a rig.
SITE_TYPE_DEFAULTS = pd.DataFrame(
    [
        ("datacenter", 1.10, 1.40, 15.0, True),   # free cooling when it is cold outside
        ("university", 1.50, 1.50, 15.0, True),   # server room with mechanical cooling only
        ("rig", 1.00, 1.00, 75.0, False),         # home or office PCs: no cooling plant, off when idle
    ],
    columns=["site_type", "pue_free", "pue_mech", "adder_eur_mwh", "stays_on"],
)

# The 8 sites: one data center in each zone, in the city of ZONE_PLACES. (site, zone, site type)
# Every site is the same kind of site and has the same cards (SITE_SET in part 3).
# So the sites differ only in their grid (price, carbon) and their weather.
# The saving of the router cannot come from the way we laid out the fleet.
SITES = [
    ("lulea-dc", "SE-SE1", "datacenter"),
    ("sundsvall-dc", "SE-SE2", "datacenter"),
    ("stockholm-dc", "SE-SE3", "datacenter"),
    ("malmo-dc", "SE-SE4", "datacenter"),
    ("oslo-dc", "NO-NO1", "datacenter"),
    ("helsinki-dc", "FI", "datacenter"),
    ("frankfurt-dc", "DE-LU", "datacenter"),
    ("warsaw-dc", "PL", "datacenter"),
]


def build_sites() -> pd.DataFrame:
    """Return the site table (SITE_COLUMNS). The zone and the place are real, the rest is assumed."""
    sites = pd.DataFrame(SITES, columns=["site", "zone", "site_type"])
    places = pd.DataFrame(ZONE_PLACES, index=["city", "lat", "lon"]).T.rename_axis("zone").reset_index()
    sites = sites.merge(places, on="zone", how="left").merge(SITE_TYPE_DEFAULTS, on="site_type", how="left")
    if sites[["city", "pue_free"]].isna().any().any():
        raise ValueError("A site has a zone that is not in ZONE_PLACES, or a site type that has no defaults.")
    sites[["lat", "lon"]] = sites[["lat", "lon"]].astype(float)
    sites["is_mock"] = True
    return sites[SITE_COLUMNS]


# =============================================================================================
# Part 3: the fleet (invented: is_mock = True on every row)
# =============================================================================================

# REAL: the GPUs of the cluster that our jobs come from (Alibaba PAI, July and August 2020).
# We counted them in the file pai_machine_spec.csv of the trace: 6,742 GPUs on 1,814 GPU machines.
# MISC is the name of the trace for older card types.
TRACE_CLUSTER_GPUS = {"V100M32": 1080, "V100": 832, "P100": 1596, "MISC": 2240, "T4": 994}
# We put the card types of the trace into four groups (OUR reading of the trace):
TRACE_GROUP = {"V100M32": "newest generation", "V100": "newest generation", "P100": "one generation older",
               "MISC": "older cards", "T4": "small cards"}
# ASSUMPTION: the card types of today that stand for each group. The T4 is a small, cheap card,
# so consumer cards stand for it.
CARD_GROUP = {"H100": "newest generation", "A100": "one generation older", "V100": "older cards",
              "RTX4090": "small cards", "RTX3090": "small cards"}

# What stands at EVERY site: (card type, number of servers, GPUs in each server). One server has one card type.
# ASSUMPTION: a fleet of today has the same share of each group as the real cluster of 2020.
# Why 32 cards: a job of the trace needs up to 8 GPUs in one server, and half of the work is in jobs
# with 5 or more GPUs. So each site needs one server with 8 fast cards. In the real cluster the newest
# generation is 28 % of the cards, and 8 of 32 cards is 25 %.
# In the real cluster the newest and the oldest cards are in machines with 8 GPUs, the others in machines with 2.
SITE_SET = [
    ("H100", 1, 8),     # newest generation:     8 of 32 = 25.0 %  (real cluster: 28.4 %)
    ("A100", 1, 8),     # one generation older:  8 of 32 = 25.0 %  (real cluster: 23.7 %)
    ("V100", 1, 8),     # older cards:          12 of 32 = 37.5 %  (real cluster: 33.2 %)
    ("V100", 1, 4),
    ("RTX4090", 1, 2),  # small cards:           4 of 32 = 12.5 %  (real cluster: 14.7 %)
    ("RTX3090", 1, 2),
]
CONSUMER_CARDS = ["RTX3090", "RTX4090"]  # these cards are in a PC, not in a server

# Power of a machine WITHOUT its GPUs, kW (ASSUMPTION, "Demo site defaults" in DESIGN.md).
SERVER_HOST_IDLE_KW = 0.8     # a server with 8 GPUs. A smaller server gets n_gpus / 8 of it.
SERVER_HOST_ACTIVE_KW = 1.5
RIG_HOST_IDLE_KW = 0.05       # one PC with consumer cards (50 W)
RIG_HOST_ACTIVE_KW = 0.15     # one PC with consumer cards (150 W)

# Age and price of each card type in the fleet.
# years in service, load share: ASSUMPTION. Older card types have been in service for longer.
#   A server card ran at full load for half of the time, a consumer card for a quarter of the time.
# new price: REAL, the column "Release price (USD)" of the Epoch row in EPOCH_NAME.
#   (The H100 has no list price. Epoch uses an analyst report: 33,600 USD for each GPU in a DGX server.)
CARD_FACTS = pd.DataFrame(
    [
        ("V100", 5.0, 8.0, 0.50, 11458),
        ("A100", 3.0, 6.0, 0.50, 15000),
        ("H100", 0.5, 3.0, 0.50, 33600),
        ("RTX3090", 3.0, 6.0, 0.25, 1499),
        ("RTX4090", 0.5, 4.0, 0.25, 1599),
    ],
    columns=["card_type", "min_years", "max_years", "load_share", "new_price_usd"],
)
HOURS_PER_YEAR = 8760
CARD_AGE_SPREAD = 0.10  # ASSUMPTION: the cards of one server differ by up to 10 % from the age of the server

# REAL: reference rate of the European Central Bank on 2026-12-04: 1 EUR = 1.0801 USD.
# https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml
EUR_PER_USD = 1 / 1.0801
# ASSUMPTION: a card loses half of its value every 3 years in service at half load = every 13,140 full-load hours.
VALUE_HALF_LIFE_FLH = 3 * HOURS_PER_YEAR * 0.5


def card_value_eur(new_price_usd, age_flh):
    """Return the assumed market value of a card today, in EUR. It halves every VALUE_HALF_LIFE_FLH hours."""
    return np.asarray(new_price_usd) * EUR_PER_USD * 0.5 ** (np.asarray(age_flh) / VALUE_HALF_LIFE_FLH)


def mix_shares() -> pd.DataFrame:
    """Return the share of each group of cards, in %: in the real cluster of the job trace and at one of our sites."""
    real = pd.Series(TRACE_CLUSTER_GPUS).groupby(pd.Series(TRACE_GROUP)).sum()
    one_site = pd.DataFrame(SITE_SET, columns=["card_type", "n_servers", "n_gpus"])
    ours = (one_site["n_servers"] * one_site["n_gpus"]).groupby(one_site["card_type"].map(CARD_GROUP)).sum()
    groups = list(dict.fromkeys(CARD_GROUP.values()))  # the groups, newest first
    return pd.DataFrame({"real_cluster_pct": real / real.sum() * 100, "our_site_pct": ours / ours.sum() * 100}).loc[groups]


def build_fleet(seed: int = 0) -> pd.DataFrame:
    """Return the fleet table (FLEET_COLUMNS): one row for each card. The same seed gives the same table.

    Every site gets the same cards, with the same ages (SITE_SET). The seed only changes the ages (and so the values).
    """
    rng = np.random.default_rng(seed)
    layout = pd.DataFrame(SITE_SET, columns=["card_type", "n_servers", "n_gpus"])

    # One row for each server of ONE site.
    servers = layout.loc[layout.index.repeat(layout["n_servers"])].reset_index(drop=True)
    servers["server_no"] = (servers.index + 1).astype(str).str.zfill(2)
    servers = servers.merge(CARD_FACTS, on="card_type", how="left")
    if servers["new_price_usd"].isna().any():
        raise ValueError("SITE_SET has a card type that is not in CARD_FACTS.")

    in_pc = servers["card_type"].isin(CONSUMER_CARDS)
    size = servers["n_gpus"] / 8
    servers["host_idle_kw"] = np.where(in_pc, RIG_HOST_IDLE_KW, SERVER_HOST_IDLE_KW * size).round(3)
    servers["host_active_kw"] = np.where(in_pc, RIG_HOST_ACTIVE_KW, SERVER_HOST_ACTIVE_KW * size).round(3)
    # The cards of a server were bought together: one draw of "years in service" for each server.
    servers["years"] = rng.uniform(servers["min_years"], servers["max_years"])

    # One row for each card of ONE site.
    cards = servers.loc[servers.index.repeat(servers["n_gpus"])].reset_index(drop=True)
    cards["card_no"] = (cards.groupby("server_no").cumcount() + 1).astype(str)
    spread = rng.uniform(1 - CARD_AGE_SPREAD, 1 + CARD_AGE_SPREAD, len(cards))
    cards["age_flh"] = (cards["years"] * HOURS_PER_YEAR * cards["load_share"] * spread).round()
    cards["value_eur"] = card_value_eur(cards["new_price_usd"], cards["age_flh"]).round()

    # The same cards at every site.
    fleet = build_sites()[["site", "zone"]].merge(cards, how="cross")
    fleet["server"] = fleet["site"] + "-s" + fleet["server_no"]
    fleet["card"] = fleet["server"] + "-g" + fleet["card_no"]
    fleet["is_mock"] = True
    return fleet[FLEET_COLUMNS]


def check_real_cluster() -> None:
    """Stop if TRACE_CLUSTER_GPUS is not what the machine table of the trace says. It downloads 30 kB one time."""
    from src.jobs import read_table  # here, so that the tests of this file do not need the trace code

    machines = read_table("pai_machine_spec")
    in_trace = machines[machines["cap_gpu"] > 0].groupby("gpu_type")["cap_gpu"].sum().to_dict()
    if in_trace != TRACE_CLUSTER_GPUS or sum(in_trace.values()) != REAL_CLUSTER_GPUS:
        raise ValueError(f"The machine table of the trace has {in_trace}. TRACE_CLUSTER_GPUS has {TRACE_CLUSTER_GPUS}.")


# =============================================================================================
# Part 4: write the files
# =============================================================================================

def check_release_prices(epoch: pd.DataFrame) -> None:
    """Stop if a price in CARD_FACTS is not the release price in the Epoch table."""
    names = CARD_FACTS["card_type"].map(EPOCH_NAME)
    in_epoch = epoch.set_index(COL_NAME).loc[names, COL_PRICE_USD].to_numpy()
    wrong = CARD_FACTS[CARD_FACTS["new_price_usd"].to_numpy() != in_epoch]
    if len(wrong) > 0:
        raise ValueError(f"These prices in CARD_FACTS are not the prices in the Epoch table:\n{wrong}")


def write_csv(table: pd.DataFrame, path, header_lines: list[str]) -> None:
    """Write a table as CSV. The file starts with comment lines. Read it with pd.read_csv(path, comment='#')."""
    if table.astype(str).apply(lambda column: column.str.contains("#")).any().any():
        raise ValueError("A value has the sign # in it. The loaders read # as the start of a comment.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"# {line}\n" for line in header_lines) + table.to_csv(index=False))


def gpu_specs_header() -> list[str]:
    """The comment lines at the top of config/gpu_specs.csv."""
    downloaded = datetime.fromtimestamp(EPOCH_CACHE_FILE.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    return [
        "One row for each GPU card type. Written by: python -m src.fleet. Do not edit by hand.",
        f"REAL: TDP, memory, FLOP/s and memory bandwidth. Source: Epoch AI ML hardware CSV ({EPOCH_URL},",
        f"  CC BY, downloaded {downloaded}). The column `source` names the Epoch row of each card.",
        "REAL: one value is not in Epoch, the tensor FP16 FLOP/s of the RTX 3090. NVIDIA's GA102 whitepaper",
        "  (table 9) gives 142 TFLOPS.",
        "REAL: embodied_kg of the H100. NVIDIA's HGX H100 product carbon footprint is 1,312 kg CO2e for a board",
        "  with 8 GPUs. 1312 / 8 = 164 (our division).",
        "ASSUMPTION on EVERY row (is_mock does not mark it): active_kw = TDP / 1000, so a busy card draws its TDP.",
        f"  idle_kw = {IDLE_SHARE_OF_TDP:.0%} of TDP (the default in docs/DESIGN.md).",
        "RULE speed_training = FLOP/s of the card / FLOP/s of the H100. FLOP/s is the 16-bit speed in Epoch:",
        f"  the column '{COL_TENSOR_FP16}'.",
        f"  If that column is empty (T4, P100): the column '{COL_FP16}'.",
        "  This rule follows the paper speed of a card. We did not check it against measured training speed.",
        "RULE speed_inference = memory bandwidth of the card / memory bandwidth of the H100.",
        "RULE precisions: fp32 and fp16 if Epoch has a FLOP/s value for that format. bf16 for Ampere or newer",
        f"  cards ({', '.join(BF16_CARDS)}): NVIDIA's GA102 whitepaper says that BF16 is new in Ampere.",
        "REAL source, but ESTIMATES of its authors: embodied_kg of A100 (150), V100 (130) and RTX4090 (120).",
        "  Table 2 of arXiv 2605.14624, version 1 (https://arxiv.org/pdf/2605.14624v1). The newest version of",
        "  that paper does not have the table. The same table gives 200 for the H100; we use NVIDIA's 164.",
        "ASSUMPTION embodied_kg of RTX3090, T4 and P100: the table has no row for them.",
        "  RTX3090 = the RTX4090 value. T4 and P100 = the V100 value. These rows have is_mock = True.",
        "is_mock = True: a hardware value in the row has no source (the word 'assumed' is in `source`).",
    ]


SITES_HEADER = [
    "One row for each site of the demo fleet. Written by: python -m src.fleet. Do not edit by hand.",
    "The sites are INVENTED: is_mock = True on every row.",
    "REAL: zone (id of the Rebase Grid API), city, lat, lon (ZONE_PLACES in src/contracts.py).",
    "ASSUMPTION: site_type, pue_free, pue_mech, adder_eur_mwh, stays_on.",
    "  Source of the values: the table 'Demo site defaults' in docs/DESIGN.md.",
    "  adder_eur_mwh: 15 for a datacenter (DESIGN.md range 10 to 20).",
    "Every site is a data center of the same kind, with the same cards (config/fleet.csv).",
    "  The sites differ only in their grid (price, carbon) and their weather.",
]

FLEET_HEADER = [
    "One row for each GPU card. Written by: python -m src.fleet (build_fleet(seed=0)). Do not edit by hand.",
    "The whole fleet is INVENTED: is_mock = True on every row. The cards of one site are SITE_SET in src/fleet.py.",
    "EVERY SITE HAS THE SAME 32 CARDS, with the same ages: 8 H100, 8 A100, 12 V100, 2 RTX4090, 2 RTX3090.",
    "REAL: the share of each group of cards follows the cluster that our jobs come from (Alibaba PAI, 2020,",
    "  6,742 GPUs, counted in pai_machine_spec.csv of the trace). Real cluster / our site:",
    "  newest generation 28.4 % / 25.0 % (H100); one generation older 23.7 % / 25.0 % (A100);",
    "  older cards 33.2 % / 37.5 % (V100); small cards 14.7 % / 12.5 % (RTX4090, RTX3090).",
    "ASSUMPTION: a fleet of today has these shares, and these card types of today stand for the groups.",
    "ASSUMPTION host_idle_kw, host_active_kw: power of the machine without its GPUs. 0.8 / 1.5 kW for a server",
    "  with 8 GPUs (half of it for 4 GPUs), 0.05 / 0.15 kW for a PC with consumer cards",
    "  ('Demo site defaults' in docs/DESIGN.md).",
    "ASSUMPTION age_flh (full-load hours) = years in service x 8760 x load share x (1 +- 10 %).",
    "  Years in service, one random draw for each server: V100 5 to 8, A100 3 to 6, H100 0.5 to 3,",
    "  RTX3090 3 to 6, RTX4090 0.5 to 4. Load share: 0.5 for server cards, 0.25 for consumer cards.",
    "ASSUMPTION value_eur = new price in EUR x 0.5 ^ (age_flh / 13140). So a card loses half of its value",
    "  every 3 years at half load. It is NOT a used-market price.",
    "  The new price is REAL: the release price in the Epoch AI ML hardware CSV (USD), V100 11458, A100 15000,",
    "  H100 33600 (an analyst report, the H100 has no list price), RTX3090 1499, RTX4090 1599.",
    "  USD to EUR is REAL: reference rate of the European Central Bank on 2026-12-04, 1 EUR = 1.0801 USD.",
]


def main() -> None:
    epoch = read_epoch()
    check_release_prices(epoch)
    check_real_cluster()
    specs, sites, fleet = build_gpu_specs(epoch), build_sites(), build_fleet(seed=0)

    write_csv(specs, GPU_SPECS_PATH, gpu_specs_header())
    write_csv(sites, ROUTER_SITES_PATH, SITES_HEADER)
    write_csv(fleet, FLEET_PATH, FLEET_HEADER)

    print(f"Wrote {GPU_SPECS_PATH.name}: {len(specs)} card types, {int((~specs['is_mock']).sum())} with is_mock = False.")
    print(specs.drop(columns="source").to_string(index=False))
    print(f"\nWrote {ROUTER_SITES_PATH.name}: {len(sites)} sites (all invented).")
    print(f"Wrote {FLEET_PATH.name}: {len(fleet)} cards in {fleet['server'].nunique()} servers (all invented).")
    one_site = fleet[fleet["site"] == fleet["site"].iloc[0]]
    print("The cards of each site:")
    print(one_site.groupby(["server", "card_type"]).agg(cards=("card", "size"), mean_age_flh=("age_flh", "mean"),
                                                        mean_value_eur=("value_eur", "mean")).round(0).to_string())
    print("\nShare of each group of cards, %:")
    print(mix_shares().round(1).to_string())
    print(f"\nThe real cluster has {REAL_CLUSTER_GPUS:,} GPUs: {REAL_CLUSTER_GPUS / len(fleet):.1f} times our fleet.")


if __name__ == "__main__":
    main()
