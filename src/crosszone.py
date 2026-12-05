"""Cross-zone replay: an OLD card in a cheap zone against a NEW card in a dear zone, over real days.

For each start slot we ask: what does the same piece of work cost on each of the two cards, if it
starts now? The cost is split into electricity, carbon and wear. The old card needs more hours and
more energy for the same work. It wins only when the electricity in its zone is cheap enough.
"""

import pandas as pd

from src.contracts import DEFAULT_PARAMS, Params
from src.cost import SLOT, cost

COST_PARTS = ["elec_eur", "carbon_eur", "wear_eur"]


def typical_card(fleet: pd.DataFrame, site: str, card_type: str) -> pd.DataFrame:
    """Return one card of this type at this site: the one with the middle age."""
    cards = fleet[(fleet["site"] == site) & (fleet["card_type"] == card_type)].sort_values("age_flh")
    if cards.empty:
        raise ValueError(f"The fleet has no {card_type} at {site}.")
    return cards.iloc[[len(cards) // 2]]


def cross_zone_replay(old: tuple[str, str], new: tuple[str, str], first_ts: pd.Timestamp, last_ts: pd.Timestamp,
                      fleet: pd.DataFrame, sites: pd.DataFrame, specs: pd.DataFrame, slots: pd.DataFrame,
                      params: Params = DEFAULT_PARAMS, work_h100_h: float = 1.0, job_class: str = "training") -> pd.DataFrame:
    """Return the cost of the same work on two cards, for each start slot from `first_ts` to `last_ts`.

    `old` and `new` are (site, card type). One row for each start slot and card:
    ts, option, site, card_type, hours, energy_kwh, co2_kg, elec_eur, carbon_eur, wear_eur, total_eur.
    The cost of moving the data is left out: both cards get the same job.
    """
    rows = []
    for option, (site, card_type) in {"old card": old, "new card": new}.items():
        card = typical_card(fleet, site, card_type)
        job = pd.Series({"job_class": job_class, "work_h100_h": work_h100_h, "k_gpus": 1, "home_site": site})
        for ts in pd.date_range(first_ts, last_ts, freq=SLOT):
            result = cost(job, card, ts, sites, specs, slots, params)
            rows.append({"ts": ts, "option": option, "site": site, "card_type": card_type,
                         "hours": (result["end_ts"] - ts) / pd.Timedelta(hours=1), **result})
    table = pd.DataFrame(rows).drop(columns=["end_ts", "move_eur"])
    table["total_eur"] = table[COST_PARTS].sum(axis=1)
    return table


def winner(replay: pd.DataFrame) -> pd.Series:
    """Return the cheaper option for each start slot."""
    total = replay.pivot(index="ts", columns="option", values="total_eur")
    return total.idxmin(axis=1).rename("winner")
