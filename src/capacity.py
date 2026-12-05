"""Capacity impact: how many NEW GPUs are not bought when the owners share their idle cards?

docs/DESIGN.md: "GPUs not bought = new GPUs the owners would need to meet all deadlines on their own
hardware (no pooling, no time shifting) minus new GPUs needed with pooling and shifting".

We run the scheduler three times:
1. ALONE. Each job starts when it arrives, at its home site, on the owner's cards. If no card is free
   (or no card fits, or the cards are too slow for the deadline), the owner buys new cards for it.
   This is the definition of DESIGN.md.
2. ALONE, WITH SHIFTING. The same, but the owner may also move a job in time, inside its deadline.
   An owner with a good scheduler of its own does this. It is the harder test for us:
   the difference to 3 is the effect of sharing the cards alone.
3. POOLED. Our scheduler may move the job in place and time. Only a job that still cannot meet its
   deadline needs new cards.

A new card is a REFERENCE_CARD (H100). A bought card stays: later jobs use it again. So the number
of cards to buy is the largest number of bought cards that are busy at the same time. Alone, each
site buys for itself. Pooled, one shared set of new cards serves all sites.

This is a report. The scheduler does not optimise it. Manufacturing CO2 avoided = cards not bought x
the CO2 of making one new card.
"""

import numpy as np
import pandas as pd

from src.contracts import DEFAULT_PARAMS, REFERENCE_CARD, SLOT_H, Params
from src.cost import SLOT
from src.schedule import arrival_order, best_placement, commit, new_state, prepare

MODES = ["alone", "alone_shifting", "pooled"]


def _bought_cards(world: dict, jobs: pd.DataFrame, mode: str, hindsight: bool) -> np.ndarray:
    """Return the number of bought cards in use, as an array [site, slot]. `mode` is one of MODES."""
    state = new_state(world)
    in_use = np.zeros((len(world["site_ids"]), world["n_slots"]), dtype=np.int32)
    for job in arrival_order(jobs).itertuples(index=False):
        if mode == "pooled":
            choice = best_placement(world, state, job, "ours", hindsight)
        elif mode == "alone_shifting":
            choice = best_placement(world, state, job, "ours", hindsight, home_only=True)
        else:
            choice = best_placement(world, state, job, "operational", hindsight, home_only=True, start_now=True)
        if choice is not None:
            commit(world, state, job, choice, "operational" if mode == "alone" else "ours", fallback=False)
            continue
        # Buy: the job runs at once on new reference cards (speed 1.0) at its home site.
        start = int((job.submit_ts - world["ts0"]) / SLOT)
        length = int(np.ceil(job.work_h100_h / SLOT_H - 1e-9))
        in_use[world["site_index"][job.home_site], start : start + length] += job.k_gpus
    return in_use


def capacity_impact(jobs: pd.DataFrame, fleet: pd.DataFrame, sites: pd.DataFrame, specs: pd.DataFrame,
                    slots: pd.DataFrame, params: Params = DEFAULT_PARAMS, hindsight: bool = False,
                    world: dict | None = None) -> dict:
    """Return the GPUs to buy alone and pooled, the difference, and the manufacturing CO2 that it avoids."""
    world = world or prepare(fleet, sites, specs, slots, params)
    # Alone, each site buys for its own peak. Pooled, one shared set of new cards serves all sites.
    alone = _bought_cards(world, jobs, "alone", hindsight).max(axis=1)
    alone_shifting = _bought_cards(world, jobs, "alone_shifting", hindsight).max(axis=1)
    pooled = int(_bought_cards(world, jobs, "pooled", hindsight).sum(axis=0).max())
    embodied_kg = float(specs.set_index("card_type").at[REFERENCE_CARD, "embodied_kg"])
    not_bought = int(alone.sum()) - pooled
    not_bought_pooling_only = int(alone_shifting.sum()) - pooled
    return {
        "gpus_alone": int(alone.sum()),
        "gpus_alone_shifting": int(alone_shifting.sum()),
        "gpus_pooled": pooled,
        "gpus_not_bought": not_bought,
        "gpus_not_bought_pooling_only": not_bought_pooling_only,
        "embodied_kg_avoided": not_bought * embodied_kg,
        "embodied_kg_avoided_pooling_only": not_bought_pooling_only * embodied_kg,
        "gpus_alone_by_site": {site: int(n) for site, n in zip(world["site_ids"], alone)},
        "gpus_alone_shifting_by_site": {site: int(n) for site, n in zip(world["site_ids"], alone_shifting)},
    }
