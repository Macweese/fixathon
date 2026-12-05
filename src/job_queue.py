"""The live job queue of the app: the data for the animation.

The queue plays the result files again, like a film. It invents nothing and it decides nothing:
- The jobs are the rows of the job table (jobs.parquet): the real jobs of the Alibaba trace.
- The site, the cards, the start and the end of each job are the rows of the placement table.
- The cost and the CO2 of each job are the numbers of the placement table too.
- A lane is one site. It has one row for each card of the fleet (config/fleet.csv).
- The price and the carbon intensity next to each site are the rows of the slot table.

There are about 9,000 jobs for each of the four strategies, so the data is packed small:
times are whole minutes, lengths are whole seconds, costs are whole steps of 1/10,000 EUR, CO2 is whole grams.

The animation is in three small files next to this file: job_queue.html, job_queue.css and job_queue.js.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import SLOT_MINUTES, STRATEGIES
from src.views import CLASS_LABELS, STRATEGY_LABELS

BASELINE = "operational"  # the film compares every strategy with this one
EUR_STEP = 1e-4           # a cost goes to the browser as a whole number of these steps
SLOT = pd.Timedelta(minutes=SLOT_MINUTES)
MINUTE = pd.Timedelta(minutes=1)
HERE = Path(__file__).parent


def page_parts() -> dict[str, str]:
    """Return the HTML, the CSS and the JavaScript of the animation, as text."""
    return {kind: (HERE / f"job_queue.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")}


def card_groups(card_types: pd.Series) -> list[list]:
    """Return the cards of one site as groups of the same type: [["H100", 8], ["A100", 8], ...].

    The cards stay in the order of the fleet file. Cards of one type are next to each other there.
    """
    new_group = card_types.ne(card_types.shift()).cumsum()
    return [[group.iloc[0], len(group)] for _, group in card_types.groupby(new_group)]


def site_lanes(fleet: pd.DataFrame, sites: pd.DataFrame) -> tuple[list[dict], pd.Series]:
    """Return (the lanes, the row of each card).

    A lane is one site: its id, its city, its zone and its groups of cards.
    The row of a card is its place in the lane of its site: 0 is the first card of the site in the fleet file.
    """
    row_of_card = pd.Series(fleet.groupby("site").cumcount().to_numpy(), index=fleet["card"].to_numpy())
    types = {site: cards for site, cards in fleet.groupby("site", sort=False)["card_type"]}
    lanes = [{"site": site.site, "city": site.city, "zone": site.zone,
              "groups": card_groups(types[site.site]) if site.site in types else []}
             for site in sites.itertuples()]
    return lanes, row_of_card


def whole(values: pd.Series) -> list[int]:
    """Round to whole numbers, as a plain list for the browser. A missing value becomes 0."""
    return values.fillna(0).round().astype("int64").tolist()


def strategy_film(rows: pd.DataFrame, jobs: pd.DataFrame, t0: pd.Timestamp, site_number: dict,
                  row_of_card: pd.Series) -> dict | None:
    """Return the film of one strategy: where and when each job runs, and what it costs.

    `rows` has the placements of the strategy in the order of `jobs`.
    Return None if a placement does not fit the fleet (a card that the fleet does not have, or a wrong number of cards).
    """
    site = rows["site"].map(site_number)
    placed = site.notna().to_numpy()  # a job that was not placed has no site: the film leaves it out
    k_gpus = jobs["k_gpus"].to_numpy()
    first_card = np.concatenate([[0], np.cumsum(k_gpus)])  # where the cards of each job start in the list of all cards

    cards = rows["cards"].reset_index(drop=True)[placed].explode()  # one row for each job and card. The index is the job number.
    card_row = cards.map(row_of_card)
    cards_of_job = np.bincount(cards.index.to_numpy(), minlength=len(jobs))
    if card_row.isna().any() or (cards_of_job[placed] != k_gpus[placed]).any():
        return None
    nth_card = cards.groupby(level=0).cumcount().to_numpy()
    card_rows = np.zeros(first_card[-1], dtype="int64")
    card_rows[first_card[cards.index.to_numpy()] + nth_card] = card_row.to_numpy()

    return {
        "site": site.fillna(-1).astype("int64").tolist(),                    # the lane number. -1 = not placed
        "start": whole((rows["start_ts"] - t0) / MINUTE),                     # minutes after t0
        "seconds": whole((rows["end_ts"] - rows["start_ts"]).dt.total_seconds()),
        "rows": card_rows.tolist(),                                          # the rows of the cards of each job, job after job
        "eur": whole(rows["total_eur"] / EUR_STEP),
        "co2_g": whole(rows["co2_kg"] * 1000),
        "late": np.flatnonzero(rows["fallback"].fillna(False).to_numpy(dtype=bool) & placed).tolist(),  # job numbers
    }


def grid_signals(slots: pd.DataFrame, zones: list[str], t0: pd.Timestamp, n_slots: int) -> tuple[list, list]:
    """Return (price, carbon): for each zone in `zones`, one whole number for each slot of the film (None = no data)."""
    times = pd.date_range(t0, periods=n_slots, freq=SLOT)
    chosen = slots[slots["ts"].between(times[0], times[-1])]
    lists = []
    for column in ("spot_eur_mwh", "ci_g_kwh"):
        table = chosen.pivot(index="ts", columns="zone", values=column).reindex(index=times, columns=sorted(set(zones)))
        # JSON has no "not a number": a slot with no data becomes None.
        lists.append([[None if pd.isna(value) else round(value) for value in table[zone]] for zone in zones])
    return lists[0], lists[1]


def queue_data(jobs: pd.DataFrame, placements: pd.DataFrame, fleet: pd.DataFrame, sites: pd.DataFrame,
               slots: pd.DataFrame, results: dict, colours: dict) -> dict | None:
    """Return everything that the animation needs, as plain lists and numbers. Return None if there is nothing to play.

    The jobs are in the order in which they arrive. Every list of a strategy has one value for each job, in that order.
    `results` is results.json: the film reads its scale factor and its two mock flags.
    `colours` has the colours of the bars: {"home", "moved"}.
    """
    jobs = jobs.sort_values(["submit_ts", "job"]).reset_index(drop=True)
    lanes, row_of_card = site_lanes(fleet, sites)
    if jobs.empty or BASELINE not in set(placements["strategy"]) or not row_of_card.index.is_unique:
        return None
    t0 = jobs["submit_ts"].min()
    site_number = {lane["site"]: number for number, lane in enumerate(lanes)}

    films = []
    for strategy in STRATEGIES:
        rows = placements[placements["strategy"] == strategy].drop_duplicates("job").set_index("job").reindex(jobs["job"])
        if rows["site"].isna().all():  # the result files do not have this strategy
            continue
        film = strategy_film(rows, jobs, t0, site_number, row_of_card)
        if film is None:
            return None
        films.append({"key": strategy, "name": STRATEGY_LABELS.get(strategy, strategy), **film})

    last_end = max(max(start + seconds / 60 for start, seconds in zip(film["start"], film["seconds"], strict=True)) for film in films)
    n_slots = int(np.ceil(last_end / SLOT_MINUTES)) + 1
    price, carbon = grid_signals(slots, [lane["zone"] for lane in lanes], t0, n_slots)
    in_film = slots["ts"].between(t0, t0 + n_slots * SLOT)
    scale = results.get("scale") or {}
    has_scale = {"factor", "real_cluster_gpus"} <= set(scale)  # a result file of an older run has no scale
    return {
        "t0": t0.isoformat(),
        "end_min": int(np.ceil(last_end)),
        "slot_min": SLOT_MINUTES,
        "eur_step": EUR_STEP,
        # Mock data is never shown as real: the film says MOCK if the tables or the result file say it.
        "jobs_are_mock": bool(jobs["is_mock"].any() or results.get("jobs_are_mock")),
        "grid_is_mock": bool(slots.loc[in_film, "is_mock"].any() or results.get("slots_are_mock")),
        "scale": {"factor": float(scale["factor"]), "gpus": int(scale["real_cluster_gpus"])} if has_scale else None,
        "colours": colours,
        "lanes": [{**lane, "price": price[number], "carbon": carbon[number]} for number, lane in enumerate(lanes)],
        "classes": [CLASS_LABELS.get(name, name) for name in jobs["job_class"].unique()],
        "jobs": {
            "arrive": whole((jobs["submit_ts"] - t0) / MINUTE),  # minutes after t0
            "gpus": jobs["k_gpus"].tolist(),
            "class": pd.factorize(jobs["job_class"])[0].tolist(),  # a number in "classes"
            "home": jobs["home_site"].map(site_number).fillna(-1).astype("int64").tolist(),
        },
        "baseline": next(number for number, film in enumerate(films) if film["key"] == BASELINE),
        "strategies": films,
    }
