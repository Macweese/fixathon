"""The simulated job queue of the app: the data for the animation.

The queue plays the replay again, like a film. The browser decides nothing:
- The customer jobs are INVENTED (src/replay.py makes them, with a fixed random seed).
- The site and the start hour of each job are the results of the replay.
- The cost, the CO2 and the wear of each job are the numbers of the replay too.

The animation is in three small files next to this file: job_queue.html, job_queue.css and job_queue.js.
"""

from pathlib import Path

import pandas as pd

from src import replay
from src.forecast import MARKET_TZ
from src.wear import BASE_UTILISATION

ROUTERS = [replay.OURS, "Lowest price", "Lowest carbon"]  # the strategies that the queue can show
PLACE_WITHIN_H = 4.0  # the film places the jobs of one day in this many hours, one after the other
TICK_EVERY_H = 6      # the time axis has a mark at 00:00, 06:00, 12:00 and 18:00
HERE = Path(__file__).parent


def page_parts() -> dict[str, str]:
    """Return the HTML, the CSS and the JavaScript of the animation, as text."""
    return {kind: (HERE / f"job_queue.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")}


def lane_rows(zones: pd.Series, start: pd.Series, end: pd.Series) -> list[int]:
    """Return a row number for each job, so that two jobs in the same row of a site never overlap in time.

    The jobs come in the order in which the router placed them. Each job takes the first row that is free.
    """
    taken = {}  # (zone, row) -> the (start, end) of each job in that row
    rows = []
    for zone, first, last in zip(zones, start, end, strict=True):
        row = 0
        while any(first < other_end and other_start < last for other_start, other_end in taken.get((zone, row), [])):
            row += 1
        taken.setdefault((zone, row), []).append((first, last))
        rows.append(row)
    return rows


def axis_ticks(t0: pd.Timestamp, n_hours: int) -> list[list]:
    """Return the marks of the time axis: [hours after t0, label, is it midnight]. The labels are market time."""
    local = pd.date_range(t0.ceil("h"), periods=n_hours, freq="h").tz_convert(MARKET_TZ)
    local = local[local.hour % TICK_EVERY_H == 0]
    midnight = local.hour == 0
    labels = local.strftime("%H:%M").where(~midnight, local.strftime("%a %d %b"))
    hours = (local - t0) / pd.Timedelta(hours=1)
    return [list(tick) for tick in zip(hours.tolist(), labels.tolist(), midnight.tolist(), strict=True)]


def queue_data(placements: pd.DataFrame, sites: pd.DataFrame, colours: dict[str, str]) -> dict | None:
    """Return everything that the animation needs, as plain lists. Return None if there is nothing to show.

    `placements` is the result of the replay. `colours` gives the colour of each zone.
    All times are hours after `t0`, the first decision time. Each list has one value for each job.
    """
    placed = replay.compared_jobs(placements).sort_values(["made_at", "job_id"])
    by_strategy = {name: part.set_index("job_id") for name, part in placed.groupby("strategy", sort=False)}
    routers = [name for name in ROUTERS if name in by_strategy]
    if replay.REFERENCE not in by_strategy or not routers:
        return None

    reference = by_strategy[replay.REFERENCE]
    jobs = reference[["made_at", "power_kw", "duration_h"]]
    t0 = jobs["made_at"].min()

    def hours(ts: pd.Series) -> pd.Series:
        return (ts - t0) / pd.Timedelta(hours=1)

    # The jobs of one day arrive together at the decision time. The film places them one after the other,
    # in the order of the replay. All of them are placed before the first of them can start.
    arrive = hours(jobs["made_at"])
    first_start = min(hours(by_strategy[name]["start_ts"]).sub(arrive).min() for name in routers)
    number_in_day = jobs.groupby("made_at").cumcount()
    gap = min(PLACE_WITHIN_H, 0.8 * first_start) / (number_in_day.max() + 1)

    zone_number = {zone: number for number, zone in enumerate(sites["zone"])}
    shown, end_h = [], 0.0
    for name in routers:
        part = by_strategy[name].reindex(jobs.index)
        start = hours(part["start_ts"])
        end = start + jobs["duration_h"]
        end_h = max(end_h, float(end.max()))
        rows = pd.Series(lane_rows(part["zone"], start, end), index=part.index)
        most_rows = rows.groupby(part["zone"]).max().add(1).reindex(sites["zone"], fill_value=0)
        shown.append({
            "name": name,
            "site": part["zone"].map(zone_number).tolist(),
            "start": start.tolist(),
            "row": rows.tolist(),
            "rows": most_rows.tolist(),
            "cost": part["cost_eur"].round(4).tolist(),
            "co2": part["co2_kg"].round(4).tolist(),
            "wear": part["wear_eur"].round(4).tolist(),
        })

    return {
        "t0": t0.isoformat(),
        "tz": MARKET_TZ,
        "end_h": end_h,
        "is_mock": bool(placements["is_mock"].any()),
        "base_share": BASE_UTILISATION,
        "sites": [{"city": site.city, "capacity_kw": float(site.capacity_kw), "colour": colours[site.zone]}
                  for site in sites.itertuples()],
        "jobs": {
            "id": jobs.index.tolist(),
            "arrive": arrive.tolist(),
            "dispatch": (arrive + gap * (number_in_day + 1)).tolist(),
            "power": jobs["power_kw"].tolist(),
            "duration": jobs["duration_h"].tolist(),
        },
        "reference": {
            "name": replay.REFERENCE,
            "cost": reference["cost_eur"].round(4).tolist(),
            "co2": reference["co2_kg"].round(4).tolist(),
            "wear": reference["wear_eur"].round(4).tolist(),
        },
        "routers": shown,
        "ticks": axis_ticks(t0, int(end_h) + 48),
    }
