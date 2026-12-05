"""Small pure functions that shape the result tables for the screens of the app (app.py).

No Streamlit and no charts here: a table goes in, a table, a number or a sentence comes out.
So each function can be tested on a small hand-made table (tests/test_views.py).
"""

import pandas as pd

from src.contracts import STRATEGIES

# The names that the screens show.
STRATEGY_LABELS = {
    "ours": "Our router",
    "operational": "Operational baseline",
    "price_only": "Lowest price only",
    "carbon_only": "Lowest carbon only",
}
COST_PARTS = {"elec_eur": "Electricity", "carbon_eur": "Carbon price", "wear_eur": "Wear", "move_eur": "Moving data"}
CLASS_LABELS = {
    "training": "training",
    "fine_tuning": "fine-tuning",
    "batch_inference": "batch inference",
    "online_inference": "online inference",
}
# The measures in which a strategy can be "the best", with the text for the screen. Lower is better in all.
MEASURES = {
    "total_eur": ("total cost", "EUR"),
    "elec_eur": ("electricity cost", "EUR"),
    "co2_kg": ("CO2 from electricity", "kg CO2e"),
    "energy_kwh": ("energy use", "kWh"),
    "wear_eur": ("wear cost", "EUR"),
    "fallbacks": ("jobs that missed the deadline rule", "jobs"),
}


# --- Numbers as text -------------------------------------------------------------------------
def fmt_number(value: float, unit: str = "") -> str:
    """Write a number with a sensible number of digits and its unit: 1,421 / 71.6 / 0.012."""
    size = abs(value)
    if unit == "jobs" or size >= 100:
        text = f"{value:,.0f}"
    elif size >= 10:
        text = f"{value:,.1f}"
    elif size >= 1:
        text = f"{value:,.2f}"
    else:
        text = f"{value:.3f}"
    return f"{text} {unit}".strip()


def fmt_eur(value: float) -> str:
    """Write an amount in EUR."""
    return fmt_number(value, "EUR")


def fmt_co2(kg: float) -> str:
    """Write a mass of CO2e: in grams below 1 kg, else in kg."""
    if abs(kg) < 1:
        return f"{kg * 1000:,.0f} g CO2e"
    return fmt_number(kg, "kg CO2e")


def signed(text_function, value: float) -> str:
    """Write a difference with its sign: +0.002 EUR, -12 g CO2e."""
    return ("+" if value >= 0 else "-") + text_function(abs(value))


# --- Savings screen --------------------------------------------------------------------------
def summary_table(summary: dict) -> pd.DataFrame:
    """Turn results["summary"] ({strategy: {column: number}}) into a table, one row for each strategy."""
    table = pd.DataFrame.from_dict(summary, orient="index")
    order = [s for s in STRATEGIES if s in table.index] + [s for s in table.index if s not in STRATEGIES]
    return table.loc[order]


def savings(table: pd.DataFrame, ours: str = "ours", base: str = "operational") -> dict:
    """Return what `ours` saves against `base`: EUR, kg CO2 and kWh, and the same as a share of the baseline."""
    saved = table.loc[base] - table.loc[ours]
    return {
        "eur_saved": float(saved["total_eur"]),
        "eur_saved_share": float(saved["total_eur"] / table.at[base, "total_eur"]),
        "co2_kg_avoided": float(saved["co2_kg"]),
        "co2_avoided_share": float(saved["co2_kg"] / table.at[base, "co2_kg"]),
        "energy_kwh_saved": float(saved["energy_kwh"]),
        "fewer_fallbacks": int(saved["fallbacks"]),
    }


def best_strategy(table: pd.DataFrame, column: str) -> list[str]:
    """Return the strategies with the lowest value in `column` (more than one if they tie)."""
    return table.index[table[column] == table[column].min()].tolist()


def honest_notes(table: pd.DataFrame, ours: str = "ours") -> list[str]:
    """Return one sentence for each measure: who is best, and how far our router is behind if it is not."""
    notes = []
    for column, (name, unit) in MEASURES.items():
        if column not in table.columns:
            continue
        best = best_strategy(table, column)
        names = " and ".join(STRATEGY_LABELS.get(s, s) for s in best)
        note = f"Lowest {name}: {names} ({fmt_number(table.at[best[0], column], unit)})."
        if ours not in best:
            gap = table.at[ours, column] - table.at[best[0], column]
            note += f" Our router has {fmt_number(table.at[ours, column], unit)}: {fmt_number(gap, unit)} more."
        notes.append(note)
    return notes


def cost_parts_long(table: pd.DataFrame) -> pd.DataFrame:
    """Return one row for each strategy and cost part: strategy, part, eur. For a stacked bar chart."""
    long = table[list(COST_PARTS)].rename_axis("strategy").reset_index().melt("strategy", var_name="part", value_name="eur")
    long["part"] = long["part"].map(COST_PARTS)
    return long


def work_share(work: dict) -> pd.DataFrame:
    """Turn {card_type: {strategy: hours}} into shares: one row for each card type, one column for each strategy.

    Each column adds up to 1. Card types are sorted by the work that they did, most first.
    """
    hours = pd.DataFrame.from_dict(work, orient="index").fillna(0.0)
    hours = hours.loc[hours.sum(axis=1).sort_values(ascending=False).index]
    return hours / hours.sum(axis=0)


# --- Timeline screen ---------------------------------------------------------------------------
def card_bars(placements: pd.DataFrame, jobs: pd.DataFrame, strategy: str, site: str) -> pd.DataFrame:
    """Return one row for each job and card at `site` under `strategy`: the bars of the timeline.

    Columns: card, job, start_ts, end_ts, card_type, job_class, home_site, origin, fallback.
    `origin` says if the job belongs to this site or was moved here from another site.
    """
    chosen = placements[(placements["strategy"] == strategy) & (placements["site"] == site)]
    bars = chosen[["job", "cards", "card_type", "start_ts", "end_ts", "fallback"]].explode("cards")
    bars = bars.rename(columns={"cards": "card"})
    bars = bars.merge(jobs[["job", "job_class", "home_site"]], on="job", how="left")
    bars["origin"] = (bars["home_site"] == site).map({True: "Job of this site", False: "Moved here from another site"})
    return bars.sort_values(["card", "start_ts"]).reset_index(drop=True)


# --- Cross-zone replay screen ------------------------------------------------------------------
def winner_runs(replay: pd.DataFrame, slot: pd.Timedelta) -> pd.DataFrame:
    """Return the blocks of time in which the same card is cheaper: one row with start, end, winner.

    `replay` is the table of src.crosszone.cross_zone_replay. `slot` is the length of one start slot.
    """
    total = replay.pivot(index="ts", columns="option", values="total_eur").sort_index()
    winner = total.idxmin(axis=1)
    block = (winner != winner.shift()).cumsum()
    runs = pd.DataFrame({"ts": winner.index, "winner": winner.to_numpy(), "block": block.to_numpy()})
    runs = runs.groupby("block").agg(start=("ts", "first"), end=("ts", "last"), winner=("winner", "first"))
    runs["end"] = runs["end"] + slot
    return runs.reset_index(drop=True)


def winner_changes(replay: pd.DataFrame, slot: pd.Timedelta) -> int:
    """Return how many times the cheaper card changes in the replay."""
    return len(winner_runs(replay, slot)) - 1


def biggest_lead(replay: pd.DataFrame, option: str = "old card") -> pd.Timestamp:
    """Return the start slot at which `option` is cheapest compared with the other card."""
    total = replay.pivot(index="ts", columns="option", values="total_eur")
    other = total.drop(columns=option).min(axis=1)
    return (total[option] - other).idxmin()


# --- One job -----------------------------------------------------------------------------------
def job_sentence(job: pd.Series, ours: pd.Series, base: pd.Series, city: dict) -> str:
    """Explain one placement in one sentence, built from the numbers of the tables.

    `job` is a row of the job table. `ours` and `base` are the rows of the placement table for our
    router and for the operational baseline. `city` gives the city name of each site.
    """
    k = int(job["k_gpus"])
    job_class = CLASS_LABELS.get(job["job_class"], job["job_class"])
    home = city.get(job["home_site"], job["home_site"])
    who = f"Job {job['job']} ({job_class}, {k} GPU{'s' if k > 1 else ''}, home {home})"
    if ours["site"] == "":
        return f"{who} fits on no card of the fleet, so our router did not place it."

    cards = f"{k} {ours['card_type']} card{'s' if k > 1 else ''}"
    where = f"ran in {city.get(ours['site'], ours['site'])} on {cards} from {ours['start_ts']:%a %d %b %H:%M} UTC"
    late = " It missed the deadline rule and ran as a fallback." if bool(ours["fallback"]) else ""
    if base["site"] == "":
        return f"{who} {where}: {fmt_eur(ours['total_eur'])}. The baseline could not place this job.{late}"
    if ours["site"] == base["site"] and ours["start_ts"] == base["start_ts"] and tuple(ours["cards"]) == tuple(base["cards"]):
        return f"{who} {where}: {fmt_eur(ours['total_eur'])}. The baseline made the same choice.{late}"

    if base["site"] == job["home_site"] and base["start_ts"] == job["submit_ts"]:
        base_where = "at home at once"
    else:
        base_where = (f"in the baseline ({city.get(base['site'], base['site'])}, {base['card_type']}, "
                      f"from {base['start_ts']:%a %d %b %H:%M} UTC)")
    link = "instead of" if ours["total_eur"] <= base["total_eur"] else "which is more than the"
    changes = []
    if base["elec_eur"] > 0:
        changes.append(f"electricity {(ours['elec_eur'] / base['elec_eur'] - 1) * 100:+.0f} %")
    changes.append(f"CO2 {signed(fmt_co2, ours['co2_kg'] - base['co2_kg'])}")
    changes.append(f"wear {signed(fmt_eur, ours['wear_eur'] - base['wear_eur'])}")
    wait_h = (ours["start_ts"] - job["submit_ts"]) / pd.Timedelta(hours=1)
    if wait_h > 0:
        changes.append(f"start {fmt_number(wait_h, 'h')} after it arrived")
    return (f"{who} {where}: {fmt_eur(ours['total_eur'])} {link} {fmt_eur(base['total_eur'])} {base_where}; "
            f"{', '.join(changes)}.{late}")
