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


def fmt_co2_large(kg: float) -> str:
    """Write a mass of CO2e in tonnes if it is 1,000 kg or more, else as `fmt_co2` does."""
    if abs(kg) >= 1000:
        return fmt_number(kg / 1000, "t CO2e")
    return fmt_co2(kg)


def signed(text_function, value: float) -> str:
    """Write a difference with its sign: +0.002 EUR, -12 g CO2e. A difference that is written as zero gets a plus."""
    text = text_function(abs(value))
    written_as_zero = not any(digit in text for digit in "123456789")
    return ("+" if value >= 0 or written_as_zero else "-") + text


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


# --- Savings screen: sentences and small tables built from the numbers ---------------------------
def pct_change(new, base):
    """Change of `new` against `base` in percent: -20 means 20 % less. Works on numbers and columns."""
    return (new / base - 1) * 100


def describe_change(what: str, change_pct: float) -> str:
    """Choose the words from the number: 'cuts the cost by 12.3 %', or 'changes the CO2 by only -0.4 %'."""
    if change_pct <= -1:
        return f"cuts {what} by {-change_pct:.1f} %"
    if change_pct >= 1:
        return f"raises {what} by {change_pct:.1f} %"
    return f"changes {what} by only {change_pct:+.1f} %"


def change_range(what: str, changes_pct: list, with_mean: bool = False) -> str:
    """Say how `what` changes over some runs: 'the cost falls by 17.0 to 21.0 %'. `with_mean` adds '(mean 19.0 %)'."""
    low, high = min(changes_pct), max(changes_pct)
    mean = sum(changes_pct) / len(changes_pct)
    if high < 0:  # it falls in every run
        text, mean_text = f"{what} falls by {-high:.1f} to {-low:.1f} %", f"{-mean:.1f}"
    elif low > 0:  # it rises in every run
        text, mean_text = f"{what} rises by {low:.1f} to {high:.1f} %", f"{mean:.1f}"
    else:
        text, mean_text = f"{what} changes by {low:+.1f} to {high:+.1f} %", f"{mean:+.1f}"
    return f"{text} (mean {mean_text} %)" if with_mean else text


def _both(steps: list) -> list:
    """Keep the steps that have a summary for our router and for the baseline."""
    return [step for step in steps or [] if {"ours", "operational"} <= set(step.get("summary", {}))]


def waiting_sentence(waiting: dict) -> str | None:
    """Say how long jobs wait with our router and in the baseline. `waiting` is results["waiting"]."""
    if not waiting or not {"ours", "operational"} <= set(waiting):
        return None
    ours, base = waiting["ours"], waiting["operational"]
    start = "The price of the saving is waiting. " if ours["median_flexible_h"] > base["median_flexible_h"] else ""
    return (f"{start}With our router a job that can wait starts a median of {ours['median_flexible_h']:.1f} hours "
            f"after it arrives (baseline: {base['median_flexible_h']:.1f} hours). "
            f"{ours['share_over_12h'] * 100:.0f} % of all jobs start more than 12 hours after they arrive "
            f"(baseline: {base['share_over_12h'] * 100:.0f} %). Every job that is not counted as late starts in time for our deadline rule.")


def seed_sentence(seed_steps: list) -> str | None:
    """Say how the saving moves over the random draws of the job classes. `seed_steps` is results["seed_steps"]."""
    steps = _both(seed_steps)
    if not steps:
        return None
    cost = [pct_change(s["summary"]["ours"]["total_eur"], s["summary"]["operational"]["total_eur"]) for s in steps]
    co2 = [pct_change(s["summary"]["ours"]["co2_kg"], s["summary"]["operational"]["co2_kg"]) for s in steps]
    return (f"The job classes are drawn at random. Over {len(steps)} draws {change_range('the cost', cost)} "
            f"and {change_range('the CO2', co2)}. This page shows draw {steps[0].get('seed', 0)}.")


def late_jobs_sentence(seed_steps: list) -> str | None:
    """Say how the number of late jobs moves over the random draws."""
    steps = _both(seed_steps)
    if not steps:
        return None
    ours = [s["summary"]["ours"]["fallbacks"] for s in steps]
    base = [s["summary"]["operational"]["fallbacks"] for s in steps]
    return (f"Over {len(steps)} draws our router is late for {min(ours):,.0f} to {max(ours):,.0f} jobs "
            f"and the baseline for {min(base):,.0f} to {max(base):,.0f} jobs.")


# --- Savings screen: the week scaled to the real cluster -------------------------------------------
def scaled_savings(saved: dict, scale: dict) -> dict | None:
    """Multiply the saving of the week by the scale factor. `saved` is savings(), `scale` is results["scale"].

    This is an estimate: nobody simulated a fleet of that size. Returns None if the result file has no scale.
    """
    if not scale or not {"real_cluster_gpus", "fleet_cards", "factor"} <= set(scale):
        return None
    return {"eur_saved": saved["eur_saved"] * scale["factor"], "co2_kg_avoided": saved["co2_kg_avoided"] * scale["factor"]}


def scale_sentence(scale: dict) -> str | None:
    """Say how large the real cluster is against our fleet. `scale` is results["scale"]."""
    if not scale or not {"real_cluster_gpus", "fleet_cards", "factor"} <= set(scale):
        return None
    return (f"The cluster that our jobs come from has {scale['real_cluster_gpus']:,} GPUs (real). "
            f"That is about {scale['factor']:.0f} times our fleet of {scale['fleet_cards']:,} cards. "
            f"About {scale['factor']:.0f} copies of our fleet and its jobs would save this much in the week.")


# --- Savings screen: where the large owners sit ----------------------------------------------------
def home_table(home_steps: list, home_shown: int | None = None, city: dict | None = None) -> pd.DataFrame | None:
    """One row for each way to place the large owners. `home_steps` is results["home_steps"].

    The columns: choice (1, 2, ...), busiest_site (the city name if `city` knows the site), eur_change_pct and
    co2_change_pct (our router against the baseline), shown (True for the choice that the page shows).
    """
    city = city or {}
    rows = []
    for number, step in enumerate(home_steps or []):
        summary = step.get("summary", {})
        if not {"ours", "operational"} <= set(summary):
            continue
        ours, base = summary["ours"], summary["operational"]
        site = step.get("busiest_home_site", "")
        rows.append({
            "choice": step.get("first_site", number) + 1,
            "busiest_site": city.get(site, site),
            "eur_change_pct": pct_change(ours["total_eur"], base["total_eur"]),
            "co2_change_pct": pct_change(ours["co2_kg"], base["co2_kg"]),
            "shown": number == home_shown,
        })
    return pd.DataFrame(rows) if rows else None


def closest_to_mean(table: pd.DataFrame) -> int:
    """Return the row label of the choice whose cost change and CO2 change are closest to the mean of all choices.

    The distance is the sum of the two gaps in percent points. This is the rule of src/schedule.py.
    """
    changes = table[["eur_change_pct", "co2_change_pct"]]
    return (changes - changes.mean()).abs().sum(axis=1).idxmin()


def home_sentence(table: pd.DataFrame | None) -> str | None:
    """Say how the saving moves with the place of the large owners. `table` is home_table()."""
    if table is None or table.empty:
        return None
    text = (f"Two owners of the trace are very large. The sites are equal, so we tried all {len(table)} ways to place them. "
            f"{change_range('The cost', table['eur_change_pct'].tolist(), with_mean=True)} "
            f"and {change_range('the CO2', table['co2_change_pct'].tolist(), with_mean=True)}.")
    shown = table[table["shown"]]
    if shown.empty:
        return text
    choice = shown["choice"].iloc[0]
    if shown.index[0] == closest_to_mean(table):
        return f"{text} This page shows the choice that is closest to the mean (choice {choice}): a typical run, not the best one."
    return f"{text} This page shows choice {choice}."


# --- Last screen: the fleet --------------------------------------------------------------------------
def cards_at_each_site(fleet: pd.DataFrame) -> str | None:
    """Return the cards of one site as text ('8 H100, 8 A100, ...') if every site has the same cards, else None."""
    counts = fleet.groupby(["site", "card_type"]).size().unstack(fill_value=0)
    if len(counts.drop_duplicates()) != 1:
        return None
    one_site = counts.iloc[0]
    return ", ".join(f"{one_site[card_type]:,} {card_type}" for card_type in fleet["card_type"].unique())


def fleet_sentence(fleet: pd.DataFrame) -> str | None:
    """Say what stands at each site, from the fleet table. None if the sites do not have the same cards."""
    cards = cards_at_each_site(fleet)
    if cards is None:
        return None
    n_sites = fleet["site"].nunique()
    return (f"Each of the {n_sites} sites has the same {len(fleet) // n_sites} cards ({cards}). "
            "The share of each group of cards follows the real cluster of the job trace. "
            "Which card of today stands for each group is assumed.")


def _names_by_group(group_of: dict, groups) -> pd.Series:
    """Turn {name: group} into one text for each group: 'RTX4090, RTX3090'."""
    names = pd.Series(list(group_of), index=list(group_of.values()))
    return names.groupby(level=0, sort=False).agg(", ".join).reindex(groups).fillna("")


def mix_table(shares: pd.DataFrame, card_group: dict, trace_group: dict | None = None) -> pd.DataFrame:
    """The groups of cards with their share in the real cluster and at one of our sites.

    `shares` is src.fleet.mix_shares() (index: group). `card_group` is src.fleet.CARD_GROUP (card type -> group).
    The column 'cards_of_today' lists the card types that stand for the group. This choice is an assumption.
    With `trace_group` (src.fleet.TRACE_GROUP) the column 'cards_in_real_cluster' lists the card types of the trace.
    """
    table = shares[["real_cluster_pct", "our_site_pct"]].copy()
    table.insert(0, "cards_of_today", _names_by_group(card_group, table.index))
    if trace_group:
        table.insert(0, "cards_in_real_cluster", _names_by_group(trace_group, table.index))
    return table.rename_axis("group").reset_index()


def hindsight_sentence(ours_eur: float, hindsight_eur: float) -> str:
    """Compare our cost with the cost of the same scheduler if it knew every price of the week."""
    change = pct_change(hindsight_eur, ours_eur)
    word = "less" if change <= 0 else "more"
    return (f"The same scheduler with perfect knowledge of the week would pay {fmt_eur(hindsight_eur)} "
            f"({abs(change):.1f} % {word}).")


OURS_ROW = "Our router: move and wait"


def lever_table(summary: dict, levers: list) -> pd.DataFrame | None:
    """Return the table 'what each part of the router does': baseline, one row for each lever, our router.

    `summary` is results["summary"], `levers` is results["levers"] (our router with one lever turned off).
    Columns: total_eur, eur_change_pct, co2_kg, co2_change_pct, fallbacks. The changes are against the baseline.
    """
    if not levers or not {"ours", "operational"} <= set(summary):
        return None
    rows = {"Baseline": summary["operational"]}
    for lever in levers:
        rows[lever.get("name", lever.get("key", "One lever"))] = lever["summary"]
    rows[OURS_ROW] = summary["ours"]
    table = pd.DataFrame.from_dict(rows, orient="index")[["total_eur", "co2_kg", "fallbacks"]]
    table["eur_change_pct"] = pct_change(table["total_eur"], table["total_eur"].iloc[0])
    table["co2_change_pct"] = pct_change(table["co2_kg"], table["co2_kg"].iloc[0])
    return table[["total_eur", "eur_change_pct", "co2_kg", "co2_change_pct", "fallbacks"]]


def lever_sentence(table: pd.DataFrame) -> str:
    """Say what each lever does alone and which row is best. Every word is chosen from the numbers."""
    parts = [f"{name}: this {describe_change('the cost', row['eur_change_pct'])} "
             f"and {describe_change('the CO2', row['co2_change_pct'])}."
             for name, row in table.iloc[1:-1].iterrows()]
    cheapest, cleanest = table["total_eur"].idxmin(), table["co2_kg"].idxmin()
    if cheapest == OURS_ROW and cleanest == OURS_ROW:
        parts.append("The saving needs both: the full router has the lowest cost and the lowest CO2 of these rows.")
    else:
        parts.append(f"The lowest cost is in the row '{cheapest}'. The lowest CO2 is in the row '{cleanest}'.")
    return " ".join(parts)


def move_cost_table(move_cost_steps: list) -> pd.DataFrame | None:
    """Return one row for each assumed cost of moving a job. `move_cost_steps` is results["move_cost_steps"].

    Columns: move_eur, ours_eur, base_eur, eur_change_pct, co2_change_pct, moved. Sorted by move_eur.
    """
    rows = []
    for step in _both(move_cost_steps):
        ours, base = step["summary"]["ours"], step["summary"]["operational"]
        rows.append({"move_eur": step["move_eur"], "ours_eur": ours["total_eur"], "base_eur": base["total_eur"],
                     "eur_change_pct": pct_change(ours["total_eur"], base["total_eur"]),
                     "co2_change_pct": pct_change(ours["co2_kg"], base["co2_kg"]), "moved": ours.get("moved")})
    if not rows:
        return None
    return pd.DataFrame(rows).sort_values("move_eur").reset_index(drop=True)


def move_cost_sentence(table: pd.DataFrame, placeholder_eur: float) -> str:
    """Say if the savings hold when a move costs more. The break-even comes from the table, not from us."""
    text = f"The cost of moving a job ({placeholder_eur:g} EUR) is a placeholder. We have no source for it."
    co2 = table["co2_change_pct"]
    if (co2 < 0).all():
        text += f" The CO2 saving is robust: {-co2.max():.1f} to {-co2.min():.1f} % less in every row."
    else:
        text += f" The CO2 saving is gone when a move costs {table.loc[co2 >= 0, 'move_eur'].iloc[0]:.2f} EUR."
    dearer = table.index[table["ours_eur"] >= table["base_eur"]]
    if len(dearer) == 0:
        text += f" The cost saving stays in every row, up to {table['move_eur'].max():.2f} EUR for each move."
    elif dearer[0] == 0:
        text += f" There is no cost saving, even when a move costs {table.at[0, 'move_eur']:.2f} EUR."
    else:
        text += (f" The cost saving is not: it is gone when a move costs about "
                 f"{table.at[dearer[0] - 1, 'move_eur']:.2f} to {table.at[dearer[0], 'move_eur']:.2f} EUR.")
    return text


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
