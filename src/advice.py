"""Small helpers for the app: the reference choice and the sentence that explains the best choice."""

import pandas as pd

HOME_ZONE = "DE-LU"  # Frankfurt: where the job runs if the customer does nothing

FACTORS = {"cost_eur": "electricity cost", "co2_kg": "CO2", "wear_eur": "hardware wear"}


def reference_row(table: pd.DataFrame, home_zone: str = HOME_ZONE) -> pd.Series | None:
    """Return the row for "run at the home site, at the earliest start". None if there is no such row."""
    home = table[table["zone"] == home_zone]
    return home.loc[home["start_ts"].idxmin()] if len(home) else None


def best_per_site(ranked: pd.DataFrame) -> pd.DataFrame:
    """Return the best start hour of each site. `ranked` is the result of rank(): best row first."""
    return ranked.drop_duplicates("zone").reset_index(drop=True)


def change_pct(new: float, old: float) -> float:
    """Return the change from `old` to `new` in percent. No result (NaN) if `old` is zero."""
    return 100 * (new / old - 1) if old else float("nan")


def explain(best: pd.Series, reference: pd.Series | None, city: dict[str, str]) -> str:
    """Return one sentence that compares the best choice with the reference choice."""
    place = city.get(best["zone"], best["zone"])
    if reference is None:
        return f"{place} has the best mix of price, carbon and wear for your weights."
    if best["zone"] == reference["zone"] and best["start_ts"] == reference["start_ts"]:
        return f"{place} at the earliest start is already the best choice for your weights."
    parts = []
    for column, name in FACTORS.items():
        change = change_pct(best[column], reference[column])
        if pd.notna(change) and abs(change) >= 0.5:
            parts.append(f"{abs(change):.0f} % {'less' if change < 0 else 'more'} {name}")
    home = city.get(reference["zone"], reference["zone"])
    if not parts:
        return f"{place} is almost the same as {home} at the earliest start."
    return f"Compared with {home} at the earliest start, this choice has " + ", ".join(parts) + "."
