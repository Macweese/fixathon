"""The app: what does the idle-GPU router save in one week of real jobs, prices and grid carbon?

Run:  streamlit run app.py

The app only READS results. It does not run the scheduler. The files come from data/ (your own
build) or from saved_data/ (the copy in Git):
    slots.parquet, jobs.parquet, placements.parquet, results.json
Build them with:  python -m src.build_grid --slots   and   python -m src.schedule

Screens: Live, Savings, Checks, Fleet, Timeline, Replay, Job, Data.
The buttons at the top choose one screen. Only that screen is made, so the page stays fast.

Every screen has the layout of the live job queue, from top to bottom:
a bar with buttons, one quiet line, four number tiles, panels, a legend, one quiet line.
The parts are made in src/style.py. The colours are in src/style.py and .streamlit/config.toml.
The design is in docs/DESIGN.md. The table formats are in part 2 of src/contracts.py.
"""

import dataclasses
import json
import random

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import contracts, job_queue, style, views
from src.contracts import DEMO_END, DEMO_START, REFERENCE_CARD, SPEED_COLUMN, STRATEGIES, Params
from src.cost import SLOT
from src.crosszone import COST_PARTS as REPLAY_PARTS
from src.crosszone import cross_zone_replay
from src.fleet import CARD_GROUP, TRACE_GROUP, mix_shares
from src.pue import FREE_BELOW_C, MECH_ABOVE_C
from src.views import CLASS_LABELS, COST_PARTS, STRATEGY_LABELS, fmt_number

st.set_page_config(page_title="Idle-GPU router", layout="wide")

# --- Colours: one fixed colour for each thing, the same on all screens (checked for colour blindness) ---
# The page has a light and a dark look. Each look has its own step of the same colours (src/style.py).
MODE = style.page_mode(st.context.theme.type)
LOOK = style.COLOURS[MODE]
st.html(style.page_css(MODE))
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = (LOOK[name] for name in ("blue", "orange", "aqua", "yellow", "magenta", "violet"))
INK, INK_SOFT, GRID, AXIS, SURFACE, NEUTRAL, BAD = (LOOK[name] for name in ("ink", "ink_soft", "grid", "axis", "surface", "neutral", "bad"))
ON_STRONG, ON_PALE = LOOK["on_strong"], LOOK["on_pale"]  # text inside a bar
CLEAR = "rgba(0,0,0,0)"  # no fill: the chart shows the page behind it
PART_COLOUR = {"Electricity": BLUE, "Carbon price": ORANGE, "Wear": AQUA, "Moving data": YELLOW}
CARD_TYPE_COLOUR = {"H100": BLUE, "A100": ORANGE, "V100": AQUA, "RTX4090": YELLOW, "RTX3090": MAGENTA}
CLASS_COLOUR = {"training": BLUE, "fine_tuning": ORANGE, "batch_inference": AQUA, "online_inference": YELLOW}
ORIGIN_COLOUR = {"Job of this site": BLUE, "Moved here from another site": ORANGE}
OPTION_COLOUR = {"old card": MAGENTA, "new card": VIOLET}
FONT = '"Source Sans", "Source Sans Pro", sans-serif'  # the font of the page

SCREENS = ["Live", "Savings", "Batching", "Checks", "Fleet", "Timeline", "Replay", "Job", "Data"]
BUILD_HINT = "Run `python -m src.build_grid --slots` and then `python -m src.schedule`."
HOUR = pd.Timedelta(hours=1)
WEEK_HOURS = (DEMO_END - DEMO_START) / HOUR


# --- Data: each file is read one time. A file that changes on disk is read again. -------------------
@st.cache_data(show_spinner=False)
def read_parquet(path: str, changed: float) -> pd.DataFrame:
    """Read one table. `changed` is the time of the last change of the file: a new file is read again."""
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def read_results(path: str, changed: float) -> dict:
    """Read results.json."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def read_config(changed: tuple) -> tuple:
    """Return (fleet, sites, specs): the three small tables in config/."""
    return contracts.load_fleet(), contracts.load_router_sites(), contracts.load_gpu_specs()


def load_data(folder) -> dict:
    """Return every table that the app shows, as a dict."""
    paths = {name: folder / path.name for name, path in [
        ("slots", contracts.SLOTS_PATH), ("jobs", contracts.JOBS_PATH),
        ("placements", contracts.PLACEMENTS_PATH), ("results", contracts.RESULTS_PATH)]}
    data = {name: read_parquet(str(path), path.stat().st_mtime) for name, path in paths.items() if name != "results"}
    contracts.check_columns(data["slots"], contracts.SLOT_COLUMNS, "slot table")
    contracts.check_columns(data["jobs"], contracts.JOB_COLUMNS, "job table")
    contracts.check_columns(data["placements"], contracts.PLACEMENT_COLUMNS, "placement table")
    data["results"] = read_results(str(paths["results"]), paths["results"].stat().st_mtime)
    config_paths = (contracts.FLEET_PATH, contracts.ROUTER_SITES_PATH, contracts.GPU_SPECS_PATH)
    data["fleet"], data["sites"], data["specs"] = read_config(tuple(p.stat().st_mtime for p in config_paths))
    data["changed"] = tuple(path.stat().st_mtime for path in [*paths.values(), *config_paths])
    return data


def model_params(results: dict) -> Params:
    """Return the Params of the run that made results.json (with its carbon price)."""
    names = {field.name for field in dataclasses.fields(Params)}
    return Params(**{name: value for name, value in results.get("params", {}).items() if name in names})


@st.cache_data(show_spinner=False)
def site_use(strategy: str, changed: tuple, _data: dict) -> pd.DataFrame:
    """Return one row for each site: how one strategy uses its cards.

    Columns: jobs (the jobs that run there), moved_in (the jobs that come from another site),
    busy (the share of the card-hours of the week in which a card of the site runs a job).
    """
    placements, jobs, fleet = _data["placements"], _data["jobs"], _data["fleet"]
    rows = placements[(placements["strategy"] == strategy) & (placements["site"] != "")]
    home = rows["job"].map(jobs.set_index("job")["home_site"])
    # Count only the hours inside the week, like the busy share in results.json (src/schedule.py).
    inside = (rows["end_ts"].clip(upper=DEMO_END) - rows["start_ts"].clip(lower=DEMO_START)).clip(lower=pd.Timedelta(0))
    use = pd.DataFrame({"jobs": 1, "moved_in": (home != rows["site"]).astype(int),
                        "card_hours": inside / HOUR * rows["cards"].map(len)}).groupby(rows["site"]).sum()
    use = use.reindex(fleet["site"].unique(), fill_value=0)
    use["busy"] = use["card_hours"] / (fleet.groupby("site").size() * WEEK_HOURS)
    return use


# --- Small parts of the page ------------------------------------------------------------------------
def put(*parts: str) -> None:
    """Put parts of src/style.py on the page, as one block."""
    st.html(style.block(*parts))


def choose(label: str, options: list, key: str, names: dict | None = None, start=None):
    """Show a row of buttons where one is pressed, and return the pressed option.

    `names` gives the text of each button. At the start the pressed option is `start`, or the first option.
    """
    kept = f"{key}_kept"  # Streamlit forgets a row of buttons that is not on the screen. This copy of the choice stays.
    if st.session_state.get(key) not in options:
        first = start if start in options else options[0]
        st.session_state[key] = st.session_state[kept] if st.session_state.get(kept) in options else first
    st.session_state[kept] = st.session_state[key]

    def press_again() -> None:
        """A click on the pressed button lifts it. Press it again, so that one button is always pressed."""
        if st.session_state[key] is None:
            st.session_state[key] = st.session_state[kept]

    return st.segmented_control(label, options, key=key, format_func=names.get if names else str,
                                on_change=press_again, label_visibility="collapsed")


def bar():
    """Start the bar of a screen: a row for its buttons. Use it as `with bar():`."""
    return st.container(horizontal=True, vertical_alignment="center", key="bar")


def readout(before: str, value: str, after: str = "") -> None:
    """Put one number at the right of the bar."""
    st.html(style.block(style.readout(before, value, after), wide=False), width="content")


def against_baseline(saved_share: float) -> dict:
    """Return the note and the tone of a tile for a share that is saved against the baseline."""
    if saved_share >= 0:
        return {"note": f"▼ {saved_share * 100:.1f} % less than the baseline", "tone": "good"}
    return {"note": f"▲ {-saved_share * 100:.1f} % more than the baseline", "tone": "bad"}


def value_and_unit(text: str) -> dict:
    """Split a text like '12 g CO2e' into the value and the unit of a tile."""
    value, _, unit = text.partition(" ")
    return {"value": value, "unit": unit}


def lowest(table: pd.DataFrame, column: str) -> str:
    """Say which strategy has the lowest value in a column: 'lowest: Our router'."""
    return "lowest: " + " and ".join(STRATEGY_LABELS.get(s, s) for s in views.best_strategy(table, column))


def naive(times: pd.Series) -> pd.Series:
    """Drop the time zone mark of UTC times, so that a chart shows UTC and not the time of the browser."""
    return pd.to_datetime(times).dt.tz_localize(None)


def chart(fig: go.Figure, height: int, key: str, right: int = 8) -> None:
    """Give a time chart the look of the page and put it on the page: no background, thin lines, quiet small text.

    `right` is the room at the right of the chart, for a name at the end of a line.
    """
    fig.update_layout(
        template="none", height=height, paper_bgcolor=CLEAR, plot_bgcolor=CLEAR, showlegend=False,
        font={"family": FONT, "size": 12, "color": INK_SOFT}, margin={"l": 8, "r": right, "t": 22, "b": 8},
        hoverlabel={"bgcolor": SURFACE, "bordercolor": AXIS, "font": {"family": FONT, "size": 12, "color": INK}})
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "automargin": True, "ticks": "",
            "tickfont": {"color": INK_SOFT, "size": 11}, "title_font": {"color": INK_SOFT, "size": 12}, "title_standoff": 8}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    # The titles of the small charts inside one figure: quiet text at the top left of each of them.
    fig.update_annotations(selector={"xref": "paper", "yanchor": "bottom", "showarrow": False}, x=0, xanchor="left",
                           font={"family": FONT, "size": 12, "color": INK_SOFT})
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


# --- Screen: Live -------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_batching(path: str, changed: float) -> dict:
    """Read batching.json (src/batch_model.py)."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


job_queue_view = st.components.v2.component("job_queue", **job_queue.page_parts())


@st.cache_data(show_spinner=False)
def queue_film(changed: tuple, mode: str, batching_path: str | None, batching_changed: float, _data: dict) -> dict | None:
    """Return the data of the live job queue. It is made one time for each set of files and each look of the page.

    `batching_path` is batching.json of the batch model (or None): with it, the film has a button for batching.
    """
    colours = {"home": style.COLOURS[mode]["blue"], "moved": style.COLOURS[mode]["orange"], "batch": style.COLOURS[mode]["violet"]}
    batching = read_batching(batching_path, batching_changed) if batching_path else None
    return job_queue.queue_data(_data["jobs"], _data["placements"], _data["fleet"], _data["sites"], _data["slots"],
                                _data["results"], colours, batching)


def live_screen(data: dict) -> None:
    """The week as a film: the jobs arrive, the router plans them, and the cards of each site run them."""
    batching = contracts.batching_file()
    film = queue_film(data["changed"], MODE, str(batching) if batching else None, batching.stat().st_mtime if batching else 0.0, data)
    if film is None:
        st.info(f"The job table, the placement table and the fleet do not fit together, so there is no film. {BUILD_HINT}")
        return
    job_queue_view(data=film, key="job_queue")


# --- Screen: Savings ----------------------------------------------------------------------------------
def strategy_bars(table: pd.DataFrame, column: str) -> str:
    """One bar for each strategy. Our router is blue."""
    return style.bars([{"label": STRATEGY_LABELS.get(s, s), "strong": s == "ours", "text": f"{table.at[s, column]:,.0f}",
                        "parts": [(table.at[s, column], BLUE if s == "ours" else NEUTRAL, "")]} for s in table.index])


def cost_bars(table: pd.DataFrame) -> str:
    """One stacked bar for each strategy: its cost, split into the four parts."""
    return style.bars([{"label": STRATEGY_LABELS.get(s, s), "strong": s == "ours", "text": f"{table.at[s, 'total_eur']:,.0f}",
                        "parts": [(table.at[s, column], PART_COLOUR[part], f"{part}: {table.at[s, column]:,.0f} EUR")
                                  for column, part in COST_PARTS.items()]} for s in table.index])


def savings_screen(data: dict) -> None:
    """The headline numbers, and the four strategies side by side."""
    results = data["results"]
    steps = results.get("carbon_price_steps") or [
        {"carbon_price_eur_t": results.get("params", {}).get("carbon_price_eur_t", float("nan")), "summary": results["summary"]}]
    with bar():
        names = {number: f"{step['carbon_price_eur_t']:,.0f} EUR/t" for number, step in enumerate(steps)}
        step = steps[choose("Carbon price", list(names), "carbon_step", names)]
        readout("Carbon price", f"{step['carbon_price_eur_t']:,.2f}", "EUR/t")
    table = views.summary_table(step["summary"])
    ours, base = table.loc["ours"], table.loc["operational"]
    saved = views.savings(table)
    scale = results.get("scale")
    scaled = views.scaled_savings(saved, scale)

    put(style.quiet("Our router against the operational baseline: every job runs at once, at its own site. "
                    "Real jobs, prices and grid carbon. Assumed: the fleet, the home sites, the deadlines, the wear and the cost of a move."))
    items = [
        {"label": "Cost saved in the week", "value": f"{saved['eur_saved']:,.0f}", "unit": "EUR",
         **against_baseline(saved["eur_saved_share"])},
        {"label": "CO2 avoided (electricity)", "value": f"{saved['co2_kg_avoided']:,.0f}", "unit": "kg CO2e",
         **against_baseline(saved["co2_avoided_share"])},
    ]
    if scaled:  # results.json of an older run does not have the key "scale"
        items.append({"label": "Saved at the size of the real cluster", "value": f"{scaled['eur_saved']:,.0f}", "unit": "EUR",
                      "note": f"x {scale['factor']:.1f} = {scale['real_cluster_gpus']:,} GPUs · "
                              f"{views.fmt_co2_large(scaled['co2_kg_avoided'])} · estimate"})
    items.append({"label": "Missed the deadline rule", "value": f"{ours['fallbacks']:,.0f}", "unit": "jobs",
                  "note": f"baseline: {base['fallbacks']:,.0f} jobs"})
    put(style.tiles(items))

    rail = style.rail(
        style.heading("Our router"),
        style.big(f"{ours.get('moved', 0):,.0f}", "jobs moved to another site"),
        style.states([("Jobs", f"{ours.get('jobs', results.get('jobs', 0)):,.0f}"), ("Not placed", f"{ours.get('not_placed', 0):,.0f}"),
                      ("Energy", f"{ours['energy_kwh']:,.0f} kWh"), ("CO2", f"{ours['co2_kg']:,.0f} kg")]),
        style.heading("Its cost", "EUR"),
        style.cards([(part, f"{ours[column]:,.0f}", PART_COLOUR[part]) for column, part in COST_PARTS.items()]),
        style.quiet(f"Total {ours['total_eur']:,.0f} EUR"))
    board = style.board([
        style.panel(style.head("Cost of the week", "EUR", lowest(table, "total_eur")), cost_bars(table)),
        style.panel(style.head("CO2 from electricity", "kg CO2e", lowest(table, "co2_kg")), strategy_bars(table, "co2_kg")),
        style.panel(style.head("Energy", "kWh", lowest(table, "energy_kwh")), strategy_bars(table, "energy_kwh")),
        style.panel(style.head("Missed the deadline rule", "jobs", lowest(table, "fallbacks")), strategy_bars(table, "fallbacks")),
    ])
    put(style.main(rail, board))
    put(style.legend(PART_COLOUR))
    put(style.quiet("A job misses the deadline rule when no free card can finish it in time. "
                    "The baseline queues each job at home, first come, first served. The schedule is made again for each carbon price."))


# --- Screen: Batching ---------------------------------------------------------------------------------
# The names of the policies of src/scheduler.py and src/batch_model.py, as the page shows them.
BATCH_POLICY_LABELS = {
    "At once, no batches": "At once, one by one (baseline)",
    "Best hour, no batches": "Best hour, one by one",
    "Best hour, largest batch": "Best hour, always the largest batch",
    "Best hour, cheapest batch (ours)": "Best hour, cheapest batch (simple rule)",
    "Best hour, the model picks the batch": "Best hour, the model picks the batch",
    "The same with a perfect forecast": "Simple rule with a perfect forecast",
}
BATCH_FACT_LABELS = {"slack": "hours the most urgent job can wait", "to_plan": "small jobs to place now",
                     "arrivals_4h": "small jobs expected in 4 hours", "free_share": "share of GPUs that are free",
                     "cheap_now": "this hour against the next 24", "hours_known": "hours of published prices",
                     "hour": "hour of the day", "weekday": "day of the week"}
BATCH_HINT = "Run `python -m src.batch_model` (about 20 minutes, needs data/grid.parquet and data/forecast.parquet)."


def batch_fact_label(fact: str) -> str:
    """Say in words what one input of the batch model is: 'cost_4' gives 'cost of a batch of 4'."""
    name, _, size = fact.partition("_")
    if size.isdigit() and name in ("cost", "wait", "extra"):
        return {"cost": f"cost of a batch of {size}", "wait": f"wait for a batch of {size}",
                "extra": f"start-up share, batch of {size}"}[name]
    return BATCH_FACT_LABELS.get(fact, fact)


def batch_bars(policies: dict, column: str, colours: dict, scale: float = 1.0, digits: int = 0) -> str:
    """One bar for each policy. Our rule and the model have their own colour, the others are grey."""
    return style.bars([{"label": BATCH_POLICY_LABELS.get(name, name), "strong": name in colours,
                        "text": f"{row[column] * scale:,.{digits}f}",
                        "parts": [(row[column] * scale, colours.get(name, NEUTRAL), "")]}
                       for name, row in policies.items() if row.get(column) is not None])


def lowest_policy(policies: dict, column: str) -> str:
    """Say which policy has the lowest value in a column."""
    name = min((name for name in policies if policies[name].get(column) is not None), key=lambda name: policies[name][column])
    return "lowest: " + BATCH_POLICY_LABELS.get(name, name)


def batching_screen(data: dict) -> None:
    """The second model: how many small jobs to start together, and when. Its own test, apart from the router."""
    path = contracts.batching_file()
    if path is None:
        with bar():
            readout("Batching", "no result yet")
        put(style.quiet(f"The batch scheduler has no result file yet. {BATCH_HINT}"))
        return
    found = read_batching(str(path), path.stat().st_mtime)
    policies = found["policies"]
    base, rule = policies[found["baseline"]], policies[found["rule"]]
    model, bound = policies.get(found["model"]), policies.get(found["hindsight"])
    colours = {found["model"]: BLUE, found["rule"]: VIOLET}
    test, days = found["test"], found["test"]["days"]

    with bar():
        readout("Carbon price", f"{found['carbon_eur_per_kg'] * 1000:,.0f}", "EUR/t")
    if found.get("grid_is_mock"):
        st.error("WARNING: the batching result was made from MOCK grid data. Its numbers are not real.")

    put(style.quiet(f"A second model, tested apart from the router: it groups small GPU jobs into batches of 1, 2, 4 or 8, and picks "
                    f"the site and the hour. Real prices and grid carbon in {', '.join(found['zones'])}, {days} test days that the "
                    "model never saw. Assumed: the jobs, the servers, their power and the start-up energy. The jobs and the "
                    "baseline are not the router's, so do not add this saving to the router's saving."))
    # The headline is the model. A result file of a run without the model shows the simple rule instead.
    lead_name = found["model"] if model is not None else found["rule"]
    lead = policies[lead_name]
    lead_label = "the batch model" if model is not None else "the batch rule"
    saved_share = 1 - lead["total_eur"] / base["total_eur"]
    items = [
        {"label": f"Saved by {lead_label}", "value": f"{base['total_eur'] - lead['total_eur']:,.0f}",
         "unit": f"EUR in {days} days", **against_baseline(saved_share)},
        {"label": "CO2 from electricity", "value": f"{lead['co2_kg'] / 1000:,.1f}", "unit": "t CO2e",
         **against_baseline(1 - lead["co2_kg"] / base["co2_kg"])},
    ]
    if model is not None:
        change = views.pct_change(model["total_eur"], rule["total_eur"])
        chance = " · a gap this small can be chance" if abs(change) < 0.5 else ""
        items.append({"label": "The model against the simple rule", "value": f"{change:+.2f}", "unit": "%",
                      "note": ("cheaper than the rule" if change < 0 else "not cheaper than the rule") + chance,
                      "tone": "good" if change < 0 else ""})
    if bound is not None:
        bound_share = 1 - bound["total_eur"] / base["total_eur"]
        items.append({"label": "The rule with a perfect forecast", "value": f"{bound_share * 100:.1f}", "unit": "% saved",
                      "note": f"the most a better forecast adds: {(bound_share - saved_share) * 100:.1f} points"})
    put(style.tiles(items))

    agree = found.get("agreement", {})
    sizes = found["batch_sizes"].get(lead_name, {})
    rail_parts = [
        style.heading("The test"),
        style.big(f"{found['jobs']:,}", f"invented jobs in {days} days"),
        style.states([("From", test["first"][:10]), ("To", test["last"][:10]), ("Sites", f"{len(found['zones'])}"),
                      ("Servers", f"{found['servers']:,} x {found['gpus_per_server']} GPUs"),
                      ("Late jobs", f"{lead['late']:,.0f}"), ("Not accepted", f"{lead['not_accepted']:,.0f}")]),
        style.heading("The batches", "of " + lead_label.removeprefix("the ")),
        style.states([("Small jobs in a batch", f"{lead['mean_batch']:.1f} on average"), ("Mean wait", f"{lead['mean_wait_h']:.1f} h"),
                      ("Starts", f"{lead['units']:,.0f}"), ("Baseline starts", f"{base['units']:,.0f}")]),
    ]
    if agree:
        rail_parts += [style.heading("The model", "LightGBM"),
                       style.states([("Trained on", f"{found['train']['days']} earlier days"), ("Decisions tested", f"{agree['decisions']:,.0f}"),
                                     ("Same size as the planner", f"model {agree['model_pct']:.1f} %"), ("", f"rule {agree['rule_pct']:.1f} %")])]
    panels = [
        style.panel(style.head(f"Cost of the {days} days", "EUR", lowest_policy(policies, "total_eur")), batch_bars(policies, "total_eur", colours)),
        style.panel(style.head("CO2 from electricity", "t CO2e", lowest_policy(policies, "co2_kg")),
                    batch_bars(policies, "co2_kg", colours, scale=1 / 1000, digits=1)),
        style.panel(style.head("Wait before the start", "hours, mean"), batch_bars(policies, "mean_wait_h", colours, digits=1)),
        style.panel(style.head(f"Small jobs by batch size, {lead_label.removeprefix('the ')}", "% of the small jobs"),
                    style.bars([{"label": f"batch of {size}", "text": f"{share:.0f} %", "parts": [(share, colours[lead_name], "")]}
                                for size, share in sizes.items() if share is not None])),
    ]
    if found.get("importance"):
        panels.append(style.panel(style.head("What the model looks at most", "% of its gain"),
                                  style.bars([{"label": batch_fact_label(fact), "text": f"{share:.0f} %", "parts": [(share, BLUE, "")]}
                                              for fact, share in found["importance"].items() if share is not None]), wide=True))
    put(style.main(style.rail(*rail_parts), style.board(panels)))
    put(style.legend({"The model": BLUE, "The simple rule": VIOLET, "Other policies": NEUTRAL}))
    put(style.quiet("Baseline: each job starts at once, alone. A batch pays the start-up of the server one time for all its jobs. "
                    "The model learns from a planner that knows the real future, and picks one batch size at each decision. "
                    "No policy may break a deadline: the hard rules stay in the scheduler. "
                    f"Made {found['made_at'][:16].replace('T', ' ')} UTC by `python -m src.batch_model`."))


# --- Screen: Checks -----------------------------------------------------------------------------------
MEASURES = {"Cost": ("total_eur", "EUR"), "CO2": ("co2_kg", "kg CO2e")}


def change_row(label: str, ours: dict, base: dict, column: str, more: str = "", strong: bool = False) -> dict:
    """Return one bar row: the change of our router against the baseline in percent. Less is blue, more is red."""
    change = views.pct_change(ours[column], base[column])
    return {"label": label, "strong": strong, "text": f"{change:+.1f} %", "more": more,
            "parts": [(abs(change), BLUE if change <= 0 else BAD, "")]}


def range_text(changes: list) -> str:
    """Write the lowest and the highest change in percent: '-27.0 to -24.3'."""
    return f"{min(changes):+.1f} to {max(changes):+.1f}"


def changes_of(steps: list, column: str) -> list:
    """Return the change of our router against the baseline in percent, for each step that has both."""
    return [views.pct_change(step["summary"]["ours"][column], step["summary"]["operational"][column])
            for step in steps or [] if {"ours", "operational"} <= set(step.get("summary", {}))]


def checks_screen(data: dict) -> None:
    """How the saving moves when one assumption changes."""
    results = data["results"]
    summary = results["summary"]
    city = data["sites"].set_index("site")["city"].to_dict()
    with bar():
        measure = choose("Measure", list(MEASURES), "check_measure")
        change = views.pct_change(summary["ours"][MEASURES[measure][0]], summary["operational"][MEASURES[measure][0]])
        readout(f"{measure} of our router", f"{change:+.1f} %", "against the baseline")
    column, unit = MEASURES[measure]
    other = "CO2" if measure == "Cost" else "Cost"
    other_column = MEASURES[other][0]

    def step_rows(steps: list, label, more) -> list:
        """One bar row for each step that has our router and the baseline."""
        return [change_row(label(step), step["summary"]["ours"], step["summary"]["operational"], column, more(step))
                for step in steps or [] if {"ours", "operational"} <= set(step.get("summary", {}))]

    put(style.quiet("Each row is a new schedule with one thing changed. The bar is the change of our router against the baseline. "
                    "Assumed: the deadlines, the home sites, the wear model and the cost of a move."))

    items = []
    waiting = results.get("waiting") or {}
    if {"ours", "operational"} <= set(waiting):
        items.append({"label": "Median wait of a job that can wait", "value": f"{waiting['ours']['median_flexible_h']:.1f}", "unit": "h",
                      "note": f"baseline {waiting['operational']['median_flexible_h']:.1f} h · "
                              f"{waiting['ours']['share_over_12h'] * 100:.0f} % of all jobs wait over 12 h"})
    draws = changes_of(results.get("seed_steps"), column)
    if draws:
        items.append({"label": f"{measure} over {len(draws)} draws of the job classes", "value": range_text(draws), "unit": "%",
                      "note": f"{other} {range_text(changes_of(results['seed_steps'], other_column))} %"})
    homes = changes_of(results.get("home_steps"), column)
    if homes:
        items.append({"label": f"{measure} over {len(homes)} places of the large owners", "value": range_text(homes), "unit": "%",
                      "note": f"{other} {range_text(changes_of(results['home_steps'], other_column))} %"})
    hindsight = results.get("ours_with_hindsight")
    if hindsight:
        less = -views.pct_change(hindsight[column], summary["ours"][column])
        items.append({"label": "With perfect knowledge of the prices", "value": f"{hindsight[column]:,.0f}", "unit": unit,
                      "note": f"{abs(less):.1f} % {'less' if less >= 0 else 'more'} than our router"})
    if items:
        put(style.tiles(items))

    panels = []
    levers = results.get("levers")
    if levers:
        rows = [("Baseline", summary["operational"]), *[(lever.get("name", "One lever"), lever["summary"]) for lever in levers],
                (views.OURS_ROW, summary["ours"])]
        panels.append(style.panel(
            style.head("What each part of the router does", "", "our router with one part turned off in each middle row"),
            style.bars([change_row(name, row, summary["operational"], column,
                                   f"{row[column]:,.0f} {unit} · {row['fallbacks']:,.0f} late", name == views.OURS_ROW)
                        for name, row in rows]), wide=True))
    rows = step_rows(results.get("carbon_price_steps"), lambda step: f"{step['carbon_price_eur_t']:,.0f} EUR/t",
                     lambda step: f"{step['summary']['ours'][column]:,.0f} {unit}")
    if rows:
        panels.append(style.panel(style.head("If the carbon price is higher", "", "EU ETS price x 1, 2, 4"), style.bars(rows)))
    rows = step_rows(results.get("wear_steps"), lambda step: step.get("name", ""),
                     lambda step: f"wear {step['summary']['ours']['wear_eur']:,.0f} EUR")
    if rows:
        panels.append(style.panel(style.head("If wear is larger", "", "only the scale of the failure curve changes"), style.bars(rows)))
    rows = step_rows(results.get("move_cost_steps"), lambda step: f"{step['move_eur']:.2f} EUR for each move",
                     lambda step: f"{step['summary']['ours'].get('moved', 0):,.0f} moved")
    if rows:
        placeholder = results.get("params", {}).get("move_eur", float("nan"))
        panels.append(style.panel(style.head("If a move costs more", "", f"{placeholder:g} EUR is a placeholder, no source"),
                                  style.bars(rows)))
    rows = step_rows(results.get("seed_steps"), lambda step: f"Draw {step.get('seed', 0)}",
                     lambda step: (f"{step['summary']['ours']['fallbacks']:,.0f} late · "
                                   f"baseline {step['summary']['operational']['fallbacks']:,.0f}"))
    if rows:
        panels.append(style.panel(style.head("Random draw of the job classes", "", "the trace has no job class"), style.bars(rows)))
    shown = results.get("home_shown")
    rows = [change_row(f"{step.get('first_site', number) + 1} · {city.get(step.get('busiest_home_site'), step.get('busiest_home_site', ''))}",
                       step["summary"]["ours"], step["summary"]["operational"], column,
                       "on this page" if number == shown else "", number == shown)
            for number, step in enumerate(results.get("home_steps") or []) if {"ours", "operational"} <= set(step.get("summary", {}))]
    if rows:
        panels.append(style.panel(style.head("Where the two large owners sit", "", "each row names the busiest owner site"),
                                  style.bars(rows)))
    if waiting:
        rows = [{"label": STRATEGY_LABELS.get(s, s), "strong": s == "ours", "text": f"{waiting[s]['median_flexible_h']:.1f} h",
                 "more": f"{waiting[s]['share_over_12h'] * 100:.0f} % wait over 12 h",
                 "parts": [(waiting[s]["median_flexible_h"], BLUE if s == "ours" else NEUTRAL, "")]}
                for s in STRATEGIES if s in waiting]
        panels.append(style.panel(style.head("Median wait of a job that can wait", "hours", "the price of the saving is waiting"),
                                  style.bars(rows)))
    if panels:
        put(style.board(panels))
    else:
        put(style.quiet("This result file has no checks. " + BUILD_HINT))
    put(style.legend({"Less than the baseline": BLUE, "More than the baseline": BAD}))
    put(style.quiet("Late = jobs that missed the deadline rule. A job that waits inside its deadline pays nothing for the wait."))


# --- Screen: Fleet ------------------------------------------------------------------------------------
def fleet_screen(data: dict) -> None:
    """The cards of each site, how a strategy uses them, and the new GPUs that are not bought."""
    results, fleet, sites = data["results"], data["fleet"], data["sites"]
    capacity, scale = results.get("capacity", {}), results.get("scale") or {}
    spec = data["specs"].set_index("card_type")
    with bar():
        strategy = choose("Strategy", [s for s in STRATEGIES if s in results["summary"]], "fleet_strategy", STRATEGY_LABELS)
        if strategy in results.get("busy_share", {}):
            readout("Cards are busy", f"{results['busy_share'][strategy] * 100:.0f} %", "of the week")
    use = site_use(strategy, data["changed"], data)
    same_cards = views.cards_at_each_site(fleet)
    n_sites = fleet["site"].nunique()

    put(style.quiet(("Every site has the same cards. " if same_cards else "")
                    + "The share of each group of cards follows the real cluster of the job trace. "
                    "Assumed: the fleet, the sites, and the home site, the class and the deadline of each job."))
    items = [{"label": "GPUs in our fleet (assumed)", "value": f"{len(fleet):,}",
              "note": f"{n_sites} sites x {len(fleet) // n_sites} cards" if same_cards else f"{n_sites} sites"}]
    if "real_cluster_gpus" in scale:
        items.append({"label": "GPUs in the real cluster of the jobs", "value": f"{scale['real_cluster_gpus']:,}",
                      "note": f"x {scale['factor']:.1f} our fleet · the scale of the estimate" if "factor" in scale else ""})
    if "gpus_not_bought_pooling_only" in capacity:  # the careful number: the owners may also wait
        items.append({"label": "New GPUs not bought (pooling)", "value": f"{capacity['gpus_not_bought_pooling_only']:,}",
                      "note": f"{capacity['gpus_not_bought']:,} if the owners run every job at once"})
        made = capacity.get("embodied_kg_avoided_pooling_only")
    elif "gpus_not_bought" in capacity:
        items.append({"label": "New GPUs not bought", "value": f"{capacity['gpus_not_bought']:,}",
                      "note": f"alone {capacity.get('gpus_alone', 0):,} · pooled {capacity.get('gpus_pooled', 0):,}"})
        made = capacity.get("embodied_kg_avoided")
    else:
        made = None
    if made is not None:
        items.append({"label": "Manufacturing CO2 of those GPUs", **value_and_unit(views.fmt_co2_large(made)),
                      "note": f"one time · {spec.at[REFERENCE_CARD, 'embodied_kg']:,.0f} kg CO2e for one {REFERENCE_CARD}"})
    put(style.tiles(items))

    # The rail: the cards of one site. It is also the legend of the squares.
    counts = fleet.groupby("card_type", sort=False).size()
    shared = n_sites if same_cards else 1  # with the same cards at every site the rail shows the cards of one site
    rail_states = [("Sites", f"{n_sites:,}"), ("GPUs", f"{len(fleet):,}")]
    if "work_share_of_fleet_capacity" in results:
        rail_states.append(("Work / capacity", f"{results['work_share_of_fleet_capacity'] * 100:.0f} %"))
    rail = style.rail(
        style.heading("Each site" if same_cards else "All sites"),
        style.big(f"{len(fleet) // shared:,}", "cards, the same at every site" if same_cards else "cards"),
        style.states(rail_states),
        style.heading("Card types", "cards"),
        style.cards([(card_type, f"{count // shared:,}", CARD_TYPE_COLOUR.get(card_type, NEUTRAL)) for card_type, count in counts.items()]))

    # The board: one panel for each site, then three panels for the whole fleet.
    home_need = results.get("work_share_of_site_capacity", {})
    alone, alone_wait = capacity.get("gpus_alone_by_site", {}), capacity.get("gpus_alone_shifting_by_site", {})
    card_types = {site: cards.tolist() for site, cards in fleet.groupby("site", sort=False)["card_type"]}
    panels = []
    for site in sites.itertuples():
        notes = []
        if site.site in home_need:
            notes.append(f"its own jobs need {home_need[site.site] * 100:.0f} % of its cards")
        if site.site in alone:
            notes.append(f"alone it buys {alone[site.site]:,} GPUs")
        if site.site in alone_wait:
            notes.append(f"{alone_wait[site.site]:,} if its jobs may wait")
        row = use.loc[site.site] if site.site in use.index else None
        panels.append(style.panel(
            style.head(site.city, site.zone, f"{row['jobs']:,.0f} jobs · {row['moved_in']:,.0f} moved in" if row is not None else "",
                       load=row["busy"] if row is not None else None),
            style.squares(card_types.get(site.site, []), CARD_TYPE_COLOUR, NEUTRAL),
            style.quiet(" · ".join(notes))))
    if "gpus_alone" in capacity:
        rows = [("Alone, every job runs at once", "gpus_alone", False), ("Alone, jobs may wait inside their deadline", "gpus_alone_shifting", False),
                ("Pooled by our router", "gpus_pooled", True)]
        panels.append(style.panel(
            style.head("New GPUs to buy", REFERENCE_CARD, f"{len(alone) or n_sites} owners, each at its own peak"),
            style.bars([{"label": label, "strong": strong, "text": f"{capacity[key]:,}",
                         "parts": [(capacity[key], BLUE if strong else NEUTRAL, "")]} for label, key, strong in rows if key in capacity])))
    work = results.get("work_h100_gpu_hours_by_card_type")
    if work:
        share = views.work_share(work)
        order = [c for c in CARD_TYPE_COLOUR if c in share.index] + [c for c in share.index if c not in CARD_TYPE_COLOUR]
        busy = results.get("busy_share", {})
        panels.append(style.panel(
            style.head("Work by card type", "% of the work", "work in H100-equivalent GPU-hours"),
            style.bars([{"label": STRATEGY_LABELS.get(s, s), "strong": s == strategy,
                         "text": f"busy {busy[s] * 100:.0f} %" if s in busy else "",
                         "parts": [(share.at[c, s] * 100, CARD_TYPE_COLOUR.get(c, NEUTRAL), f"{c}: {share.at[c, s] * 100:.1f} % of the work")
                                   for c in order]} for s in STRATEGIES if s in share.columns])))
    mix = views.mix_table(mix_shares(), CARD_GROUP, TRACE_GROUP).set_index("group").rename_axis("Group of cards").rename(columns={
        "cards_in_real_cluster": "Cards in the real cluster (2020)", "cards_of_today": "Cards of today in our fleet",
        "real_cluster_pct": "Real cluster (%)", "our_site_pct": "Each of our sites (%)"})
    panels.append(style.panel(
        style.head("Our mix against the real cluster", "", "real: the shares of the cluster. Assumed: the groups and the cards of today"),
        style.table(mix, {"Real cluster (%)": "{:.1f}", "Each of our sites (%)": "{:.1f}"}), wide=True))
    put(style.main(rail, style.board(panels)))
    put(style.legend({card_type: CARD_TYPE_COLOUR.get(card_type, NEUTRAL) for card_type in counts.index}
                     | {f"meter: card-hours of the week that are busy ({STRATEGY_LABELS.get(strategy, strategy)})": INK}))
    put(style.quiet("The GPUs to buy come from short bursts of jobs. They depend strongly on the assumed home sites and deadlines. "
                    "Read them as an illustration, not as a forecast. The scheduler does not optimise them."))


# --- Screen: Timeline ---------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def timeline_bars(strategy: str, site: str, changed: tuple, _data: dict) -> pd.DataFrame:
    """Return the bars of one strategy and site (one row for each job and card)."""
    return views.card_bars(_data["placements"], _data["jobs"], strategy, site)


def timeline_figure(bars: pd.DataFrame, cards: pd.DataFrame, zone_slots: pd.DataFrame, signal_title: str, signal: str,
                    colours: dict, group: pd.Series, last: pd.Timestamp) -> go.Figure:
    """One row for each card with its jobs as bars, and the price (or the carbon intensity) of the zone above it."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.2, 0.8],
                        subplot_titles=[signal_title, "Jobs on each card"])
    fig.add_trace(go.Scatter(
        x=naive(zone_slots["ts"]), y=zone_slots[signal], mode="lines", line={"color": INK_SOFT, "width": 1.5, "shape": "hv"},
        hovertemplate="%{x|%a %d %b %H:%M}: %{y:,.1f}<extra></extra>"), row=1, col=1)
    row_of_card = dict(zip(cards["card"], range(len(cards)), strict=True))
    for name, colour in colours.items():
        part = bars[group == name]
        if part.empty:
            continue
        fig.add_trace(go.Bar(
            base=naive(part["start_ts"]), x=(part["end_ts"] - part["start_ts"]) / pd.Timedelta(milliseconds=1),
            y=part["card"].map(row_of_card), orientation="h", width=0.72, marker={"color": colour, "line": {"width": 0}},
            customdata=part[["job", "job_class", "home_site", "card"]].fillna("unknown").assign(
                start=naive(part["start_ts"]).dt.strftime("%a %d %b %H:%M"), end=naive(part["end_ts"]).dt.strftime("%a %d %b %H:%M")),
            hovertemplate=("Job %{customdata[0]}<br>%{customdata[1]}, home %{customdata[2]}<br>"
                           "%{customdata[4]} to %{customdata[5]} UTC<extra>%{customdata[3]}</extra>")), row=2, col=1)
    # The names at the left: one for each group of cards of the same type, in the middle of the group.
    first_row, middles, names = 0, [], []
    for card_type, count in job_queue.card_groups(cards["card_type"]):
        middles.append(first_row + (count - 1) / 2)
        names.append(f"{count} {card_type}")
        first_row += count
        if first_row < len(cards):
            fig.add_hline(y=first_row - 0.5, line={"color": GRID, "width": 1}, row=2, col=1)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(type="date", range=[DEMO_START.tz_localize(None), last.tz_localize(None)], tickformat="%a %d %b",
                     dtick=24 * 3600 * 1000)
    fig.update_yaxes(range=[len(cards) - 0.5, -0.5], tickvals=middles, ticktext=names, showgrid=False, row=2, col=1)
    fig.update_yaxes(rangemode="tozero", nticks=4, row=1, col=1)
    return fig


def timeline_screen(data: dict) -> None:
    """One row for each card of one site, jobs as bars, with the price of the zone on the same time axis."""
    sites, slots = data["sites"].set_index("site"), data["slots"]
    signals = {"spot_eur_mwh": ("Price", "Day-ahead price in {zone} (EUR/MWh), real"),
               "ci_g_kwh": ("Carbon", "Carbon intensity in {zone} (g CO2e/kWh), real")}
    with bar():
        strategy = choose("Strategy", [s for s in STRATEGIES if s in data["results"]["summary"]], "tl_strategy", STRATEGY_LABELS)
        site = choose("Site", sites.index.tolist(), "tl_site", sites["city"].to_dict())
        colour_by = choose("Colour of the bars", ["origin", "job_class"], "tl_colour", {"origin": "Home or moved", "job_class": "Job class"})
        signal = choose("Line above the bars", list(signals), "tl_signal", {key: name for key, (name, _) in signals.items()})
        readout(sites.at[site, "city"], sites.at[site, "zone"])
    zone = sites.at[site, "zone"]
    cards = data["fleet"][data["fleet"]["site"] == site]
    bars = timeline_bars(strategy, site, data["changed"], data)
    last = max(DEMO_END, bars["end_ts"].max().ceil("D")) if len(bars) else DEMO_END
    zone_slots = slots[(slots["zone"] == zone) & (slots["ts"] >= DEMO_START) & (slots["ts"] < last)].sort_values("ts")
    week = zone_slots[zone_slots["ts"] < DEMO_END]
    use = site_use(strategy, data["changed"], data)

    put(style.quiet("One row for each card. One bar for each job on a card. Times are UTC. A job that waits can run after the week. "
                    f"Assumed: the cards of this site, the home site and the class of each job, and a fee of "
                    f"{sites.at[site, 'adder_eur_mwh']:.0f} EUR/MWh on top of the price."))
    items = [
        {"label": "Jobs on these cards", "value": f"{bars['job'].nunique():,}", "note": f"{len(cards):,} cards"},
        {"label": "Moved here from another site", "value": f"{bars.loc[bars['origin'] != 'Job of this site', 'job'].nunique():,}", "unit": "jobs"},
        {"label": "Cards are busy", "value": f"{use.at[site, 'busy'] * 100:.0f}" if site in use.index else "-", "unit": "% of the week"},
    ]
    if len(week):
        items.append({"label": f"Day-ahead price in {zone} (real)", "value": f"{week['spot_eur_mwh'].mean():,.1f}", "unit": "EUR/MWh",
                      "note": f"mean of the week · carbon {week['ci_g_kwh'].mean():,.0f} g CO2e/kWh"})
    put(style.tiles(items))

    if colour_by == "origin":
        colours, group = ORIGIN_COLOUR, bars["origin"]
    else:
        colours = {CLASS_LABELS[c]: colour for c, colour in CLASS_COLOUR.items()} | {"unknown": NEUTRAL}
        group = bars["job_class"].map(CLASS_LABELS).fillna("unknown")
    figure = timeline_figure(bars, cards, zone_slots, signals[signal][1].format(zone=zone), signal, colours, group, last)
    chart(figure, 230 + 12 * len(cards), "timeline")
    put(style.legend({name: colour for name, colour in colours.items() if (group == name).any()}))


# --- Screen: Replay -----------------------------------------------------------------------------------
WORK_STEPS = [0.5, 1.0, 2.0, 4.0, 8.0]  # the sizes of the job that the screen offers, in H100-hours


def card_hours(specs: pd.DataFrame, card_type: str, work_h100_h: float, job_class: str) -> float:
    """Hours that a card type needs for the work."""
    return work_h100_h / float(specs.set_index("card_type").at[card_type, SPEED_COLUMN[job_class]])


@st.cache_data(show_spinner="Replaying the day on both cards ...")
def replay_day(old: tuple, new: tuple, day: str, work_h100_h: float, job_class: str, params: Params,
               changed: tuple, _data: dict) -> pd.DataFrame:
    """Return the cross-zone replay of one day: the cost of the same work on two cards for each start slot."""
    sites, specs, slots = _data["sites"], _data["specs"], _data["slots"]
    first = pd.Timestamp(day, tz="UTC")
    last = first + pd.Timedelta(days=1) - SLOT
    # Give the cost function only the slots that it can need. This makes it much faster.
    longest = max(card_hours(specs, card_type, work_h100_h, job_class) for _, card_type in (old, new))
    zones = sites.loc[sites["site"].isin([old[0], new[0]]), "zone"]
    needed = slots[slots["zone"].isin(zones) & (slots["ts"] >= first) & (slots["ts"] <= last + pd.Timedelta(hours=longest) + SLOT)]
    return cross_zone_replay(old, new, first, last, _data["fleet"], sites, specs, needed, params, work_h100_h, job_class)


def default_replay_day(days: list, old: tuple, new: tuple, work_h100_h: float, job_class: str, params: Params, data: dict):
    """Return the first of the days on which the cheaper card changes. If there is no such day, return the first day."""
    for day in days:
        replay = replay_day(old, new, f"{day:%Y-%m-%d}", work_h100_h, job_class, params, data["changed"], data)
        if views.winner_changes(replay, SLOT) >= 1:
            return day
    return days[0]


def replay_figure(replay: pd.DataFrame, zone_slots: pd.DataFrame, names: dict, zones: dict, chosen: pd.Timestamp) -> go.Figure:
    """Three rows on one time axis: the total cost on each card, the cheaper card, the prices of the two zones."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.5, 0.08, 0.42],
                        subplot_titles=["Total cost of the job if it starts at this time (EUR)", "The cheaper card",
                                        "Day-ahead price of the two zones (EUR/MWh), real"])
    for option, colour in OPTION_COLOUR.items():
        rows = replay[replay["option"] == option]
        fig.add_trace(go.Scatter(
            x=naive(rows["ts"]), y=rows["total_eur"], mode="lines", line={"color": colour, "width": 2},
            hovertemplate="%{y:.3f} EUR<extra>" + names[option] + "</extra>"), row=1, col=1)
        price = zone_slots[zone_slots["zone"] == zones[option]]
        fig.add_trace(go.Scatter(
            x=naive(price["ts"]), y=price["spot_eur_mwh"], mode="lines", line={"color": colour, "width": 2, "shape": "hv"},
            hovertemplate="%{y:,.1f} EUR/MWh<extra>" + zones[option] + "</extra>"), row=3, col=1)
        other = zone_slots[zone_slots["zone"] != zones[option]]["spot_eur_mwh"]
        higher = other.empty or price["spot_eur_mwh"].iloc[-1] >= other.iloc[-1]
        fig.add_annotation(x=naive(price["ts"]).iloc[-1], y=price["spot_eur_mwh"].iloc[-1], text=zones[option], font={"color": INK_SOFT},
                           showarrow=False, xanchor="left", xshift=6, yanchor="bottom" if higher else "top", row=3, col=1)
    for run in views.winner_runs(replay, SLOT).itertuples():
        start, end = run.start.tz_localize(None), run.end.tz_localize(None)
        fig.add_trace(go.Bar(
            base=[start], x=[(end - start) / pd.Timedelta(milliseconds=1)], y=["cheaper"], orientation="h",
            marker={"color": OPTION_COLOUR[run.winner], "line": {"color": SURFACE, "width": 2}},
            text="old" if run.winner == "old card" else "new", textposition="inside", insidetextanchor="middle",
            textfont={"color": ON_PALE if run.winner == "old card" else ON_STRONG, "size": 11},
            hovertemplate=f"{names[run.winner]}<br>{start:%H:%M} to {end:%H:%M} UTC<extra></extra>"), row=2, col=1)
    fig.add_vline(x=chosen.tz_localize(None), line={"color": INK, "width": 1})
    day = replay["ts"].min().tz_localize(None)
    fig.update_layout(barmode="overlay", hovermode="x unified", uniformtext={"minsize": 10, "mode": "hide"})
    fig.update_xaxes(type="date", range=[day, day + pd.Timedelta(days=1)], tickformat="%H:%M", dtick=3 * 3600 * 1000)
    fig.update_yaxes(rangemode="tozero", tickformat=".2f", nticks=5, row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=2, col=1)
    fig.update_yaxes(rangemode="tozero", nticks=5, row=3, col=1)
    return fig


def replay_screen(data: dict) -> None:
    """An old card in a cheap zone against a new card in a dear zone, over one real day."""
    fleet, sites, specs, slots = data["fleet"], data["sites"].set_index("site"), data["specs"], data["slots"]
    params = model_params(data["results"])
    pairs = list(fleet.groupby(["site", "card_type"], sort=False).size().index)

    def pair_name(pair: tuple) -> str:
        return f"{pair[1]} in {sites.at[pair[0], 'city']} ({sites.at[pair[0], 'zone']})"

    def first_pair(wanted: list) -> int:
        return next((pairs.index(pair) for pair in wanted if pair in pairs), 0)

    row = bar()
    with row:
        old = st.selectbox("Old card (cheap zone)", pairs, format_func=lambda pair: f"Old card: {pair_name(pair)}", key="cz_old",
                           width=280, index=first_pair([("lulea-dc", "A100"), ("lulea-dc", "V100")]), label_visibility="collapsed")
        new = st.selectbox("New card (dear zone)", pairs, format_func=lambda pair: f"New card: {pair_name(pair)}", key="cz_new",
                           width=280, index=first_pair([("frankfurt-dc", "H100"), ("malmo-dc", "H100")]), label_visibility="collapsed")
        job_class = choose("Job class", list(SPEED_COLUMN), "cz_class", CLASS_LABELS)
        work = choose("Work", WORK_STEPS, "cz_work", {hours: f"{hours:g} H100-h" for hours in WORK_STEPS}, start=1.0)
    # The day must leave room for the slower card to finish inside the slot table.
    longest = max(card_hours(specs, card_type, work, job_class) for _, card_type in (old, new))
    last_day = (slots["ts"].max() - pd.Timedelta(hours=longest) - pd.Timedelta(days=1)).normalize()
    days = [day for day in pd.date_range(DEMO_START, DEMO_END - pd.Timedelta(days=1), freq="D") if day <= last_day] or [DEMO_START]
    found = default_replay_day(days, old, new, work, job_class, params, data)
    choice = f"{old}_{new}_{work}_{job_class}"  # a new choice of cards or work starts again at the day that we found
    if st.session_state.get("cz_choice") != choice:
        st.session_state["cz_choice"], st.session_state["cz_day"] = choice, found
        st.session_state.pop("cz_day_kept", None)
    with row:
        day = choose("Day", days, "cz_day", {day: f"{day:%a %d %b}" for day in days})

    replay = replay_day(old, new, f"{day:%Y-%m-%d}", work, job_class, params, data["changed"], data)
    names = {"old card": f"Old card: {pair_name(old)}", "new card": f"New card: {pair_name(new)}"}
    zones = {"old card": sites.at[old[0], "zone"], "new card": sites.at[new[0], "zone"]}
    zone_slots = slots[slots["zone"].isin(zones.values()) & (slots["ts"] >= day) & (slots["ts"] < day + pd.Timedelta(days=1))].sort_values("ts")
    runs = views.winner_runs(replay, SLOT)
    total = replay.pivot(index="ts", columns="option", values="total_eur")
    old_wins = int((total["old card"] < total["new card"]).sum())
    times = total.index.tolist()
    slot_key = f"cz_slot_{choice}_{day:%Y%m%d}"
    chosen = st.session_state.get(slot_key, views.biggest_lead(replay, "old card") if old_wins else times[0])
    row = replay[replay["ts"] == chosen].set_index("option")

    fees = {option: sites.at[pair[0], "adder_eur_mwh"] for option, pair in (("old card", old), ("new card", new))}
    fee = (f"{fees['old card']:.0f} EUR/MWh at both sites" if fees["old card"] == fees["new card"]
           else f"{fees['old card']:.0f} and {fees['new card']:.0f} EUR/MWh")
    put(style.quiet(f"The same job on both cards: {work:g} H100-hour{'s' if work != 1 else ''} of {CLASS_LABELS[job_class]} on one GPU. "
                    f"Real: prices, grid carbon, temperature, card speeds. Assumed: card age and value, wear, PUE, and a fee of {fee}."
                    + (" Both cards are in the same zone, so they pay the same price." if zones["old card"] == zones["new card"] else "")))

    def card_tile(option: str, label: str) -> dict:
        return {"label": f"{label}, start {chosen:%H:%M} UTC", "value": f"{row.at[option, 'total_eur']:.3f}", "unit": "EUR",
                "note": f"{row.at[option, 'hours']:.2f} h · {row.at[option, 'energy_kwh']:.2f} kWh · {views.fmt_co2(row.at[option, 'co2_kg'])}"}

    put(style.tiles([
        {"label": "The old card is cheaper for", "value": f"{old_wins}", "unit": f"of {len(times)} start times"},
        {"label": "The cheaper card changes", "value": f"{len(runs) - 1}", "unit": f"time{'s' if len(runs) != 2 else ''} on this day",
         "note": "" if len(runs) > 1 else "pick another pair of cards or another day"},
        card_tile("old card", "Old card"), card_tile("new card", "New card")]))

    chart(replay_figure(replay, zone_slots, names, zones, chosen), 520, "replay", right=56)
    st.select_slider("Start time of the job (UTC)", options=times, value=chosen, format_func=lambda ts: f"{ts:%H:%M}",
                     key=slot_key, label_visibility="collapsed")

    part_names = {"elec_eur": "Electricity", "carbon_eur": "Carbon price", "wear_eur": "Wear"}
    split = style.bars([{"label": names[option], "text": f"{row.at[option, 'total_eur']:.3f}",
                         "parts": [(row.at[option, column], PART_COLOUR[part_names[column]],
                                    f"{part_names[column]}: {row.at[option, column]:.3f} EUR") for column in REPLAY_PARTS]}
                        for option in OPTION_COLOUR])
    numbers = pd.DataFrame({
        "Hours for the job": row["hours"], "Energy (kWh)": row["energy_kwh"], "CO2 (kg CO2e)": row["co2_kg"],
        "Electricity (EUR)": row["elec_eur"], "Carbon price (EUR)": row["carbon_eur"], "Wear (EUR)": row["wear_eur"],
        "Total (EUR)": row["total_eur"]}).loc[list(OPTION_COLOUR)]
    numbers.index = ["Old card", "New card"]
    put(style.board([
        style.panel(style.head("Cost split", "EUR", f"start at {chosen:%H:%M} UTC · the cost of a move is left out"), split),
        style.panel(style.head("The numbers", "", f"carbon price {params.carbon_price_eur_t:,.2f} EUR/t"),
                    style.table(numbers.T.rename_axis(""), {"Old card": "{:.3f}", "New card": "{:.3f}"}))]))
    put(style.legend({names["old card"]: OPTION_COLOUR["old card"], names["new card"]: OPTION_COLOUR["new card"],
                      **{part: PART_COLOUR[part] for part in part_names.values()}}))


# --- Screen: Job --------------------------------------------------------------------------------------
def pick_random_job(job_ids: list) -> None:
    """Put a random job in the job picker."""
    st.session_state["job_pick"] = random.choice(job_ids)


def job_screen(data: dict) -> None:
    """One job, where each strategy put it, and one sentence built from the numbers."""
    jobs, placements = data["jobs"], data["placements"]
    sites = data["sites"].set_index("site")
    job_ids = jobs.loc[jobs["job"].isin(placements["job"]), "job"].tolist()
    if not job_ids:
        st.warning(f"No job of the job table is in the placement table. {BUILD_HINT}")
        return
    with bar():
        job_id = st.selectbox("Job", job_ids, key="job_pick", width=250, label_visibility="collapsed")
        st.button("Random job", on_click=pick_random_job, args=(job_ids,), key="job_random")
    job = jobs[jobs["job"] == job_id].iloc[0]
    rows = placements[placements["job"] == job_id].set_index("strategy")
    city = sites["city"].to_dict()
    both = {"ours", "operational"} <= set(rows.index)

    if both:
        put(style.text(views.job_sentence(job, rows.loc["ours"], rows.loc["operational"], city)))

    def cost_tile(strategy: str) -> dict:
        placed = rows.loc[strategy]
        if placed["site"] == "":
            return {"label": STRATEGY_LABELS[strategy], "value": "-", "note": "not placed"}
        return {"label": STRATEGY_LABELS[strategy], "value": f"{placed['total_eur']:.3f}", "unit": "EUR",
                "note": f"{city.get(placed['site'], placed['site'])} · {int(job['k_gpus'])} x {placed['card_type']} · "
                        f"{placed['start_ts']:%a %d %b %H:%M} UTC"}

    if both:
        ours, base = rows.loc["ours"], rows.loc["operational"]
        items = [cost_tile("ours"), cost_tile("operational")]
        if ours["site"] != "":
            wait_h = (ours["start_ts"] - job["submit_ts"]) / HOUR
            items += [
                {"label": "CO2 of this job with our router", **value_and_unit(views.fmt_co2(ours["co2_kg"])),
                 "note": f"baseline: {views.fmt_co2(base['co2_kg'])}" if base["site"] != "" else ""},
                {"label": "Start after it arrives", "value": f"{wait_h:.1f}", "unit": "h",
                 "note": "missed the deadline rule" if bool(ours["fallback"]) else f"deadline {job['deadline_ts']:%a %d %b %H:%M} UTC",
                 "tone": "bad" if bool(ours["fallback"]) else ""}]
        put(style.tiles(items))

    # The rail: the job. What the trace says is real. What our rules add is assumed.
    from_trace = [("GPUs", f"{int(job['k_gpus'])}"), ("Memory", f"{job['mem_gb']:.1f} GB per GPU"),
                  ("Arrives", f"{job['submit_ts']:%a %d %b %H:%M}")]
    if "trace_duration_h" in job.index:
        from_trace.append(("Length", f"{job['trace_duration_h']:.2f} h"))
    if "trace_gpu_type" in job.index:
        from_trace.append(("GPU type", str(job["trace_gpu_type"])))
    our_rules = [("Job class", CLASS_LABELS.get(job["job_class"], job["job_class"])), ("Work", f"{job['work_h100_h']:.3f} H100-h"),
                 ("Deadline", f"{job['deadline_ts']:%a %d %b %H:%M}"), ("Home site", city.get(job["home_site"], job["home_site"])),
                 ("Stays at home", "yes" if job["stay_local"] else "no"), ("Number format", str(job["precision"]))]
    rail = style.rail(style.heading("From the trace", "real"), style.states(from_trace),
                      style.heading("Our rules", "assumed"), style.states(our_rules))

    # The board: where each strategy put the job, and what it costs there.
    placed = rows.reindex([s for s in STRATEGIES if s in rows.index])
    placed = placed[placed["site"] != ""]  # a strategy that did not place the job has no row
    where = pd.DataFrame({
        "Site": placed["site"].map(lambda s: city.get(s, s)),
        "Cards": [f"{len(cards)} x {card_type}" for cards, card_type in zip(placed["cards"], placed["card_type"], strict=True)],
        "Start": placed["start_ts"].dt.strftime("%a %d %b %H:%M"),
        "End": placed["end_ts"].dt.strftime("%a %d %b %H:%M"),
        "Deadline rule": placed["fallback"].map({True: "missed", False: "met"}),
        "Energy (kWh)": placed["energy_kwh"], "CO2 (kg CO2e)": placed["co2_kg"], "Total (EUR)": placed["total_eur"],
    })
    where.index = [STRATEGY_LABELS.get(s, s) for s in placed.index]
    cost = style.bars([{"label": STRATEGY_LABELS.get(s, s), "strong": s == "ours", "text": f"{row['total_eur']:.3f}",
                        "parts": [(row[column], PART_COLOUR[part], f"{part}: {row[column]:.3f} EUR") for column, part in COST_PARTS.items()]}
                       for s, row in placed.iterrows()])
    co2 = style.bars([{"label": STRATEGY_LABELS.get(s, s), "strong": s == "ours", "text": views.fmt_co2(row["co2_kg"]),
                       "parts": [(row["co2_kg"], BLUE if s == "ours" else NEUTRAL, "")]} for s, row in placed.iterrows()])
    put(style.main(rail, style.board([
        style.panel(style.head("Where each strategy put it", "", "times are UTC"),
                    style.table(where.rename_axis("Strategy"), {"Energy (kWh)": "{:.3f}", "CO2 (kg CO2e)": "{:.3f}", "Total (EUR)": "{:.3f}"},
                                strong=STRATEGY_LABELS["ours"]), wide=True),
        style.panel(style.head("Cost of this job", "EUR"), cost),
        style.panel(style.head("CO2 of this job", "from electricity"), co2)])))
    put(style.legend(PART_COLOUR))
    put(style.quiet("The sentence at the top is a template that is filled with these numbers. No language model writes it."))


# --- Screen: Data -------------------------------------------------------------------------------------
PARAM_NOTES = {
    "carbon_price_eur_t": ("Carbon price, EUR for each tonne of CO2", "Real (EU ETS)"),
    "activation_energy_ev": ("Activation energy of the heat rule (Arrhenius), eV", "Assumed"),
    "theta_ref_c": ("GPU temperature at which one hour ages a card by one hour, deg C", "Assumed"),
    "replace_failed": ("1 = a failed card is replaced, so its manufacturing CO2 counts", "Assumed"),
    "weibull_beta": ("Shape of the failure curve (Weibull)", "Real (fitted to Titan)"),
    "weibull_eta_flh": ("Scale of the failure curve, full-load hours", "Assumed"),
    "restart_eur": ("Work lost when a card fails, EUR", "Assumed"),
    "cycle_eur": ("Cost of one start of a job on a card, EUR", "Assumed"),
    "move_eur": ("Cost of sending the data of a job to another site, EUR", "Assumed"),
    "move_delay_h": ("Transfer time before a moved job can start, hours", "Assumed"),
    "runtime_buffer": ("The deadline is checked against this many times the runtime", "Assumed"),
}
NOT_MODELLED = [
    "Rebound effect. Cheaper compute can raise the total use of compute.",
    "Imports in the carbon intensity. We count the power that a zone makes, not the power that it imports.",
    "Network energy. Moving the data of a job has a flat cost and a delay, but no energy and no CO2.",
    "Prediction of idle time. The app knows the whole fleet. It does not predict when a card is free.",
    "Jobs that pause. Each job runs in one block, on one site.",
    f"A queue from the week before. The fleet is empty on {DEMO_START:%A}.",
    "The cost of waiting. A job that waits inside its deadline pays nothing for it.",
    "No language model. The sentence on the screen 'Job' is a template.",
    "No map. The screen 'Fleet' shows the same numbers for each site.",
]


def facts_table(data: dict) -> pd.DataFrame:
    """Return the table 'what is real, what is assumed', with numbers read from the files."""
    results, slots, fleet, sites, specs = data["results"], data["slots"], data["fleet"], data["sites"], data["specs"]
    carbon = results.get("carbon_price", {})
    price_note = f"{carbon.get('eur_t', results['params']['carbon_price_eur_t']):,.2f} EUR/t"
    if carbon.get("date"):
        price_note += f", read on {carbon['date']}"
    if carbon.get("is_fallback"):
        price_status, price_note = "FALLBACK", price_note + ". The price service did not answer. This is the saved value of our design document."
    else:
        price_status = "Real"
    is_mock = f"Invented: is_mock is True on {fleet['is_mock'].mean():.0%} of the rows."
    cards = views.cards_at_each_site(fleet)
    if cards:  # every site has the same cards
        n_sites = fleet["site"].nunique()
        fleet_note = f"{len(fleet):,} cards: the same {len(fleet) // n_sites} at each of {n_sites} sites ({cards}). {is_mock}"
    else:
        fleet_note = f"{len(fleet):,} cards. {is_mock}"
    same_kind = sites[["site_type", "pue_free", "pue_mech", "adder_eur_mwh", "stays_on"]].drop_duplicates()
    if len(same_kind) == 1:
        sites_note = (f"{len(sites):,} sites of the same kind ({same_kind['site_type'].iloc[0]}). "
                      "The sites differ only in grid and weather.")
    else:
        sites_note = f"{len(sites):,} sites."
    scale = results.get("scale", {})
    cluster = f"{scale['real_cluster_gpus']:,} GPUs. " if "real_cluster_gpus" in scale else ""
    rows = [
        ("Day-ahead prices for each 15 minutes", "Real", "Rebase Grid API (ENTSO-E data)",
         (f"{slots['zone'].nunique()} zones, {slots['ts'].min():%d %b} to {slots['ts'].max():%d %b %Y}. "
         f"{slots['filled'].mean():.1%} of the rows had a gap that we filled.")),
        ("Generation mix and carbon intensity", "Real", "Rebase / ENTSO-E mix x IPCC life-cycle factors",
         "It counts the power made in the zone. Imports are ignored. It is the average, not the marginal intensity."),
        ("Outside temperature", "Real", "Open-Meteo", "One place for each zone. Sites in the same zone share it."),
        ("Job sizes, lengths and arrival times", "Real", "Alibaba GPU cluster trace 2020 (CC BY 4.0), Weng and others, NSDI 2022",
         f"{len(data['jobs']):,} jobs, moved onto the demo week."),
        ("GPU specs: power limit, memory, speed", "Real", "Epoch AI ML hardware table",
         "Speed follows FLOP/s (training) or memory bandwidth (inference)."),
        ("Carbon price", price_status, "EU ETS allowance price (OilPriceAPI)", price_note),
        ("Shape of the failure curve (Weibull)", "Real", "Fitted to the failures of the Titan supercomputer",
         f"Shape = {results.get('weibull_beta', float('nan')):.3f}. The Titan boards were a bad case, not a rule for all GPUs."),
        ("Manufacturing CO2 of a card", "Real for the H100, estimated for the others", "NVIDIA product carbon footprint (H100)",
         "Used only for the GPUs not bought, and for a failed card that is replaced."),
        ("Share of each group of cards in a real cluster", "Real", "Machine table (pai_machine_spec.csv) of the Alibaba GPU cluster trace 2020",
         f"{cluster}It is the cluster that the jobs come from. The four groups are our reading of its card types. See the screen 'Fleet'."),
        ("The fleet: cards, servers, ages", "Assumed", "config/fleet.csv", fleet_note),
        ("Which card of today stands for each group", "Assumed", "Our rule",
         "The real cluster has the cards of 2020. We put cards of today in their place. See the screen 'Fleet'."),
        ("The sites: type, place in a zone", "Assumed", "config/router_sites.csv",
         f"{sites_note} Invented: is_mock is True on {sites['is_mock'].mean():.0%} of the rows. Only the zone and the city are real."),
        ("Job class, number format, deadline, home site, stay at home", "Assumed", "Our rules",
         (f"The trace does not have them. The classes are drawn at random. The deadline of online inference is "
          f"{results.get('params', {}).get('runtime_buffer', float('nan')):g} x its runtime in the trace, so on a faster card it has a little room.")),
        ("Runtime of each job", "Assumed", "Known exactly when the job arrives (from the trace)",
         "A real scheduler has an estimate."),
        ("Queue of the baseline", "Assumed", "Our rule", "First come, first served at home."),
        ("PUE of each site", "Assumed", "Site defaults of the design",
         (f"It moves between a cold-weather value and a warm-weather value with the real outside temperature "
         f"({FREE_BELOW_C:g} to {MECH_ABOVE_C:g} deg C).")),
        ("Fee added to the price (grid fees, taxes)", "Assumed", "Site defaults of the design",
         ", ".join(f"{value:.0f} EUR/MWh ({kind})" for kind, value in sites.groupby("site_type")["adder_eur_mwh"].first().items())),
        ("Idle and active power of a card", "Assumed", "A busy card draws its power limit (TDP)",
         (f"An idle card draws {(specs['idle_kw'] / specs['active_kw']).mean():.0%} of it. Real servers should be measured. "
         "Rated power is too high.")),
        ("Power of the server without its GPUs", "Assumed", "Site defaults of the design", "Idle and at full load."),
        ("GPU temperature", "Assumed", "Our rule",
         (f"GPU = inlet air + {contracts.GPU_DELTA_T_C:g} deg C. With free cooling the inlet air is the outside air "
         f"+ {contracts.INLET_APPROACH_C:g} deg C, kept between {contracts.INLET_MIN_C:g} and {contracts.INLET_MAX_C:g} deg C. "
         f"With no free cooling it is {contracts.INLET_SETPOINT_C:g} deg C.")),
        ("Scale of the failure curve (Weibull)", "Assumed", "Titan fit with our assumption on its load",
         f"Scale = {results.get('weibull_eta_flh', float('nan')):,.0f} full-load hours."),
        ("Market value of each card", "Assumed", "config/fleet.csv", "A new price that halves with age."),
        ("Restart, start and move costs", "Assumed", "Flat values", "See the model numbers."),
    ]
    return pd.DataFrame(rows, columns=["Input", "Status", "Source", "Note"]).set_index("Input")


def params_table(results: dict) -> pd.DataFrame:
    """Return the numbers of the cost model that the run used, with what they mean."""
    rows = []
    for name, value in results.get("params", {}).items():
        if value is None and name in results:  # None = "the fitted value", which results.json has at the top level
            value = results[name]
        meaning, status = PARAM_NOTES.get(name, ("", "Assumed"))
        rows.append({"Name": name, "Value": f"{value:g}" if isinstance(value, (int, float)) else str(value),
                     "Meaning": meaning, "Status": status})
    return pd.DataFrame(rows, columns=["Name", "Value", "Meaning", "Status"]).set_index("Name")


def numbers_as_text(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (the table with its numbers written as text, the formats that put these columns at the right of the table)."""
    shown = frame.copy()
    whole, other = frame.select_dtypes("integer").columns, frame.select_dtypes("float").columns
    shown[whole] = frame[whole].map("{:,}".format)
    shown[other] = frame[other].map(fmt_number)
    return shown, dict.fromkeys([*whole, *other], "{}")


def data_screen(data: dict) -> None:
    """What is real, what is assumed, what is not modelled, and the tables behind the fleet."""
    results = data["results"]
    facts = facts_table(data)
    tables = {
        "Inputs": (lambda: facts, "Every input of the model, and if it is real or assumed."),
        "Model numbers": (lambda: params_table(results), ("The numbers of the cost model in this run. "
                          "Assumed: every number except the carbon price and the shape of the failure curve.")),
        "Not modelled": (lambda: pd.DataFrame(index=pd.Index(NOT_MODELLED, name="What the model leaves out")),
                         "The savings are the result of a model, not a measurement."),
        "Sites": (lambda: data["sites"].set_index("site"), "Assumed: the type, the PUE, the fee and if the site stays on. Real: the zone and the city."),
        "Card types": (lambda: data["specs"].set_index("card_type"), "Real: Epoch AI. Assumed: the idle power, and every row with is_mock = True."),
        "Fleet": (lambda: data["fleet"].groupby(["site", "card_type"], sort=False).agg(
            cards=("card", "size"), mean_age_full_load_hours=("age_flh", "mean"), mean_value_eur=("value_eur", "mean")).reset_index(
            ).set_index("site"), "Assumed: every card of the fleet, its age and its value."),
    }
    with bar():
        name = choose("Table", list(tables), "data_table")
        readout("Results made", str(results.get("made_at", "at an unknown time"))[:16].replace("T", " "), "UTC")
    make_table, line = tables[name]
    put(style.quiet(line))
    carbon = results.get("carbon_price", {})
    put(style.tiles([
        {"label": "Real inputs", "value": f"{facts['Status'].str.startswith('Real').sum()}", "note": "grid, weather, jobs, card specs"},
        {"label": "Assumed inputs", "value": f"{(facts['Status'] == 'Assumed').sum()}", "note": "fleet, sites, deadlines, wear, moves"},
        {"label": "Carbon price" + (" (FALLBACK)" if carbon.get("is_fallback") else " (real)"),
         "value": f"{carbon.get('eur_t', results.get('params', {}).get('carbon_price_eur_t', float('nan'))):,.2f}", "unit": "EUR/t",
         "note": f"EU ETS, read on {carbon['date']}" if carbon.get("date") else "EU ETS"},
        {"label": "Mock data", "value": "yes" if results.get("slots_are_mock") or results.get("jobs_are_mock") else "no",
         "note": "prices, grid carbon, temperature and jobs"}]))
    put(style.table(*numbers_as_text(make_table())))


# --- The page -----------------------------------------------------------------------------------------
SCREEN_FUNCTIONS = dict(zip(SCREENS, [live_screen, savings_screen, batching_screen, checks_screen, fleet_screen, timeline_screen, replay_screen,
                                      job_screen, data_screen], strict=True))


def main() -> None:
    """Draw the page: the top with the buttons of the screens, the warnings, and the chosen screen."""
    folder = contracts.router_folder()
    if folder is None:
        st.error(f"The result files are not there. {BUILD_HINT}")
        st.stop()
    try:
        data = load_data(folder)
    except (OSError, ValueError, KeyError) as error:  # for example a file that is being written right now
        st.error(f"A result file cannot be read ({error}). Wait a moment and load the page again. If this stays: {BUILD_HINT}")
        st.stop()
    results = data["results"]

    with st.container(horizontal=True, vertical_alignment="center", key="top"):
        st.html(style.block(style.title("Idle-GPU router"), wide=False), width="content")
        screen = choose("Screen", SCREENS, "screen")
        st.html(style.block(style.facts(
            f"{DEMO_START:%d} to {DEMO_END - SLOT:%d %b %Y} · {results.get('jobs', len(data['jobs'])):,} jobs · "
            f"{results.get('cards', len(data['fleet'])):,} GPUs · {data['fleet']['site'].nunique()} sites"), wide=False), width="content")
    if results.get("slots_are_mock"):
        st.error("WARNING: the prices, carbon intensity and temperature are MOCK data. They are invented. No number on this page is real.")
    if results.get("jobs_are_mock"):
        st.error("WARNING: the jobs are MOCK data. They are invented. No number on this page is real.")
    known = data["placements"]["job"].isin(data["jobs"]["job"]).mean()
    if known < 1:
        st.warning(f"The job table and the placement table do not match: {1 - known:.0%} of the placed jobs are not in the job table. "
                   f"The job table is newer. Run `python -m src.schedule` again. Until then the screens 'Timeline' and 'Job' are not complete.")

    if screen == "Live":  # the live job queue has its own frame
        live_screen(data)
    else:
        with st.container(key="stage"):
            SCREEN_FUNCTIONS[screen](data)


main()
