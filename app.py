"""The app: what does the idle-GPU router save in one week of real jobs, prices and grid carbon?

Run:  streamlit run app.py

The app only READS results. It does not run the scheduler. The files come from data/ (your own
build) or from saved_data/ (the copy in Git):
    slots.parquet, jobs.parquet, placements.parquet, results.json
Build them with:  python -m src.build_grid --slots   and   python -m src.schedule

Screens (tabs): Savings, Live job queue, Timeline, Cross-zone replay, One job, What is real and what is assumed.
The look of the page is in .streamlit/config.toml and src/style.py.
The design is in docs/DESIGN.md. The table formats are in part 2 of src/contracts.py.
"""

import dataclasses
import json
import random

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import contracts, job_queue, views
from src.contracts import DEMO_END, DEMO_START, REFERENCE_CARD, SPEED_COLUMN, STRATEGIES, Params
from src.cost import SLOT
from src.crosszone import COST_PARTS as REPLAY_PARTS
from src.crosszone import cross_zone_replay
from src.fleet import CARD_GROUP, TRACE_GROUP, mix_shares
from src.pue import FREE_BELOW_C, MECH_ABOVE_C
from src.style import COLOURS, PAGE_CSS, page_mode
from src.views import CLASS_LABELS, STRATEGY_LABELS, fmt_eur, fmt_number

st.set_page_config(page_title="Idle-GPU router", layout="wide")
st.html(PAGE_CSS)

# --- Colours: one fixed colour for each thing, the same in all charts (checked for colour blindness) ---
# The page has a light and a dark look. Each look has its own step of the same colours (src/style.py).
MODE = page_mode(st.context.theme.type)
LOOK = COLOURS[MODE]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = (LOOK[name] for name in ("blue", "orange", "aqua", "yellow", "magenta", "violet"))
INK, INK_SOFT, GRID, AXIS, SURFACE, NEUTRAL = (LOOK[name] for name in ("ink", "ink_soft", "grid", "axis", "surface", "neutral"))
ON_STRONG, ON_PALE = LOOK["on_strong"], LOOK["on_pale"]  # text inside a bar
CLEAR = "rgba(0,0,0,0)"  # no fill: the chart shows the page behind it
PART_COLOUR = {"Electricity": BLUE, "Carbon price": ORANGE, "Wear": AQUA, "Moving data": YELLOW}
CARD_TYPE_COLOUR = {"H100": BLUE, "A100": ORANGE, "V100": AQUA, "RTX4090": YELLOW, "RTX3090": MAGENTA}
CLASS_COLOUR = {"training": BLUE, "fine_tuning": ORANGE, "batch_inference": AQUA, "online_inference": YELLOW}
ORIGIN_COLOUR = {"Job of this site": BLUE, "Moved here from another site": ORANGE}
OPTION_COLOUR = {"old card": MAGENTA, "new card": VIOLET}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

TABS = ["Savings", "Live job queue", "Timeline", "Cross-zone replay", "One job", "What is real, what is assumed"]
BUILD_HINT = "Run `python -m src.build_grid --slots` and then `python -m src.schedule`."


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


# --- Charts: one look for all of them ------------------------------------------------------------
def style(fig: go.Figure, height: int, legend_right: bool = False, right: int = 30) -> go.Figure:
    """Give a chart the shared look: no background, thin grey grid, legend on top, room for the axis labels.

    `legend_right` puts the legend at the top right. Use it when the chart has titles at the top left.
    """
    legend = {"orientation": "h", "yanchor": "bottom", "y": 1.03, "title_text": "", "traceorder": "normal",
              "font": {"color": INK_SOFT}, "x": 1 if legend_right else 0, "xanchor": "right" if legend_right else "left"}
    fig.update_layout(
        template="none", height=height, paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
        font={"family": FONT, "size": 13, "color": INK}, margin={"l": 10, "r": right, "t": 50, "b": 10},
        legend=legend, hoverlabel={"bgcolor": SURFACE, "bordercolor": AXIS, "font": {"family": FONT, "color": INK}},
    )
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "automargin": True, "ticks": "",
            "tickfont": {"color": INK_SOFT, "size": 12}, "title_font": {"color": INK_SOFT, "size": 12}, "title_standoff": 10}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    # The titles of the small charts inside one figure: at the top left of each of them.
    fig.update_annotations(selector={"yanchor": "bottom", "showarrow": False, "xref": "paper"},
                           font={"family": FONT, "size": 13, "color": INK})
    return fig


def show(fig: go.Figure, key: str) -> None:
    """Put a chart on the page."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def naive(times: pd.Series) -> pd.Series:
    """Drop the time zone mark of UTC times, so that the chart shows UTC and not the time of the browser."""
    return pd.to_datetime(times).dt.tz_localize(None)


# --- Tab 1: savings ------------------------------------------------------------------------------
def cost_split_figure(table: pd.DataFrame) -> go.Figure:
    """Stacked bars: the total cost of each strategy, split into its four parts."""
    long = views.cost_parts_long(table)
    labels = [STRATEGY_LABELS.get(s, s) for s in table.index]
    fig = go.Figure()
    for part, colour in PART_COLOUR.items():
        rows = long[long["part"] == part].set_index("strategy").loc[table.index]
        fig.add_trace(go.Bar(
            y=labels, x=rows["eur"], name=part, orientation="h", width=0.5,
            marker={"color": colour, "line": {"color": SURFACE, "width": 2}},
            hovertemplate="%{y}<br>" + part + ": %{x:,.0f} EUR<extra></extra>"))
    for label, total in zip(labels, table["total_eur"], strict=True):
        fig.add_annotation(y=label, x=total, text=f"<b>{total:,.0f} EUR</b>", showarrow=False, xanchor="left", xshift=6)
    fig.update_layout(barmode="stack", barcornerradius=4)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="EUR", range=[0, table["total_eur"].max() * 1.15], tickformat=",.0f")
    return style(fig, 330)


def measures_figure(table: pd.DataFrame) -> go.Figure:
    """Three small bar charts next to each other: CO2, energy and the jobs that missed the deadline rule."""
    measures = [("co2_kg", "CO2 from electricity (kg CO2e)"), ("energy_kwh", "Energy (kWh)"),
                ("fallbacks", "Missed deadline rule (jobs)")]
    labels = [STRATEGY_LABELS.get(s, s) for s in table.index]
    colours = [BLUE if s == "ours" else NEUTRAL for s in table.index]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=[title for _, title in measures],
                        horizontal_spacing=0.05)
    for col, (column, title) in enumerate(measures, start=1):
        fig.add_trace(go.Bar(
            y=labels, x=table[column], orientation="h", width=0.5, marker_color=colours, showlegend=False,
            text=[f"{value:,.0f}" for value in table[column]], textposition="outside", cliponaxis=False,
            textfont={"color": INK}, hovertemplate="%{y}: %{x:,.0f}<extra>" + title + "</extra>"), row=1, col=col)
        fig.update_xaxes(range=[0, table[column].max() * 1.3], tickformat=",.0f", nticks=4, tickangle=0, row=1, col=col)
    fig.update_layout(barcornerradius=4)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return style(fig, 300)


def work_share_figure(share: pd.DataFrame) -> go.Figure:
    """Stacked bars to 100 %: the share of the work that each card type did, for each strategy."""
    strategies = [s for s in STRATEGIES if s in share.columns]
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    order = [c for c in CARD_TYPE_COLOUR if c in share.index] + [c for c in share.index if c not in CARD_TYPE_COLOUR]
    fig = go.Figure()
    for card_type in order:
        values = share.loc[card_type, strategies] * 100
        fig.add_trace(go.Bar(
            y=labels, x=values, name=card_type, orientation="h", width=0.5,
            marker={"color": CARD_TYPE_COLOUR.get(card_type, NEUTRAL), "line": {"color": SURFACE, "width": 2}},
            text=[f"{v:.0f} %" if v >= 6 else "" for v in values], textposition="inside", insidetextanchor="middle",
            textfont={"color": ON_PALE if card_type in ("RTX4090", "RTX3090") else ON_STRONG},
            hovertemplate="%{y}<br>" + card_type + ": %{x:.1f} % of the work<extra></extra>"))
    fig.update_layout(barmode="stack", barcornerradius=4, uniformtext={"minsize": 11, "mode": "hide"})
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="Share of the work (H100-equivalent GPU-hours), %", range=[0, 100], ticksuffix=" %")
    return style(fig, 330)


def capacity_figure(by_site: pd.DataFrame) -> go.Figure:
    """Bars: the new GPUs that each owner must buy alone. One bar group for each site. This replaces the map."""
    fig = go.Figure()
    for (name, values), colour in zip(by_site.items(), [BLUE, ORANGE], strict=False):
        fig.add_trace(go.Bar(
            x=by_site.index, y=values, name=name, marker={"color": colour, "line": {"color": SURFACE, "width": 2}},
            text=[f"{value:,.0f}" for value in values], textposition="outside", cliponaxis=False,
            textfont={"color": INK, "size": 11}, hovertemplate="%{x}: %{y:,.0f} new GPUs<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.35, barcornerradius=4, showlegend=len(by_site.columns) > 1)
    fig.update_yaxes(title_text="New GPUs", range=[0, by_site.to_numpy().max() * 1.15])
    fig.update_xaxes(showgrid=False)
    return style(fig, 380)


def strategy_table(table: pd.DataFrame):
    """The summary table as shown on screen: clear column names with units, rounded numbers."""
    columns = {
        "total_eur": "Total (EUR)", "elec_eur": "Electricity (EUR)", "carbon_eur": "Carbon price (EUR)",
        "wear_eur": "Wear (EUR)", "move_eur": "Moving data (EUR)", "co2_kg": "CO2 (kg CO2e)",
        "energy_kwh": "Energy (kWh)", "fallbacks": "Missed deadline rule (jobs)", "moved": "Moved (jobs)",
        "not_placed": "Not placed (jobs)",
    }
    shown = table[[c for c in columns if c in table.columns]].rename(columns=columns)
    shown.index = [STRATEGY_LABELS.get(s, s) for s in shown.index]
    return shown.rename_axis("Strategy").style.format("{:,.0f}")


def scaled_block(saved: dict, scale: dict | None) -> None:
    """Show the saving of the week multiplied up to the size of the real cluster. It is an estimate."""
    scaled = views.scaled_savings(saved, scale)
    if scaled is None:  # results.json of an older run does not have the key "scale"
        return
    with st.container(border=True):
        st.markdown("**Scaled to a real cluster**")
        left, right, words = st.columns([1, 1, 2])
        left.metric("Cost saved in the week, scaled", fmt_eur(scaled["eur_saved"]))
        left.caption(f"{fmt_eur(saved['eur_saved'])} x {scale['factor']:.1f}. Estimate, not simulated.")
        right.metric("CO2 avoided in the week, scaled", views.fmt_co2_large(scaled["co2_kg_avoided"]))
        right.caption(f"{fmt_number(saved['co2_kg_avoided'], 'kg CO2e')} x {scale['factor']:.1f}. Estimate, not simulated.")
        with words:
            st.markdown(views.scale_sentence(scale) + " The two GPU numbers above are not scaled.")
            st.info("This is an estimate. We did not simulate a fleet of this size. "
                    "It assumes the same mix of cards and the same jobs for each card.")


def large_owners_block(results: dict, city: dict) -> None:
    """Show how the saving moves with the place of the two large owners: one sentence and a small table."""
    homes = views.home_table(results.get("home_steps"), results.get("home_shown"), city)
    if homes is None:  # results.json of an older run does not have the key "home_steps"
        return
    st.markdown("**Where the large owners sit.** " + views.home_sentence(homes))
    shown = homes.assign(shown=homes["shown"].map({True: "yes", False: ""})).rename(columns={
        "choice": "Choice", "busiest_site": "Busiest owner site", "eur_change_pct": "Cost against the baseline (%)",
        "co2_change_pct": "CO2 against the baseline (%)", "shown": "Shown on this page"})
    bold = homes["shown"].map({True: "font-weight: 700", False: ""})
    st.dataframe(shown.style.apply(lambda column: bold, axis=0).format(
        {"Cost against the baseline (%)": "{:+.1f}", "CO2 against the baseline (%)": "{:+.1f}"}),
        hide_index=True, width="content")
    st.caption("Busiest owner site: the site whose own jobs need the largest share of what its cards can do. "
               "Assumed: which owner sits at which site. The trace does not say it.")


def savings_tab(data: dict) -> None:
    """Tab 1: the headline numbers, the four strategies, the GPUs not bought, the work by card type."""
    results = data["results"]
    table = views.summary_table(results["summary"])
    saved = views.savings(table)
    capacity = results.get("capacity", {})
    lam = results.get("params", {}).get("carbon_price_eur_t")
    spec = data["specs"].set_index("card_type")

    st.subheader("Our router against the operational baseline")
    st.markdown(
        "**Operational baseline:** every job runs as soon as possible at its owner's site, on the owner's cards. "
        "**Our router:** each job goes to the site, card type and start time with the lowest total cost "
        "(electricity + carbon price + wear + moving data). The deadline is a hard rule: "
        "a job is late only if no free card can meet its deadline when the job is placed.")
    col = [column.container(border=True, height="stretch") for column in st.columns(4)]
    col[0].metric("Cost saved in the week", fmt_eur(saved["eur_saved"]))
    col[0].caption(f"{saved['eur_saved_share']:.1%} less than the baseline ({fmt_eur(table.at['operational', 'total_eur'])}). "
                   "Counted for the jobs that arrive in the week. Some of them run in the days after it.")
    col[1].metric("CO2 avoided (electricity)", fmt_number(saved["co2_kg_avoided"], "kg CO2e"))
    col[1].caption(f"{saved['co2_avoided_share']:.1%} less than the baseline "
                   f"({fmt_number(table.at['operational', 'co2_kg'], 'kg CO2e')}). The cost includes the carbon price of "
                   f"the CO2 that our schedule emits ({fmt_eur(table.at['ours', 'carbon_eur'])} of our cost).")
    one_card = (f"{spec.at[REFERENCE_CARD, 'embodied_kg']:,.0f} kg CO2e to make one {REFERENCE_CARD}. "
                "This is a one-time number, not a number for each week.")
    if "gpus_not_bought_pooling_only" in capacity and "embodied_kg_avoided_pooling_only" in capacity:
        # The careful number: the owners may also wait, so only the sharing of cards counts.
        col[2].metric("New GPUs not bought (pooling)", f"{capacity['gpus_not_bought_pooling_only']:,}")
        col[2].caption(f"Both sides may wait. Against owners that run every job at once the number is "
                       f"{capacity['gpus_not_bought']:,} ({fmt_number(capacity['embodied_kg_avoided'], 'kg CO2e')}).")
        col[3].metric("Manufacturing CO2 of those GPUs", fmt_number(capacity["embodied_kg_avoided_pooling_only"], "kg CO2e"))
        col[3].caption(one_card)
    elif "gpus_not_bought" in capacity:
        col[2].metric("New GPUs not bought", f"{capacity['gpus_not_bought']:,}")
        col[2].caption(f"Alone the owners must buy {capacity.get('gpus_alone', 0):,}. "
                       f"The shared pool must buy {capacity.get('gpus_pooled', 0):,}.")
        col[3].metric("Manufacturing CO2 of those GPUs", fmt_number(capacity["embodied_kg_avoided"], "kg CO2e"))
        col[3].caption(one_card)
    scaled_block(saved, results.get("scale"))
    for sentence in (views.waiting_sentence(results.get("waiting")), views.seed_sentence(results.get("seed_steps"))):
        if sentence:  # results.json of an older run does not have these keys
            st.markdown(sentence)
    large_owners_block(results, data["sites"].set_index("site")["city"].to_dict())
    st.caption(
        f"One week: {DEMO_START:%d %b} to {DEMO_END - SLOT:%d %b %Y}. {results.get('jobs', 0):,} jobs on {results.get('cards', 0):,} GPUs. "
        f"Carbon price: {lam:,.2f} EUR for each tonne of CO2. The numbers are small because it is one week on a small fleet. "
        "We do not scale them up to a year."
        + (f" The jobs of the week need {results['work_share_of_fleet_capacity']:.0%} of the work that the fleet can do in a week."
           if "work_share_of_fleet_capacity" in results else ""))
    st.caption(
        "Assumed: the fleet, the sites, the home site and the deadline of each job, the wear model and the cost of moving data. "
        "Real: prices, carbon intensity, temperature, job sizes and arrival times. See the last tab.")

    hindsight = results.get("ours_with_hindsight")
    if hindsight:
        st.markdown("**Perfect knowledge.** Our router plans with the prices that are published when a job arrives. "
                    + views.hindsight_sentence(table.at["ours", "total_eur"], hindsight["total_eur"]))

    # --- C. One lever at a time ---
    levers = views.lever_table(results["summary"], results.get("levers"))
    if levers is not None:
        st.subheader("What each part of the router does")
        shown = levers.rename(columns={
            "total_eur": "Total (EUR)", "eur_change_pct": "Cost against the baseline (%)", "co2_kg": "CO2 (kg CO2e)",
            "co2_change_pct": "CO2 against the baseline (%)", "fallbacks": "Missed deadline rule (jobs)"})
        st.dataframe(shown.style.format({
            "Total (EUR)": "{:,.0f}", "Cost against the baseline (%)": "{:+.1f}", "CO2 (kg CO2e)": "{:,.0f}",
            "CO2 against the baseline (%)": "{:+.1f}", "Missed deadline rule (jobs)": "{:,.0f}"}), width="stretch")
        st.markdown(views.lever_sentence(levers))
        st.caption("Each middle row is our router with one lever turned off. Assumed: deadlines, home sites, wear and moving costs.")

    # --- The four strategies, for one carbon price step ---
    st.subheader("The four strategies")
    steps = results.get("carbon_price_steps", [])
    step_table, step_price = table, lam
    if steps:
        names = [f"{step['factor']} x ETS price = {step['carbon_price_eur_t']:,.2f} EUR/t" for step in steps]
        choice = st.radio("Carbon price (the schedule is made again for each price)", names, horizontal=True, key="carbon_step")
        step = steps[names.index(choice)]
        step_table, step_price = views.summary_table(step["summary"]), step["carbon_price_eur_t"]
    step_saved = views.savings(step_table)
    st.markdown(
        f"At {step_price:,.2f} EUR/t our router saves **{fmt_eur(step_saved['eur_saved'])}** and "
        f"**{fmt_number(step_saved['co2_kg_avoided'], 'kg CO2e')}** against the operational baseline. "
        f"In this run it misses the deadline rule for {step_table.at['ours', 'fallbacks']:,.0f} jobs. "
        f"The baseline misses it for {step_table.at['operational', 'fallbacks']:,.0f} jobs.")
    st.dataframe(strategy_table(step_table), width="stretch")
    left, right = st.columns([5, 6])
    with left:
        st.markdown("**Cost of the week by strategy (EUR)**")
        show(cost_split_figure(step_table), "cost_split")
    with right:
        st.markdown("**CO2, energy and missed deadlines by strategy.** Blue is our router.")
        show(measures_figure(step_table), "measures")
    st.markdown("**Our router is not the best at everything.** Who wins each measure:")
    st.markdown("\n".join(f"- {note}" for note in views.honest_notes(step_table)))
    late = views.late_jobs_sentence(results.get("seed_steps"))
    st.caption(
        "A job misses the deadline rule when no card can finish it in time. It then takes the placement that finishes first. "
        "This can be hours later. The baseline does not share and does not choose its hours: each job queues for its owner's "
        "cards at home, first come, first served. A real operator may run urgent jobs first, and then fewer baseline jobs "
        "would be late. The number of late jobs is the number of this run. It changes between the random draws of the job classes."
        + (f" {late}" if late else ""))
    st.caption("Assumed: deadlines, home sites, wear and moving costs. The cost of each strategy is counted with the full model.")

    # --- GPUs not bought ---
    if "gpus_alone_by_site" in capacity:
        st.subheader("GPUs not bought")
        st.markdown(
            f"They come from short bursts: many jobs that arrive in the same {contracts.SLOT_MINUTES} minutes. "
            f"The number for 'alone' is the sum of {len(capacity['gpus_alone_by_site'])} peaks at different times. "
            "The job class and the deadline are our assumption, so **read these numbers as an illustration, not as a forecast.**")
        left, right = st.columns([6, 5])
        by_site = pd.DataFrame({"Every job runs at once": capacity["gpus_alone_by_site"]})
        if "gpus_alone_shifting_by_site" in capacity:
            by_site["Jobs may wait inside their deadline"] = pd.Series(capacity["gpus_alone_shifting_by_site"])
        by_site = by_site.fillna(0).sort_values(by_site.columns[0], ascending=False)
        by_site.index = [data["sites"].set_index("site")["city"].get(site, site) for site in by_site.index]
        with left:
            st.markdown("**New GPUs that each owner must buy alone**")
            show(capacity_figure(by_site), "capacity")
        with right:
            st.markdown(
                f"**Alone:** each owner runs every job at once on its own cards. If no card is free, the owner buys a new "
                f"{REFERENCE_CARD}. The {len(by_site)} owners buy **{capacity['gpus_alone']:,}** cards together.\n\n"
                f"**Pooled:** our router may move a job in place and time. Only a job that still misses its deadline needs "
                f"a new card. The pool buys **{capacity['gpus_pooled']:,}** cards.\n\n"
                f"**Not bought:** {capacity['gpus_not_bought']:,} cards. Making them emits "
                f"{fmt_number(capacity['embodied_kg_avoided'], 'kg CO2e')}.")
            if "gpus_alone_shifting" in capacity:
                st.markdown(f"**Alone, but with waiting:** if each owner may shift its jobs in time, the owners buy "
                            f"**{capacity['gpus_alone_shifting']:,}** cards.")
            if "gpus_not_bought_pooling_only" in capacity:
                extra = capacity.get("embodied_kg_avoided_pooling_only")
                made = f" Making them emits {fmt_number(extra, 'kg CO2e')}." if extra is not None else ""
                st.markdown(f"**Pooling alone** (the owners already wait) avoids "
                            f"**{capacity['gpus_not_bought_pooling_only']:,}** cards.{made} "
                            "This is the careful number. It is the headline at the top.")
        st.caption(
            "Assumed: the fleet, and the home site, the class and the deadline of each job. These numbers depend strongly on them: "
            "an owner whose jobs need more than its own cards can do must buy many. "
            + ("Every site has the same cards, so the owners differ only in their jobs. " if views.cards_at_each_site(data["fleet"]) else "")
            + "The scheduler does not optimise this number. It is a report.")

    # --- Work by card type ---
    work = results.get("work_h100_gpu_hours_by_card_type")
    if work:
        st.subheader("Which cards do the work?")
        left, right = st.columns([6, 5])
        with left:
            st.markdown("**Share of the work by card type (%)**")
            show(work_share_figure(views.work_share(work)), "work_share")
        with right:
            hours = pd.DataFrame.from_dict(work, orient="index").fillna(0.0)
            order = [c for c in CARD_TYPE_COLOUR if c in hours.index] + [c for c in hours.index if c not in CARD_TYPE_COLOUR]
            hours = hours.loc[order, [s for s in STRATEGIES if s in hours.columns]].rename(columns=STRATEGY_LABELS)
            st.markdown("Work in H100-equivalent GPU-hours:")
            st.dataframe(hours.rename_axis("Card type").style.format("{:,.0f}"), width="stretch")
            busy = results.get("busy_share", {})
            if busy:
                text = ", ".join(f"{STRATEGY_LABELS.get(s, s)} {share:.0%}" for s, share in busy.items())
                st.caption(f"Share of all card-hours of the week in which a card runs a job: {text}. "
                           "Old cards are slower, so the same work keeps them busy for longer.")
        same = " Every site has the same cards, so no card type belongs to one place." if views.cards_at_each_site(data["fleet"]) else ""
        st.caption(f"Assumed: the fleet (which cards exist).{same} Real: the speed of each card type (Epoch AI).")

    # --- Wear check ---
    wear_steps = [step for step in results.get("wear_steps", []) if {"ours", "operational"} <= set(step.get("summary", {}))]
    if wear_steps:
        st.subheader("What if wear is larger?")
        rows = []
        for step in wear_steps:
            wear_table = views.summary_table(step["summary"])
            wear_saved = views.savings(wear_table)
            rows.append({
                "Wear model": step.get("name", ""),
                "Our router (EUR)": wear_table.at["ours", "total_eur"],
                "Baseline (EUR)": wear_table.at["operational", "total_eur"],
                "Wear in our cost (EUR)": wear_table.at["ours", "wear_eur"],
                "Saved (EUR)": wear_saved["eur_saved"],
                "CO2 avoided (kg CO2e)": wear_saved["co2_kg_avoided"],
                "Cheapest strategy": " and ".join(STRATEGY_LABELS.get(s, s) for s in views.best_strategy(wear_table, "total_eur")),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Wear model").style.format("{:,.0f}", subset=[
            "Our router (EUR)", "Baseline (EUR)", "Wear in our cost (EUR)", "Saved (EUR)", "CO2 avoided (kg CO2e)"]), width="stretch")
        st.caption("Assumed: the wear model. The schedule is made again for each row. Only the scale of the failure curve changes.")

    # --- Move cost check ---
    moves = views.move_cost_table(results.get("move_cost_steps"))
    if moves is not None:
        st.subheader("What if moving a job costs more?")
        shown = moves.rename(columns={
            "move_eur": "Move cost (EUR for each job)", "ours_eur": "Our router (EUR)", "base_eur": "Baseline (EUR)",
            "eur_change_pct": "Cost against the baseline (%)", "co2_change_pct": "CO2 against the baseline (%)",
            "moved": "Jobs moved"}).set_index("Move cost (EUR for each job)")
        shown.index = [f"{value:.2f}" for value in shown.index]
        st.dataframe(shown.rename_axis("Move cost (EUR for each job)").style.format({
            "Our router (EUR)": "{:,.0f}", "Baseline (EUR)": "{:,.0f}", "Cost against the baseline (%)": "{:+.1f}",
            "CO2 against the baseline (%)": "{:+.1f}", "Jobs moved": "{:,.0f}"}), width="stretch")
        st.caption("Assumed: " + views.move_cost_sentence(moves, results.get("params", {}).get("move_eur", float("nan")))
                   + " The schedule is made again for each row. The baseline never moves a job.")


# --- Tab 2: live job queue -----------------------------------------------------------------------
job_queue_view = st.components.v2.component("job_queue", **job_queue.page_parts())


@st.cache_data(show_spinner=False)
def queue_film(changed: tuple, mode: str, _data: dict) -> dict | None:
    """Return the data of the live job queue. It is made one time for each set of files and each look of the page."""
    colours = {"home": COLOURS[mode]["blue"], "moved": COLOURS[mode]["orange"]}  # the colours of the tab 'Timeline'
    return job_queue.queue_data(_data["jobs"], _data["placements"], _data["fleet"], _data["sites"], _data["slots"],
                                _data["results"], colours)


def queue_tab(data: dict) -> None:
    """Tab 2: the week as a film. The jobs arrive, the router plans them, and the cards of each site run them."""
    st.subheader("The week as a film")
    st.markdown(
        "Every job of the week arrives at its real time. The router plans it when it arrives: a site, cards and a start time. "
        "Each site is a panel with one row for each of its GPUs. Pick a strategy to see where it puts the same jobs.")
    film = queue_film(data["changed"], MODE, data)
    if film is None:
        st.info(f"The job table, the placement table and the fleet do not fit together, so there is no film. {BUILD_HINT}")
        return
    job_queue_view(data=film, key="job_queue")
    scale = data["results"].get("scale")
    st.caption(
        "The film plays the result files again. It does not run the scheduler and it invents nothing. "
        "The numbers count each job when it arrives. At the end of the film they are the totals of the tab 'Savings'. Times are UTC."
        + (f" The saving times {scale['factor']:.1f} is an estimate for a cluster of {scale['real_cluster_gpus']:,} GPUs. "
           "We did not simulate a fleet of that size." if views.scale_sentence(scale) else ""))
    cards = views.cards_at_each_site(data["fleet"])
    st.caption(
        "Assumed: the fleet" + (f" (every site has the same cards: {cards})" if cards else "")
        + ", and the home site, the class and the deadline of each job. "
        "Real: the arrival time and the number of GPUs of each job, its length in the trace, "
        "and the day-ahead price and the carbon intensity next to each site.")


# --- Tab 3: timeline -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def timeline_bars(strategy: str, site: str, changed: tuple, _data: dict) -> pd.DataFrame:
    """Return the bars of one strategy and site (one row for each job and card)."""
    return views.card_bars(_data["placements"], _data["jobs"], strategy, site)


def timeline_figure(bars: pd.DataFrame, cards: pd.DataFrame, zone_slots: pd.DataFrame, signal: str,
                    colour_by: str, zone: str) -> go.Figure:
    """One row for each card with its jobs as bars, and the price (or carbon) of the zone above it."""
    signal_title = {"spot_eur_mwh": f"Day-ahead price in {zone} (EUR/MWh), real",
                    "ci_g_kwh": f"Carbon intensity in {zone} (g CO2e/kWh), real"}[signal]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.22, 0.78], subplot_titles=[signal_title, "Jobs on each card"])
    fig.add_trace(go.Scatter(
        x=naive(zone_slots["ts"]), y=zone_slots[signal], mode="lines", line={"color": INK_SOFT, "width": 1.5, "shape": "hv"},
        showlegend=False, hovertemplate="%{x|%a %d %b %H:%M}: %{y:,.1f}<extra></extra>"), row=1, col=1)
    label = dict(zip(cards["card"], cards["label"], strict=True))
    colours = ORIGIN_COLOUR if colour_by == "origin" else {CLASS_LABELS[c]: colour for c, colour in CLASS_COLOUR.items()}
    group = bars["origin"] if colour_by == "origin" else bars["job_class"].map(CLASS_LABELS).fillna("unknown")
    for name, colour in {**colours, "unknown": NEUTRAL}.items():
        part = bars[group == name]
        if part.empty:
            continue
        fig.add_trace(go.Bar(
            base=naive(part["start_ts"]), x=(part["end_ts"] - part["start_ts"]) / pd.Timedelta(milliseconds=1),
            y=part["card"].map(label), orientation="h", name=name, marker={"color": colour, "line": {"width": 0}},
            customdata=part[["job", "job_class", "home_site"]].fillna("unknown").assign(
                start=naive(part["start_ts"]).dt.strftime("%a %d %b %H:%M"), end=naive(part["end_ts"]).dt.strftime("%a %d %b %H:%M")),
            hovertemplate=("Job %{customdata[0]}<br>%{customdata[1]}, home %{customdata[2]}<br>"
                           "%{customdata[3]} to %{customdata[4]} UTC<extra>%{y}</extra>")), row=2, col=1)
    first = DEMO_START.tz_localize(None)
    last = max(DEMO_END.tz_localize(None), naive(bars["end_ts"]).max().ceil("D")) if len(bars) else DEMO_END.tz_localize(None)
    fig.update_layout(barmode="overlay", bargap=0.3)
    fig.update_xaxes(type="date", range=[first, last], tickformat="%a %d %b", dtick=24 * 3600 * 1000)
    fig.update_xaxes(title_text="Time (UTC)", row=2, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=cards["label"].tolist()[::-1], showgrid=False,
                     tickfont={"size": 10, "color": INK_SOFT}, range=[-0.5, len(cards) - 0.5], row=2, col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    fig.update_annotations(selector={"xref": "paper", "yanchor": "bottom"}, x=0, xanchor="left")  # titles at the left
    return style(fig, 320 + 15 * len(cards), legend_right=True)


def timeline_tab(data: dict) -> None:
    """Tab 3: one row for each card of one site, jobs as bars, with the price of the zone on the same time axis."""
    st.subheader("When and where the jobs run")
    sites = data["sites"].set_index("site")
    col = st.columns([2, 2, 3, 3])
    strategy = col[0].selectbox("Strategy", STRATEGIES, format_func=lambda s: STRATEGY_LABELS.get(s, s), key="tl_strategy")
    site = col[1].selectbox("Site", sites.index.tolist(), key="tl_site",
                            format_func=lambda s: f"{sites.at[s, 'city']} ({s}, {sites.at[s, 'zone']})")
    colour_by = col[2].radio("Colour of the bars", ["origin", "job_class"], horizontal=True, key="tl_colour",
                             format_func={"origin": "Home job or moved job", "job_class": "Job class"}.get)
    signal = col[3].radio("Line above the bars", ["spot_eur_mwh", "ci_g_kwh"], horizontal=True, key="tl_signal",
                          format_func={"spot_eur_mwh": "Price", "ci_g_kwh": "Carbon intensity"}.get)

    zone = sites.at[site, "zone"]
    cards = data["fleet"][data["fleet"]["site"] == site].sort_values("card").copy()
    cards["label"] = cards["card"].str.replace(f"{site}-", "", regex=False) + " " + cards["card_type"]
    bars = timeline_bars(strategy, site, data["changed"], data)
    slots = data["slots"]
    last = max(DEMO_END, bars["end_ts"].max().ceil("D")) if len(bars) else DEMO_END
    zone_slots = slots[(slots["zone"] == zone) & (slots["ts"] >= DEMO_START) & (slots["ts"] < last)].sort_values("ts")

    moved_in = int(bars.loc[bars["origin"] != "Job of this site", "job"].nunique())
    st.markdown(
        f"**{sites.at[site, 'city']}** has {len(cards):,} cards. With the strategy *{STRATEGY_LABELS.get(strategy, strategy)}* "
        f"they run {bars['job'].nunique():,} jobs. {moved_in:,} of these jobs come from another site.")
    show(timeline_figure(bars, cards, zone_slots, signal, colour_by, zone), "timeline")
    st.caption(
        "Each bar is one job on one card. A job with more than one GPU has one bar on each of its cards. "
        f"Times are UTC. Jobs arrive from {DEMO_START:%a %d %b} to {DEMO_END - SLOT:%a %d %b}. A job that waits can run after that week.")
    st.caption(
        f"Assumed: the cards of this site, the home site and the class of each job, and the fee of "
        f"{sites.at[site, 'adder_eur_mwh']:.0f} EUR/MWh that the cost model adds to the price. "
        "Real: the price, the carbon intensity, and the size, length and arrival time of each job.")


# --- Tab 4: cross-zone replay --------------------------------------------------------------------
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


def default_replay_day(old: tuple, new: tuple, work_h100_h: float, job_class: str, params: Params, data: dict):
    """Return the first day of the demo week on which the cheaper card changes (None if there is no such day)."""
    for day in pd.date_range(DEMO_START, DEMO_END - pd.Timedelta(days=1), freq="D"):
        replay = replay_day(old, new, f"{day:%Y-%m-%d}", work_h100_h, job_class, params, data["changed"], data)
        if views.winner_changes(replay, SLOT) >= 1:
            return day.date()
    return None


def replay_figure(replay: pd.DataFrame, zone_slots: pd.DataFrame, names: dict, zones: dict, chosen: pd.Timestamp) -> go.Figure:
    """Three rows on one time axis: the total cost on each card, the cheaper card, the prices of the two zones."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.5, 0.08, 0.42],
                        subplot_titles=["Total cost of the job if it starts at this time (EUR)", "The cheaper card",
                                        "Day-ahead price of the two zones (EUR/MWh), real"])
    for option, colour in OPTION_COLOUR.items():
        rows = replay[replay["option"] == option]
        fig.add_trace(go.Scatter(
            x=naive(rows["ts"]), y=rows["total_eur"], mode="lines", name=names[option], legendgroup=option,
            line={"color": colour, "width": 2}, hovertemplate="%{y:.3f} EUR<extra>" + names[option] + "</extra>"), row=1, col=1)
        price = zone_slots[zone_slots["zone"] == zones[option]]
        fig.add_trace(go.Scatter(
            x=naive(price["ts"]), y=price["spot_eur_mwh"], mode="lines", name=zones[option], legendgroup=option,
            showlegend=False, line={"color": colour, "width": 2, "shape": "hv"},
            hovertemplate="%{y:,.1f} EUR/MWh<extra>" + zones[option] + "</extra>"), row=3, col=1)
        other = zone_slots[zone_slots["zone"] != zones[option]]["spot_eur_mwh"]
        higher = other.empty or price["spot_eur_mwh"].iloc[-1] >= other.iloc[-1]
        fig.add_annotation(x=naive(price["ts"]).iloc[-1], y=price["spot_eur_mwh"].iloc[-1], text=zones[option],
                           showarrow=False, xanchor="left", xshift=6, yanchor="bottom" if higher else "top", row=3, col=1)
    runs = views.winner_runs(replay, SLOT)
    for run in runs.itertuples():
        start, end = run.start.tz_localize(None), run.end.tz_localize(None)
        fig.add_trace(go.Bar(
            base=[start], x=[(end - start) / pd.Timedelta(milliseconds=1)], y=["cheaper"], orientation="h", showlegend=False,
            marker={"color": OPTION_COLOUR[run.winner], "line": {"color": SURFACE, "width": 2}},
            text="old" if run.winner == "old card" else "new", textposition="inside", insidetextanchor="middle",
            textfont={"color": ON_PALE if run.winner == "old card" else ON_STRONG, "size": 11},
            hovertemplate=f"{names[run.winner]}<br>{start:%H:%M} to {end:%H:%M} UTC<extra></extra>"), row=2, col=1)
    fig.add_vline(x=chosen.tz_localize(None), line={"color": INK_SOFT, "width": 1})
    day = replay["ts"].min().tz_localize(None)
    fig.update_layout(barmode="overlay", hovermode="x unified", uniformtext={"minsize": 10, "mode": "hide"})
    fig.update_xaxes(type="date", range=[day, day + pd.Timedelta(days=1)], tickformat="%H:%M", dtick=3 * 3600 * 1000)
    fig.update_xaxes(title_text="Start time of the job (UTC)", row=3, col=1)
    fig.update_yaxes(title_text="EUR", rangemode="tozero", tickformat=".2f", row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=2, col=1)
    fig.update_yaxes(title_text="EUR/MWh", rangemode="tozero", row=3, col=1)
    fig.update_annotations(selector={"xref": "paper", "yanchor": "bottom"}, x=0, xanchor="left")  # titles at the left
    return style(fig, 660, legend_right=True, right=70)


def replay_split_figure(at_slot: pd.DataFrame, names: dict) -> go.Figure:
    """Stacked bars: the cost of the job on each card at one start slot, split into electricity, carbon and wear."""
    part_names = {"elec_eur": "Electricity", "carbon_eur": "Carbon price", "wear_eur": "Wear"}
    rows = at_slot.set_index("option").loc[list(OPTION_COLOUR)]
    labels = [names[option] for option in rows.index]
    fig = go.Figure()
    for column in REPLAY_PARTS:
        part = part_names[column]
        fig.add_trace(go.Bar(
            y=labels, x=rows[column], name=part, orientation="h", width=0.45,
            marker={"color": PART_COLOUR[part], "line": {"color": SURFACE, "width": 2}},
            hovertemplate="%{y}<br>" + part + ": %{x:.3f} EUR<extra></extra>"))
    for label, total in zip(labels, rows["total_eur"], strict=True):
        fig.add_annotation(y=label, x=total, text=f"<b>{total:.3f} EUR</b>", showarrow=False, xanchor="left", xshift=6)
    fig.update_layout(barmode="stack", barcornerradius=4)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="EUR for the job", range=[0, rows["total_eur"].max() * 1.25], tickformat=".2f")
    return style(fig, 240)


def replay_tab(data: dict) -> None:
    """Tab 4: an old card in a cheap zone against a new card in a dear zone, over one real day."""
    st.subheader("Old card in a cheap zone against new card in a dear zone")
    st.markdown(
        "Both cards get the same job. The old card needs more hours and more energy for it. "
        "It wins only when the electricity in its zone is cheap enough. The chart replays one real day: "
        "for each start time it shows what the job costs on each card.")
    fleet, sites, specs, slots = data["fleet"], data["sites"].set_index("site"), data["specs"], data["slots"]
    params = model_params(data["results"])
    pairs = list(fleet.groupby(["site", "card_type"], sort=False).size().index)

    def pair_name(pair: tuple) -> str:
        return f"{pair[1]} in {sites.at[pair[0], 'city']} ({sites.at[pair[0], 'zone']})"

    def first_pair(wanted: list) -> int:
        return next((pairs.index(pair) for pair in wanted if pair in pairs), 0)

    col = st.columns([3, 3, 2, 2, 2])
    old = col[0].selectbox("Old card (cheap zone)", pairs, format_func=pair_name, key="cz_old",
                           index=first_pair([("lulea-dc", "A100"), ("lulea-dc", "V100")]))
    new = col[1].selectbox("New card (dear zone)", pairs, format_func=pair_name, key="cz_new",
                           index=first_pair([("frankfurt-dc", "H100"), ("malmo-dc", "H100")]))
    work = col[2].number_input("Work (H100-hours)", min_value=0.25, max_value=8.0, value=1.0, step=0.25, key="cz_work")
    job_class = col[3].selectbox("Job class", list(SPEED_COLUMN), format_func=CLASS_LABELS.get, key="cz_class")

    # The day must leave room for the slower card to finish inside the slot table.
    longest = max(card_hours(specs, card_type, work, job_class) for _, card_type in (old, new))
    first_day = slots["ts"].min().date()
    last_day = (slots["ts"].max() - pd.Timedelta(hours=longest) - pd.Timedelta(days=1)).date()
    found = default_replay_day(old, new, work, job_class, params, data)
    day = col[4].date_input("Day", value=found or DEMO_START.date(), min_value=first_day, max_value=last_day,
                            key=f"cz_day_{old}_{new}_{work}_{job_class}")
    if found is None:
        st.info("For these two cards the cheaper card does not change on any day of the demo week. Pick another pair or day.")

    replay = replay_day(old, new, f"{day:%Y-%m-%d}", work, job_class, params, data["changed"], data)
    names = {"old card": f"Old card: {pair_name(old)}", "new card": f"New card: {pair_name(new)}"}
    zones = {"old card": sites.at[old[0], "zone"], "new card": sites.at[new[0], "zone"]}
    if zones["old card"] == zones["new card"]:
        st.info("Both cards are in the same zone, so they pay the same price. Only the cards differ.")
    day_start = pd.Timestamp(day, tz="UTC")
    zone_slots = slots[slots["zone"].isin(zones.values()) & (slots["ts"] >= day_start)
                       & (slots["ts"] < day_start + pd.Timedelta(days=1))].sort_values("ts")

    runs = views.winner_runs(replay, SLOT)
    total = replay.pivot(index="ts", columns="option", values="total_eur")
    old_wins = int((total["old card"] < total["new card"]).sum())
    times = total.index.tolist()
    best = views.biggest_lead(replay, "old card") if old_wins else times[0]
    st.markdown(
        f"**{day:%A %d %B %Y}.** The old card is cheaper for {old_wins} of {len(times)} start times. "
        f"The cheaper card changes {len(runs) - 1} time{'s' if len(runs) != 2 else ''} on this day.")
    chosen = st.select_slider("Start time for the cost split below (UTC)", options=times, value=best,
                              format_func=lambda ts: f"{ts:%H:%M}", key=f"cz_slot_{old}_{new}_{work}_{job_class}_{day}")
    show(replay_figure(replay, zone_slots, names, zones, chosen), "replay")

    at_slot = replay[replay["ts"] == chosen]
    row = at_slot.set_index("option")
    st.markdown(f"**Cost split for a start at {chosen:%H:%M} UTC.** The work is {work:g} H100-hour{'s' if work != 1 else ''} "
                f"of {CLASS_LABELS[job_class]} on one GPU.")
    left, right = st.columns([6, 5])
    with left:
        show(replay_split_figure(at_slot, names), "replay_split")
    with right:
        facts = pd.DataFrame({
            "Hours for the job": row["hours"], "Energy (kWh)": row["energy_kwh"], "CO2 (kg CO2e)": row["co2_kg"],
            "Electricity (EUR)": row["elec_eur"], "Carbon price (EUR)": row["carbon_eur"], "Wear (EUR)": row["wear_eur"],
            "Total (EUR)": row["total_eur"]}).loc[list(OPTION_COLOUR)]
        facts.index = ["Old card", "New card"]
        st.dataframe(facts.T.style.format("{:.3f}"), width="stretch")
    adders = {option: sites.at[pair[0], "adder_eur_mwh"] for option, pair in (("old card", old), ("new card", new))}
    if adders["old card"] == adders["new card"]:
        fee = f"{adders['old card']:.0f} EUR/MWh at both sites"
    else:
        fee = f"{adders['old card']:.0f} EUR/MWh at the old card's site, {adders['new card']:.0f} EUR/MWh at the new card's site"
    st.caption(
        f"Assumed: the two cards (their age and value come from the invented fleet), the wear model, the PUE of each site, "
        f"and the fee added to the price ({fee}). Real: the prices, the carbon intensity, the temperature and the card speeds. "
        f"Carbon price: {params.carbon_price_eur_t:,.2f} EUR/t. The cost of moving the data is left out: both cards get the same job.")


# --- Tab 5: one job ------------------------------------------------------------------------------
def pick_random_job(job_ids: list) -> None:
    """Put a random job in the job picker."""
    st.session_state["job_pick"] = random.choice(job_ids)


def job_tab(data: dict) -> None:
    """Tab 5: one job, where each strategy put it, and one sentence built from the numbers."""
    st.subheader("Why did this job run there?")
    jobs, placements = data["jobs"], data["placements"]
    sites = data["sites"].set_index("site")
    job_ids = jobs.loc[jobs["job"].isin(placements["job"]), "job"].tolist()
    if not job_ids:
        st.warning(f"No job of the job table is in the placement table. {BUILD_HINT}")
        return
    col = st.columns([3, 1, 4])
    job_id = col[0].selectbox("Job", job_ids, key="job_pick")
    col[1].markdown("&nbsp;")
    col[1].button("Random job", on_click=pick_random_job, args=(job_ids,), key="job_random")

    job = jobs[jobs["job"] == job_id].iloc[0]
    rows = placements[placements["job"] == job_id].set_index("strategy")
    if {"ours", "operational"} <= set(rows.index):
        st.info(views.job_sentence(job, rows.loc["ours"], rows.loc["operational"], sites["city"].to_dict()))
    st.caption("This sentence is a template that is filled with the numbers below. No language model writes it.")

    left, right = st.columns([4, 7])
    with left:
        st.markdown("**The job**")
        facts = [
            ("Job class", CLASS_LABELS.get(job["job_class"], job["job_class"]), "assumed"),
            ("GPUs", f"{int(job['k_gpus'])}", "real"),
            ("Memory for each GPU", f"{job['mem_gb']:.1f} GB", "real"),
            ("Work", f"{job['work_h100_h']:.3f} H100-hours", "real length, our speed table"),
            ("Arrives", f"{job['submit_ts']:%a %d %b %H:%M} UTC", "real, moved onto the demo week"),
            ("Deadline", f"{job['deadline_ts']:%a %d %b %H:%M} UTC", "assumed"),
            ("Home site", f"{sites['city'].get(job['home_site'], job['home_site'])} ({job['home_site']})", "assumed"),
            ("Data must stay at home", "yes" if job["stay_local"] else "no", "assumed"),
            ("Number format", str(job["precision"]), "assumed"),
        ]
        if "trace_gpu_type" in job.index:
            facts.append(("GPU type in the trace", str(job["trace_gpu_type"]), "real"))
        if "trace_duration_h" in job.index:
            facts.append(("Length in the trace", f"{job['trace_duration_h']:.2f} h", "real"))
        st.table(pd.DataFrame(facts, columns=["Field", "Value", "Real or assumed"]).set_index("Field"))
    with right:
        st.markdown("**Where each strategy put it**")
        placed = rows.reindex([s for s in STRATEGIES if s in rows.index])
        shown = pd.DataFrame({
            "Site": placed["site"].map(lambda s: sites["city"].get(s, "not placed")),
            "Card type": placed["card_type"],
            "Start (UTC)": placed["start_ts"].dt.strftime("%a %d %b %H:%M"),
            "End (UTC)": placed["end_ts"].dt.strftime("%a %d %b %H:%M"),
            "Total (EUR)": placed["total_eur"], "Electricity (EUR)": placed["elec_eur"],
            "Carbon price (EUR)": placed["carbon_eur"], "Wear (EUR)": placed["wear_eur"],
            "Moving data (EUR)": placed["move_eur"], "CO2 (kg CO2e)": placed["co2_kg"], "Energy (kWh)": placed["energy_kwh"],
            "Missed deadline rule": placed["fallback"].map({True: "yes", False: "no"}),
        })
        shown.index = [STRATEGY_LABELS.get(s, s) for s in shown.index]
        numbers = shown.select_dtypes("number").columns
        shown[numbers] = shown[numbers].map(lambda value: "-" if pd.isna(value) else f"{value:.3f}")
        st.table(shown.fillna("-").astype(str).T)
    st.caption("Assumed: the job class, the deadline, the home site, the number format and if the data must stay at home. "
               "Real: the number of GPUs, the memory, the length and the arrival time (Alibaba 2020 trace).")


# --- Tab 6: real and assumed ---------------------------------------------------------------------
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
    "No language model. The sentence in the tab 'One job' is a template.",
    "No map. A bar chart shows the same numbers.",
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
         f"{cluster}It is the cluster that the jobs come from. The four groups are our reading of its card types. See the table below."),
        ("The fleet: cards, servers, ages", "Assumed", "config/fleet.csv", fleet_note),
        ("Which card of today stands for each group", "Assumed", "Our rule",
         "The real cluster has the cards of 2020. We put cards of today in their place. See the table below."),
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
        ("Restart, start and move costs", "Assumed", "Flat values", "See the table of model numbers below."),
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
    return pd.DataFrame(rows).set_index("Name")


def facts_tab(data: dict) -> None:
    """Tab 6: what is real, what is assumed, what is not modelled."""
    results = data["results"]
    st.subheader("What is real, what is assumed")
    st.markdown("The grid data and the jobs are **real**. The fleet, the wear model and the deadlines are **assumed**. "
                "So the savings are the result of a model, not a measurement.")
    st.table(facts_table(data))

    st.subheader("The cards at each site")
    st.markdown(views.fleet_sentence(data["fleet"]) or "The sites do not have the same cards. See the fleet table at the end of this tab.")
    mix = views.mix_table(mix_shares(), CARD_GROUP, TRACE_GROUP).rename(columns={
        "group": "Group of cards", "cards_in_real_cluster": "Cards in the real cluster (2020)",
        "cards_of_today": "Cards of today in our fleet", "real_cluster_pct": "Share in the real cluster (%)",
        "our_site_pct": "Share at each of our sites (%)"})
    st.dataframe(mix.style.format({"Share in the real cluster (%)": "{:.1f}", "Share at each of our sites (%)": "{:.1f}"}),
                 hide_index=True, width="content")
    st.caption("Real: the share in the real cluster (GPUs counted in the machine table of the trace). "
               "Assumed: the four groups, and which cards of today stand for each group. "
               "MISC is the name of the trace for older card types. "
               "Our shares are not the same as the real ones because one site is small and its cards come in whole servers.")

    st.subheader("The numbers of the cost model in this run")
    st.table(params_table(results))
    st.caption(f"Assumed: every number in this table except the carbon price and the shape of the failure curve. "
               f"Results made at {results.get('made_at', 'an unknown time')}.")

    st.subheader("Not modelled")
    st.markdown("\n".join(f"- {line}" for line in NOT_MODELLED))

    st.subheader("The tables behind the fleet")
    with st.expander("Sites (assumed: type, PUE, fee, stays on)"):
        st.dataframe(data["sites"].set_index("site"), width="stretch")
    with st.expander("Card types (real: Epoch AI. Assumed: idle power, and every row with is_mock = True)"):
        st.dataframe(data["specs"].set_index("card_type"), width="stretch")
    with st.expander("Fleet by site and card type (assumed)"):
        fleet = data["fleet"].groupby(["site", "card_type"]).agg(
            cards=("card", "size"), mean_age_full_load_hours=("age_flh", "mean"), mean_value_eur=("value_eur", "mean"))
        st.dataframe(fleet.style.format("{:,.0f}"), width="stretch")


# --- The page ------------------------------------------------------------------------------------
def main() -> None:
    """Draw the page: title, warnings, and the six tabs."""
    st.title("Idle-GPU router")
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

    st.markdown("We send each compute job to a GPU that already exists and is idle, at the place and hour where power is "
                "cheap and clean. This page shows one week: real jobs, real prices and real grid carbon, on an **assumed** fleet. "
                + (views.fleet_sentence(data["fleet"]) or ""))
    if results.get("slots_are_mock"):
        st.error("WARNING: the prices, carbon intensity and temperature are MOCK data. They are invented. No number on this page is real.")
    if results.get("jobs_are_mock"):
        st.error("WARNING: the jobs are MOCK data. They are invented. No number on this page is real.")
    known = data["placements"]["job"].isin(data["jobs"]["job"]).mean()
    if known < 1:
        st.warning(f"The job table and the placement table do not match: {1 - known:.0%} of the placed jobs are not in the job table. "
                   f"The job table is newer. Run `python -m src.schedule` again. Until then the tabs 'Timeline' and 'One job' are not complete.")
    if "carbon_step" in st.session_state and not results.get("carbon_price_steps"):
        del st.session_state["carbon_step"]

    for tab, draw in zip(st.tabs(TABS), [savings_tab, queue_tab, timeline_tab, replay_tab, job_tab, facts_tab], strict=True):
        with tab:
            draw(data)


main()
