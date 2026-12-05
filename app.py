"""The app: pick the best data center site and start hour for one compute job.

Run:  streamlit run app.py

The app reads grid.parquet, forecast.parquet and replay.parquet from data/ (your own build).
If they are not there, it reads the small saved copy of real data in saved_data/.
If that is not there, it makes MOCK data and shows a clear warning.

The look of the page is in .streamlit/config.toml and in src/style.py.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import contracts, job_queue, style
from src import replay as replay_module
from src.advice import best_per_site, change_pct, explain, reference_row
from src.contracts import FORECAST_PATH, GRID_PATH, ZONES, Job, Weights, load_forecast, load_grid, load_sites
from src.forecast import DECISION_HOUR_UTC, MARKET_TZ, backtest, scores
from src.mock import make_mock_grid
from src.rank import candidates, has_room, score
from src.wear import BASE_UTILISATION, GPU_PRICE_EUR, wear_per_hour

MAIN_STRATEGIES = ["Lowest price", "Lowest carbon", replay_module.OURS]
FACTOR_TITLES = {"cost_eur": "Electricity cost (EUR)", "co2_kg": "CO2 from electricity (kg)",
                 "wear_eur": "Hardware wear (EUR)"}

NO_TOOLBAR = {"displayModeBar": False}  # the charts do not show the Plotly buttons

st.set_page_config(page_title="Best data center for your job", layout="wide")
st.html(style.PAGE_CSS)
MODE = style.page_mode(st.context.theme.type)  # "light" or "dark": the charts follow the page
SITE_COLOUR, CHART = style.SITE_COLOURS[MODE], style.CHART_COLOURS[MODE]
# The animated job queue is a small web component. Its three parts are files in src/.
job_queue_view = st.components.v2.component("job_queue", **job_queue.page_parts())


# --- Data ----------------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Return (grid, forecast, sites). Use mock data if the real files are not there."""
    sites = load_sites()
    folder = contracts.data_folder()
    if folder is not None:
        return load_grid(folder / GRID_PATH.name), load_forecast(folder / FORECAST_PATH.name), sites
    grid = make_mock_grid(days=30)
    return grid, backtest(grid, days=8), sites


@st.cache_data
def load_replay(is_mock: bool):
    """Return the replay results. Real data: read the file. Mock data: run a short replay now."""
    folder = contracts.data_folder()
    if not is_mock and folder is not None and (folder / replay_module.REPLAY_PATH.name).exists():
        return pd.read_parquet(folder / replay_module.REPLAY_PATH.name)
    grid, forecast, sites = load_data()
    days = replay_module.complete_days(forecast)[-7:]
    return replay_module.replay(grid, forecast, sites, replay_module.make_jobs(forecast, days))


@st.cache_data
def load_queue(is_mock: bool, mode: str):
    """Return the data for the animated job queue. Streamlit keeps it, so the film does not start again."""
    _, _, sites = load_data()
    return job_queue.queue_data(load_replay(is_mock), sites, style.SITE_COLOURS[mode])


@st.cache_data
def job_tables(day, power_kw: float, duration_h: int, first_hour: int, last_hour: int, busy: tuple):
    """Return (plan table, real table) for one job: every site and start hour.

    The plan table uses what was known on the day before. The real table uses what happened.
    `busy` is the share of each site that other customers use, in the order of the site table.
    """
    grid, forecast, sites = load_data()
    sites = sites.assign(base_load_kw=sites["capacity_kw"] * busy)  # the wear model reads this column
    plan = forecast[forecast["made_at"] == day]
    day_start = plan["ts"].min()
    job = Job(power_kw, duration_h, day_start + pd.Timedelta(hours=first_hour), day_start + pd.Timedelta(hours=last_hour))
    real_hours = grid[grid["ts"].between(plan["ts"].min(), plan["ts"].max())]
    return candidates(plan, sites, job, wear_per_hour), candidates(real_hours, sites, job, wear_per_hour)


def local_time(ts) -> str:
    return pd.Timestamp(ts).tz_convert(MARKET_TZ).strftime("%a %d %b, %H:%M")


# --- Charts --------------------------------------------------------------------------------
def bar_panels(titles: list[str], names: list[str], values: list[pd.Series], colours: list[str], label: str,
               hover: str) -> go.Figure:
    """Small bar charts side by side, with one bar for each name and the value at the end of each bar.

    `values` has one list of numbers for each chart. `label` and `hover` are the number formats.
    """
    figure = make_subplots(rows=1, cols=len(titles), subplot_titles=titles, shared_yaxes=True, horizontal_spacing=0.05)
    for column_number, numbers in enumerate(values, start=1):
        figure.add_trace(
            go.Bar(y=names, x=numbers, orientation="h", marker={"color": colours, "cornerradius": 4},
                   text=numbers.map(label.format), textposition="outside", cliponaxis=False,
                   hovertemplate="%{y}: %{x:" + hover + "}<extra></extra>", showlegend=False),
            row=1, col=column_number,
        )
        # Leave room for the number labels at the ends of the bars.
        low, high = min(numbers.min(), 0), max(numbers.max(), 0)
        room = 0.3 * max(high - low, 1e-9)
        figure.update_xaxes(range=[low - room if low < 0 else 0, high + room], row=1, col=column_number)
    # Each bar has its number, so the chart needs no grid and no axis numbers.
    figure = style.tidy(figure, MODE, height=70 + 34 * len(names))
    figure.update_xaxes(showgrid=False, showticklabels=False, zeroline=True)
    return figure.update_yaxes(showgrid=False)


def factor_chart(per_site: pd.DataFrame, city: dict, best_zone: str) -> go.Figure:
    """Three small bar charts: the cost, the CO2 and the wear of the best start at each site.

    The recommended site has its colour. The other sites are grey.
    """
    rows = per_site.iloc[::-1]  # Plotly draws the first row at the bottom
    colours = [SITE_COLOUR[zone] if zone == best_zone else CHART["muted"] for zone in rows["zone"]]
    return bar_panels(list(FACTOR_TITLES.values()), [city[zone] for zone in rows["zone"]],
                      [rows[column] for column in FACTOR_TITLES], colours, label="{:,.1f}", hover=",.2f")


def timeline_chart(plan: pd.DataFrame, column: str, title: str, best: pd.Series, duration_h: int, city: dict) -> go.Figure:
    """One line for each site over the hours of the day. The chosen time window is grey."""
    figure = go.Figure()
    for zone in ZONES:
        part = plan[plan["zone"] == zone].sort_values("ts")
        chosen = zone == best["zone"]
        figure.add_trace(go.Scatter(
            x=part["ts"].dt.tz_convert(MARKET_TZ), y=part[column], name=city[zone], mode="lines",
            line={"color": SITE_COLOUR[zone], "width": 3.5 if chosen else 2},
            hovertemplate="%{y:,.0f}<extra>" + city[zone] + "</extra>",
        ))
    start = best["start_ts"].tz_convert(MARKET_TZ)
    figure.add_vrect(x0=start, x1=start + pd.Timedelta(hours=duration_h), fillcolor=CHART["shade"],
                     line_width=0, annotation_text="the job runs here", annotation_position="top left")
    figure.update_layout(title={"text": title, "font": {"size": 14}}, hovermode="x unified",
                         legend={"orientation": "h", "y": -0.25})
    figure.update_xaxes(tickformat="%H:%M", title_text="Hour of the day (Central European time)", showgrid=False)
    figure.update_yaxes(rangemode="tozero")
    return style.tidy(figure, MODE, height=330)


def replay_chart(table: pd.DataFrame) -> go.Figure:
    """Three small bar charts: the change of each strategy against the reference, in percent.

    Our strategy is blue. The other strategies are grey.
    """
    measures = {"cost_eur_vs_ref_pct": "Electricity cost", "co2_kg_vs_ref_pct": "CO2 from electricity",
                "wear_eur_vs_ref_pct": "Hardware wear"}
    rows = table.loc[[name for name in MAIN_STRATEGIES if name in table.index]].iloc[::-1]
    colours = [CHART["accent"] if name == replay_module.OURS else CHART["muted"] for name in rows.index]
    return bar_panels([f"{name}, change in %" for name in measures.values()], list(rows.index),
                      [rows[column] for column in measures], colours, label="{:+.0f} %", hover="+.1f")


def share_chart(share: pd.DataFrame, city: dict) -> go.Figure:
    """One bar for each strategy: the share of the job energy that went to each site."""
    share = share.iloc[::-1]
    figure = go.Figure()
    for zone in [zone for zone in ZONES if zone in share.columns]:
        # A thin line in the colour of the page keeps the parts of a bar apart.
        figure.add_trace(go.Bar(y=share.index, x=share[zone], name=city[zone], orientation="h",
                                marker={"color": SITE_COLOUR[zone], "line": {"color": CHART["surface"], "width": 2}},
                                hovertemplate="%{y}: %{x:.0f} % in " + city[zone] + "<extra></extra>"))
    figure.update_layout(barmode="stack", xaxis_title="Share of the job energy, in %",
                         legend={"orientation": "h", "y": -0.3, "traceorder": "normal"})
    figure.update_yaxes(showgrid=False)
    return style.tidy(figure, MODE, height=110 + 40 * len(share))


# --- Page ----------------------------------------------------------------------------------
grid, forecast, sites = load_data()
city = dict(zip(sites["zone"], sites["city"], strict=True))
is_mock = bool(grid["is_mock"].any() or forecast["is_mock"].any())

st.title("Best data center for your compute job")
st.caption("We rank five European sites by electricity price, carbon emissions and hardware wear. You set the weights.")
if is_mock:
    st.error("MOCK DATA. The prices, the carbon values and the temperatures on this page are invented. "
             "Run `python -m src.build_grid`, `python -m src.forecast` and `python -m src.replay` to get real data.")

days = replay_module.complete_days(forecast)
if not days:
    st.error("The forecast file has no complete day. Run `python -m src.forecast` again.")
    st.stop()
day_start = forecast.groupby("made_at")["ts"].min()
if contracts.data_folder() == contracts.SAVED_DIR:
    first_day, last_day = (day_start[day].tz_convert(MARKET_TZ) for day in (days[0], days[-1]))
    st.caption(f"Real grid data from {first_day.day} {first_day:%B} to {last_day.day} {last_day:%B %Y}. "
               "This is the saved copy in the folder `saved_data/`. The README says how to get newer data.")

with st.sidebar:
    st.header("Your job")
    day = st.selectbox("Day of the job", days[::-1], format_func=lambda d: local_time(day_start[d])[:10])
    power_kw = st.number_input("Power (kW of IT load)", min_value=1.0, max_value=150.0, value=50.0, step=5.0)
    duration_h = st.slider("Duration (hours)", 1, 23, 4)
    first_hour, last_hour = st.slider("The job can run between these hours of the day", 0, 24, (0, 24))
    st.header("What is important to you?")
    weights = Weights(price=st.slider("Low price", 0, 10, 5), carbon=st.slider("Low carbon", 0, 10, 5),
                      wear=st.slider("Low hardware wear", 0, 10, 5))
    st.caption("0 = not important. 10 = very important. Only the ratio between the three values matters.")
    with st.expander("How full is each site?"):
        st.caption("The share of each site that other customers use, in %. A full site runs hotter, so one more job "
                   "causes more wear there. 50 % for all sites is our assumption.")
        busy = tuple(st.slider(city[zone], 0, 95, round(100 * BASE_UTILISATION), step=5, key=f"busy_{zone}") / 100
                     for zone in sites["zone"])

if last_hour - first_hour < duration_h:
    st.warning("The time window is shorter than the job. Make the window longer or the job shorter.")
    st.stop()
if weights.price + weights.carbon + weights.wear == 0:
    st.warning("Set one weight or more above zero.")
    st.stop()

plan_table, real_table = job_tables(day, power_kw, duration_h, first_hour, last_hour, busy)
with_room = sites.loc[has_room(sites.assign(base_load_kw=sites["capacity_kw"] * busy), power_kw), "zone"]
plan_table = plan_table[plan_table["zone"].isin(with_room)]  # the job must fit in the free part of the site
if plan_table.empty:
    st.warning("There is no data for this day and time window, or no site has enough free capacity.")
    st.stop()
ranked = score(plan_table, weights)
best, reference = ranked.iloc[0], reference_row(plan_table)
per_site = best_per_site(ranked).set_index("zone").reindex([zone for zone in ZONES if zone in set(ranked["zone"])]).reset_index()

placements = load_replay(is_mock)
totals = replay_module.summary(placements)
n_days, n_jobs = placements["made_at"].nunique(), int(totals["jobs"].iloc[0])
replay_is_mock = bool(placements["is_mock"].any())
replay_kind = "MOCK" if replay_is_mock else "real"
if replay_is_mock and not is_mock:
    st.error("MOCK DATA. This replay file was made from invented grid data. Run `python -m src.replay` again.")

pick_tab, queue_tab, replay_tab, about_tab = st.tabs(["Pick a site", "Live job queue", "Replay of the last weeks",
                                                      "About the data"])

with pick_tab:
    with st.container(border=True):
        st.caption("Recommendation for your job")
        st.subheader(f"Run the job in {city[best['zone']]}, start {local_time(best['start_ts'])}")
        st.write(explain(best, reference, city))
        columns = st.columns(4)
        for box, (column, title) in zip(columns, FACTOR_TITLES.items(), strict=False):
            delta = None if reference is None else change_pct(best[column], reference[column])
            box.metric(title, f"{best[column]:,.1f}",
                       None if delta is None or pd.isna(delta) else f"{delta:+.0f} % vs Frankfurt now", delta_color="inverse")
        columns[3].metric("CO2 in worn hardware (kg)", f"{best['wear_kg_co2e']:,.2f}")
        st.caption(f"The plan uses what was known at {DECISION_HOUR_UTC}:00 UTC on the day before: the day-ahead prices "
                   "(real) and our carbon forecast. Times are Central European time.")

    real = real_table[(real_table["zone"] == best["zone"]) & (real_table["start_ts"] == best["start_ts"])]
    if len(real):
        real = real.iloc[0]
        st.info(f"**What really happened on that day:** the job caused {real['co2_kg']:,.1f} kg CO2 from electricity. "
                f"Our forecast said {best['co2_kg']:,.1f} kg. The electricity cost was {real['cost_eur']:,.1f} EUR. "
                f"The plan said {best['cost_eur']:,.1f} EUR.")

    st.subheader("The best start at each site")
    st.caption(f"{city[best['zone']]} is the recommended site. It has its colour. Lower is better.")
    st.plotly_chart(factor_chart(per_site, city, best["zone"]), width="stretch", config=NO_TOOLBAR)

    st.subheader("The day, hour by hour")
    plan_day = forecast[forecast["made_at"] == day]
    left, right = st.columns(2)
    left.plotly_chart(timeline_chart(plan_day, "price_eur_mwh", "Day-ahead price (EUR/MWh)", best, duration_h, city),
                      width="stretch", config=NO_TOOLBAR)
    right.plotly_chart(timeline_chart(plan_day, "ci_g_kwh", "Carbon intensity forecast (g CO2e/kWh)", best, duration_h, city),
                       width="stretch", config=NO_TOOLBAR)

    with st.expander("Table: the best start at each site"):
        table = per_site.assign(site=per_site["zone"].map(city), start=per_site["start_ts"].map(local_time))
        st.dataframe(table[["site", "start", "cost_eur", "co2_kg", "wear_eur", "wear_kg_co2e", "score"]].round(2),
                     hide_index=True, width="stretch")

with queue_tab:
    st.subheader("Simulated job queue")
    st.caption(f"This is a film of the replay: {n_jobs} invented jobs over {n_days} days, with {replay_kind} grid data. "
               f"The jobs of the next day arrive at {DECISION_HOUR_UTC}:00 UTC. The router places them one after the other. "
               "Then they run. At speed 1×, one second is one hour.")
    queue = load_queue(is_mock, MODE)
    if queue is None:
        st.info("The replay has no jobs to show. Run `python -m src.replay` again.")
    else:
        job_queue_view(data=queue, key="job_queue")
    st.caption(f"The numbers count a job when it is finished. The arrows compare with the reference strategy "
               f"**{replay_module.REFERENCE}**, for the same jobs. Other customers use {BASE_UTILISATION:.0%} of each site "
               "(assumption). The queue does not use the inputs in the sidebar.")

with replay_tab:
    st.subheader(f"{n_jobs} invented jobs over {n_days} days, with {replay_kind} grid data")
    st.write("Each strategy placed the same jobs. Each site has a capacity limit. Only the reference strategy "
             "**Always Frankfurt, start at once** has no limit. The bars show the change against this reference. Lower is better.")
    shown = [name for name in [replay_module.REFERENCE, *MAIN_STRATEGIES] if name in totals.index]
    st.plotly_chart(replay_chart(totals), width="stretch", config=NO_TOOLBAR)
    st.caption("The customer jobs and the age of the hardware at each site are invented. The failure rates are a bad case "
               "(see About the data). So the wear bars show a direction, not a size.")
    st.subheader("Where the jobs ran")
    st.plotly_chart(share_chart(replay_module.site_share(placements).loc[shown], city), width="stretch", config=NO_TOOLBAR)
    with st.expander("Table: the totals for each strategy"):
        st.dataframe(totals.loc[shown, ["jobs", "cost_eur", "co2_kg", "wear_eur", "wear_kg_co2e", "total_eur", "total_kg"]].round(0),
                     width="stretch")

with about_tab:
    st.subheader("What is real and what is an assumption")
    st.table(pd.DataFrame([
        ["Day-ahead prices", "MOCK" if is_mock else "Real", "ENTSO-E, read with the Rebase Grid API"],
        ["Carbon intensity", "MOCK" if is_mock else "Calculated from real data",
         "Real generation for each fuel (ENTSO-E) x emission factors (IPCC 2014, Electricity Maps). Imports are not counted."],
        ["Carbon forecast", "Model", "LightGBM, tested on days that it did not see (table below)"],
        ["Outside temperature", "MOCK" if is_mock else "Real", "Open-Meteo"],
        ["Failure rate of GPUs by age and heat", "Counted from real data",
         "30,207 GPU boards of the Titan supercomputer (Oak Ridge). The old boards had a part that corroded: a bad case."],
        ["From a site to a heat level", "Assumption", "Our formula: load of the site and outside temperature"],
        ["PUE, age of the hardware, capacity of each site", "Assumption", "config/sites.csv: a scenario that we invented"],
        ["Load of other customers at each site", "Assumption",
         f"{BASE_UTILISATION:.0%} of each site. Change it in the sidebar: \"How full is each site?\""],
        ["Price of a GPU", "Assumption", f"{GPU_PRICE_EUR:,} EUR"],
        ["Customer jobs in the replay and in the job queue", "Assumption", "Invented, with a fixed random seed"],
    ], columns=["Input", "Type", "Source"]).set_index("Input"))
    st.write("The wear numbers are an example of a bad case. The old Titan boards had a part that corroded: after about "
             "3 years, many boards failed, and more in the warm places of the cabinets. This is not a rule for all GPUs. "
             "An operator must put in its own failure data.")
    st.subheader("How good is the carbon forecast?")
    st.write("Mean error in g CO2e/kWh on the days in this app. The baseline is the simple rule "
             "\"the same as the newest known day\".")
    st.dataframe(scores(forecast), hide_index=True, width="stretch")
    st.subheader("Does the better forecast change the result?")
    st.write("The same strategy (lowest carbon) in the replay, with three different carbon forecasts. "
             "The perfect forecast is not possible in real life. It shows the limit.")
    forecast_rows = {"Lowest carbon, simple forecast": "The simple rule (baseline)", "Lowest carbon": "Our model",
                     "Lowest carbon, perfect forecast": "Perfect forecast"}
    known = [name for name in forecast_rows if name in totals.index]
    st.dataframe(totals.loc[known, ["co2_kg", "cost_eur"]].rename(index=forecast_rows).round(0), width="stretch")
    st.subheader("The sites")
    st.dataframe(sites, hide_index=True, width="stretch")
