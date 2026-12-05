"""The website of reGPU: one static page for GitHub Pages, made from the saved result files.

Run:  python -m src.build_site
It writes the folder _site/. To look at it, start a small web server and open http://localhost:8000:
    python -m http.server -d _site 8000

The page invents nothing. Every number comes from saved_data/ (the copy in Git), the files that the app reads:
- the number tiles, the result table and the sentences below it come from results.json (with src/views.py)
- the live job queue is the film of the app's screen "Live" (src/job_queue.py). Python writes it to film.json.
  The browser plays it with the same animation as the app (src/job_queue.html, .css and .js).
If the result files are mock data, the page says so in red at the top.

The fixed parts of the page are in the folder site/. The workflow .github/workflows/pages.yml runs this script
and publishes _site/ on GitHub Pages.
"""

import argparse
import html
import json
import shutil
import tomllib
from pathlib import Path
from string import Template

import pandas as pd

from src import contracts, job_queue, style, views
from src.contracts import DEMO_END, DEMO_START, SAVED_DIR, SLOT_MINUTES

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = ROOT / "site"
OUT_DIR = ROOT / "_site"
VIDEO = ROOT / "docs" / "video" / "demo_draft_computer_voice.mp4"
THEME_FILE = ROOT / ".streamlit" / "config.toml"
REPO_URL = "https://github.com/Macweese/fixathon"
STATIC_FILES = ["site.css", "site.js"]  # copied from site/ as they are
QUEUE_FILES = ["job_queue.css", "job_queue.js"]  # copied from src/: the animation of the app
MINUS = "−"  # a real minus sign for the large numbers


def text(value) -> str:
    """Make any value safe to put into the page: the browser never reads it as HTML."""
    return html.escape(str(value))


def read_inputs(folder: Path) -> dict:
    """Read the result files of one folder and the small tables of config/."""
    inputs = {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("slots", "jobs", "placements")}
    contracts.check_columns(inputs["slots"], contracts.SLOT_COLUMNS, "slot table")
    contracts.check_columns(inputs["jobs"], contracts.JOB_COLUMNS, "job table")
    contracts.check_columns(inputs["placements"], contracts.PLACEMENT_COLUMNS, "placement table")
    inputs["results"] = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    batching = folder / contracts.BATCHING_PATH.name
    inputs["batching"] = json.loads(batching.read_text(encoding="utf-8")) if batching.exists() else None
    inputs["fleet"], inputs["sites"] = contracts.load_fleet(), contracts.load_router_sites()
    return inputs


def film_colours(mode: str) -> dict:
    """Return the colours of the bars of the film for one page mode: the same as in the app."""
    look = style.COLOURS[mode]
    return {"home": look["blue"], "moved": look["orange"], "batch": look["violet"]}


def theme_css() -> str:
    """Return the CSS variables of the light and the dark page.

    The page colours come from .streamlit/config.toml and the data colours from src/style.py, as in the app.
    The animation of the job queue reads the --st-... names, because in the app Streamlit sets them.
    """
    theme = tomllib.loads(THEME_FILE.read_text(encoding="utf-8"))["theme"]
    blocks = []
    for mode in ("light", "dark"):
        page, look = theme[mode], style.COLOURS[mode]
        names = {
            "--st-background-color": page["backgroundColor"], "--st-secondary-background-color": page["secondaryBackgroundColor"],
            "--st-text-color": page["textColor"], "--st-border-color": page["borderColor"], "--link": page["linkColor"],
            "--st-red-text-color": look["bad"], "--st-green-text-color": look["good"],
            **{f"--{name}": look[name] for name in ("blue", "orange", "aqua", "violet")},
        }
        values = " ".join(f"{name}: {value};" for name, value in names.items())
        blocks.append(f":root {{ {values} }}" if mode == "light"
                      else f"@media (prefers-color-scheme: dark) {{ :root {{ {values} }} }}")
    return "\n".join(blocks)


def change(new: float, base: float) -> str:
    """Write the change of `new` against `base` with its sign: '-26.0 %'."""
    return f"{views.pct_change(new, base):+.1f} %"


def result_rows(table: pd.DataFrame) -> str:
    """Return the rows of the result table as HTML: one row for each strategy. The baseline has no change."""
    base = table.loc["operational"]
    rows = []
    for strategy, row in table.iterrows():
        is_base = strategy == "operational"
        cells = [
            f'<th scope="row">{text(views.STRATEGY_LABELS.get(strategy, strategy))}</th>',
            f"<td>{text(views.fmt_number(row['total_eur']))}</td>",
            f"<td>{'' if is_base else text(change(row['total_eur'], base['total_eur']))}</td>",
            f"<td>{text(views.fmt_number(row['co2_kg']))}</td>",
            f"<td>{'' if is_base else text(change(row['co2_kg'], base['co2_kg']))}</td>",
            f"<td>{text(views.fmt_number(row['energy_kwh']))}</td>",
            f"<td>{row['fallbacks']:,.0f}</td>",
            f"<td>{row['moved']:,.0f}</td>",
        ]
        opening = '<tr class="is-ours">' if strategy == "ours" else "<tr>"
        rows.append(opening + "".join(cells) + "</tr>")
    return "\n".join(rows)


def notes(results: dict, table: pd.DataFrame) -> str:
    """Return the sentences below the result table, as HTML paragraphs. Each sentence is made from the numbers."""
    sentences = [views.waiting_sentence(results.get("waiting"))]
    levers = views.lever_table(results["summary"], results.get("levers"))
    if levers is not None:
        sentences.append(views.lever_sentence(levers))
    sentences.append(views.seed_sentence(results.get("seed_steps")))
    moves = views.move_cost_table(results.get("move_cost_steps"))
    if moves is not None:
        sentences.append(views.move_cost_sentence(moves, results.get("params", {}).get("move_eur", 0.0)))
    if "ours_with_hindsight" in results:
        sentences.append(views.hindsight_sentence(table.at["ours", "total_eur"], results["ours_with_hindsight"]["total_eur"]))
    scaled = views.scaled_savings(views.savings(table), results.get("scale"))
    if scaled:
        scale = results["scale"]
        sentences.append(f"At the size of the real cluster ({scale['real_cluster_gpus']:,} GPUs, {scale['factor']:.1f} times "
                         f"our fleet) this is about {scaled['eur_saved']:,.0f} EUR and "
                         f"{views.fmt_co2_large(scaled['co2_kg_avoided'])} less in one week. "
                         f"This is an estimate: a multiplication, not a simulation.")
    return "\n".join(f"<p>{text(sentence)}</p>" for sentence in sentences if sentence)


def mock_banner(results: dict, film: dict) -> str:
    """Return a red warning if any input is mock data, else nothing. Mock data is never shown as real."""
    mock = []
    if results.get("jobs_are_mock") or film["jobs_are_mock"]:
        mock.append("the jobs")
    if results.get("slots_are_mock") or film["grid_is_mock"]:
        mock.append("the prices and the grid carbon")
    if not mock:
        return ""
    return (f'<p class="mock" role="alert">WARNING: {text(" and ".join(mock))} are MOCK data. '
            f"They are invented. No number on this page is real.</p>")


def page_values(inputs: dict, film: dict) -> dict:
    """Return the value of each word that starts with a dollar sign in site/index.html."""
    results = inputs["results"]
    table = views.summary_table(results["summary"])
    saved = views.savings(table)
    ours, base = table.loc["ours"], table.loc["operational"]
    queue = job_queue.page_parts()["html"]
    config = {"film": "film.json", "colours": {mode: film_colours(mode) for mode in ("light", "dark")}}
    week = f"{DEMO_START:%d} to {DEMO_END - pd.Timedelta(minutes=SLOT_MINUTES):%d %B %Y}"
    return {
        "theme_css": theme_css(),
        "config": json.dumps(config).replace("</", "<\\/"),  # JSON inside a script tag
        "mock_banner": mock_banner(results, film),
        "week": text(week),
        "cost_cut": text(f"{MINUS}{saved['eur_saved_share'] * 100:.1f} %"),
        "cost_note": text(f"{base['total_eur']:,.0f} to {ours['total_eur']:,.0f} EUR in the week"),
        "co2_cut": text(f"{MINUS}{saved['co2_avoided_share'] * 100:.1f} %"),
        "co2_note": text(f"{base['co2_kg']:,.0f} to {ours['co2_kg']:,.0f} kg CO2e from electricity"),
        "jobs": text(f"{results.get('jobs', len(inputs['jobs'])):,}"),
        "cards": text(f"{results.get('cards', len(inputs['fleet'])):,}"),
        "sites": text(f"{inputs['fleet']['site'].nunique()}"),
        "carbon_price": text(f"{results.get('params', {}).get('carbon_price_eur_t', 0):.2f}"),
        "real_gpus": text(f"{results.get('scale', {}).get('real_cluster_gpus', 0):,}"),
        "queue_html": queue,
        "result_rows": result_rows(table),
        "result_notes": notes(results, table),
        "made_at": text(results.get("made_at", "an unknown time")),
        "repo": text(REPO_URL),
        "video": '<video controls preload="metadata" src="demo.mp4"></video>' if VIDEO.exists()
                 else "<p>The demo video is not in this build.</p>",
    }


def build(folder: Path = SAVED_DIR, out: Path = OUT_DIR) -> Path:
    """Build the website from the result files in `folder` into the folder `out`. Return the path of index.html."""
    inputs = read_inputs(folder)
    film = job_queue.queue_data(inputs["jobs"], inputs["placements"], inputs["fleet"], inputs["sites"], inputs["slots"],
                                inputs["results"], film_colours("light"), inputs["batching"])
    if film is None:
        raise ValueError("The job table, the placement table and the fleet do not fit together, so there is no film.")
    page = Template((TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")).substitute(page_values(inputs, film))

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "film.json").write_text(json.dumps(film, separators=(",", ":")), encoding="utf-8")
    for name in STATIC_FILES:
        shutil.copy(TEMPLATE_DIR / name, out / name)
    for name in QUEUE_FILES:
        shutil.copy(job_queue.HERE / name, out / name)
    if VIDEO.exists():
        shutil.copy(VIDEO, out / "demo.mp4")
    return out / "index.html"


def main() -> None:
    """Build the website. Arguments: --data (the folder with the result files) and --out (the output folder)."""
    parser = argparse.ArgumentParser(description="Build the static website of reGPU for GitHub Pages.")
    parser.add_argument("--data", type=Path, default=SAVED_DIR, help="folder with the result files (default: saved_data/)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default: _site/)")
    args = parser.parse_args()
    page = build(args.data, args.out)
    print(f"Wrote {page.parent}. Look at it with: python -m http.server -d {page.parent} 8000")


if __name__ == "__main__":
    main()
