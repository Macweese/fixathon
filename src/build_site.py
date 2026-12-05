"""The website of reGPU: the app itself, running in the browser, for GitHub Pages.

Run:  python -m src.build_site
It writes the folder _site/ with two files:
- index.html: a small page that starts the app with stlite. Stlite runs Streamlit and Python (Pyodide) inside
  the browser, so a static host such as GitHub Pages can show the real app. No server runs our code.
- app.zip: app.py, src/, config/, .streamlit/config.toml and the saved results in saved_data/.
  It never has the folder data/, so the website always shows the saved copy that is in Git.

The page looks exactly like `streamlit run app.py`, because it IS app.py. Nothing is copied by hand,
so the website cannot fall behind the app: each push to main builds it again (.github/workflows/pages.yml).

The first visit downloads Python and the packages (about 30 seconds). The browser keeps most of them for later visits.
Stlite runs a newer Python and pandas than our requirements.txt. We checked every screen of the app in it.

To look at the website on your own computer:
    python -m src.build_site
    python -m http.server -d _site 8000      and then open http://localhost:8000
"""

import argparse
import shutil
import zipfile
from pathlib import Path
from string import Template

from src.contracts import (
    BATCHING_PATH,
    CONFIG_DIR,
    JOBS_PATH,
    PLACEMENTS_PATH,
    RESULTS_PATH,
    ROOT,
    SAVED_DIR,
    SLOTS_PATH,
)

OUT_DIR = ROOT / "_site"
PAGE_TEMPLATE = ROOT / "site" / "index.html"
ARCHIVE_NAME = "app.zip"

# The version of stlite. Its Streamlit must be new enough for app.py (st.components.v2 needs stlite 1.12.3 or newer).
# Change it only after a look at every screen of the website.
STLITE_VERSION = "1.13.0"
STLITE_URL = f"https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE_VERSION}/build"

# The Python packages that the app imports, besides Streamlit (stlite brings it, with pandas and numpy).
# scipy: src/wear_cost.py. requests: src/fleet.py imports it (the app makes no network call). pyarrow: the .parquet files.
REQUIREMENTS = ["plotly", "scipy", "pyarrow", "requests"]

# The saved results that the app reads (app.py, load_data and contracts.batching_file).
SAVED_FILES = [path.name for path in (SLOTS_PATH, JOBS_PATH, PLACEMENTS_PATH, RESULTS_PATH, BATCHING_PATH)]
QUEUE_PARTS = ["job_queue.html", "job_queue.css", "job_queue.js"]  # src/job_queue.py reads these
FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # every file in the zip gets this time, so the same files give the same zip


def app_files() -> list[Path]:
    """Return every file that the app needs, as paths inside the repository, in a fixed order."""
    files = [ROOT / "app.py", ROOT / ".streamlit" / "config.toml"]
    files += sorted((ROOT / "src").glob("*.py")) + [ROOT / "src" / name for name in QUEUE_PARTS]
    files += sorted(CONFIG_DIR.glob("*.csv"))
    files += [SAVED_DIR / name for name in SAVED_FILES if (SAVED_DIR / name).exists()]
    return files


def write_archive(path: Path, files: list[Path]) -> None:
    """Write the files into one zip. Inside the zip each file has its path in the repository (src/cost.py, ...)."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for file in files:
            entry = zipfile.ZipInfo(file.relative_to(ROOT).as_posix(), date_time=FIXED_TIME)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16  # a normal file that everybody can read
            archive.writestr(entry, file.read_bytes())


def page(archive_name: str) -> str:
    """Return index.html: site/index.html with the stlite version, the packages and the name of the zip filled in."""
    values = {
        "stlite_url": STLITE_URL,
        "requirements": ", ".join(f'"{name}"' for name in REQUIREMENTS),
        "archive": archive_name,
    }
    return Template(PAGE_TEMPLATE.read_text(encoding="utf-8")).substitute(values)


def build(out: Path = OUT_DIR) -> Path:
    """Build the website into the folder `out`. Return the path of index.html.

    Stop with an error if a result file is missing: the app would only show "the result files are not there".
    """
    missing = [name for name in SAVED_FILES if name != BATCHING_PATH.name and not (SAVED_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"saved_data/ does not have {', '.join(missing)}. Run python -m src.save_data first.")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_archive(out / ARCHIVE_NAME, app_files())
    (out / "index.html").write_text(page(ARCHIVE_NAME), encoding="utf-8")
    return out / "index.html"


def main() -> None:
    """Build the website. Argument: --out (the output folder, default _site/)."""
    parser = argparse.ArgumentParser(description="Build the website of reGPU: the app, running in the browser.")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default: _site/)")
    index = build(parser.parse_args().out)
    size_mb = (index.parent / ARCHIVE_NAME).stat().st_size / 1e6
    print(f"Wrote {index.parent} ({ARCHIVE_NAME}: {size_mb:.1f} MB). Look at it with: python -m http.server -d {index.parent} 8000")


if __name__ == "__main__":
    main()
