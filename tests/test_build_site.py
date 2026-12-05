"""Tests of the website (src/build_site.py): the website is the app itself, with everything that it needs in one zip."""

import subprocess
import sys
import zipfile

import pytest

from src import build_site
from src.contracts import SAVED_DIR

# Runs every screen of the app from the unpacked zip and prints the screens that fail. Python starts in that folder,
# so `src` and the saved results come from the zip, not from the repository.
RUN_EVERY_SCREEN = """
from streamlit.testing.v1 import AppTest
failed = []
for screen in ["Live", "Savings", "Batching", "Checks", "Fleet", "Timeline", "Replay", "Job", "Data"]:
    at = AppTest.from_file("app.py", default_timeout=180)
    at.session_state["screen"] = screen
    at.run()
    if at.exception or at.error:
        failed.append(screen)
print("FAILED:", failed)
"""


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The website, built into a temporary folder."""
    if not (SAVED_DIR / "results.json").exists():
        pytest.skip("saved_data/ has no result files")
    out = tmp_path_factory.mktemp("site")
    build_site.build(out)
    return out


def names_in_zip(site) -> set[str]:
    with zipfile.ZipFile(site / build_site.ARCHIVE_NAME) as archive:
        return set(archive.namelist())


def test_the_site_is_a_page_and_one_zip(site):
    assert {path.name for path in site.iterdir()} == {"index.html", build_site.ARCHIVE_NAME}


def test_the_page_starts_the_app_from_the_zip(site):
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "$" not in page, "a $name of the template was not filled in"
    assert f"@stlite/browser@{build_site.STLITE_VERSION}/" in page
    assert 'entrypoint: "app.py"' in page
    assert f'url: "{build_site.ARCHIVE_NAME}"' in page


def test_the_zip_has_the_app_and_the_saved_results(site):
    names = names_in_zip(site)
    assert {"app.py", ".streamlit/config.toml", "src/__init__.py", "src/job_queue.js", "config/fleet.csv"} <= names
    assert {f"saved_data/{name}" for name in build_site.SAVED_FILES if (SAVED_DIR / name).exists()} <= names
    assert not any(name.startswith("data/") for name in names), "the website shows only the saved copy in Git"


def test_the_same_files_give_the_same_zip(tmp_path):
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    build_site.write_archive(first, build_site.app_files())
    build_site.write_archive(second, build_site.app_files())
    assert first.read_bytes() == second.read_bytes()


def test_every_screen_runs_from_the_zip_alone(site, tmp_path):
    """The app in the zip finds all its code and data in the zip: every screen runs without an error."""
    pytest.importorskip("streamlit")
    with zipfile.ZipFile(site / build_site.ARCHIVE_NAME) as archive:
        archive.extractall(tmp_path)
    run = subprocess.run([sys.executable, "-c", RUN_EVERY_SCREEN], cwd=tmp_path, capture_output=True, text=True,
                         timeout=600, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "FAILED: []" in run.stdout, run.stdout[-2000:]
