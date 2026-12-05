"""Tests of the website (src/build_site.py): the page is made from the saved result files and invents nothing."""

import json
import re

import pandas as pd
import pytest

from src import build_site, job_queue, views
from src.contracts import SAVED_DIR


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The website, built from saved_data/ into a temporary folder."""
    if not (SAVED_DIR / "results.json").exists():
        pytest.skip("saved_data/ has no result files")
    out = tmp_path_factory.mktemp("site")
    build_site.build(SAVED_DIR, out)
    return out


def test_every_file_of_the_page_is_there(site):
    names = {path.name for path in site.iterdir()}
    assert {"index.html", "film.json", "site.css", "site.js", "job_queue.css", "job_queue.js"} <= names


def test_the_page_has_no_empty_place(site):
    page = (site / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"\$[a-z_]", page), "a $name of the template was not filled in"


def test_the_numbers_come_from_the_result_file(site):
    results = json.loads((SAVED_DIR / "results.json").read_text(encoding="utf-8"))
    saved = views.savings(views.summary_table(results["summary"]))
    page = (site / "index.html").read_text(encoding="utf-8")
    assert f"{saved['eur_saved_share'] * 100:.1f} %" in page
    assert f"{saved['co2_avoided_share'] * 100:.1f} %" in page
    assert f"{results['jobs']:,}" in page
    assert results["made_at"] in page


def test_the_film_is_the_film_of_the_app(site):
    film = json.loads((site / "film.json").read_text(encoding="utf-8"))
    jobs = pd.read_parquet(SAVED_DIR / "jobs.parquet")
    assert len(film["jobs"]["arrive"]) == len(jobs)
    assert [strategy["key"] for strategy in film["strategies"]][film["baseline"]] == job_queue.BASELINE
    assert (site / "job_queue.js").read_text(encoding="utf-8") == (job_queue.HERE / "job_queue.js").read_text(encoding="utf-8")


def test_the_page_defines_every_colour_that_the_queue_reads():
    """The animation reads --st-... values that Streamlit sets in the app. On the website, the page must set them."""
    wanted = set(re.findall(r"var\((--st-[a-z-]+)", (job_queue.HERE / "job_queue.css").read_text(encoding="utf-8")))
    wanted |= set(re.findall(r"var\((--st-[a-z-]+)", (job_queue.HERE / "job_queue.js").read_text(encoding="utf-8")))
    defined = build_site.theme_css() + (build_site.TEMPLATE_DIR / "site.css").read_text(encoding="utf-8")
    missing = {name for name in wanted if f"{name}:" not in defined}
    assert not missing


def test_mock_data_gets_a_warning():
    real_film = {"jobs_are_mock": False, "grid_is_mock": False}
    assert build_site.mock_banner({}, real_film) == ""
    assert "MOCK" in build_site.mock_banner({"slots_are_mock": True}, real_film)
    assert "MOCK" in build_site.mock_banner({}, {"jobs_are_mock": True, "grid_is_mock": False})


def test_text_from_the_data_is_never_read_as_html():
    assert build_site.text("<b>Lulea</b>") == "&lt;b&gt;Lulea&lt;/b&gt;"
