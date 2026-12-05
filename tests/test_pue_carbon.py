"""Tests for the cooling model and the carbon price of the idle-GPU router."""

import json

import numpy as np
import pandas as pd
import pytest
import requests

from src import carbon_price as cp
from src.pue import pue_site

ANSWER = {"status": "success", "data": {"prices": [
    {"code": "EU_CARBON_EUR", "price": 84.12, "currency": "EUR", "updated_at": "2026-12-05T00:00:59Z"}]}}
DAY = pd.Timestamp("2026-12-05 03:00", tz="UTC")


def test_pue_matches_the_numbers_of_the_design():
    # DESIGN.md: 1.10 below 8 C, 1.25 at 13 C, 1.40 above 18 C.
    assert pue_site(1.10, 1.40, [-10, 8, 13, 18, 30]).tolist() == pytest.approx([1.10, 1.10, 1.25, 1.40, 1.40])


def test_pue_of_a_site_with_no_free_cooling_does_not_change():
    assert pue_site(1.5, 1.5, [-10, 13, 30]).tolist() == [1.5, 1.5, 1.5]


def test_pue_works_for_many_sites_and_slots_at_once():
    out = pue_site([[1.1], [1.0]], [[1.4], [1.0]], [[0, 13, 25]])  # 2 sites x 3 slots
    assert np.allclose(out, [[1.1, 1.25, 1.4], [1.0, 1.0, 1.0]])


def test_carbon_price_is_read_and_saved(tmp_path, monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self): pass
        def json(self): return ANSWER

    monkeypatch.setattr(cp, "_CACHE", tmp_path)
    monkeypatch.setattr(cp.requests, "get", lambda *a, **k: calls.append(1) or Response())
    first, second = cp.carbon_price(DAY), cp.carbon_price(DAY)
    assert first == second == {"eur_t": 84.12, "date": "2026-12-05", "is_fallback": False}
    assert len(calls) == 1  # the second call reads the saved answer
    assert json.loads((tmp_path / "2026-12-05.json").read_text()) == ANSWER


def test_carbon_price_falls_back_and_says_so(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(cp, "_CACHE", tmp_path)
    monkeypatch.setattr(cp.requests, "get", no_network)
    assert cp.carbon_price(DAY) == {"eur_t": 82.16, "date": "2026-11-19", "is_fallback": True}
    assert not list(tmp_path.iterdir())  # a fallback is never saved as if it were real


def test_a_price_in_another_currency_is_refused():
    wrong = {"data": {"prices": [{"code": "EU_CARBON_EUR", "price": 90.0, "currency": "USD", "updated_at": "2026-12-05"}]}}
    with pytest.raises(ValueError):
        cp.parse_price(wrong)
