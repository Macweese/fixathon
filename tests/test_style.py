"""Tests of the look of the app (src/style.py): the colours, the page CSS and the small HTML parts."""

import re

import pandas as pd
import pytest

from src import style


def test_both_page_modes_have_the_same_colour_names():
    assert set(style.COLOURS["light"]) == set(style.COLOURS["dark"])
    for look in style.COLOURS.values():
        assert all(re.fullmatch(r"#[0-9a-f]{6}", colour) for colour in look.values())


def test_page_mode_is_light_when_streamlit_does_not_know_it():
    assert style.page_mode("dark") == "dark"
    assert style.page_mode("light") == "light"
    assert style.page_mode(None) == "light"


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_page_css_has_a_colour_for_every_name(mode):
    css = style.page_css(mode)
    assert not re.search(r"\{[a-z_]+\}", css)  # no name in braces is left
    assert f"--ink: {style.COLOURS[mode]['ink']};" in css
    assert f"--page: {style.COLOURS[mode]['surface']};" in css


def test_a_text_from_the_data_is_never_read_as_html():
    bad = '<b onclick="x()">A&B</b>'
    for part in (style.title(bad), style.facts(bad), style.readout(bad, bad, bad), style.quiet(bad), style.text(bad),
                 style.tiles([{"label": bad, "value": bad, "unit": bad, "note": bad}]), style.heading(bad, bad), style.big(bad, bad),
                 style.states([(bad, bad)]), style.cards([(bad, bad, bad)]), style.head(bad, bad, bad),
                 style.bars([{"label": bad, "parts": [(1, bad, bad)], "text": bad, "more": bad}]),
                 style.table(pd.DataFrame({bad: [bad]}, index=pd.Index([bad], name=bad))), style.legend({bad: bad}),
                 style.squares([bad], {}, bad)):
        assert "<b onclick" not in part
        assert "&lt;b onclick" in part


def test_tiles_show_the_label_the_number_and_the_note():
    shown = style.tiles([{"label": "Cost saved", "value": "358", "unit": "EUR", "note": "26 % less", "tone": "good"},
                         {"label": "Jobs", "value": "9,046"}])
    assert shown.count('class="dash-tile"') == 2
    assert '<div class="dash-tile-value">358<small>EUR</small></div>' in shown
    assert '<div class="dash-tile-note is-good" title="26 % less">26 % less</div>' in shown
    assert '<div class="dash-tile-note" title="">&nbsp;</div>' in shown  # an empty note keeps the height of the tile


def test_the_longest_bar_fills_the_width():
    shown = style.bars([{"label": "a", "parts": [(30, "#111111", ""), (10, "#222222", "")], "text": "40"},
                        {"label": "b", "parts": [(20, "#111111", "")], "text": "20", "strong": True}])
    assert re.findall(r"--w: ([0-9.]+)%", shown) == ["75.00", "25.00", "50.00"]
    assert 'class="dash-bar-label is-strong"' in shown
    assert "has-more" not in shown


def test_bars_with_only_zeros_do_not_fail():
    shown = style.bars([{"label": "a", "parts": [(0, "#111111", "")], "text": "0", "more": "nothing"}])
    assert "--w: 0.00%" in shown
    assert 'class="dash-bars has-more"' in shown
    assert style.bars([]) == '<div class="dash-bars"></div>'


def test_table_puts_numbers_at_the_right_and_writes_a_missing_number_as_a_dash():
    frame = pd.DataFrame({"Site": ["Lulea", "Oslo"], "Total": [1020.4, float("nan")]}, index=pd.Index(["Our router", "Baseline"], name="Strategy"))
    shown = style.table(frame, {"Total": "{:,.0f}"}, strong="Our router")
    assert "<th>Strategy</th><th>Site</th>" in shown
    assert '<th class="is-num">Total</th>' in shown
    assert '<tr class="is-strong"><th>Our router</th><td>Lulea</td><td class="is-num">1,020</td></tr>' in shown
    assert '<tr><th>Baseline</th><td>Oslo</td><td class="is-num">-</td></tr>' in shown


def test_table_can_be_a_plain_list():
    shown = style.table(pd.DataFrame(index=pd.Index(["one", "two"], name="Not modelled")))
    assert "<thead><tr><th>Not modelled</th></tr></thead>" in shown
    assert "<tr><th>one</th></tr><tr><th>two</th></tr>" in shown


def test_head_can_show_a_load():
    assert "dash-meter" not in style.head("Lulea", "SE-SE1", "5 jobs")
    shown = style.head("Lulea", "SE-SE1", "5 jobs", load=0.337)
    assert "--f: 0.337" in shown and "34 %" in shown
    assert "--f: 1.000" in style.head("Lulea", load=1.4)  # the meter is never longer than its frame


def test_squares_have_one_square_for_each_card():
    shown = style.squares(["H100", "H100", "T4"], {"H100": "#257de0"}, "#b5b5b5")
    assert shown.count("<i ") == 3
    assert shown.count("--c: #257de0") == 2 and shown.count("--c: #b5b5b5") == 1


def test_only_a_wide_block_changes_with_the_width_of_the_page():
    assert style.block("x") == '<div class="dash is-wide">x</div>'
    assert style.block("x", wide=False) == '<div class="dash">x</div>'
