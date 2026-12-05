"""The look of the app: the colours, the page CSS and the small HTML parts of every screen.

Every screen has the layout of the live job queue (src/job_queue.css), from top to bottom:
- a bar with buttons, and one number at its right
- one quiet line of text
- a row of number tiles: a quiet label, a large number with its unit, one short note
- a narrow rail at the left, and a board of panels in two columns at the right
- a legend, and one quiet line at the bottom

A function here makes one of these parts as HTML text. It does not know the data and it does not call Streamlit.
Every text from the data goes through `safe`, so the browser never reads it as HTML.

The page colours (background, text, borders) are also in .streamlit/config.toml. Keep the two files the same.
The data colours are one tested set: people with colour blindness can tell them apart.
"""

import html

import pandas as pd

# One dict for each page mode. app.py reads the dict of the page that the visitor has.
#   blue ... violet   the data colours. One thing keeps one colour on every screen.
#   ink, ink_soft     normal text, and the quiet text of the axes of a chart
#   grid, axis        the thin lines of a chart
#   surface           the page. It is also the fill of a pressed button.
#   soft, line        the fill behind a row of buttons, and the border of a tile or a panel
#   neutral           a bar that is not the point of the chart
#   on_strong         text inside a bar with a strong colour
#   on_pale           text inside a bar with a light colour (yellow, magenta)
#   good, bad         the text of a note that says "less" or "more"
COLOURS = {
    "light": {
        "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac", "violet": "#6a4ce2",
        "ink": "#191919", "ink_soft": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "surface": "#ffffff", "neutral": "#b5b5b5",
        "soft": "#f4f4f3", "line": "#e7e7e7", "on_strong": "#ffffff", "on_pale": "#191919", "good": "#006c10", "bad": "#bd4043",
    },
    "dark": {
        "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "yellow": "#d28e05", "magenta": "#e24d8b", "violet": "#9887ef",
        "ink": "#efefef", "ink_soft": "#9c9c9c", "grid": "#303030", "axis": "#474747", "surface": "#191919", "neutral": "#5c5c5c",
        "soft": "#262626", "line": "#303030", "on_strong": "#0b0b0b", "on_pale": "#0b0b0b", "good": "#53c556", "bad": "#ff6c6c",
    },
}

# The CSS of the page. The words in {braces} are the colours of the page mode.
# The sizes are the sizes of src/job_queue.css, so that every screen looks like the live job queue.
CSS = """
<style>
:root { --ink: {ink}; --quiet: color-mix(in srgb, {ink} 62%, transparent); --line: {line}; --soft: {soft}; --page: {surface};
        --good: {good}; --bad: {bad}; }

/* Streamlit shows wide pages from edge to edge. A limit on the width is easier to read. */
[data-testid="stMainBlockContainer"] { max-width: 82rem; padding-top: 2.5rem; padding-bottom: 4rem; }

/* --- The top of the page, and the frame and the bar of a screen ------------------------------ */
.st-key-top { gap: 8px 16px; }
.st-key-top > div:has(.dash-facts), .st-key-bar > div:has(.dash-readout) { margin-left: auto; }
.st-key-stage { padding: 16px; border: 1px solid var(--line); border-radius: 12px; }
.st-key-bar { gap: 8px 12px; }
[data-testid="stWidgetLabel"] p { font-size: 12px; color: var(--quiet); }

/* A row of buttons where one is pressed: a soft bar, and the pressed button has the colour of the page. */
[data-testid="stButtonGroup"] [role="radiogroup"] { gap: 0; padding: 2px; background: var(--soft); border-radius: 8px;
                                                    width: fit-content; max-width: 100%; flex-wrap: wrap; }
[data-testid="stButtonGroup"] [role="radiogroup"] button {
  min-height: 28px; height: 28px; margin: 0; padding: 0 10px; border: 0; border-radius: 6px;
  background: none; color: var(--quiet); font-weight: 400; box-shadow: none;
}
[data-testid="stButtonGroup"] [role="radiogroup"] button * { font-size: 13px; font-weight: inherit; color: inherit; }
[data-testid="stButtonGroup"] [role="radiogroup"] button:hover,
[data-testid="stButtonGroup"] [role="radiogroup"] button:active,
[data-testid="stButtonGroup"] [role="radiogroup"] button:focus { color: var(--ink); background: none; border: 0; }
[data-testid="stButtonGroup"] [role="radiogroup"] button:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
[data-testid="stButtonGroup"] [role="radiogroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] [role="radiogroup"] button[kind$="Active"] {
  color: var(--ink); font-weight: 600; background: var(--page) !important; box-shadow: 0 0 0 1px var(--line);
}

/* A list to choose from and a plain button in the bar: as high as the rows of buttons, with the same text size. */
.st-key-bar [data-testid="stSelectbox"] [role="group"], .st-key-bar [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.st-key-bar [data-testid="stButton"] button { min-height: 32px; height: 32px; }
.st-key-bar [data-testid="stSelectbox"] input, .st-key-bar [data-testid="stSelectbox"] [data-baseweb="select"] div,
.st-key-bar [data-testid="stButton"] button p { font-size: 13px; }

/* --- Our own parts. They all sit inside a block with the class "dash". ------------------------ */
.dash { color: var(--ink); font-size: 13px; line-height: 1.35; }
.dash.is-wide { container: dash / inline-size; }
.dash p, .dash dl, .dash ol { margin: 0; padding: 0; }
.dash-title { margin: 0; padding: 0; font-size: 18px; font-weight: 650; line-height: 32px; white-space: nowrap; }
.dash-facts { color: var(--quiet); font-size: 12px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.dash-readout { color: var(--quiet); font-variant-numeric: tabular-nums; white-space: nowrap; line-height: 32px; }
.dash-readout b { margin: 0 6px 0 8px; color: var(--ink); font-size: 18px; font-weight: 600; }
.dash-quiet { color: var(--quiet); font-size: 12px; }
.dash-quiet.is-bad { color: var(--bad); font-weight: 600; }
.dash .dash-text { font-size: 14px; }

/* The number tiles. */
.dash-tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.dash-tile { padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; min-width: 0; }
.dash-tile-label, .dash-tile-note { color: var(--quiet); font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dash-tile-value { margin: 2px 0; font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap;
                   overflow: hidden; text-overflow: ellipsis; }
.dash-tile-value small { margin-left: 4px; font-size: 12px; font-weight: 400; color: var(--quiet); }
.dash-tile-note.is-good { color: var(--good); }
.dash-tile-note.is-bad { color: var(--bad); }

/* The rail at the left and the board of panels at the right. */
.dash-main { display: grid; grid-template-columns: 172px minmax(0, 1fr); gap: 20px; }
.dash-heading { margin-bottom: 6px; font-weight: 600; }
.dash-heading:not(:first-child) { margin-top: 18px; }
.dash-heading + .dash-states { margin-top: 0; }
.dash-heading span { margin-left: 4px; color: var(--quiet); font-weight: 400; }
.dash-big b { display: block; font-size: 28px; font-weight: 600; line-height: 1.1; font-variant-numeric: tabular-nums; }
.dash-big span { color: var(--quiet); font-size: 12px; }
.dash .dash-states { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; margin: 10px 0 0; font-size: 12px; }
.dash-states dt { color: var(--quiet); }
.dash-states dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
.dash .dash-cards { display: flex; flex-direction: column; gap: 4px; list-style: none; }
.dash-rail > .dash-quiet { margin-top: 6px; }
.dash-card { display: flex; justify-content: space-between; gap: 8px; height: 26px; margin: 0; padding: 0 8px; line-height: 26px;
             font-size: 12px; background: var(--soft); border-left: 3px solid var(--c); border-radius: 4px; white-space: nowrap;
             font-variant-numeric: tabular-nums; }
.dash-card span:first-child { overflow: hidden; text-overflow: ellipsis; }
.dash-card span:last-child { color: var(--quiet); }
.dash-board { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 20px; align-content: start; min-width: 0; }
.dash-panel { min-width: 0; }
.dash-panel.is-wide { grid-column: 1 / -1; }
.dash-head { display: flex; align-items: baseline; gap: 8px; height: 22px; font-size: 12px; white-space: nowrap; overflow: hidden; }
.dash-head b { font-size: 13px; font-weight: 600; }
.dash-head span { color: var(--quiet); font-variant-numeric: tabular-nums; }
.dash-head .is-meta { margin-left: auto; overflow: hidden; text-overflow: ellipsis; }
.dash-load { min-width: 76px; text-align: right; }
.dash-meter { display: inline-block; vertical-align: middle; width: 32px; height: 4px; margin: 0 6px 2px 0; border-radius: 2px;
              background: var(--soft); overflow: hidden; }
.dash-meter i { display: block; height: 100%; background: var(--ink); transform-origin: left; transform: scaleX(var(--f)); }
.dash-body { padding-top: 10px; border-top: 1px solid var(--line); }
.dash-body > .dash-quiet { margin-top: 8px; }

/* Bars: a name, a bar and its number in each row. */
.dash-bars { display: grid; grid-template-columns: max-content minmax(40px, 1fr) max-content; gap: 9px 10px; align-items: center; }
.dash-bars.has-more { grid-template-columns: max-content minmax(40px, 1fr) max-content max-content; }
.dash-bars span { white-space: nowrap; font-variant-numeric: tabular-nums; }
.dash-bar-label { max-width: 300px; overflow: hidden; text-overflow: ellipsis; color: var(--quiet); }
.dash-bar-label.is-strong { color: var(--ink); font-weight: 600; }
.dash-bar-track { display: flex; gap: 2px; height: 10px; }
.dash-bar-track i { flex: 0 1 var(--w); min-width: 0; border-radius: 2px; background: var(--c); }
.dash-bar-value { text-align: right; }
.dash-bar-more { color: var(--quiet); font-size: 12px; text-align: right; }

/* A table: small text, thin lines, numbers at the right. */
.dash-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.dash-table th, .dash-table td { padding: 5px 12px 5px 0; border: 0; border-bottom: 1px solid var(--line); text-align: left;
                                 font-weight: 400; vertical-align: top; }
.dash-table thead th { padding-top: 0; color: var(--quiet); font-size: 12px; white-space: nowrap; }
.dash-table tbody tr:last-child > * { border-bottom: 0; }
.dash-table .is-num { padding: 5px 0 5px 12px; text-align: right; white-space: nowrap; }
.dash-table thead .is-num { padding-top: 0; }
.dash-table tr.is-strong > * { font-weight: 600; }
.dash-table.has-numbers tbody th { white-space: nowrap; }

/* A legend, and the cards of a site as small squares. */
.dash-legend { display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--quiet); font-size: 12px; }
.dash-legend span { display: flex; align-items: center; gap: 6px; white-space: nowrap; }
.dash-legend i { width: 14px; height: 6px; border-radius: 1px; background: var(--c); }
.dash-squares { display: flex; flex-wrap: wrap; gap: 2px; }
.dash-squares i { width: 12px; height: 12px; border-radius: 2px; background: var(--c); }

/* On a narrow page the panels are below each other, and the rail goes above the board. */
@container dash (max-width: 940px) {
  .dash-board { grid-template-columns: minmax(0, 1fr); }
}
@container dash (max-width: 680px) {
  .dash-main { grid-template-columns: minmax(0, 1fr); }
  .dash-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .dash-bar-more { display: none; }
}
</style>
"""


def page_mode(theme_type: str | None) -> str:
    """Return "dark" or "light". Streamlit gives None when it does not know the theme: then use "light"."""
    return "dark" if theme_type == "dark" else "light"


def page_css(mode: str) -> str:
    """Return the CSS of the page for one page mode ("light" or "dark")."""
    css = CSS
    for name, colour in COLOURS[mode].items():
        css = css.replace("{" + name + "}", colour)
    return css


def safe(text) -> str:
    """Return a text that the browser shows as it is. A name from the data is never read as HTML."""
    return html.escape(str(text))


def block(*parts: str, wide: bool = True) -> str:
    """Put parts in one block of the page. Every part must be inside a block: the block gives it the text size and colour.

    A wide block fills the width of the page, and its parts go below each other on a narrow page.
    Use `wide=False` for a small part that is only as wide as its text (the name of the app, the number in the bar).
    """
    return f'<div class="dash{" is-wide" if wide else ""}">{"".join(parts)}</div>'


# --- The top of the page and of a screen ----------------------------------------------------------
def title(name: str) -> str:
    """Return the name of the app."""
    return f'<h1 class="dash-title">{safe(name)}</h1>'


def facts(text: str) -> str:
    """Return the facts of the week: a quiet line at the right of the top of the page."""
    return f'<div class="dash-facts">{safe(text)}</div>'


def readout(before: str, value: str, after: str = "") -> str:
    """Return the one number at the right of the bar of a screen: quiet text, the number, quiet text."""
    return f'<div class="dash-readout">{safe(before)}<b>{safe(value)}</b>{safe(after)}</div>'


def quiet(text: str, bad: bool = False) -> str:
    """Return one quiet line of text. `bad` makes it red and bold (for a warning)."""
    return f'<p class="dash-quiet{" is-bad" if bad else ""}">{safe(text)}</p>'


def text(words: str) -> str:
    """Return one line of normal text."""
    return f'<p class="dash-text">{safe(words)}</p>'


def tiles(items: list[dict]) -> str:
    """Return a row of number tiles.

    Each item is a dict: "label", "value", and if you want "unit", "note" and "tone".
    The tone "good" makes the note green, the tone "bad" makes it red.
    """
    parts = []
    for item in items:
        tone = f' is-{item["tone"]}' if item.get("tone") else ""
        note = safe(item.get("note", ""))
        parts.append(
            f'<div class="dash-tile"><div class="dash-tile-label">{safe(item["label"])}</div>'
            f'<div class="dash-tile-value">{safe(item["value"])}<small>{safe(item.get("unit", ""))}</small></div>'
            f'<div class="dash-tile-note{tone}" title="{note}">{note or "&nbsp;"}</div></div>')
    return f'<div class="dash-tiles">{"".join(parts)}</div>'


# --- The rail: the narrow column at the left of a screen -------------------------------------------
def rail(*parts: str) -> str:
    """Return the rail. Its parts come from heading, big, states and cards."""
    return f'<div class="dash-rail">{"".join(parts)}</div>'


def heading(name: str, unit: str = "") -> str:
    """Return a small heading of the rail, with a quiet unit after it."""
    return f'<div class="dash-heading">{safe(name)}<span>{safe(unit)}</span></div>'


def big(value: str, label: str) -> str:
    """Return one large number with a quiet line below it."""
    return f'<div class="dash-big"><b>{safe(value)}</b><span>{safe(label)}</span></div>'


def states(pairs: list[tuple[str, str]]) -> str:
    """Return a short list of names and numbers. Each pair is (name, number)."""
    rows = "".join(f"<dt>{safe(name)}</dt><dd>{safe(value)}</dd>" for name, value in pairs)
    return f'<dl class="dash-states">{rows}</dl>'


def cards(rows: list[tuple[str, str, str]]) -> str:
    """Return a list of small cards with a coloured edge. Each row is (name, number, colour)."""
    items = "".join(f'<li class="dash-card" style="--c: {safe(colour)}"><span>{safe(name)}</span><span>{safe(value)}</span></li>'
                    for name, value, colour in rows)
    return f'<ol class="dash-cards">{items}</ol>'


# --- The board: panels in two columns ---------------------------------------------------------------
def main(rail_html: str, board_html: str) -> str:
    """Put a rail at the left of a board."""
    return f'<div class="dash-main">{rail_html}{board_html}</div>'


def board(panels: list[str]) -> str:
    """Return a board: the panels in two columns."""
    return f'<div class="dash-board">{"".join(panels)}</div>'


def head(name: str, unit: str = "", note: str = "", load: float | None = None) -> str:
    """Return the head of a panel: the name, its unit in quiet text, and a quiet note at the right.

    `load` (0 to 1) adds a small meter and the number in percent, like the load of a site in the live job queue.
    """
    meter = ""
    if load is not None:
        meter = (f'<span class="dash-load"><span class="dash-meter"><i style="--f: {min(max(load, 0), 1):.3f}"></i></span>'
                 f"{load * 100:.0f} %</span>")
    return (f'<div class="dash-head"><b>{safe(name)}</b><span>{safe(unit)}</span>'
            f'<span class="is-meta" title="{safe(note)}">{safe(note)}</span>{meter}</div>')


def panel(head_html: str, *body: str, wide: bool = False) -> str:
    """Return one panel: a head, a thin line, and the body below it. `wide` gives it both columns of the board."""
    return f'<div class="dash-panel{" is-wide" if wide else ""}">{head_html}<div class="dash-body">{"".join(body)}</div></div>'


def bars(rows: list[dict]) -> str:
    """Return horizontal bars, one row for each dict.

    A row has "label", "parts" and "text", and if you want "strong" (bold label) and "more" (quiet text at the far right).
    "parts" is a list of (number, colour, hover text): one part for a plain bar, more parts for a stacked bar.
    The longest bar fills the width. The other bars are drawn against it.
    """
    longest = max((sum(value for value, _, _ in row["parts"]) for row in rows), default=0) or 1
    has_more = any(row.get("more") for row in rows)
    cells = []
    for row in rows:
        parts = "".join(f'<i style="--c: {safe(colour)}; --w: {max(value, 0) / longest * 100:.2f}%" title="{safe(tip)}"></i>'
                        for value, colour, tip in row["parts"])
        strong = " is-strong" if row.get("strong") else ""
        cells.append(f'<span class="dash-bar-label{strong}" title="{safe(row["label"])}">{safe(row["label"])}</span>'
                     f'<span class="dash-bar-track">{parts}</span><span class="dash-bar-value">{safe(row["text"])}</span>')
        if has_more:
            cells.append(f'<span class="dash-bar-more">{safe(row.get("more", ""))}</span>')
    return f'<div class="dash-bars{" has-more" if has_more else ""}">{"".join(cells)}</div>'


NUMBER, STRONG = ' class="is-num"', ' class="is-strong"'  # the marks of a number cell and of a bold row


def table(frame: pd.DataFrame, formats: dict[str, str] | None = None, strong=None) -> str:
    """Return a table. The index of `frame` is the first column.

    `formats` gives a number format for a column, for example {"Total": "{:,.0f}"}. Such a column stands at the right.
    A value that is missing is shown as "-". `strong` is the index label of a row in bold.
    """
    formats = formats or {}
    cells = [f"<th>{safe(frame.index.name or '')}</th>"]
    cells += [f"<th{NUMBER if column in formats else ''}>{safe(column)}</th>" for column in frame.columns]
    lines = [f'<thead><tr>{"".join(cells)}</tr></thead><tbody>']
    for label, row in zip(frame.index, frame.to_numpy(dtype=object), strict=True):  # this also works for a table with no columns
        cells = [f"<th>{safe(label)}</th>"]
        for column, value in zip(frame.columns, row, strict=True):
            if column not in formats:
                cells.append(f"<td>{safe(value)}</td>")
            else:
                cells.append(f"<td{NUMBER}>{'-' if pd.isna(value) else safe(formats[column].format(value))}</td>")
        lines.append(f"<tr{STRONG if label == strong else ''}>{''.join(cells)}</tr>")
    return f'<table class="dash-table{" has-numbers" if formats else ""}">{"".join(lines)}</tbody></table>'


def legend(entries: dict[str, str]) -> str:
    """Return a legend. `entries` is {text: colour}."""
    parts = [f'<span><i style="--c: {safe(colour)}"></i>{safe(name)}</span>' for name, colour in entries.items()]
    return f'<div class="dash-legend">{"".join(parts)}</div>'


def squares(card_types: list[str], colour_of: dict[str, str], other: str) -> str:
    """Return one small square for each card, coloured by its type. `other` is the colour of a type that `colour_of` does not have."""
    parts = "".join(f'<i style="--c: {safe(colour_of.get(card_type, other))}" title="{safe(card_type)}"></i>' for card_type in card_types)
    return f'<div class="dash-squares">{parts}</div>'
