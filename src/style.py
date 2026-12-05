"""The look of the app: the colours of the charts and the page CSS.

The page colours (background, text, borders) are in .streamlit/config.toml.
This file has the colours of the charts and of the job queue, for the light page and for the dark page.
The data colours are one tested set: people with colour blindness can tell them apart.
"""

# One dict for each page mode. app.py reads the dict of the page that the visitor has.
#   blue ... violet   the data colours. One thing keeps one colour in every chart.
#   ink, ink_soft     normal text, and the quiet text of the axes and the legends
#   grid, axis        the thin lines of a chart
#   surface           the page behind a chart. It is also the thin gap between the parts of a stacked bar.
#   neutral           a bar that is not the point of the chart
#   on_strong         text inside a bar with a strong colour
#   on_pale           text inside a bar with a light colour (yellow, magenta)
COLOURS = {
    "light": {
        "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac", "violet": "#6a4ce2",
        "ink": "#191919", "ink_soft": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "surface": "#ffffff", "neutral": "#9c9c9c",
        "on_strong": "#ffffff", "on_pale": "#191919",
    },
    "dark": {
        "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "yellow": "#d28e05", "magenta": "#e24d8b", "violet": "#9887ef",
        "ink": "#efefef", "ink_soft": "#9c9c9c", "grid": "#303030", "axis": "#474747", "surface": "#191919", "neutral": "#6b6b6b",
        "on_strong": "#0b0b0b", "on_pale": "#0b0b0b",  # dark text is easier to read on every dark-page colour
    },
}

# Small changes to the page that the theme file cannot make.
# Streamlit shows wide pages from edge to edge. A limit on the width is easier to read.
PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 82rem; padding-top: 3rem; padding-bottom: 4rem; }
[data-testid="stMetricLabel"] p, [data-testid="stCaptionContainer"] { letter-spacing: 0.01em; }
[data-testid="stTab"] p { font-size: 0.95rem; }
</style>
"""


def page_mode(theme_type: str | None) -> str:
    """Return "dark" or "light". Streamlit gives None when it does not know the theme: then use "light"."""
    return "dark" if theme_type == "dark" else "light"
