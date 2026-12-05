"""The look of the app: the colours, the page CSS and the shared layout of the charts.

The page colours (background, text, borders) are in .streamlit/config.toml.
This file has the colours of the charts. Each site keeps its colour in every chart and in the job queue.
The five site colours are one tested set: people with colour blindness can tell them apart.
"""

import plotly.graph_objects as go

from src.contracts import ZONES

# One fixed colour for each site. The dark page has its own steps of the same five colours.
SITE_COLOURS = {
    "light": dict(zip(ZONES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"], strict=True)),
    "dark": dict(zip(ZONES, ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"], strict=True)),
}

# The colours of the chart parts that are not data.
#   surface = the page behind the chart     muted = a bar that is not the point of the chart
#   grid    = the thin lines of the chart   accent = the bar that is the point of the chart
CHART_COLOURS = {
    "light": {"surface": "#ffffff", "muted": "#c2c2c2", "grid": "#e7e7e7", "accent": "#257de0", "shade": "rgba(25,25,25,0.06)"},
    "dark": {"surface": "#191919", "muted": "#5c5c5c", "grid": "#303030", "accent": "#338ced", "shade": "rgba(239,239,239,0.08)"},
}

# Small changes to the page that the theme file cannot make.
# Streamlit shows wide pages from edge to edge. A limit on the width is easier to read.
PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 80rem; padding-top: 3rem; padding-bottom: 4rem; }
[data-testid="stMetricLabel"] p, [data-testid="stCaptionContainer"] { letter-spacing: 0.01em; }
[data-testid="stTab"] p { font-size: 0.95rem; }
</style>
"""


def page_mode(theme_type: str | None) -> str:
    """Return "dark" or "light". Streamlit gives None when it does not know the theme: then use "light"."""
    return "dark" if theme_type == "dark" else "light"


def tidy(figure: go.Figure, mode: str, height: int) -> go.Figure:
    """Give a chart the shared quiet look: no background, thin grid lines, small margins."""
    grid = CHART_COLOURS[mode]["grid"]
    figure.update_layout(height=height, margin={"l": 8, "r": 8, "t": 36, "b": 8}, bargap=0.4,
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hoverlabel={"font_size": 13})
    figure.update_xaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    figure.update_yaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    figure.update_annotations(font_size=13)  # the titles of the small charts
    return figure
