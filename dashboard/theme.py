"""Chart colours and Plotly styling.

Colours come from the dataviz reference palette. The 5-step ordinal blue ramps for the credit bands were checked with
validate_palette.js --ordinal (light and dark): all checks pass. Every chart has one series (slot 1) or the ordinal ramp,
so no chart relies on telling categorical hues apart.
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

LIGHT = {
    "series": "#257de0", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
    "ref": "#9c9c9c", "ramp": ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"],
}
DARK = {
    "series": "#338ced", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
    "ref": "#666666", "ramp": ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"],
}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def colors() -> dict:
    try:
        return DARK if st.context.theme.type == "dark" else LIGHT
    except Exception:   # older Streamlit or no theme info: fall back to light
        return LIGHT


def style(fig: go.Figure, height: int = 320, x_title: str = "", y_title: str = "", x_grid: bool = False,
          y_grid: bool = True) -> go.Figure:
    """Recessive hairline grid on the value axis only (unless asked), margins sized to fit the tick labels."""
    c = colors()
    axis = dict(gridcolor=c["grid"], linecolor=c["axis"], zeroline=False, showline=True, ticks="", automargin=True,
                tickfont=dict(color=c["ink2"]), title_font=dict(color=c["ink2"]), title_standoff=10)
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=24, b=10), font=dict(family=FONT, color=c["ink"], size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False, bargap=0.15,
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(**axis, title_text=x_title, showgrid=x_grid)
    fig.update_yaxes(**axis, title_text=y_title, showgrid=y_grid)
    return fig


def show(fig: go.Figure) -> None:
    # theme=None keeps the palette above instead of Streamlit's own colours
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})
