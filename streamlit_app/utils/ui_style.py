
"""Shared visual styling for RetailFlow."""

from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

APP_DIR = Path(__file__).resolve().parents[1]

PRIMARY = "#615DCD"
SECONDARY = "#529889"
POSITIVE = "#529B60"
NEGATIVE = "#BD4038"
ORANGE = "#C5672F"

TEXT = "#22253A"
MUTED = "#697386"
BORDER = "#E3E5EB"
BACKGROUND = "#FFFFFF"


GLOBAL_CSS = """
<style>

/* Main application spacing */

[data-testid="stMainBlockContainer"] {
    max-width: 1800px;
    padding-top: 4.75rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* Heading hierarchy */

[data-testid="stMainBlockContainer"] h1 {
    font-size: 2.25rem;
    font-weight: 700;
    letter-spacing: -0.035em;
    padding-top: 0;
    padding-bottom: 0.3rem;
}

[data-testid="stMainBlockContainer"] h2 {
    font-size: 1.65rem;
    font-weight: 650;
    letter-spacing: -0.02em;
}

[data-testid="stMainBlockContainer"] h3 {
    font-size: 1.3rem;
    font-weight: 600;
}

/* KPI cards */

[data-testid="stMetricValue"] {
    font-weight: 650;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.025em;
}

[data-testid="stMetricLabel"] {
    font-weight: 500;
}

/* Top navigation */

[data-testid="stHeader"] {
    border-bottom: 1px solid #ECEEF2;
}

/* Tables and charts */

[data-testid="stDataFrame"] {
    border-radius: 8px;
}

[data-testid="stCaptionContainer"] {
    line-height: 1.5;
}

/* Dividers */

hr {
    border-color: #ECEEF2;
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
}

/* Responsive layout */

@media (max-width: 768px) {

    [data-testid="stMainBlockContainer"] {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 5.25rem !important;
    }

    [data-testid="stMainBlockContainer"] h1 {
        font-size: 1.8rem;
    }

    [data-testid="stMainBlockContainer"] h2 {
        font-size: 1.4rem;
    }
}

</style>
"""


def apply_global_style():

    logo = APP_DIR / "assets" / "retailflow_icon.svg"

    if not logo.is_file():
        raise FileNotFoundError(
            "RetailFlow branding asset is missing."
        )

    st.logo(
        str(logo),
        size="large",
    )

    st.markdown(
        GLOBAL_CSS,
        unsafe_allow_html=True,
    )


def monthly_metric(
    column,
    label,
    value,
    trend,
    field,
    key,
    color=PRIMARY,
    kind="area",
    money=False,
    absolute=False,
    help_text=None,
):

    data = trend.sort_values("month_date").copy()

    months = data["month_date"].dt.strftime("%Y-%m").tolist()

    hover_months = (
        data["month_date"]
        .dt.strftime("%B %Y")
        .tolist()
    )

    series = data[field]

    if absolute:
        series = series.abs()

    values = [
        None if pd.isna(v) else float(v)
        for v in series
    ]

    # Numerical month labels at three-month intervals.
    if len(months) <= 3:
        positions = list(range(len(months)))
    else:
        positions = list(range(0, len(months), 3))

        if positions[-1] != len(months) - 1:
            positions.append(len(months) - 1)

    tick_values = [months[i] for i in positions]
    tick_labels = [months[i][-2:] for i in positions]

    # Full month and exact value on hover.
    value_format = (
        "£%{y:,.2f}" if money else "%{y:,.0f}"
    )

    hover_template = (
        "%{customdata}<br>"
        + value_format
        + "<extra></extra>"
    )

    fig = go.Figure()

    if kind == "bar":

        fig.add_trace(go.Bar(
            x=months,
            y=values,
            width=0.62,
            marker_color=color,
            customdata=hover_months,
            hovertemplate=hover_template,
        ))

    else:

        red, green, blue = (
            int(color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        fig.add_trace(go.Scatter(
            x=months,
            y=values,
            mode="lines+markers",
            marker=dict(size=3, color=color),
            line=dict(color=color, width=2),
            fill="tozeroy" if kind == "area" else None,
            fillcolor=f"rgba({red},{green},{blue},0.12)",
            connectgaps=False,
            customdata=hover_months,
            hovertemplate=hover_template,
        ))

    fig.update_layout(
        height=100,
        margin=dict(l=10, r=10, t=5, b=22),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x",
        hoverlabel=dict(font_size=12),
    )

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=months,
        tickmode="array",
        tickvals=tick_values,
        ticktext=tick_labels,
        tickfont=dict(size=10, color=MUTED),
        showgrid=False,
        showline=False,
        zeroline=False,
        fixedrange=True,
    )

    fig.update_yaxes(
        visible=False,
        fixedrange=True,
    )

    delta_color = {
        PRIMARY: "primary",
        POSITIVE: "green",
        ORANGE: "orange",
    }.get(color, "primary")

    with column.container(border=True):

        st.metric(
            label,
            value,
            delta="Monthly trend",
            delta_arrow="off",
            delta_color=delta_color,
            help=help_text,
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key=key,
            theme=None,
            config={
                "displayModeBar": False,
                "scrollZoom": False,
            },
        )
