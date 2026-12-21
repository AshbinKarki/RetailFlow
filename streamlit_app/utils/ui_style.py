
"""Shared visual styling for RetailFlow."""

from pathlib import Path

import streamlit as st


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
