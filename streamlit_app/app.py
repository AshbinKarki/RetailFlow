
"""RetailFlow — Intelligent Retail Decision Support Platform."""

from utils.ui_style import apply_global_style
from pathlib import Path
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================
# 1. APPLICATION CONFIGURATION
# ============================================

st.set_page_config(
    page_title="RetailFlow",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent

LOCAL_BUILD = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    / "RetailFlow"
    / "streamlit-build"
)

PACKAGED_ASSETS = APP_DIR / "demo_assets"

if PACKAGED_ASSETS.is_dir():

    ASSET_DIR = PACKAGED_ASSETS

else:

    ASSET_DIR = LOCAL_BUILD

DATA_DIR = ASSET_DIR / "data"

MODEL_DIR = ASSET_DIR / "model"

GITHUB_URL = (
    "https://github.com/AshbinKarki/RetailFlow"
)

PRIMARY = "#615DCD"
SECONDARY = "#529889"
POSITIVE = "#529B60"
NEGATIVE = "#BD4038"
ORANGE = "#C5672F"
TEXT = "#171717"
GRID = "#E5E7EB"

PALETTE = [
    PRIMARY,
    SECONDARY,
    ORANGE,
    "#4787CE",
    "#AD4C95",
    "#8B949E",
    "#D6A84B",
    "#71A77A",
]

ALL_MARKETS = "All markets"


# ============================================
# 2. CACHED DATA LOADERS
# ============================================

@st.cache_data(show_spinner=False)
def load_parquet(filename):

    return pd.read_parquet(
        DATA_DIR / filename
    )


@st.cache_data(show_spinner=False)
def load_json(filename):

    return json.loads(
        (DATA_DIR / filename).read_text(
            encoding="utf-8"
        )
    )


if not (
    DATA_DIR / "executive_metrics.json"
).is_file():

    st.error(
        "RetailFlow analytics assets are missing. "
        "Complete Stage 11.2 before launching."
    )

    st.stop()


# ============================================
# 3. FORMATTING UTILITIES
# ============================================

def currency(value, compact=False):

    if pd.isna(value):
        return "N/A"

    value = float(value)

    sign = "-" if value < 0 else ""

    amount = abs(value)

    if compact:

        if amount >= 1_000_000:

            return (
                f"{sign}£"
                f"{amount / 1_000_000:.2f}M"
            )

        if amount >= 1_000:

            return (
                f"{sign}£"
                f"{amount / 1_000:.1f}K"
            )

    return f"{sign}£{amount:,.2f}"


def format_figure(fig, height=340):

    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial, sans-serif",
            size=12,
            color=TEXT,
        ),
        margin=dict(
            l=10,
            r=15,
            t=20,
            b=15,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_size=12,
        ),
        colorway=PALETTE,
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
    )

    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
    )

    return fig


def display_chart(fig, key):

    st.plotly_chart(
        fig,
        theme=None,
        width="stretch",
        config={
            "displaylogo": False,
            "scrollZoom": False,
            "responsive": True,
        },
        key=key,
    )


# ============================================
# 4. REUSABLE PAGE HEADER
# ============================================

def page_header(title, subtitle):

    left, right = st.columns([5, 1])

    with left:

        st.title(title)

        st.caption(subtitle)

    with right:

        st.link_button(
            "GitHub",
            GITHUB_URL,
            icon=":material/code:",
            width="stretch",
        )


# ============================================
# 5. EXECUTIVE OVERVIEW
# ============================================

def overview_page():

    summary = load_json(
        "executive_metrics.json"
    )

    period_kpis = load_parquet(
        "period_kpis.parquet"
    )

    monthly = load_parquet(
        "monthly_sales.parquet"
    )

    heatmap_data = load_parquet(
        "purchase_heatmap.parquet"
    )

    page_header(
        "Overview",
        "Retail performance, customer behavior "
        "and business intelligence.",
    )

    st.caption(
        "Historical dataset · "
        f"{summary['start_date']} to "
        f"{summary['end_date']} · GBP"
    )

    # ----------------------------------------
    # Interactive filters
    # ----------------------------------------

    filter_left, filter_right = st.columns(
        [2, 3]
    )

    with filter_left:

        period = st.segmented_control(
            "Reporting period",
            options=["3M", "6M", "12M", "All"],
            default="All",
            key="overview_period",
        ) or "All"

    available = period_kpis.loc[
        period_kpis["period"].eq(period)
    ].copy()

    countries = sorted(
        available.loc[
            available["market"].ne(ALL_MARKETS),
            "market",
        ].unique()
    )

    with filter_right:

        market = st.selectbox(
            "Market",
            options=[ALL_MARKETS] + countries,
            key="overview_market",
        )

    selected = available.loc[
        available["market"].eq(market)
    ]

    if len(selected) != 1:

        st.warning(
            "No unique KPI record is available "
            "for this selection."
        )

        st.stop()

    kpi = selected.iloc[0]

    start = pd.Timestamp(
        kpi["start_date"]
    )

    end = pd.Timestamp(
        kpi["end_date"]
    )

    start_month = start.strftime("%Y-%m")

    end_month = end.strftime("%Y-%m")

    period_months = pd.period_range(
        start=start,
        end=end,
        freq="M",
    ).astype(str)

    trend = monthly.loc[
        monthly["market"].eq(market)
        & monthly["month"].between(
            start_month,
            end_month,
        )
    ].copy()

    trend = (
        trend.set_index("month")
        .reindex(period_months)
        .rename_axis("month")
        .reset_index()
    )

    for column in [
        "gross_sales_gbp",
        "net_sales_gbp",
        "cancellation_credit_gbp",
        "sales_invoices",
        "purchasing_customers",
    ]:

        trend[column] = (
            trend[column].fillna(0)
        )

    trend["month_date"] = pd.to_datetime(
        trend["month"] + "-01"
    )

    st.caption(
        f"Showing {start:%d %b %Y} – "
        f"{end:%d %b %Y}. "
        "December 2011 is a partial month."
    )

    # ----------------------------------------
    # Export and SQL transparency
    # ----------------------------------------

    export_col, sql_col, space = st.columns(
        [1, 1, 4]
    )

    with export_col:

        export_data = trend[
            [
                "month",
                "gross_sales_gbp",
                "cancellation_credit_gbp",
                "net_sales_gbp",
                "sales_invoices",
                "purchasing_customers",
            ]
        ].copy()

        export_data.insert(
            0, "market", market
        )

        st.download_button(
            "Export",
            data=export_data.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="retailflow_monthly_sales.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    with sql_col:

        st.link_button(
            "SQL",
            GITHUB_URL
            + "/blob/main/dbt/models/marts/"
            + "mart_daily_sales.sql",
            icon=":material/code:",
            width="stretch",
        )

    # ----------------------------------------
    # KPI cards with real sparklines
    # ----------------------------------------

    st.subheader("Retail performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Net revenue",
        currency(
            kpi["net_sales_gbp"],
            compact=True,
        ),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="green", border=True,
        chart_data=trend[
            "net_sales_gbp"
        ].tolist(),
        chart_type="area",
        help=(
            "Gross sales plus signed "
            "cancellation credits."
        ),
    )

    c2.metric(
        "Sales invoices",
        f"{int(kpi['sales_invoices']):,}",
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="primary", border=True,
        chart_data=trend[
            "sales_invoices"
        ].tolist(),
        chart_type="area",
        help=(
            "Distinct qualifying purchase "
            "invoices in the selected period."
        ),
    )

    c3.metric(
        "Customers",
        f"{int(kpi['purchasing_customers']):,}",
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="primary", border=True,
        chart_data=trend[
            "purchasing_customers"
        ].tolist(),
        chart_type="area",
        help=(
            "Distinct identified purchasing "
            "customers. Monthly customer counts "
            "are not summed to calculate this KPI."
        ),
    )

    c4.metric(
        "Average order value",
        currency(
            kpi["average_order_value_gbp"]
        ),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="green", border=True,
        chart_data=trend[
            "average_order_value_gbp"
        ].dropna().tolist(),
        chart_type="line",
        help=(
            "Gross sales divided by the "
            "distinct sales invoice count."
        ),
    )

    # ----------------------------------------
    # Monthly revenue and waterfall charts
    # ----------------------------------------

    left, right = st.columns([1.6, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Revenue performance**"
            )

            st.caption(
                "Monthly gross and net retail sales"
            )

            revenue_fig = go.Figure()

            revenue_fig.add_trace(
                go.Scatter(
                    x=trend["month_date"],
                    y=trend["gross_sales_gbp"],
                    name="Gross sales",
                    mode="lines+markers",
                    line=dict(
                        color=PRIMARY,
                        width=2,
                    ),
                    fill="tozeroy",
                    fillcolor=(
                        "rgba(97,93,205,0.13)"
                    ),
                    hovertemplate=(
                        "%{x|%b %Y}<br>"
                        "Gross: £%{y:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            revenue_fig.add_trace(
                go.Scatter(
                    x=trend["month_date"],
                    y=trend["net_sales_gbp"],
                    name="Net sales",
                    mode="lines+markers",
                    line=dict(
                        color=SECONDARY,
                        width=2,
                    ),
                    fill="tozeroy",
                    fillcolor=(
                        "rgba(82,152,137,0.15)"
                    ),
                    hovertemplate=(
                        "%{x|%b %Y}<br>"
                        "Net: £%{y:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            revenue_fig.update_yaxes(
                tickprefix="£",
            )

            revenue_fig.update_xaxes(
                tickformat="%b %Y",
            )

            revenue_fig = format_figure(
                revenue_fig
            )

            display_chart(
                revenue_fig,
                "overview_revenue",
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Revenue bridge**"
            )

            st.caption(
                "Gross sales to net revenue"
            )

            gross = float(
                kpi["gross_sales_gbp"]
            )

            credit = float(
                kpi["cancellation_credit_gbp"]
            )

            net = float(
                kpi["net_sales_gbp"]
            )

            waterfall = go.Figure(
                go.Waterfall(
                    measure=[
                        "absolute",
                        "relative",
                        "total",
                    ],
                    x=[
                        "Gross sales",
                        "Cancellations",
                        "Net revenue",
                    ],
                    y=[
                        gross,
                        credit,
                        0,
                    ],
                    text=[
                        currency(gross, True),
                        currency(credit, True),
                        currency(net, True),
                    ],
                    textposition="outside",
                    decreasing=dict(
                        marker=dict(color=ORANGE)
                    ),
                    increasing=dict(
                        marker=dict(color=SECONDARY)
                    ),
                    totals=dict(
                        marker=dict(color=PRIMARY)
                    ),
                    connector=dict(
                        line=dict(
                            color="#B0B4BE"
                        )
                    ),
                )
            )

            waterfall.update_yaxes(
                tickprefix="£",
            )

            waterfall.update_traces(
                cliponaxis=False
            )

            waterfall = format_figure(
                waterfall
            )

            waterfall.update_layout(
                showlegend=False,
                margin=dict(
                    l=10,
                    r=10,
                    t=35,
                    b=15,
                ),
            )

            display_chart(
                waterfall,
                "overview_waterfall",
            )

    # ----------------------------------------
    # Purchase activity heatmap
    # ----------------------------------------

    with st.container(border=True):

        st.markdown(
            "**When customers purchase**"
        )

        st.caption(
            "Qualifying purchase lines by "
            "weekday and recorded hour"
        )

        activity = heatmap_data.loc[
            heatmap_data["market"].eq(market)
            & heatmap_data["month"].between(
                start_month,
                end_month,
            )
        ]

        heat = activity.pivot_table(
            index="weekday",
            columns="hour",
            values="sales_lines",
            aggfunc="sum",
            fill_value=0,
        )

        heat = (
            heat.reindex(
                index=range(7),
                columns=range(24),
                fill_value=0,
            )
            .fillna(0)
        )

        weekdays = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]

        hours = [
            f"{h:02d}:00"
            for h in range(24)
        ]

        heat_fig = go.Figure(
            go.Heatmap(
                z=heat.to_numpy(),
                x=hours,
                y=weekdays,
                colorscale=[
                    [0.0, "#F5F3FF"],
                    [0.25, "#DDD9F8"],
                    [0.5, "#ADA6E9"],
                    [0.75, "#8279D8"],
                    [1.0, PRIMARY],
                ],
                xgap=2,
                ygap=2,
                colorbar=dict(
                    title="Sales lines"
                ),
                hovertemplate=(
                    "%{y}<br>"
                    "%{x}<br>"
                    "Sales lines: %{z:,.0f}"
                    "<extra></extra>"
                ),
            )
        )

        heat_fig = format_figure(
            heat_fig,
            height=300,
        )

        heat_fig.update_yaxes(
            autorange="reversed",
            showgrid=False,
        )

        heat_fig.update_xaxes(
            tickangle=0,
            tickvals=hours[::3],
        )

        display_chart(
            heat_fig,
            "overview_heatmap",
        )

    # ----------------------------------------
    # Market contribution and rankings
    # ----------------------------------------

    market_mix = available.loc[
        available["market"].ne(ALL_MARKETS)
        & available["gross_sales_gbp"].gt(0)
    ].sort_values(
        "gross_sales_gbp",
        ascending=False,
    )

    left, right = st.columns([1, 1.5])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Revenue contribution**"
            )

            st.caption(
                "All markets · selected period "
                "· gross sales"
            )

            top_markets = market_mix.head(
                7
            )[
                ["market", "gross_sales_gbp"]
            ].copy()

            other_revenue = market_mix.iloc[
                7:
            ]["gross_sales_gbp"].sum()

            if other_revenue > 0:

                top_markets = pd.concat(
                    [
                        top_markets,
                        pd.DataFrame({
                            "market": ["Other"],
                            "gross_sales_gbp": [
                                other_revenue
                            ],
                        }),
                    ],
                    ignore_index=True,
                )

            donut = go.Figure(
                go.Pie(
                    labels=top_markets["market"],
                    values=top_markets[
                        "gross_sales_gbp"
                    ],
                    hole=0.68,
                    marker=dict(
                        colors=PALETTE,
                        line=dict(
                            color="#FFFFFF",
                            width=2,
                        ),
                    ),
                    textinfo="none",
                    hovertemplate=(
                        "%{label}<br>"
                        "£%{value:,.2f}<br>"
                        "%{percent}"
                        "<extra></extra>"
                    ),
                )
            )

            donut.add_annotation(
                text=currency(
                    market_mix[
                        "gross_sales_gbp"
                    ].sum(),
                    compact=True,
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20),
            )

            donut = format_figure(
                donut,
                height=320,
            )

            donut.update_layout(
                legend=dict(
                    orientation="h",
                    y=-0.05,
                )
            )

            display_chart(
                donut,
                "overview_market_donut",
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Top markets**"
            )

            st.caption(
                "All markets · ranked by gross sales"
            )

            ranking = market_mix.head(
                10
            ).sort_values(
                "gross_sales_gbp"
            )

            bar = go.Figure(
                go.Bar(
                    x=ranking[
                        "gross_sales_gbp"
                    ],
                    y=ranking["market"],
                    orientation="h",
                    marker_color=PRIMARY,
                    hovertemplate=(
                        "%{y}<br>"
                        "Gross: £%{x:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            bar = format_figure(
                bar,
                height=320,
            )

            bar.update_xaxes(
                tickprefix="£",
            )

            display_chart(
                bar,
                "overview_market_ranking",
            )

    # ----------------------------------------
    # Footer
    # ----------------------------------------

    st.divider()

    st.caption(
        "RetailFlow · Professional Portfolio Edition "
        "· Historical data from the UCI Online Retail "
        "dataset · No live AWS queries."
    )


# ============================================
# 6. REMAINING PAGE SKELETONS
# ============================================

def sales_page():

    from components.sales_dashboard import render_sales

    render_sales(
        load_parquet=load_parquet,
        page_header=page_header,
        currency=currency,
        format_figure=format_figure,
        display_chart=display_chart,
    )


def customers_page():

    from components.customer_dashboard import render_customers

    render_customers(
        load_parquet=load_parquet,
        page_header=page_header,
        currency=currency,
        format_figure=format_figure,
        display_chart=display_chart,
    )


def products_page():

    from components.product_dashboard import render_products

    render_products(
        load_parquet=load_parquet,
        page_header=page_header,
        currency=currency,
        format_figure=format_figure,
        display_chart=display_chart,
    )


def ml_page():

    from components.ml_dashboard import render_ml

    render_ml(
        model_dir=MODEL_DIR,
        load_json=load_json,
        page_header=page_header,
        currency=currency,
        format_figure=format_figure,
        display_chart=display_chart,
    )


def campaigns_page():

    from components.campaign_dashboard import (
        render_campaigns,
    )

    render_campaigns(
        data_dir=DATA_DIR,
        load_json=load_json,
        page_header=page_header,
        currency=currency,
        format_figure=format_figure,
        display_chart=display_chart,
    )


def mlops_page():

    from components.mlops_dashboard import (
        render_mlops,
    )

    render_mlops(
        data_dir=DATA_DIR,
        model_dir=MODEL_DIR,
        load_json=load_json,
        load_parquet=load_parquet,
        page_header=page_header,
        format_figure=format_figure,
        display_chart=display_chart,
    )

# ============================================
# 7. HORIZONTAL NAVIGATION
# ============================================


pages = [
    st.Page(
        overview_page,
        title="Overview",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        sales_page,
        title="Sales",
        icon=":material/monitoring:",
        url_path="sales",
    ),
    st.Page(
        customers_page,
        title="Customers",
        icon=":material/groups:",
        url_path="customers",
    ),
    st.Page(
        products_page,
        title="Products",
        icon=":material/inventory_2:",
        url_path="products",
    ),
    st.Page(
        ml_page,
        title="ML Studio",
        icon=":material/psychology:",
        url_path="ml-studio",
    ),
    st.Page(
        campaigns_page,
        title="Campaigns",
        icon=":material/ads_click:",
        url_path="campaigns",
    ),
    st.Page(
        mlops_page,
        title="MLOps",
        icon=":material/account_tree:",
        url_path="mlops",
    ),
]


apply_global_style()

navigation = st.navigation(
    pages,
    position="top",
)

navigation.run()
