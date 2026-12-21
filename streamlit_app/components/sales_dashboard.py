
"""RetailFlow sales and market analytics dashboard."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PRIMARY = "#615DCD"
SECONDARY = "#529889"
ORANGE = "#C5672F"
ALL_MARKETS = "All markets"


def render_sales(
    load_parquet,
    page_header,
    currency,
    format_figure,
    display_chart,
):

    # ========================================
    # 1. LOAD DATA
    # ========================================

    period_kpis = load_parquet(
        "period_kpis.parquet"
    )

    monthly = load_parquet(
        "monthly_sales.parquet"
    )

    daily = load_parquet(
        "daily_sales.parquet"
    )

    page_header(
        "Sales Analytics",
        "Revenue performance, market intelligence "
        "and cancellation analysis.",
    )

    # ========================================
    # 2. INTERACTIVE FILTERS
    # ========================================

    left, right = st.columns([2, 3])

    with left:

        period = st.segmented_control(
            "Reporting period",
            ["3M", "6M", "12M", "All"],
            default="All",
            key="sales_period",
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

    with right:

        market = st.selectbox(
            "Market",
            [ALL_MARKETS] + countries,
            key="sales_market",
        )

    selected = available.loc[
        available["market"].eq(market)
    ]

    if selected.empty:

        st.warning("No data for this selection.")
        return

    kpi = selected.iloc[0]

    start = pd.Timestamp(kpi["start_date"])
    end = pd.Timestamp(kpi["end_date"])

    st.caption(
        f"{start:%d %b %Y} – {end:%d %b %Y} "
        "· December 2011 is a partial month."
    )

    start_month = start.strftime("%Y-%m")
    end_month = end.strftime("%Y-%m")

    trend = monthly.loc[
        monthly["market"].eq(market)
        & monthly["month"].between(
            start_month,
            end_month,
        )
    ].copy()

    month_index = pd.period_range(
        start=start,
        end=end,
        freq="M",
    ).astype(str)

    trend = (
        trend.set_index("month")
        .reindex(month_index)
        .rename_axis("month")
        .reset_index()
    )

    for column in [
        "gross_sales_gbp",
        "net_sales_gbp",
        "cancellation_credit_gbp",
        "sales_invoices",
    ]:

        trend[column] = trend[column].fillna(0)

    trend["month_date"] = pd.to_datetime(
        trend["month"] + "-01"
    )

    # ========================================
    # 3. KPI CARDS
    # ========================================

    st.subheader("Revenue performance")

    a, b, c, d = st.columns(4)

    a.metric(
        "Gross sales",
        currency(kpi["gross_sales_gbp"], True),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="primary", height="stretch", border=True,
        chart_data=trend[
            "gross_sales_gbp"
        ].tolist(),
        chart_type="area",
    )

    b.metric(
        "Net revenue",
        currency(kpi["net_sales_gbp"], True),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="green", height="stretch", border=True,
        chart_data=trend[
            "net_sales_gbp"
        ].tolist(),
        chart_type="area",
    )

    c.metric(
        "Cancellation credits",
        currency(
            abs(kpi["cancellation_credit_gbp"]),
            True,
        ),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="orange", height="stretch", border=True,
        chart_data=trend[
            "cancellation_credit_gbp"
        ].abs().tolist(),
        chart_type="bar",
    )

    cancellation_rate = float(
        kpi["cancellation_rate_pct"]
    )

    d.metric(
        "Cancellation value rate",
        (
            f"{cancellation_rate:.2f}%"
            if pd.notna(cancellation_rate)
            else "N/A"
        ),
        height="stretch", border=True,
        help=(
            "Absolute cancellation credit value "
            "divided by gross sales."
        ),
    )

    # ========================================
    # 4. MONTHLY SALES CHART
    # ========================================

    left, right = st.columns([1.6, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Monthly sales performance**"
            )

            st.caption(
                "Gross sales and net revenue by month"
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=trend["month_date"],
                    y=trend["gross_sales_gbp"],
                    name="Gross sales",
                    marker_color=PRIMARY,
                    hovertemplate=(
                        "%{x|%b %Y}<br>"
                        "Gross sales: £%{y:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=trend["month_date"],
                    y=trend["net_sales_gbp"],
                    name="Net revenue",
                    mode="lines+markers",
                    line=dict(
                        color=SECONDARY,
                        width=3,
                    ),
                    hovertemplate=(
                        "%{x|%b %Y}<br>"
                        "Net revenue: £%{y:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.update_yaxes(
                tickprefix="£"
            )

            fig.update_xaxes(
                tickformat="%b %Y"
            )

            display_chart(
                format_figure(fig, height=350),
                "sales_monthly_revenue",
            )

    # ========================================
    # 5. CANCELLATION RATE GAUGE
    # ========================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Cancellation value rate**"
            )

            st.caption(
                "Cancellation credits relative "
                "to gross sales"
            )

            if pd.isna(cancellation_rate):

                st.info(
                    "No qualifying gross sales "
                    "for this selection."
                )

            else:

                axis_max = max(
                    100,
                    cancellation_rate * 1.1,
                )

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=cancellation_rate,
                        number={
                            "suffix": "%",
                            "valueformat": ".2f",
                            "font": {"size": 40},
                        },
                        gauge={
                            "axis": {
                                "range": [0, axis_max]
                            },
                            "bar": {
                                "color": ORANGE
                            },
                            "bgcolor": "#F0EFF8",
                            "borderwidth": 0,
                        },
                    )
                )

                gauge.update_layout(
                    height=350,
                    paper_bgcolor="#FFFFFF",
                    margin=dict(
                        l=35,
                        r=35,
                        t=50,
                        b=35,
                    ),
                )

                display_chart(
                    gauge,
                    "sales_cancel_gauge",
                )

            st.caption(
                "A value-based cancellation measure, "
                "not the percentage of cancelled orders."
            )

    # ========================================
    # 6. DAILY AND MONTHLY TRENDS
    # ========================================

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("**Daily net revenue**")

            daily_trend = daily.loc[
                daily["market"].eq(market)
            ].copy()

            daily_trend["date"] = pd.to_datetime(
                daily_trend["date"]
            )

            daily_trend = daily_trend.loc[
                daily_trend["date"].between(
                    start,
                    end,
                )
            ]

            daily_trend = (
                daily_trend.set_index("date")
                .reindex(
                    pd.date_range(start, end)
                )
                .rename_axis("date")
                .reset_index()
            )

            daily_trend["net_sales_gbp"] = (
                daily_trend[
                    "net_sales_gbp"
                ].fillna(0)
            )

            daily_trend["rolling_revenue"] = (
                daily_trend["net_sales_gbp"]
                .rolling(7, min_periods=1)
                .mean()
            )

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=daily_trend["date"],
                    y=daily_trend["net_sales_gbp"],
                    name="Daily revenue",
                    line=dict(
                        color="#B8B5E7",
                        width=1,
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=daily_trend["date"],
                    y=daily_trend["rolling_revenue"],
                    name="7-day moving average",
                    line=dict(
                        color=PRIMARY,
                        width=2.5,
                    ),
                )
            )

            fig.update_yaxes(
                tickprefix="£"
            )

            display_chart(
                format_figure(fig, 320),
                "sales_daily_revenue",
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Monthly cancellation credits**"
            )

            fig = go.Figure(
                go.Bar(
                    x=trend["month_date"],
                    y=trend[
                        "cancellation_credit_gbp"
                    ].abs(),
                    marker_color=ORANGE,
                    name="Cancellation credits",
                )
            )

            fig.update_yaxes(
                tickprefix="£"
            )

            fig.update_xaxes(
                tickformat="%b %Y"
            )

            display_chart(
                format_figure(fig, 320),
                "sales_cancellations",
            )

    # ========================================
    # 7. INTERNATIONAL MARKET COMPARISON
    # ========================================

    st.subheader("Market intelligence")

    st.caption(
        "Cross-market comparison for the selected "
        "reporting period, independent of the "
        "individual market filter above."
    )

    markets = available.loc[
        available["market"].ne(ALL_MARKETS)
    ].copy()

    left, right = st.columns([2, 3])

    with left:

        exclude_uk = st.toggle(
            "Exclude United Kingdom",
            value=False,
            key="sales_exclude_uk",
        )

    with right:

        metric = st.segmented_control(
            "Ranking metric",
            ["Gross sales", "Net revenue", "Orders"],
            default="Gross sales",
            key="sales_ranking_metric",
        ) or "Gross sales"

    if exclude_uk:

        markets = markets.loc[
            markets["market"].ne("United Kingdom")
        ]

    ranking_columns = {
        "Gross sales": "gross_sales_gbp",
        "Net revenue": "net_sales_gbp",
        "Orders": "sales_invoices",
    }

    ranking_column = ranking_columns[metric]

    ranked = markets.sort_values(
        ranking_column,
        ascending=False,
    )

    with st.container(border=True):

        st.markdown("**Top 10 markets**")

        top = ranked.head(10).sort_values(
            ranking_column
        )

        fig = go.Figure(
            go.Bar(
                x=top[ranking_column],
                y=top["market"],
                orientation="h",
                marker_color=PRIMARY,
                text=[
                    (
                        f"{int(value):,}"
                        if metric == "Orders"
                        else currency(value, True)
                    )
                    for value in top[ranking_column]
                ],
                textposition="outside",
                cliponaxis=False,
            )
        )

        if metric != "Orders":

            fig.update_xaxes(
                tickprefix="£"
            )

        fig = format_figure(fig, 380)

        fig.update_layout(
            margin=dict(
                l=15,
                r=85,
                t=15,
                b=15,
            )
        )

        display_chart(
            fig,
            "sales_market_ranking",
        )

    # ========================================
    # 8. SEARCHABLE ANALYTICAL TABLE
    # ========================================

    with st.container(border=True):

        st.markdown(
            "**Market performance table**"
        )

        search = st.text_input(
            "Search market",
            placeholder="Search country...",
            key="sales_country_search",
        )

        table = ranked.copy()

        if search.strip():

            table = table.loc[
                table["market"].str.contains(
                    search.strip(),
                    case=False,
                    regex=False,
                    na=False,
                )
            ]

        table = table[
            [
                "market",
                "gross_sales_gbp",
                "net_sales_gbp",
                "sales_invoices",
                "purchasing_customers",
                "average_order_value_gbp",
                "cancellation_rate_pct",
            ]
        ].copy()

        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "market": "Market",

                "gross_sales_gbp":
                    st.column_config.NumberColumn(
                        "Gross sales",
                        format="£%.2f",
                    ),

                "net_sales_gbp":
                    st.column_config.NumberColumn(
                        "Net revenue",
                        format="£%.2f",
                    ),

                "sales_invoices": "Orders",

                "purchasing_customers":
                    "Customers",

                "average_order_value_gbp":
                    st.column_config.NumberColumn(
                        "Avg. order value",
                        format="£%.2f",
                    ),

                "cancellation_rate_pct":
                    st.column_config.NumberColumn(
                        "Cancellation rate (%)",
                        format="%.2f",
                    ),
            },
        )

        st.caption(
            f"{len(table)} markets displayed"
        )

        export = table.assign(
            reporting_period=period,
            start_date=start.date().isoformat(),
            end_date=end.date().isoformat(),
        )

        st.download_button(
            "Export market analytics",
            export.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="retailflow_market_analytics.csv",
            mime="text/csv",
            icon=":material/download:",
            key="sales_export",
        )

    # ========================================
    # 9. FOOTER
    # ========================================

    st.divider()

    st.caption(
        "RetailFlow · Historical retail analytics "
        "· GBP · No live AWS queries"
    )
