
"""RetailFlow customer intelligence and RFM segmentation."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================
# 1. CUSTOMER SEGMENT CONFIGURATION
# ============================================

PRIMARY = "#615DCD"
SECONDARY = "#529889"

SEGMENT_COLORS = {
    "Champions": "#529B60",
    "Loyal Customers": "#615DCD",
    "Regular Customers": "#4787CE",
    "Recent Low Frequency": "#529889",
    "At Risk": "#C5672F",
    "Dormant": "#BD4038",
}

SEGMENT_ACTIONS = {
    "Champions": (
        "Reward loyalty with exclusive offers "
        "and early product access."
    ),
    "Loyal Customers": (
        "Encourage cross-selling and introduce "
        "loyalty rewards."
    ),
    "Regular Customers": (
        "Increase purchase frequency through "
        "personalized recommendations."
    ),
    "Recent Low Frequency": (
        "Encourage a second purchase through "
        "onboarding campaigns."
    ),
    "At Risk": (
        "Test targeted win-back campaigns "
        "and personalized incentives."
    ),
    "Dormant": (
        "Test low-cost reactivation campaigns "
        "before allocating more budget."
    ),
}


def render_customers(
    load_parquet,
    page_header,
    currency,
    format_figure,
    display_chart,
):

    # ========================================
    # 2. LOAD VALIDATED RFM DATA
    # ========================================

    rfm = load_parquet(
        "rfm_segments.parquet"
    ).copy()

    scores = load_parquet(
        "rfm_scores.parquet"
    ).copy()

    rfm = rfm.sort_values(
        "customers",
        ascending=False
    ).reset_index(drop=True)

    total_customers = int(
        rfm["customers"].sum()
    )

    snapshot_date = pd.Timestamp(
        rfm["as_of_date"].iloc[0]
    )

    page_header(
        "Customer Intelligence",
        "Customer segmentation, purchase behavior "
        "and marketing opportunities.",
    )

    st.caption(
        f"RFM snapshot: {snapshot_date:%d %b %Y} "
        "· Full historical period · All markets"
    )

    # ========================================
    # 3. SEGMENT FILTERS
    # ========================================

    options = rfm[
        "customer_segment"
    ].tolist()

    def reset_segments():

        st.session_state[
            "customer_segments"
        ] = options

        st.session_state[
            "customer_search"
        ] = ""

        st.session_state[
            "customer_chart_revision"
        ] = (
            st.session_state.get(
                "customer_chart_revision", 0
            ) + 1
        )

    left, right = st.columns([5, 1])

    with right:

        st.button(
            "Reset filters",
            icon=":material/restart_alt:",
            on_click=reset_segments,
            width="stretch",
        )

    with left:

        selected_segments = st.multiselect(
            "Customer segments",
            options=options,
            default=options,
            key="customer_segments",
        )

    filtered = rfm.loc[
        rfm["customer_segment"].isin(
            selected_segments
        )
    ].copy()

    if filtered.empty:

        st.info(
            "Select at least one customer segment."
        )

        return

    selected_count = int(
        filtered["customers"].sum()
    )

    # ========================================
    # 4. WEIGHTED CUSTOMER METRICS
    # ========================================

    def weighted_average(column):

        return float(
            (
                filtered[column]
                * filtered["customers"]
            ).sum()
            / selected_count
        )

    avg_frequency = weighted_average(
        "avg_frequency"
    )

    avg_recency = weighted_average(
        "avg_recency_days"
    )

    avg_monetary = weighted_average(
        "avg_monetary_gbp"
    )

    # ========================================
    # 5. CUSTOMER KPI CARDS
    # ========================================

    st.subheader("Customer portfolio")

    a, b, c, d = st.columns(4)

    a.metric(
        "Purchasing customers",
        f"{selected_count:,}",
        border=True,
        help=(
            "Unique identified customers with "
            "at least one qualifying purchase."
        ),
    )

    b.metric(
        "Average frequency",
        f"{avg_frequency:.2f}",
        border=True,
        help=(
            "Average number of qualifying "
            "purchase invoices per customer."
        ),
    )

    c.metric(
        "Average recency",
        f"{avg_recency:.1f} days",
        border=True,
        help=(
            "Average days since the most "
            "recent qualifying purchase."
        ),
    )

    d.metric(
        "Average monetary value",
        currency(avg_monetary),
        border=True,
        help=(
            "Average historical net sales "
            "per purchasing customer."
        ),
    )

    # ========================================
    # 6. CUSTOMER SEGMENT BUBBLE CHART
    # ========================================

    left, right = st.columns([1.6, 1])

    chart_segments = set()

    with left:

        with st.container(border=True):

            st.markdown(
                "**Purchase frequency vs. monetary value**"
            )

            st.caption(
                "Each bubble represents one RFM segment. "
                "Bubble size represents customer count. "
                "Select bubbles to filter the table below."
            )

            fig = go.Figure()

            max_customers = float(
                filtered["customers"].max()
            )

            size_reference = (
                2 * max_customers / (65 ** 2)
            )

            for row in filtered.itertuples(
                index=False
            ):

                segment = row.customer_segment

                fig.add_trace(
                    go.Scatter(
                        x=[row.avg_frequency],
                        y=[row.avg_monetary_gbp],
                        mode="markers",
                        name=segment,
                        customdata=[[
                            segment,
                            int(row.customers),
                            float(row.avg_recency_days),
                        ]],
                        marker=dict(
                            size=[row.customers],
                            sizemode="area",
                            sizeref=size_reference,
                            sizemin=10,
                            color=SEGMENT_COLORS.get(
                                segment,
                                PRIMARY,
                            ),
                            opacity=0.80,
                            line=dict(
                                color="#FFFFFF",
                                width=1.5,
                            ),
                        ),
                        hovertemplate=(
                            "<b>%{customdata[0]}</b>"
                            "<br>Customers: "
                            "%{customdata[1]:,}"
                            "<br>Average frequency: "
                            "%{x:.2f}"
                            "<br>Average monetary value: "
                            "£%{y:,.2f}"
                            "<br>Average recency: "
                            "%{customdata[2]:.1f} days"
                            "<extra></extra>"
                        ),
                    )
                )

            fig = format_figure(
                fig,
                height=360,
            )

            fig.update_xaxes(
                title="Average purchase frequency",
                rangemode="tozero",
            )

            fig.update_yaxes(
                title="Average monetary value",
                tickprefix="£",
            )

            fig.update_layout(
                clickmode="event+select",
                margin=dict(
                    l=15,
                    r=20,
                    t=45,
                    b=30,
                ),
            )

            revision = st.session_state.get(
                "customer_chart_revision", 0
            )

            filter_key = "|".join(
                sorted(selected_segments)
            )

            event = st.plotly_chart(
                fig,
                theme=None,
                width="stretch",
                on_select="rerun",
                selection_mode=(
                    "points", "box", "lasso"
                ),
                key=(
                    f"customer_bubble_"
                    f"{revision}_{filter_key}"
                ),
                config={
                    "displaylogo": False,
                    "scrollZoom": False,
                },
            )

            for point in event.selection.points:

                values = point.get(
                    "customdata"
                )

                if values:

                    chart_segments.add(
                        values[0]
                    )

    # ========================================
    # 7. CUSTOMER DISTRIBUTION DONUT
    # ========================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Customer distribution**"
            )

            st.caption(
                "Customer share across "
                "selected RFM segments"
            )

            donut = go.Figure(
                go.Pie(
                    labels=filtered[
                        "customer_segment"
                    ],
                    values=filtered[
                        "customers"
                    ],
                    hole=0.70,
                    sort=False,
                    marker=dict(
                        colors=[
                            SEGMENT_COLORS.get(
                                segment,
                                PRIMARY
                            )
                            for segment in filtered[
                                "customer_segment"
                            ]
                        ],
                        line=dict(
                            color="#FFFFFF",
                            width=3,
                        ),
                    ),
                    textinfo="percent",
                    hovertemplate=(
                        "%{label}<br>"
                        "Customers: %{value:,}<br>"
                        "Share: %{percent}"
                        "<extra></extra>"
                    ),
                )
            )

            donut.add_annotation(
                x=0.5,
                y=0.5,
                text=(
                    f"<b>{selected_count:,}</b>"
                    "<br>Customers"
                ),
                showarrow=False,
                font=dict(size=17),
            )

            donut = format_figure(
                donut,
                height=360,
            )

            donut.update_layout(
                margin=dict(
                    l=15,
                    r=15,
                    t=10,
                    b=70,
                ),
                legend=dict(
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.12,
                    yanchor="top",
                    font=dict(size=10),
                ),
            )

            display_chart(
                donut,
                "customer_distribution",
            )

    # ========================================
    # 8. RFM SCORE HEATMAP
    # ========================================

    left, right = st.columns([1, 1.2])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Recency and frequency matrix**"
            )

            st.caption(
                "Customer counts by RFM scores. "
                "Higher scores indicate more recent "
                "or more frequent purchasing."
            )

            selected_scores = scores.loc[
                scores["customer_segment"].isin(
                    selected_segments
                )
            ]

            matrix = (
                selected_scores.pivot_table(
                    index="r_score",
                    columns="f_score",
                    values="customers",
                    aggfunc="sum",
                    fill_value=0,
                )
                .reindex(
                    index=range(1, 6),
                    columns=range(1, 6),
                    fill_value=0,
                )
                .fillna(0)
                .astype(int)
            )

            heatmap = go.Figure(
                go.Heatmap(
                    z=matrix.to_numpy(),
                    x=list(range(1, 6)),
                    y=list(range(1, 6)),
                    colorscale=[
                        [0, "#F5F3FF"],
                        [0.25, "#DDD9F8"],
                        [0.5, "#ADA6E9"],
                        [0.75, "#8279D8"],
                        [1, PRIMARY],
                    ],
                    text=matrix.to_numpy(),
                    texttemplate="%{text}",
                    xgap=3,
                    ygap=3,
                    colorbar=dict(
                        title="Customers"
                    ),
                    hovertemplate=(
                        "Recency score: %{y}<br>"
                        "Frequency score: %{x}<br>"
                        "Customers: %{z:,}"
                        "<extra></extra>"
                    ),
                )
            )

            heatmap = format_figure(
                heatmap,
                height=320,
            )

            heatmap.update_xaxes(
                title="Frequency score",
                dtick=1,
            )

            heatmap.update_yaxes(
                title="Recency score",
                dtick=1,
                showgrid=False,
            )

            display_chart(
                heatmap,
                "customer_rfm_heatmap",
            )

    # ========================================
    # 9. SEGMENT REVENUE COMPARISON
    # ========================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Net revenue by customer segment**"
            )

            st.caption(
                "Historical net sales from "
                "identified purchasing customers"
            )

            revenue = filtered.sort_values(
                "net_sales_gbp",
                ascending=True,
            )

            fig = go.Figure(
                go.Bar(
                    x=revenue["net_sales_gbp"],
                    y=revenue["customer_segment"],
                    orientation="h",
                    marker_color=[
                        SEGMENT_COLORS.get(
                            segment,
                            PRIMARY,
                        )
                        for segment in revenue[
                            "customer_segment"
                        ]
                    ],
                    text=[
                        currency(value, True)
                        for value in revenue[
                            "net_sales_gbp"
                        ]
                    ],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate=(
                        "%{y}<br>"
                        "Net revenue: £%{x:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig = format_figure(
                fig,
                height=320,
            )

            fig.update_xaxes(
                tickprefix="£",
            )

            fig.update_yaxes(
                showgrid=False,
                automargin=True,
            )

            fig.update_layout(
                margin=dict(
                    l=15,
                    r=90,
                    t=15,
                    b=20,
                ),
            )

            display_chart(
                fig,
                "customer_segment_revenue",
            )

    # ========================================
    # 10. CROSS-FILTERED SEGMENT TABLE
    # ========================================

    st.subheader("Customer segment intelligence")

    with st.container(border=True):

        table = filtered.copy()

        if chart_segments:

            table = table.loc[
                table["customer_segment"].isin(
                    chart_segments
                )
            ]

            st.caption(
                "Chart selection: "
                + ", ".join(
                    sorted(chart_segments)
                )
            )

        search = st.text_input(
            "Search customer segment",
            placeholder="Search Champions, Loyal, At Risk...",
            key="customer_search",
        )

        if search.strip():

            table = table.loc[
                table[
                    "customer_segment"
                ].str.contains(
                    search.strip(),
                    case=False,
                    regex=False,
                    na=False,
                )
            ]

        table["customer_share"] = (
            table["customers"]
            / total_customers
        )

        table["recommended_strategy"] = (
            table["customer_segment"]
            .map(SEGMENT_ACTIONS)
        )

        table = table[
            [
                "customer_segment",
                "customers",
                "customer_share",
                "avg_recency_days",
                "avg_frequency",
                "avg_monetary_gbp",
                "net_sales_gbp",
                "recommended_strategy",
            ]
        ].sort_values(
            "customers",
            ascending=False,
        )

        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "customer_segment": "Segment",

                "customers":
                    st.column_config.NumberColumn(
                        "Customers",
                        format='%,d',
                    ),

                "customer_share":
                    st.column_config.ProgressColumn(
                        "Portfolio share",
                        format="percent",
                        min_value=0,
                        max_value=1,
                    ),

                "avg_recency_days":
                    st.column_config.NumberColumn(
                        "Avg. recency (days)",
                        format="%.1f",
                    ),

                "avg_frequency":
                    st.column_config.NumberColumn(
                        "Avg. frequency",
                        format="%.2f",
                    ),

                "avg_monetary_gbp":
                    st.column_config.NumberColumn(
                        "Avg. monetary value",
                        format="£%.2f",
                    ),

                "net_sales_gbp":
                    st.column_config.NumberColumn(
                        "Net revenue",
                        format="£%.2f",
                    ),

                "recommended_strategy":
                    st.column_config.TextColumn(
                        "Suggested strategy",
                        width="large",
                    ),
            },
        )

        st.caption(
            f"{len(table)} segments displayed "
            f"· {int(table['customers'].sum()):,} customers"
        )

        if not table.empty:

            export = table.assign(
                snapshot_date=(
                    snapshot_date.date().isoformat()
                )
            )

            st.download_button(
                "Export customer analytics",
                data=export.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=(
                    "retailflow_customer_segments.csv"
                ),
                mime="text/csv",
                icon=":material/download:",
                key="customer_export",
            )

    # ========================================
    # 11. BUSINESS STRATEGY PANEL
    # ========================================

    st.subheader("Recommended business actions")

    action_segments = table[
        "customer_segment"
    ].tolist()

    for index in range(
        0, len(action_segments), 3
    ):

        columns = st.columns(3)

        for column, segment in zip(
            columns,
            action_segments[index:index + 3],
        ):

            segment_data = rfm.loc[
                rfm["customer_segment"].eq(
                    segment
                )
            ].iloc[0]

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"**{segment}**"
                    )

                    st.metric(
                        "Customers",
                        f"{int(segment_data['customers']):,}",
                    )

                    st.caption(
                        SEGMENT_ACTIONS[segment]
                    )

    st.caption(
        "Suggested strategies are business hypotheses. "
        "Their incremental impact should be evaluated "
        "using controlled experiments."
    )

    # ========================================
    # 12. METHODOLOGY
    # ========================================

    with st.expander(
        "Understanding RFM segmentation"
    ):

        st.markdown(
            """
            **Recency (R):** Days since a customer's
            most recent qualifying purchase.

            **Frequency (F):** Number of distinct
            qualifying purchase invoices.

            **Monetary value (M):** Historical net
            sales after eligible cancellation credits.

            Each metric receives a score from 1 to 5
            using cumulative distribution ranking.

            Business rules assign customers to six
            mutually exclusive RFM segments.

            Customers without identifiers or without
            qualifying purchases are excluded from
            customer segmentation.
            """
        )

        st.link_button(
            "View RFM SQL model",
            "https://github.com/AshbinKarki/"
            "RetailFlow/blob/main/dbt/models/"
            "marts/mart_customer_rfm.sql",
            icon=":material/code:",
        )

    st.divider()

    st.caption(
        "RetailFlow · Aggregate customer analytics "
        "· Historical snapshot · No individual "
        "customer identifiers · No live AWS queries"
    )
