
"""RetailFlow product performance and portfolio analytics."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PRIMARY = "#615DCD"
SECONDARY = "#529889"
ORANGE = "#C5672F"
POSITIVE = "#529B60"


def render_products(
    load_parquet,
    page_header,
    currency,
    format_figure,
    display_chart,
):

    # ==========================================
    # 1. LOAD PRODUCT DATA
    # ==========================================

    products = load_parquet(
        "product_performance.parquet"
    ).copy()

    monthly = load_parquet(
        "product_monthly.parquet"
    ).copy()

    products["stock_code"] = (
        products["stock_code"].astype(str)
    )

    monthly["stock_code"] = (
        monthly["stock_code"].astype(str)
    )

    products["product_description"] = (
        products["product_description"]
        .fillna("Unknown description")
    )

    sold = products.loc[
        products["sales_lines"].gt(0)
    ].copy()

    gross_total = float(
        products["gross_sales_gbp"].sum()
    )

    net_total = float(
        products["net_sales_gbp"].sum()
    )

    month_index = pd.period_range(
        start=monthly["month"].min(),
        end=monthly["month"].max(),
        freq="M",
    ).astype(str)

    page_header(
        "Product Performance",
        "Product intelligence, revenue concentration "
        "and cancellation analysis.",
    )

    st.caption(
        "Full historical period · All markets "
        "· December 2010 to December 2011 · GBP"
    )

    # ==========================================
    # 2. PRODUCT PORTFOLIO KPIs
    # ==========================================

    monthly_totals = (
        monthly.groupby("month")[
            [
                "gross_sales_gbp",
                "net_sales_gbp",
                "sold_quantity",
            ]
        ]
        .sum()
        .reindex(month_index, fill_value=0)
    )

    monthly_product_counts = (
        monthly.loc[
            monthly["sales_lines"].gt(0)
        ]
        .groupby("month")["stock_code"]
        .nunique()
        .reindex(month_index, fill_value=0)
    )

    st.subheader("Product portfolio")

    a, b, c, d = st.columns(4)

    a.metric(
        "Products sold",
        f"{len(sold):,}",
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="primary", border=True,
        chart_data=(
            monthly_product_counts.tolist()
        ),
        chart_type="area",
        help=(
            "Distinct stock codes with at least "
            "one qualifying sale. The sparkline "
            "shows monthly distinct counts."
        ),
    )

    b.metric(
        "Gross sales",
        currency(gross_total, True),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="primary", border=True,
        chart_data=monthly_totals[
            "gross_sales_gbp"
        ].tolist(),
        chart_type="area",
    )

    c.metric(
        "Net revenue",
        currency(net_total, True),
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="green", border=True,
        chart_data=monthly_totals[
            "net_sales_gbp"
        ].tolist(),
        chart_type="area",
    )

    d.metric(
        "Units sold",
        f"{int(products['sold_quantity'].sum()):,}",
        delta="Monthly trend",
        delta_arrow="off",
        delta_color="primary", border=True,
        chart_data=monthly_totals[
            "sold_quantity"
        ].tolist(),
        chart_type="area",
    )

    st.caption(
        f"{len(products):,} observed stock codes "
        f"· {len(sold):,} stock codes with sales. "
        "Stock codes may include non-merchandise "
        "items such as charges."
    )

    # ==========================================
    # 3. PRODUCT SEARCH AND FILTERS
    # ==========================================

    st.subheader("Product intelligence")

    left, middle, right = st.columns(
        [3, 2, 1]
    )

    with left:

        search = st.text_input(
            "Search products",
            placeholder=(
                "Search product name or stock code..."
            ),
            key="product_search",
        )

    with middle:

        ranking_metric = st.selectbox(
            "Rank products by",
            [
                "Gross sales",
                "Net revenue",
                "Units sold",
                "Cancellation credits",
            ],
            key="product_rank_metric",
        )

    with right:

        top_n = st.selectbox(
            "Top products",
            [5, 10, 15, 20],
            index=1,
            key="product_top_n",
        )

    sold_only = st.toggle(
        "Show only stock codes with sales",
        value=True,
        key="product_sold_only",
    )

    merchandise_only = st.toggle(
        "Exclude known non-merchandise codes",
        value=True,
        key="product_merchandise_only",
        help=(
            "Exclude known postage, carriage, fees, "
            "manual adjustments, discounts, gift "
            "vouchers and sample stock codes from "
            "product rankings and catalog results."
        ),
    )

    ranking_columns = {
        "Gross sales": "gross_sales_gbp",
        "Net revenue": "net_sales_gbp",
        "Units sold": "sold_quantity",
        "Cancellation credits": "credit_amount_gbp",
    }

    catalog = (
        sold.copy()
        if sold_only
        else products.copy()
    )

    # ==========================================
    # MERCHANDISE CLASSIFICATION
    # ==========================================

    non_merchandise_codes = {
        "DOT",
        "POST",
        "C2",
        "M",
        "AMAZONFEE",
        "BANK CHARGES",
        "B",
        "D",
        "CRUK",
        "S",
    }

    normalized_codes = (
        catalog["stock_code"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    non_merchandise_mask = (
        normalized_codes.isin(
            non_merchandise_codes
        )
        |
        normalized_codes.str.startswith(
            "GIFT_0001_",
            na=False,
        )
    )

    excluded_count = int(
        non_merchandise_mask.sum()
    )

    if merchandise_only:

        catalog = catalog.loc[
            ~non_merchandise_mask
        ].copy()

        st.caption(
            f"{excluded_count:,} known non-merchandise "
            "stock codes excluded. Portfolio KPIs and "
            "full-portfolio Pareto analysis remain "
            "unchanged."
        )

    else:

        st.caption(
            "All matching stock codes are included, "
            "including postage, fees, vouchers and "
            "administrative entries."
        )

    catalog["credit_amount_gbp"] = (
        catalog["cancellation_credit_gbp"].abs()
    )

    catalog["revenue_share"] = (
        catalog["gross_sales_gbp"]
        / gross_total
        if gross_total > 0
        else 0.0
    )

    if search.strip():

        query = search.strip()

        catalog = catalog.loc[
            catalog["product_description"]
            .str.contains(
                query,
                case=False,
                regex=False,
                na=False,
            )
            |
            catalog["stock_code"]
            .str.contains(
                query,
                case=False,
                regex=False,
                na=False,
            )
        ]

    rank_column = ranking_columns[
        ranking_metric
    ]

    catalog = catalog.sort_values(
        [rank_column, "stock_code"],
        ascending=[False, True],
    ).reset_index(drop=True)

    # ==========================================
    # 4. PARETO REVENUE CONCENTRATION
    # ==========================================

    pareto = (
        sold.loc[
            sold["gross_sales_gbp"].gt(0)
        ]
        .sort_values(
            ["gross_sales_gbp", "stock_code"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    pareto["product_rank"] = (
        np.arange(len(pareto)) + 1
    )

    pareto["cumulative_share"] = (
        pareto["gross_sales_gbp"].cumsum()
        / pareto["gross_sales_gbp"].sum()
        * 100
    )

    products_for_80 = int(
        np.searchsorted(
            pareto["cumulative_share"]
            .to_numpy(),
            80,
            side="left",
        ) + 1
    )

    share_for_80 = (
        products_for_80
        / len(pareto)
        * 100
    )

    # ==========================================
    # 5. PRODUCT RANKINGS AND PARETO CHART
    # ==========================================

    left, right = st.columns([1.3, 1])

    with left:

        with st.container(border=True):

            st.markdown("**Top products**")

            st.caption(
                f"Top {top_n} matching stock codes "
                f"by {ranking_metric.lower()}"
            )

            if catalog.empty:

                st.info(
                    "No products match the search."
                )

            else:

                top = (
                    catalog.head(top_n)
                    .sort_values(rank_column)
                    .copy()
                )

                top["chart_label"] = [
                    (
                        f"{description[:32]}…"
                        if len(description) > 32
                        else description
                    )
                    + f" [{code}]"
                    for description, code in zip(
                        top["product_description"],
                        top["stock_code"],
                    )
                ]

                is_quantity = (
                    ranking_metric == "Units sold"
                )

                labels = [
                    (
                        f"{int(value):,}"
                        if is_quantity
                        else currency(value, True)
                    )
                    for value in top[rank_column]
                ]

                fig = go.Figure(
                    go.Bar(
                        x=top[rank_column],
                        y=top["chart_label"],
                        orientation="h",
                        marker_color=(
                            ORANGE
                            if ranking_metric
                            == "Cancellation credits"
                            else PRIMARY
                        ),
                        text=labels,
                        textposition="outside",
                        cliponaxis=False,
                        customdata=top[
                            [
                                "product_description",
                                "stock_code",
                            ]
                        ].to_numpy(),
                        hovertemplate=(
                            "<b>%{customdata[0]}</b>"
                            "<br>Stock code: "
                            "%{customdata[1]}"
                            "<br>Value: "
                            "%{x:,.2f}"
                            "<extra></extra>"
                        ),
                    )
                )

                fig = format_figure(
                    fig,
                    height=max(
                        380,
                        len(top) * 25 + 100,
                    ),
                )

                fig.update_xaxes(
                    tickprefix=(
                        "" if is_quantity else "£"
                    )
                )

                fig.update_yaxes(
                    showgrid=False,
                    automargin=True,
                )

                fig.update_layout(
                    margin=dict(
                        l=15,
                        r=90,
                        t=20,
                        b=20,
                    )
                )

                display_chart(
                    fig,
                    "product_top_ranking",
                )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Revenue concentration — Pareto**"
            )

            st.caption(
                "All products with positive gross sales, "
                "independent of the catalog filters."
            )

            fig = go.Figure(
                go.Scatter(
                    x=pareto["product_rank"],
                    y=pareto[
                        "cumulative_share"
                    ],
                    mode="lines",
                    line=dict(
                        color=PRIMARY,
                        width=3,
                    ),
                    fill="tozeroy",
                    fillcolor=(
                        "rgba(97,93,205,0.12)"
                    ),
                    hovertemplate=(
                        "Products: %{x:,}<br>"
                        "Cumulative revenue: "
                        "%{y:.2f}%"
                        "<extra></extra>"
                    ),
                )
            )

            fig.add_hline(
                y=80,
                line_dash="dash",
                line_color=ORANGE,
                annotation_text="80% of gross sales",
                annotation_position="bottom right",
            )

            fig.add_vline(
                x=products_for_80,
                line_dash="dot",
                line_color=SECONDARY,
            )

            fig.add_trace(
                go.Scatter(
                    x=[products_for_80],
                    y=[
                        pareto.iloc[
                            products_for_80 - 1
                        ]["cumulative_share"]
                    ],
                    mode="markers",
                    marker=dict(
                        size=10,
                        color=SECONDARY,
                    ),
                    showlegend=False,
                )
            )

            fig = format_figure(
                fig,
                height=380,
            )

            fig.update_xaxes(
                title="Products ranked by gross sales"
            )

            fig.update_yaxes(
                title="Cumulative revenue share",
                range=[0, 105],
                ticksuffix="%",
            )

            fig.update_layout(
                showlegend=False
            )

            display_chart(
                fig,
                "product_pareto",
            )

            st.metric(
                "Products generating at least 80% of sales",
                f"{products_for_80:,}",
            )

            st.caption(
                f"{share_for_80:.1f}% of stock codes "
                "with positive gross sales account "
                "for at least 80% of gross revenue."
            )

    # ==========================================
    # 6. PRODUCT TREND SPARKLINES
    # ==========================================

    trend_matrix = (
        monthly.pivot_table(
            index="stock_code",
            columns="month",
            values="gross_sales_gbp",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(
            columns=month_index,
            fill_value=0,
        )
        .fillna(0)
    )

    trend_lookup = {
        code: row.tolist()
        for code, row in trend_matrix.iterrows()
    }

    catalog["monthly_trend"] = [
        trend_lookup.get(
            code,
            [0.0] * len(month_index),
        )
        for code in catalog["stock_code"]
    ]

    # ==========================================
    # 7. INTERACTIVE PRODUCT CATALOG
    # ==========================================

    with st.container(border=True):

        header_left, header_right = st.columns(
            [4, 1]
        )

        with header_left:

            st.markdown("**Product catalog**")

            st.caption(
                f"{len(catalog):,} matching products "
                "· Sorted by selected ranking metric"
            )

        with header_right:

            row_limit = st.selectbox(
                "Display rows",
                [50, 100, 250, 500],
                key="product_table_limit",
            )

        table_columns = [
            "stock_code",
            "product_description",
            "gross_sales_gbp",
            "net_sales_gbp",
            "monthly_trend",
            "revenue_share",
            "sold_quantity",
            "credited_quantity",
            "cancellation_rate_pct",
            "sales_invoices",
        ]

        table = catalog.head(
            row_limit
        )[table_columns].copy()

        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            height=420,
            column_config={
                "stock_code": "Stock code",

                "product_description":
                    st.column_config.TextColumn(
                        "Product",
                        width="large",
                    ),

                "gross_sales_gbp":
                    st.column_config.NumberColumn(
                        "Gross sales (£)",
                        format="%.2f",
                    ),

                "net_sales_gbp":
                    st.column_config.NumberColumn(
                        "Net revenue (£)",
                        format="%.2f",
                    ),

                "monthly_trend":
                    st.column_config.LineChartColumn(
                        "Revenue trend",
                        help=(
                            "Monthly gross sales, "
                            "December 2010 through "
                            "December 2011."
                        ),
                        y_min=0,
                        width="medium",
                    ),

                "revenue_share":
                    st.column_config.ProgressColumn(
                        "Revenue share",
                        format="percent",
                        min_value=0,
                        max_value=1,
                        help=(
                            "Share of total portfolio "
                            "gross sales."
                        ),
                    ),

                "sold_quantity": "Units sold",

                "credited_quantity": "Credited units",

                "cancellation_rate_pct":
                    st.column_config.NumberColumn(
                        "Credit / gross (%)",
                        format="%.2f",
                    ),

                "sales_invoices": "Sales invoices",
            },
        )

        st.caption(
            f"Showing {len(table):,} of "
            f"{len(catalog):,} matching products."
        )

        st.caption(
            "Sparklines show each product's own "
            "monthly revenue trend. Their vertical "
            "scales may differ."
        )

        # Export all filtered products,
        # not just the visible table rows.

        export_columns = [
            column
            for column in table_columns
            if column != "monthly_trend"
        ]

        export = catalog[
            export_columns
        ].copy()

        # Protect spreadsheet applications from
        # interpreting text fields as formulas.

        def spreadsheet_safe(value):

            text = str(value)

            if text.lstrip().startswith(
                ("=", "+", "-", "@")
            ) or text.startswith(
                ("\t", "\r", "\n")
            ):

                return "'" + text

            return text

        for column in [
            "stock_code",
            "product_description",
        ]:

            export[column] = (
                export[column]
                .map(spreadsheet_safe)
            )

        st.download_button(
            "Export product analytics",
            data=export.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                "retailflow_product_analytics.csv"
            ),
            mime="text/csv",
            icon=":material/download:",
            key="product_export",
            disabled=catalog.empty,
        )

    # ==========================================
    # 8. INDIVIDUAL PRODUCT DRILL-DOWN
    # ==========================================

    st.subheader("Product deep dive")

    if catalog.empty:

        st.info(
            "No matching products available. "
            "Change the search or filters."
        )

        return

    product_labels = (
        catalog.set_index("stock_code")[
            "product_description"
        ].to_dict()
    )

    product_code = st.selectbox(
        "Select a product to explore",
        options=catalog[
            "stock_code"
        ].tolist(),
        format_func=lambda code: (
            f"{code} — "
            f"{product_labels[code]}"
        ),
        key="product_drilldown",
    )

    detail = catalog.loc[
        catalog["stock_code"].eq(
            product_code
        )
    ].iloc[0]

    with st.container(border=True):

        st.markdown(
            f"**{detail['product_description']}**"
        )

        st.caption(
            f"Stock code: {product_code}"
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "Gross sales",
            currency(
                detail["gross_sales_gbp"],
                True,
            ),
            border=True,
        )

        b.metric(
            "Net revenue",
            currency(
                detail["net_sales_gbp"],
                True,
            ),
            border=True,
        )

        c.metric(
            "Units sold",
            f"{int(detail['sold_quantity']):,}",
            border=True,
        )

        rate = detail[
            "cancellation_rate_pct"
        ]

        d.metric(
            "Cancellation value rate",
            (
                f"{float(rate):.2f}%"
                if pd.notna(rate)
                else "N/A"
            ),
            border=True,
        )

    # ==========================================
    # 9. PRODUCT MONTHLY REVENUE
    # ==========================================

    detail_monthly = (
        monthly.loc[
            monthly["stock_code"].eq(
                product_code
            )
        ]
        .set_index("month")
        .reindex(month_index)
        .rename_axis("month")
        .reset_index()
    )

    numeric_columns = [
        "gross_sales_gbp",
        "net_sales_gbp",
        "cancellation_credit_gbp",
        "sold_quantity",
        "credited_quantity",
    ]

    detail_monthly[numeric_columns] = (
        detail_monthly[numeric_columns]
        .fillna(0)
    )

    detail_monthly["month_date"] = (
        pd.to_datetime(
            detail_monthly["month"] + "-01"
        )
    )

    left, right = st.columns([1.3, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Monthly product revenue**"
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=detail_monthly[
                        "month_date"
                    ],
                    y=detail_monthly[
                        "gross_sales_gbp"
                    ],
                    name="Gross sales",
                    marker_color=PRIMARY,
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=detail_monthly[
                        "month_date"
                    ],
                    y=detail_monthly[
                        "net_sales_gbp"
                    ],
                    mode="lines+markers",
                    name="Net revenue",
                    line=dict(
                        color=SECONDARY,
                        width=2.5,
                    ),
                )
            )

            fig = format_figure(
                fig, height=340
            )

            fig.update_yaxes(
                tickprefix="£"
            )

            fig.update_xaxes(
                tickformat="%b %Y"
            )

            display_chart(
                fig,
                "product_detail_revenue",
            )

    # ==========================================
    # 10. SOLD AND CREDITED QUANTITIES
    # ==========================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Sold vs. credited units**"
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=detail_monthly[
                        "month_date"
                    ],
                    y=detail_monthly[
                        "sold_quantity"
                    ],
                    name="Sold units",
                    marker_color=POSITIVE,
                )
            )

            fig.add_trace(
                go.Bar(
                    x=detail_monthly[
                        "month_date"
                    ],
                    y=detail_monthly[
                        "credited_quantity"
                    ],
                    name="Credited units",
                    marker_color=ORANGE,
                )
            )

            fig = format_figure(
                fig, height=340
            )

            fig.update_layout(
                barmode="group"
            )

            fig.update_xaxes(
                tickformat="%b %Y"
            )

            display_chart(
                fig,
                "product_detail_quantity",
            )

    # ==========================================
    # 11. METHODOLOGY AND FOOTER
    # ==========================================

    with st.expander(
        "Understanding product performance metrics"
    ):

        st.markdown(
            """
            **Gross sales:** Value of qualifying
            positive-price purchase transactions.

            **Net revenue:** Gross sales plus
            signed cancellation credits.

            **Credited quantity:** Absolute
            quantity from qualifying cancellation
            transactions.

            **Cancellation value rate:** Absolute
            cancellation credits divided by
            gross sales.

            **Pareto analysis:** Products are ranked
            by positive gross sales to calculate
            cumulative revenue contribution.

            **Revenue share:** Product gross sales
            divided by total portfolio gross sales.

            December 2011 contains only nine days
            of historical observations.

            These metrics measure revenue and
            transaction activity, not profit or
            inventory availability.
            """
        )

        st.link_button(
            "View product performance SQL",
            "https://github.com/AshbinKarki/"
            "RetailFlow/blob/main/dbt/models/"
            "marts/mart_product_performance.sql",
            icon=":material/code:",
        )

    st.divider()

    st.caption(
        "RetailFlow · Historical product analytics "
        "· Aggregate data · No live AWS queries"
    )
