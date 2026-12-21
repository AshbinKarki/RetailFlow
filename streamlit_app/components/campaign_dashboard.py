
"""RetailFlow historical marketing campaign simulator."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PRIMARY = "#615DCD"
SECONDARY = "#529889"
POSITIVE = "#529B60"
ORANGE = "#C5672F"
GRAY = "#94A3B8"


# ==========================================
# 1. LOAD AND VALIDATE CAMPAIGN ASSETS
# ==========================================

@st.cache_data(show_spinner=False)
def load_campaign_data(data_dir):

    path = (
        Path(data_dir)
        / "campaign_targeting.csv"
    )

    data = pd.read_csv(path)

    required = {
        "target_percentage",
        "customers_targeted",
        "actual_purchasers_captured",
        "expected_random_purchasers",
        "model_capture_rate",
        "random_capture_rate",
        "targeting_precision",
        "lift",
    }

    if not required.issubset(data.columns):

        raise RuntimeError(
            "Campaign asset schema mismatch."
        )

    data = data.sort_values(
        "target_percentage"
    ).reset_index(drop=True)

    if data["target_percentage"].tolist() != list(
        range(5, 101, 5)
    ):

        raise RuntimeError(
            "Unexpected campaign scenarios."
        )

    if not np.isfinite(
        data[list(required)].to_numpy(dtype=float)
    ).all():

        raise RuntimeError(
            "Non-finite campaign metrics."
        )

    if not data[
        "actual_purchasers_captured"
    ].is_monotonic_increasing:

        raise RuntimeError(
            "Invalid cumulative purchaser counts."
        )

    return data


# ==========================================
# 2. CAMPAIGN DASHBOARD
# ==========================================

def render_campaigns(
    data_dir,
    load_json,
    page_header,
    currency,
    format_figure,
    display_chart,
):

    campaign = load_campaign_data(
        str(data_dir)
    ).copy()

    metrics = load_json(
        "heldout_metrics.json"
    )

    total_customers = int(
        metrics["test_customers"]
    )

    total_purchasers = int(
        metrics["actual_purchasers"]
    )

    if not 0 < total_purchasers <= total_customers:

        raise RuntimeError(
            "Invalid held-out population counts."
        )

    targeted_counts = campaign["customers_targeted"]

    captured_counts = campaign[
        "actual_purchasers_captured"
    ]

    if (
        (targeted_counts <= 0).any()
        or (targeted_counts > total_customers).any()
        or (captured_counts < 0).any()
        or (captured_counts > targeted_counts).any()
        or (captured_counts > total_purchasers).any()
        or (
            targeted_counts - captured_counts
            > total_customers - total_purchasers
        ).any()
    ):

        raise RuntimeError(
            "Invalid campaign population counts."
        )

    final = campaign.iloc[-1]

    if (
        int(final["customers_targeted"])
        != total_customers
        or int(final["actual_purchasers_captured"])
        != total_purchasers
    ):

        raise RuntimeError(
            "Campaign population reconciliation failed."
        )

    # Recalculate exact rates from aggregate counts.

    campaign["actual_target_fraction"] = (
        targeted_counts / total_customers
    )

    campaign["model_capture_rate"] = (
        captured_counts / total_purchasers
    )

    campaign["random_capture_rate"] = (
        campaign["actual_target_fraction"]
    )

    campaign["expected_random_purchasers"] = (
        campaign["actual_target_fraction"]
        * total_purchasers
    )

    campaign["targeting_precision"] = (
        captured_counts / targeted_counts
    )

    campaign["lift"] = (
        campaign["model_capture_rate"]
        / campaign["random_capture_rate"]
    )

    page_header(
        "Marketing Campaign Simulator",
        "Customer prioritization, campaign capacity "
        "and historical targeting performance.",
    )

    st.caption(
        f"Held-out snapshot: {metrics['snapshot_date']} "
        f"· {total_customers:,} eligible customers "
        "· Frozen Random Forest v1.0.0"
    )

    # ==========================================
    # 3. CAMPAIGN CONTROLS
    # ==========================================

    st.subheader("Campaign configuration")

    with st.container(border=True):

        left, right = st.columns([2, 1])

        with left:

            percentage = st.slider(
                "Percentage of customers to target",
                min_value=5,
                max_value=100,
                value=20,
                step=5,
                format="%d%%",
                key="campaign_percentage",
                help=(
                    "Customers are ranked by calibrated "
                    "purchase probability. Campaign "
                    "capacity is rounded up to a whole "
                    "customer."
                ),
            )

        with right:

            cost_per_contact = st.number_input(
                "Contact cost per customer (£)",
                min_value=0.0,
                max_value=100.0,
                value=0.50,
                step=0.10,
                format="%.2f",
                key="campaign_contact_cost",
            )

        st.caption(
            "Contact costs are hypothetical assumptions. "
            "Historical purchases are observed outcomes, "
            "not purchases caused by marketing."
        )

    selected = campaign.loc[
        campaign["target_percentage"].eq(
            percentage
        )
    ].iloc[0]

    targeted = int(
        selected["customers_targeted"]
    )

    captured = int(
        selected["actual_purchasers_captured"]
    )

    expected_random = float(
        selected["expected_random_purchasers"]
    )

    capture_rate = float(
        selected["model_capture_rate"]
    )

    random_rate = float(
        selected["random_capture_rate"]
    )

    lift = float(selected["lift"])

    precision = float(
        selected["targeting_precision"]
    )

    # ==========================================
    # 4. CAMPAIGN KPI CARDS
    # ==========================================

    st.subheader("Campaign performance")

    a, b, c, d = st.columns(4)

    a.metric(
        "Customers targeted",
        f"{targeted:,}",
        border=True,
    )

    b.metric(
        "Purchasers captured",
        f"{captured:,}",
        border=True,
        help=(
            "Actual historical purchasers within "
            "the model's selected customer group."
        ),
    )

    c.metric(
        "Purchaser capture rate",
        f"{capture_rate:.2%}",
        border=True,
        help=(
            "Captured historical purchasers divided "
            "by all historical purchasers."
        ),
    )

    d.metric(
        "Targeting lift",
        f"{lift:.2f}x",
        border=True,
        help=(
            "Model purchaser capture rate divided "
            "by expected random capture rate."
        ),
    )

    # ==========================================
    # 5. MODEL VS RANDOM TARGETING
    # ==========================================

    left, right = st.columns([1.4, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Model-based vs. random targeting**"
            )

            st.caption(
                "Historical purchasers captured "
                "at the same targeting capacity"
            )

            fig = go.Figure(
                go.Bar(
                    x=[
                        "Random targeting",
                        "Model targeting",
                    ],
                    y=[
                        expected_random,
                        captured,
                    ],
                    marker_color=[
                        GRAY,
                        PRIMARY,
                    ],
                    text=[
                        f"{expected_random:,.1f}",
                        f"{captured:,}",
                    ],
                    textposition="outside",
                    cliponaxis=False,
                )
            )

            fig = format_figure(
                fig, height=340
            )

            fig.update_yaxes(
                title="Historical purchasers",
                rangemode="tozero",
            )

            fig.update_layout(
                showlegend=False,
                margin=dict(
                    l=15,
                    r=15,
                    t=40,
                    b=20,
                ),
            )

            display_chart(
                fig,
                "campaign_model_random",
            )

            difference = (
                captured - expected_random
            )

            st.caption(
                f"Model targeting captures "
                f"{difference:+,.1f} more historical "
                "purchasers than the random "
                "selection expectation."
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Purchaser coverage**"
            )

            st.caption(
                "Share of all actual purchasers "
                "included in the selected group"
            )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=capture_rate * 100,
                    number={
                        "suffix": "%",
                        "valueformat": ".2f",
                        "font": {"size": 38},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100]
                        },
                        "bar": {
                            "color": PRIMARY
                        },
                        "bgcolor": "#F0EFF8",
                        "borderwidth": 0,
                        "threshold": {
                            "line": {
                                "color": ORANGE,
                                "width": 3,
                            },
                            "thickness": 0.8,
                            "value": random_rate * 100,
                        },
                    },
                )
            )

            fig.update_layout(
                height=340,
                paper_bgcolor="#FFFFFF",
                margin=dict(
                    l=30,
                    r=30,
                    t=40,
                    b=20,
                ),
            )

            display_chart(
                fig,
                "campaign_capture_gauge",
            )

            st.caption(
                "Orange marker: expected random "
                f"coverage of {random_rate:.2%}."
            )

    # ==========================================
    # 6. CUMULATIVE GAINS CHART
    # ==========================================

    st.subheader("Targeting intelligence")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown(
                "**Cumulative gains curve**"
            )

            st.caption(
                "Purchaser capture as targeting "
                "capacity increases"
            )

            population_share = (
                campaign["actual_target_fraction"]
                * 100
            )

            model_capture = (
                campaign["model_capture_rate"]
                * 100
            )

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=[0] + population_share.tolist(),
                    y=[0] + model_capture.tolist(),
                    mode="lines+markers",
                    name="Model targeting",
                    line=dict(
                        color=PRIMARY,
                        width=3,
                    ),
                    marker=dict(size=5),
                    fill="tozeroy",
                    fillcolor=(
                        "rgba(97,93,205,0.10)"
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[0, 100],
                    mode="lines",
                    name="Random targeting",
                    line=dict(
                        color=GRAY,
                        dash="dash",
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[random_rate * 100],
                    y=[capture_rate * 100],
                    mode="markers",
                    name="Selected campaign",
                    marker=dict(
                        color=ORANGE,
                        size=12,
                    ),
                )
            )

            fig = format_figure(
                fig, height=360
            )

            fig.update_xaxes(
                title="Population targeted",
                ticksuffix="%",
                range=[0, 103],
            )

            fig.update_yaxes(
                title="Purchasers captured",
                ticksuffix="%",
                range=[0, 103],
            )

            display_chart(
                fig,
                "campaign_gains",
            )

    # ==========================================
    # 7. LIFT CHART
    # ==========================================

    with right:

        with st.container(border=True):

            st.markdown("**Targeting lift curve**")

            st.caption(
                "Model performance relative "
                "to random targeting"
            )

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=(
                        campaign[
                            "actual_target_fraction"
                        ] * 100
                    ),
                    y=campaign["lift"],
                    mode="lines+markers",
                    name="Model lift",
                    line=dict(
                        color=PRIMARY,
                        width=3,
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[1, 1],
                    mode="lines",
                    name="Random baseline",
                    line=dict(
                        color=GRAY,
                        dash="dash",
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[random_rate * 100],
                    y=[lift],
                    mode="markers",
                    name="Selected campaign",
                    marker=dict(
                        color=ORANGE,
                        size=12,
                    ),
                )
            )

            fig = format_figure(
                fig, height=360
            )

            fig.update_xaxes(
                title="Population targeted",
                ticksuffix="%",
                range=[0, 103],
            )

            fig.update_yaxes(
                title="Cumulative targeting lift",
                ticksuffix="x",
                rangemode="tozero",
            )

            display_chart(
                fig,
                "campaign_lift",
            )

    # ==========================================
    # 8. CUSTOMER TARGETING SANKEY DIAGRAM
    # ==========================================

    st.subheader("Customer targeting flow")

    not_targeted = (
        total_customers - targeted
    )

    targeted_nonpurchasers = (
        targeted - captured
    )

    missed_purchasers = (
        total_purchasers - captured
    )

    other_nonpurchasers = (
        not_targeted - missed_purchasers
    )

    with st.container(border=True):

        st.markdown(
            "**From eligible customers to observed outcomes**"
        )

        st.caption(
            "Historical customer population, campaign "
            "selection and actual purchasing outcomes"
        )

        labels = [
            f"Eligible customers ({total_customers:,})",
            f"Targeted ({targeted:,})",
            f"Not targeted ({not_targeted:,})",
            f"Targeted purchasers ({captured:,})",
            (
                "Targeted non-purchasers "
                f"({targeted_nonpurchasers:,})"
            ),
            f"Missed purchasers ({missed_purchasers:,})",
            (
                "Other non-purchasers "
                f"({other_nonpurchasers:,})"
            ),
        ]

        flows = [
            (0, 1, targeted, "rgba(97,93,205,0.30)"),
            (0, 2, not_targeted, "rgba(148,163,184,0.25)"),
            (1, 3, captured, "rgba(82,155,96,0.40)"),
            (
                1, 4, targeted_nonpurchasers,
                "rgba(197,103,47,0.30)"
            ),
            (
                2, 5, missed_purchasers,
                "rgba(189,64,56,0.30)"
            ),
            (
                2, 6, other_nonpurchasers,
                "rgba(148,163,184,0.25)"
            ),
        ]

        flows = [
            flow for flow in flows
            if flow[2] > 0
        ]

        fig = go.Figure(
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=25,
                    thickness=22,
                    label=labels,
                    color=[
                        PRIMARY,
                        PRIMARY,
                        GRAY,
                        POSITIVE,
                        ORANGE,
                        "#BD4038",
                        GRAY,
                    ],
                    line=dict(
                        color="#FFFFFF",
                        width=1,
                    ),
                ),
                link=dict(
                    source=[
                        f[0] for f in flows
                    ],
                    target=[
                        f[1] for f in flows
                    ],
                    value=[
                        f[2] for f in flows
                    ],
                    color=[
                        f[3] for f in flows
                    ],
                ),
            )
        )

        fig.update_layout(
            height=400,
            paper_bgcolor="#FFFFFF",
            font=dict(size=12),
            margin=dict(
                l=15,
                r=15,
                t=20,
                b=20,
            ),
        )

        display_chart(
            fig,
            "campaign_sankey",
        )

    # ==========================================
    # 9. CAMPAIGN COST ANALYSIS
    # ==========================================

    st.subheader("Campaign economics")

    campaign_cost = (
        targeted * cost_per_contact
    )

    model_cost_per_capture = (
        campaign_cost / captured
        if captured > 0
        else None
    )

    random_cost_per_capture = (
        campaign_cost / expected_random
        if expected_random > 0
        else None
    )

    a, b, c = st.columns(3)

    a.metric(
        "Illustrative campaign cost",
        currency(campaign_cost),
        border=True,
    )

    b.metric(
        "Model cost per purchaser captured",
        (
            currency(model_cost_per_capture)
            if model_cost_per_capture is not None
            else "N/A"
        ),
        border=True,
    )

    c.metric(
        "Random cost per expected capture",
        (
            currency(random_cost_per_capture)
            if random_cost_per_capture is not None
            else "N/A"
        ),
        border=True,
    )

    if (
        model_cost_per_capture is not None
        and random_cost_per_capture is not None
        and random_cost_per_capture > 0
    ):

        efficiency = (
            1 - model_cost_per_capture
            / random_cost_per_capture
        ) * 100

        st.caption(
            f"Model targeting has a "
            f"{abs(efficiency):.2f}% "
            f"{'lower' if efficiency >= 0 else 'higher'} "
            "illustrative cost per historical "
            "purchaser captured than random targeting."
        )

    st.caption(
        "This is a hypothetical contact-cost comparison, "
        "not measured customer acquisition cost, "
        "incremental revenue, profit or campaign ROI."
    )

    # ==========================================
    # 10. CAMPAIGN TARGETING SCENARIO TABLE
    # ==========================================

    st.subheader("Campaign scenario comparison")

    with st.container(border=True):

        table = campaign[
            [
                "target_percentage",
                "customers_targeted",
                "actual_purchasers_captured",
                "expected_random_purchasers",
                "model_capture_rate",
                "targeting_precision",
                "lift",
            ]
        ].copy()

        table["campaign_cost_gbp"] = (
            table["customers_targeted"]
            * cost_per_contact
        )

        table["cost_per_capture_gbp"] = (
            table["campaign_cost_gbp"]
            / table[
                "actual_purchasers_captured"
            ].replace(0, np.nan)
        )

        def highlight_selection(row):

            color = (
                "background-color: #EEEDF7"
                if row["target_percentage"]
                == percentage
                else ""
            )

            return [color] * len(row)

        styled = table.style.apply(
            highlight_selection,
            axis=1,
        )

        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            height=440,
            column_config={
                "target_percentage":
                    st.column_config.NumberColumn(
                        "Target capacity",
                        format="%d%%",
                    ),

                "customers_targeted":
                    "Customers targeted",

                "actual_purchasers_captured":
                    "Purchasers captured",

                "expected_random_purchasers":
                    st.column_config.NumberColumn(
                        "Expected random capture",
                        format="%.1f",
                    ),

                "model_capture_rate":
                    st.column_config.ProgressColumn(
                        "Purchaser coverage",
                        format="percent",
                        min_value=0,
                        max_value=1,
                    ),

                "targeting_precision":
                    st.column_config.NumberColumn(
                        "Targeting precision",
                        format="percent",
                    ),

                "lift":
                    st.column_config.NumberColumn(
                        "Lift",
                        format="%.2fx",
                    ),

                "campaign_cost_gbp":
                    st.column_config.NumberColumn(
                        "Campaign cost",
                        format="£%.2f",
                    ),

                "cost_per_capture_gbp":
                    st.column_config.NumberColumn(
                        "Cost per capture",
                        format="£%.2f",
                    ),
            },
        )

        st.caption(
            "20 historical targeting scenarios. "
            "The selected scenario is highlighted."
        )

        export = table.assign(
            contact_cost_assumption_gbp=(
                cost_per_contact
            ),
            historical_snapshot=(
                metrics["snapshot_date"]
            ),
        )

        st.download_button(
            "Export campaign scenarios",
            data=export.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                "retailflow_campaign_scenarios.csv"
            ),
            mime="text/csv",
            icon=":material/download:",
            key="campaign_export",
        )

    # ==========================================
    # 11. BUSINESS INTERPRETATION
    # ==========================================

    st.subheader("Campaign decision summary")

    with st.container(border=True):

        st.markdown(
            f"""
            At **{percentage}% targeting capacity**,
            the model selects **{targeted:,} customers**
            and captures **{captured:,} historical
            purchasers**.

            This represents **{capture_rate:.2%}**
            of all actual purchasers and a cumulative
            targeting lift of **{lift:.2f}x** compared
            with random selection.

            The selected group has a historical
            purchaser rate of **{precision:.2%}**.
            """
        )

        st.caption(
            "Campaign capacity should be chosen using "
            "business constraints and future controlled "
            "experiments, not optimized retrospectively "
            "on this held-out dataset."
        )

    # ==========================================
    # 12. METHODOLOGY AND LIMITATIONS
    # ==========================================

    with st.expander(
        "Understanding campaign targeting"
    ):

        st.markdown(
            """
            **Targeting capacity:** The proportion
            of eligible customers selected for a
            hypothetical campaign.

            **Purchaser capture rate:** Historical
            purchasers in the targeted group divided
            by all historical purchasers.

            **Random targeting expectation:** Expected
            purchaser count from a uniform random
            selection of the same size.

            **Targeting precision:** Historical
            purchasers divided by targeted customers.

            **Cumulative lift:** Model purchaser
            capture rate divided by expected random
            capture rate.

            **Contact cost:** An illustrative assumption
            multiplied by the number of customers
            selected.

            This simulator evaluates purchase propensity,
            not treatment response or causal uplift.

            Establishing incremental revenue or campaign
            profitability would require treatment and
            control outcomes, contribution margins,
            and actual campaign cost data.
            """
        )

    st.divider()

    st.caption(
        "RetailFlow · Historical campaign simulation "
        "· Aggregate evaluation data · No actual "
        "marketing intervention · No AWS queries"
    )
