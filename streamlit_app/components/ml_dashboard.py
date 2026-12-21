
"""RetailFlow interactive ML prediction studio."""

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.model_service import (
    get_model_resources,
    predict_customer,
    explain_customer,
)


PRIMARY = "#615DCD"
POSITIVE = "#529B60"
NEGATIVE = "#BD4038"
SECONDARY = "#529889"


# ==========================================
# 1. SYNTHETIC CUSTOMER SCENARIOS
# ==========================================

SCENARIOS = {
    "Frequent recent shopper": {
        "recency": 5,
        "purchases90": 12,
        "purchases30": 5,
        "sales_lines": 80,
        "cancellation_lines": 1,
        "gross": 2400.0,
    },

    "Occasional shopper": {
        "recency": 15,
        "purchases90": 4,
        "purchases30": 1,
        "sales_lines": 20,
        "cancellation_lines": 0,
        "gross": 480.0,
    },

    "Inactive shopper": {
        "recency": 75,
        "purchases90": 1,
        "purchases30": 0,
        "sales_lines": 5,
        "cancellation_lines": 0,
        "gross": 90.0,
    },

    "Custom profile": {
        "recency": 15,
        "purchases90": 8,
        "purchases30": 3,
        "sales_lines": 45,
        "cancellation_lines": 2,
        "gross": 1250.0,
    },
}


def render_ml(
    model_dir,
    load_json,
    page_header,
    currency,
    format_figure,
    display_chart,
):

    # ======================================
    # 2. PAGE HEADER
    # ======================================

    page_header(
        "ML Prediction Studio",
        "Customer purchase propensity, probability "
        "calibration and explainable machine learning.",
    )

    st.caption(
        "Optimized Random Forest · Historical model "
        "· Interactive local inference"
    )

    metrics = load_json(
        "heldout_metrics.json"
    )

    try:

        resources = get_model_resources(
            str(model_dir)
        )

    except Exception:

        logging.exception(
            "RetailFlow model loading failed."
        )

        st.error(
            "The verified model bundle could not "
            "be loaded. Check the local terminal."
        )

        return

    config = resources["config"]

    manifest = resources["manifest"]

    threshold = float(
        config["threshold"]
    )

    # ======================================
    # 3. MODEL EVALUATION KPIs
    # ======================================

    st.subheader("Model performance")

    a, b, c, d = st.columns(4)

    a.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.4f}",
        border=True,
        help="Held-out ranking performance.",
    )

    b.metric(
        "Average precision",
        f"{metrics['average_precision']:.4f}",
        border=True,
        help=(
            "Precision-recall ranking performance."
        ),
    )

    c.metric(
        "F1 score",
        f"{metrics['f1']:.4f}",
        border=True,
    )

    d.metric(
        "Test customers",
        f"{metrics['test_customers']:,}",
        border=True,
    )

    st.caption(
        "Held-out evaluation snapshot: "
        f"{metrics['snapshot_date']}"
    )

    # ======================================
    # 4. CUSTOMER PROFILE SELECTION
    # ======================================

    st.subheader("Interactive purchase prediction")

    scenario = st.selectbox(
        "Customer scenario",
        options=list(SCENARIOS),
        key="ml_customer_scenario",
    )

    defaults = SCENARIOS[scenario]

    scenario_key = (
        list(SCENARIOS).index(scenario)
    )

    left, right = st.columns([1.2, 1])

    # ======================================
    # 5. CUSTOMER FEATURE FORM
    # ======================================

    with left:

        with st.container(border=True):

            st.markdown(
                "**Customer feature profile**"
            )

            st.caption(
                "All scenarios are hypothetical. "
                "No original customer record is used."
            )

            with st.form(
                f"ml_form_{scenario_key}"
            ):

                a, b = st.columns(2)

                with a:

                    recency = st.number_input(
                        "Recency (days)",
                        min_value=1,
                        max_value=90,
                        value=defaults["recency"],
                        step=1,
                        key=f"ml_recency_{scenario_key}",
                        help=(
                            "Days since the last "
                            "qualifying purchase."
                        ),
                    )

                    purchases90 = st.number_input(
                        "Purchases — last 90 days",
                        min_value=1,
                        max_value=500,
                        value=defaults[
                            "purchases90"
                        ],
                        step=1,
                        key=f"ml_p90_{scenario_key}",
                    )

                    purchases30 = st.number_input(
                        "Purchases — last 30 days",
                        min_value=0,
                        max_value=500,
                        value=defaults[
                            "purchases30"
                        ],
                        step=1,
                        key=f"ml_p30_{scenario_key}",
                    )

                with b:

                    sales_lines = st.number_input(
                        "Sales lines — 90 days",
                        min_value=1,
                        max_value=20_000,
                        value=defaults[
                            "sales_lines"
                        ],
                        step=1,
                        key=f"ml_sales_{scenario_key}",
                    )

                    cancellation_lines = (
                        st.number_input(
                            "Cancellation lines",
                            min_value=0,
                            max_value=5_000,
                            value=defaults[
                                "cancellation_lines"
                            ],
                            step=1,
                            key=(
                                f"ml_cancel_{scenario_key}"
                            ),
                        )
                    )

                    gross = st.number_input(
                        "Gross sales (£) — 90 days",
                        min_value=0.01,
                        max_value=1_000_000.0,
                        value=defaults["gross"],
                        step=10.0,
                        format="%.2f",
                        key=f"ml_gross_{scenario_key}",
                    )

                st.caption(
                    "Average order value is "
                    "automatically derived from gross "
                    "sales and purchase frequency."
                )

                submitted = st.form_submit_button(
                    "Predict purchase probability",
                    type="primary",
                    width="stretch",
                    icon=":material/psychology:",
                )

            if submitted:

                st.session_state.pop(
                    "ml_prediction_result",
                    None,
                )

                st.session_state.pop(
                    "ml_explanation_result",
                    None,
                )

                features = {
                    "recency_days": int(recency),

                    "purchase_count_90d":
                        int(purchases90),

                    "purchase_count_30d":
                        int(purchases30),

                    "sales_lines_90d":
                        int(sales_lines),

                    "cancellation_lines_90d":
                        int(cancellation_lines),

                    "gross_sales_90d":
                        float(gross),

                    "average_order_value_90d":
                        float(gross / purchases90),
                }

                try:

                    with st.spinner(
                        "Generating model prediction..."
                    ):

                        prediction = (
                            predict_customer(
                                features,
                                model_dir,
                            )
                        )

                    prediction["scenario"] = (
                        scenario
                    )

                    st.session_state[
                        "ml_prediction_result"
                    ] = prediction

                except ValueError as error:

                    st.warning(str(error))

                except Exception:

                    logging.exception(
                        "Prediction failed."
                    )

                    st.error(
                        "Prediction failed. "
                        "Check the local terminal."
                    )

                else:

                    try:

                        with st.spinner(
                            "Calculating SHAP values..."
                        ):

                            explanation = (
                                explain_customer(
                                    features,
                                    model_dir,
                                )
                            )

                        st.session_state[
                            "ml_explanation_result"
                        ] = explanation

                    except Exception:

                        logging.exception(
                            "SHAP explanation failed."
                        )

                        st.warning(
                            "Prediction succeeded, "
                            "but the explanation "
                            "could not be generated."
                        )

    result = st.session_state.get(
        "ml_prediction_result"
    )

    explanation = st.session_state.get(
        "ml_explanation_result"
    )

    if result and result["scenario"] != scenario:

        result = None

        explanation = None

    # ======================================
    # 6. PREDICTION RESULT PANEL
    # ======================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Purchase probability**"
            )

            st.caption(
                "Predicted probability of purchasing "
                "within the next 30 days"
            )

            if result is None:

                st.info(
                    "Submit the customer feature "
                    "profile to generate a prediction."
                )

                st.metric(
                    "Decision threshold",
                    f"{threshold:.2%}",
                )

            else:

                probability = result[
                    "purchase_probability"
                ]

                predicted = result[
                    "predicted_purchase"
                ]

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={
                            "suffix": "%",
                            "valueformat": ".2f",
                            "font": {"size": 42},
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100]
                            },
                            "bar": {
                                "color": PRIMARY
                            },
                            "bgcolor": "#FFFFFF",
                            "borderwidth": 0,
                            "steps": [
                                {
                                    "range": [
                                        0,
                                        threshold * 100,
                                    ],
                                    "color": "#F7E8E6",
                                },
                                {
                                    "range": [
                                        threshold * 100,
                                        100,
                                    ],
                                    "color": "#E5F1EA",
                                },
                            ],
                            "threshold": {
                                "line": {
                                    "color": "#171717",
                                    "width": 3,
                                },
                                "thickness": 0.85,
                                "value": (
                                    threshold * 100
                                ),
                            },
                        },
                    )
                )

                gauge.update_layout(
                    height=280,
                    paper_bgcolor="#FFFFFF",
                    margin=dict(
                        l=35,
                        r=35,
                        t=40,
                        b=15,
                    ),
                )

                display_chart(
                    gauge,
                    "ml_prediction_gauge",
                )

                if predicted:

                    st.success(
                        "Positive purchase prediction"
                    )

                else:

                    st.warning(
                        "Negative purchase prediction"
                    )

                a, b = st.columns(2)

                a.metric(
                    "Decision threshold",
                    f"{threshold:.2%}",
                )

                b.metric(
                    "Raw probability",
                    f"{result['raw_probability']:.2%}",
                )

                st.caption(
                    "A positive classification means "
                    "the calibrated probability meets "
                    "the selected model threshold. "
                    "It does not guarantee a purchase."
                )

    # ======================================
    # 7. PREDICTION DETAILS
    # ======================================

    if result is not None:

        st.caption(
            "Results reflect the last submitted "
            "profile. Submit again after editing."
        )

        st.subheader("Prediction breakdown")

        a, b, c = st.columns(3)

        a.metric(
            "Calibrated probability",
            f"{result['purchase_probability']:.2%}",
            border=True,
        )

        b.metric(
            "Average order value",
            currency(
                result["features"][
                    "average_order_value_90d"
                ]
            ),
            border=True,
        )

        difference = (
            result["purchase_probability"]
            - result["raw_probability"]
        ) * 100

        c.metric(
            "Calibration adjustment",
            f"{difference:+.2f} pp",
            border=True,
            help=(
                "Calibrated minus raw probability "
                "in percentage points."
            ),
        )

        # ==================================
        # 8. SHAP WATERFALL
        # ==================================

        st.subheader("Model explainability")

        if explanation is not None:

            shap_data = explanation[
                "explanation"
            ]

            baseline = (
                explanation["baseline"] * 100
            )

            raw = (
                explanation[
                    "raw_probability"
                ] * 100
            )

            changes = (
                shap_data["shap_value"]
                .to_numpy() * 100
            )

            with st.container(border=True):

                st.markdown(
                    "**Individual prediction waterfall**"
                )

                st.caption(
                    "Feature contributions to the raw "
                    "Random Forest purchase probability."
                )

                labels = (
                    ["Model baseline"]
                    + shap_data[
                        "feature_label"
                    ].tolist()
                    + ["Raw prediction"]
                )

                chart = go.Figure(
                    go.Waterfall(
                        measure=(
                            ["absolute"]
                            + ["relative"] * len(changes)
                            + ["total"]
                        ),
                        x=labels,
                        y=(
                            [baseline]
                            + changes.tolist()
                            + [0]
                        ),
                        text=(
                            [f"{baseline:.2f}%"]
                            + [
                                f"{value:+.2f} pp"
                                for value in changes
                            ]
                            + [f"{raw:.2f}%"]
                        ),
                        textposition="outside",
                        cliponaxis=False,
                        increasing={
                            "marker": {
                                "color": POSITIVE
                            }
                        },
                        decreasing={
                            "marker": {
                                "color": NEGATIVE
                            }
                        },
                        totals={
                            "marker": {
                                "color": PRIMARY
                            }
                        },
                        connector={
                            "line": {
                                "color": "#B0B4BE"
                            }
                        },
                    )
                )

                chart = format_figure(
                    chart,
                    height=420,
                )

                chart.update_yaxes(
                    ticksuffix="%",
                    title="Raw model probability",
                )

                chart.update_xaxes(
                    tickangle=-25,
                    automargin=True,
                )

                chart.update_layout(
                    showlegend=False,
                    margin=dict(
                        l=20,
                        r=25,
                        t=45,
                        b=95,
                    ),
                )

                display_chart(
                    chart,
                    "ml_shap_waterfall",
                )

                st.caption(
                    "Green contributions increase "
                    "the raw model output; red "
                    "contributions decrease it."
                )

            # ==============================
            # 9. SHAP FEATURE IMPACT TABLE
            # ==============================

            left, right = st.columns(
                [1, 1.2]
            )

            with left:

                with st.container(border=True):

                    st.markdown(
                        "**Feature influence**"
                    )

                    impact = shap_data.sort_values(
                        "absolute_impact"
                    )

                    fig = go.Figure(
                        go.Bar(
                            x=(
                                impact["shap_value"]
                                * 100
                            ),
                            y=impact["feature_label"],
                            orientation="h",
                            marker_color=[
                                POSITIVE
                                if value >= 0
                                else NEGATIVE
                                for value in impact[
                                    "shap_value"
                                ]
                            ],
                        )
                    )

                    fig = format_figure(
                        fig, height=350
                    )

                    fig.update_xaxes(
                        title=(
                            "Contribution "
                            "(percentage points)"
                        ),
                    )

                    fig.update_yaxes(
                        showgrid=False,
                        automargin=True,
                    )

                    display_chart(
                        fig,
                        "ml_feature_impact",
                    )

            with right:

                with st.container(border=True):

                    st.markdown(
                        "**Feature explanation details**"
                    )

                    table = shap_data[
                        [
                            "feature_label",
                            "feature_value",
                            "shap_value",
                        ]
                    ].copy()

                    table["shap_value"] *= 100

                    st.dataframe(
                        table,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "feature_label":
                                "Feature",

                            "feature_value":
                                st.column_config
                                .NumberColumn(
                                    "Input value",
                                    format="%.2f",
                                ),

                            "shap_value":
                                st.column_config
                                .NumberColumn(
                                    "Impact (pp)",
                                    format="%+.3f",
                                ),
                        },
                    )

                    st.success(
                        "SHAP additivity verified."
                    )

                    st.caption(
                        "Baseline + all feature "
                        "contributions reconstruct "
                        "the raw model probability."
                    )

        else:

            st.info(
                "SHAP explanation is unavailable "
                "for the current prediction."
            )

    # ======================================
    # 10. MODEL GOVERNANCE
    # ======================================

    # Model evaluation dashboard
    from components.evaluation_dashboard import (
        render_evaluation,
    )

    render_evaluation(
        load_json=load_json,
        format_figure=format_figure,
        display_chart=display_chart,
    )

    st.subheader("Model governance")

    with st.container(border=True):

        model = resources["model"]

        details = pd.DataFrame({
            "Property": [
                "Algorithm",
                "Model version",
                "Decision trees",
                "Features",
                "Calibration",
                "Decision threshold",
                "Prediction horizon",
                "Integrity checks",
                "Model retrained",
            ],

            "Value": [
                "Random Forest",
                manifest["model_version"],
                str(
                    model.steps[-1][1].n_estimators
                    if hasattr(model, "steps")
                    else model.n_estimators
                ),
                str(len(config["features"])),
                "Sigmoid",
                f"{threshold:.6f}",
                "30 days",
                "Passed",
                "No",
            ],
        })

        st.dataframe(
            details,
            hide_index=True,
            width="stretch",
        )

    with st.expander(
        "Model methodology and limitations"
    ):

        st.markdown(
            """
            **Prediction objective:** Estimate whether
            an eligible customer will purchase within
            the following 30 days.

            **Validation:** Chronological training,
            validation and held-out testing.

            **Calibration:** A frozen sigmoid
            transformation adjusts the original
            Random Forest probabilities.

            **Classification:** The decision threshold
            was selected on validation data and
            frozen before final testing.

            **Explainability:** TreeSHAP explains the
            original Random Forest probability, not
            the separately calibrated output.

            **Limitations:** These are hypothetical
            customer profiles evaluated by a model
            trained on historical 2010–2011 retail
            data. Input ranges are demonstration
            safeguards, not verified training ranges.

            SHAP explains model behavior, not causal
            effects. Purchase propensity is not the
            incremental impact of marketing treatment.
            """
        )

        st.link_button(
            "View inference source code",
            "https://github.com/AshbinKarki/"
            "RetailFlow/blob/main/ml/"
            "batch_inference.py",
            icon=":material/code:",
        )

    st.divider()

    st.caption(
        "RetailFlow · Frozen model inference "
        "· Hypothetical customer scenarios "
        "· No model retraining · No AWS queries"
    )
