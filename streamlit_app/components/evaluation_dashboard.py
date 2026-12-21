
"""RetailFlow held-out model evaluation dashboard."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PRIMARY = "#615DCD"
SECONDARY = "#529889"
ORANGE = "#C5672F"
GRAY = "#94A3B8"


def render_evaluation(
    load_json,
    format_figure,
    display_chart,
):

    evaluation = load_json(
        "model_evaluation.json"
    )

    metrics = evaluation["metrics"]

    confusion = evaluation[
        "confusion_matrix"
    ]

    curves = pd.DataFrame(
        evaluation["curve_points"]
    )

    threshold = evaluation["threshold"]

    prevalence = evaluation["prevalence"]

    st.divider()

    st.header("Model evaluation")

    st.caption(
        "Independent held-out test snapshot: "
        f"{evaluation['snapshot_date']} "
        f"· {evaluation['test_customers']:,} customers "
        "· Frozen model and classification threshold"
    )

    # ======================================
    # 1. CLASSIFICATION METRICS
    # ======================================

    a, b, c, d = st.columns(4)

    a.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}",
        border=True,
    )

    b.metric(
        "Precision",
        f"{metrics['precision']:.2%}",
        border=True,
    )

    c.metric(
        "Recall",
        f"{metrics['recall']:.2%}",
        border=True,
    )

    d.metric(
        "F1 score",
        f"{metrics['f1']:.4f}",
        border=True,
    )

    # ======================================
    # 2. ROC CURVE
    # ======================================

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown(
                "**Receiver operating characteristic**"
            )

            st.caption(
                f"Exact ROC-AUC: "
                f"{metrics['roc_auc']:.4f}"
            )

            roc = go.Figure()

            roc.add_trace(
                go.Scatter(
                    x=curves[
                        "false_positive_rate"
                    ],
                    y=curves[
                        "true_positive_rate"
                    ],
                    mode="lines",
                    name="Random Forest",
                    line=dict(
                        color=PRIMARY,
                        width=3,
                    ),
                    fill="tozeroy",
                    fillcolor=(
                        "rgba(97,93,205,0.10)"
                    ),
                )
            )

            roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random classifier",
                    line=dict(
                        color=GRAY,
                        dash="dash",
                    ),
                )
            )

            tn = confusion["true_negative"]
            fp = confusion["false_positive"]
            fn = confusion["false_negative"]
            tp = confusion["true_positive"]

            roc.add_trace(
                go.Scatter(
                    x=[fp / (fp + tn)],
                    y=[tp / (tp + fn)],
                    mode="markers",
                    name="Frozen threshold",
                    marker=dict(
                        color=ORANGE,
                        size=10,
                    ),
                )
            )

            roc = format_figure(
                roc, height=350
            )

            roc.update_xaxes(
                title="False positive rate",
                range=[0, 1.03],
            )

            roc.update_yaxes(
                title="True positive rate",
                range=[0, 1.03],
            )

            display_chart(
                roc,
                "evaluation_roc",
            )

    # ======================================
    # 3. PRECISION-RECALL CURVE
    # ======================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Precision-recall curve**"
            )

            st.caption(
                f"Exact average precision: "
                f"{metrics['average_precision']:.4f}"
            )

            pr = go.Figure()

            pr.add_trace(
                go.Scatter(
                    x=curves["recall"],
                    y=curves["precision"],
                    mode="lines",
                    name="Random Forest",
                    line=dict(
                        color=PRIMARY,
                        width=3,
                    ),
                )
            )

            pr.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[
                        prevalence,
                        prevalence,
                    ],
                    mode="lines",
                    name="Prevalence baseline",
                    line=dict(
                        color=GRAY,
                        dash="dash",
                    ),
                )
            )

            pr.add_trace(
                go.Scatter(
                    x=[metrics["recall"]],
                    y=[metrics["precision"]],
                    mode="markers",
                    name="Frozen threshold",
                    marker=dict(
                        color=ORANGE,
                        size=10,
                    ),
                )
            )

            pr = format_figure(
                pr, height=350
            )

            pr.update_xaxes(
                title="Recall",
                range=[0, 1.03],
            )

            pr.update_yaxes(
                title="Precision",
                range=[0, 1.03],
            )

            display_chart(
                pr,
                "evaluation_pr",
            )

    st.caption(
        "Curves use aggregate fixed-threshold "
        "points for display. ROC-AUC and average "
        "precision are calculated from the full "
        "held-out prediction scores."
    )

    # ======================================
    # 4. CONFUSION MATRIX
    # ======================================

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown(
                "**Confusion matrix**"
            )

            st.caption(
                f"Frozen classification threshold: "
                f"{threshold:.2%}"
            )

            matrix = [
                [tn, fp],
                [fn, tp],
            ]

            matrix_fig = go.Figure(
                go.Heatmap(
                    z=matrix,
                    x=[
                        "No purchase",
                        "Purchase",
                    ],
                    y=[
                        "No purchase",
                        "Purchase",
                    ],
                    text=matrix,
                    texttemplate="%{text}",
                    colorscale=[
                        [0, "#F5F3FF"],
                        [0.5, "#ADA6E9"],
                        [1, PRIMARY],
                    ],
                    xgap=4,
                    ygap=4,
                    showscale=False,
                    hovertemplate=(
                        "Actual: %{y}<br>"
                        "Predicted: %{x}<br>"
                        "Customers: %{z:,}"
                        "<extra></extra>"
                    ),
                )
            )

            matrix_fig = format_figure(
                matrix_fig, height=350
            )

            matrix_fig.update_xaxes(
                title="Predicted class"
            )

            matrix_fig.update_yaxes(
                title="Actual class",
                autorange="reversed",
                showgrid=False,
            )

            display_chart(
                matrix_fig,
                "evaluation_confusion",
            )

    # ======================================
    # 5. CALIBRATION RELIABILITY
    # ======================================

    with right:

        with st.container(border=True):

            st.markdown(
                "**Probability calibration**"
            )

            st.caption(
                "Predicted probability versus "
                "observed purchase frequency"
            )

            calibration_fig = go.Figure()

            calibration_fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect calibration",
                    line=dict(
                        color=GRAY,
                        dash="dash",
                    ),
                )
            )

            for name, label, color in [
                ("raw", "Raw probability", ORANGE),
                (
                    "calibrated",
                    "Calibrated probability",
                    SECONDARY,
                ),
            ]:

                points = pd.DataFrame(
                    evaluation["calibration"][name]
                )

                if points.empty:
                    continue

                calibration_fig.add_trace(
                    go.Scatter(
                        x=points[
                            "mean_probability"
                        ],
                        y=points[
                            "observed_purchase_rate"
                        ],
                        customdata=points[
                            "count"
                        ],
                        mode="lines+markers",
                        name=label,
                        line=dict(
                            color=color,
                            width=2.5,
                        ),
                        marker=dict(size=7),
                        hovertemplate=(
                            "Predicted: %{x:.2%}<br>"
                            "Observed: %{y:.2%}<br>"
                            "Customers: %{customdata:,}"
                            "<extra></extra>"
                        ),
                    )
                )

            calibration_fig = format_figure(
                calibration_fig,
                height=350,
            )

            calibration_fig.update_xaxes(
                title="Mean predicted probability",
                tickformat=".0%",
                range=[0, 1.03],
            )

            calibration_fig.update_yaxes(
                title="Observed purchase frequency",
                tickformat=".0%",
                range=[0, 1.03],
            )

            display_chart(
                calibration_fig,
                "evaluation_calibration",
            )

    st.caption(
        "Calibration uses ten equal-width "
        "probability bins. Bins containing "
        "fewer than 20 customers are omitted."
    )

    # ======================================
    # 6. CONFUSION MATRIX INTERPRETATION
    # ======================================

    a, b, c, d = st.columns(4)

    a.metric(
        "True positives",
        f"{tp:,}",
        border=True,
        help="Actual purchasers correctly identified.",
    )

    b.metric(
        "False positives",
        f"{fp:,}",
        border=True,
        help="Non-purchasers predicted to purchase.",
    )

    c.metric(
        "False negatives",
        f"{fn:,}",
        border=True,
        help="Actual purchasers missed by the model.",
    )

    d.metric(
        "True negatives",
        f"{tn:,}",
        border=True,
        help="Non-purchasers correctly identified.",
    )

    # ======================================
    # 7. PROBABILITY QUALITY COMPARISON
    # ======================================

    st.subheader("Probability quality")

    comparison = pd.DataFrame(
        evaluation["probability_comparison"]
    )

    left, right = st.columns(2)

    for container, metric, label, key in [
        (
            left,
            "brier_score",
            "Brier score",
            "evaluation_brier",
        ),
        (
            right,
            "log_loss",
            "Log loss",
            "evaluation_logloss",
        ),
    ]:

        with container:

            with st.container(border=True):

                st.markdown(
                    f"**{label}**"
                )

                st.caption(
                    "Lower values indicate better "
                    "probability scoring performance."
                )

                fig = go.Figure(
                    go.Bar(
                        x=comparison["model"],
                        y=comparison[metric],
                        marker_color=[
                            ORANGE,
                            SECONDARY,
                        ],
                        text=[
                            f"{value:.4f}"
                            for value in comparison[
                                metric
                            ]
                        ],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )

                fig = format_figure(
                    fig, height=280
                )

                fig.update_layout(
                    showlegend=False,
                    margin=dict(
                        l=15,
                        r=15,
                        t=30,
                        b=20,
                    ),
                )

                display_chart(fig, key)

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
        column_config={
            "model": "Model output",

            "roc_auc":
                st.column_config.NumberColumn(
                    "ROC-AUC",
                    format="%.4f",
                ),

            "average_precision":
                st.column_config.NumberColumn(
                    "Average precision",
                    format="%.4f",
                ),

            "brier_score":
                st.column_config.NumberColumn(
                    "Brier score",
                    format="%.4f",
                ),

            "log_loss":
                st.column_config.NumberColumn(
                    "Log loss",
                    format="%.4f",
                ),
        },
    )

    raw_metrics = comparison.iloc[0]

    calibrated_metrics = comparison.iloc[1]

    st.caption(
        "Calibration improves probability "
        "interpretation when supported by "
        "evaluation. It is not guaranteed to "
        "improve every held-out metric."
    )

    a, b = st.columns(2)

    for container, metric, label in [
        (a, "brier_score", "Brier score change"),
        (b, "log_loss", "Log loss change"),
    ]:

        change = (
            calibrated_metrics[metric]
            - raw_metrics[metric]
        )

        container.metric(
            label,
            f"{change:+.4f}",
            border=True,
            help="Calibrated score minus raw score.",
        )

    # ======================================
    # 8. HISTORICAL MODEL COMPARISON
    # ======================================

    history = evaluation[
        "historical_comparison"
    ]

    if history:

        st.subheader(
            "Historical model comparison"
        )

        st.caption(
            "Recorded final test comparison "
            "from the original RetailFlow evaluation."
        )

        st.dataframe(
            pd.DataFrame(history),
            hide_index=True,
            width="stretch",
        )

    # ======================================
    # 9. EVALUATION METHODOLOGY
    # ======================================

    with st.expander(
        "Understanding model evaluation"
    ):

        st.markdown(
            """
            **ROC-AUC:** Measures the model's ability
            to rank purchasers above non-purchasers.

            **Average precision:** Summarizes
            precision-recall performance across
            classification thresholds.

            **Precision:** Among customers predicted
            to purchase, the proportion that actually
            purchased.

            **Recall:** Among actual purchasers, the
            proportion correctly identified.

            **F1:** Harmonic mean of precision
            and recall.

            **Brier score:** Mean squared error
            between predicted probabilities and
            binary outcomes.

            **Log loss:** Penalizes inaccurate
            probability estimates, especially
            confidently incorrect predictions.

            **Calibration:** Compares predicted
            probabilities with observed event rates.

            The model and threshold were selected
            using historical development data and
            frozen before independent testing.

            No retraining, threshold optimization,
            or model selection is performed on
            this dashboard.
            """
        )

    st.caption(
        "Historical evaluation is not a guarantee "
        "of future model performance."
    )
