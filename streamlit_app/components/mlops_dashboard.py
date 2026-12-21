
"""RetailFlow architecture, reliability and MLOps dashboard."""

from pathlib import Path
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]

GITHUB_URL = "https://github.com/AshbinKarki/RetailFlow"

PRIMARY = "#615DCD"
SECONDARY = "#529889"
POSITIVE = "#529B60"
ORANGE = "#C5672F"
GRAY = "#94A3B8"


def render_mlops(
    data_dir,
    model_dir,
    load_json,
    load_parquet,
    page_header,
    format_figure,
    display_chart,
):

    # ==========================================
    # 1. LOAD VALIDATED DEPLOYMENT EVIDENCE
    # ==========================================

    quality = load_json(
        "data_quality_summary.json"
    )

    executive = load_json(
        "executive_metrics.json"
    )

    evaluation = load_json(
        "model_evaluation.json"
    )

    data_dir = Path(data_dir)
    model_dir = Path(model_dir)

    page_header(
        "Architecture & MLOps",
        "Data engineering, platform reliability, "
        "automated testing and model governance.",
    )

    st.caption(
        "Engineering evidence from recorded "
        "RetailFlow executions · No live AWS queries"
    )

    # ==========================================
    # 2. PLATFORM KPI CARDS
    # ==========================================

    st.subheader("Platform health")

    a, b, c, d = st.columns(4)

    a.metric(
        "Transaction records",
        f"{quality['source_records']:,}",
        border=True,
    )

    b.metric(
        "Storage reduction",
        "72.6%",
        border=True,
        help=(
            "Previously measured reduction from "
            "Bronze CSV to Silver Parquet."
        ),
    )

    c.metric(
        "dbt tests passed",
        "40 / 40",
        border=True,
        help="Previously recorded Gold validation.",
    )

    d.metric(
        "Local pytest tests",
        "83 / 83",
        border=True,
        help=(
            "Recorded local automated test suite, "
            "before Streamlit-specific tests."
        ),
    )

    st.caption(
        "Pipeline and testing results are historical "
        "engineering evidence, not live service status."
    )

    # ==========================================
    # 3. SYSTEM ARCHITECTURE
    # ==========================================

    st.subheader("Platform architecture")

    left, right = st.columns([1.2, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**End-to-end RetailFlow architecture**"
            )

            architecture_path = (
                ROOT / "docs" / "images"
                / "architecture"
                / "retailflow_architecture.svg"
            )

            if architecture_path.is_file():

                st.image(
                    str(architecture_path),
                    width="stretch",
                )

            else:

                st.markdown(
                    """
                    **UCI Online Retail**

                    ↓

                    **Bronze — S3 CSV**

                    ↓

                    **Silver — PySpark / Parquet**

                    ↓

                    **Gold — dbt / Glue / Athena**

                    ↓

                    **Power BI / Machine Learning**

                    ↓

                    **Streamlit deployment**
                    """
                )

            st.caption(
                "AWS data platform with a separate "
                "offline Streamlit serving layer."
            )

    with right:

        architecture_layers = [
            (
                "Bronze — Raw ingestion",
                "AWS S3 · Python · IAM",
                "305 daily CSV batches preserving "
                "original transaction records.",
            ),
            (
                "Silver — Data transformation",
                "PySpark · Apache Parquet",
                "Explicit schemas, transaction "
                "classification and lineage.",
            ),
            (
                "Gold — Analytical modeling",
                "dbt · AWS Glue · Athena",
                "Eight physical analytical tables "
                "and one ephemeral staging model.",
            ),
            (
                "Business intelligence",
                "Power BI · SQL · DAX",
                "Executive, customer and "
                "product performance dashboards.",
            ),
            (
                "Machine learning",
                "scikit-learn · Optuna · SHAP",
                "Temporal validation, purchase "
                "propensity and explainability.",
            ),
            (
                "Orchestration and governance",
                "Airflow · Docker · MLflow",
                "Reproducible workflows, quality "
                "gates and experiment tracking.",
            ),
            (
                "Continuous integration",
                "pytest · GitHub Actions",
                "Automated dependency, syntax "
                "and unit testing.",
            ),
        ]

        for title, stack, description in (
            architecture_layers
        ):

            with st.container(border=True):

                st.markdown(f"**{title}**")
                st.caption(stack)
                st.write(description)

    # ==========================================
    # 4. STORAGE OPTIMIZATION
    # ==========================================

    st.subheader("Data engineering performance")

    left, right = st.columns([1.2, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Bronze vs. Silver storage**"
            )

            st.caption(
                "Recorded storage measurements, "
                "rounded to two decimal places"
            )

            bronze_size = 54.73
            silver_size = 15.01

            reduction = (
                1 - silver_size / bronze_size
            ) * 100

            fig = go.Figure(
                go.Bar(
                    x=[
                        "Bronze CSV",
                        "Silver Parquet",
                    ],
                    y=[
                        bronze_size,
                        silver_size,
                    ],
                    marker_color=[
                        ORANGE,
                        PRIMARY,
                    ],
                    text=[
                        "54.73 MB",
                        "15.01 MB",
                    ],
                    textposition="outside",
                    cliponaxis=False,
                )
            )

            fig = format_figure(
                fig, height=320
            )

            fig.update_yaxes(
                title="Storage size (MB)",
                range=[0, 65],
            )

            display_chart(
                fig,
                "mlops_storage",
            )

            st.metric(
                "Storage reduction",
                f"{reduction:.2f}%",
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Transaction preservation**"
            )

            source_rows = int(
                quality["source_records"]
            )

            fig = go.Figure(
                go.Bar(
                    x=[
                        "Source",
                        "Bronze",
                        "Silver",
                    ],
                    y=[
                        source_rows,
                        source_rows,
                        source_rows,
                    ],
                    marker_color=[
                        GRAY,
                        ORANGE,
                        PRIMARY,
                    ],
                    text=[
                        f"{source_rows:,}"
                    ] * 3,
                    textposition="outside",
                    cliponaxis=False,
                )
            )

            fig = format_figure(
                fig, height=320
            )

            fig.update_yaxes(
                title="Transaction records",
                range=[0, source_rows * 1.2],
            )

            display_chart(
                fig,
                "mlops_row_preservation",
            )

            st.caption(
                "Historical pipeline validation "
                "confirmed row preservation "
                "across these three layers."
            )

    # ==========================================
    # 5. DATA QUALITY ANALYTICS
    # ==========================================

    st.subheader("Data quality and validation")

    a, b, c, d = st.columns(4)

    a.metric(
        "Silver batches",
        f"{quality['local_parquet_files']:,}",
        border=True,
    )

    b.metric(
        "Unique source row identifiers",
        f"{quality['unique_source_rows']:,}",
        border=True,
    )

    c.metric(
        "Missing customer IDs",
        f"{quality['missing_customer_ids']:,}",
        border=True,
    )

    d.metric(
        "Missing descriptions",
        f"{quality['missing_descriptions']:,}",
        border=True,
    )

    categories = pd.DataFrame(
        [
            {
                "category": key,
                "records": value,
            }
            for key, value in quality[
                "transaction_categories"
            ].items()
        ]
    )

    categories["share"] = (
        categories["records"]
        / source_rows
    )

    category_labels = {
        "candidate_sales":
            "Qualifying sales",
        "cancellation_credit":
            "Cancellation credits",
        "zero_price":
            "Zero-price transactions",
        "negative_price":
            "Negative-price transactions",
        "review_other":
            "Other review records",
    }

    categories["category"] = (
        categories["category"]
        .map(category_labels)
        .fillna(categories["category"])
    )

    categories = categories.sort_values(
        "records",
        ascending=False,
    )

    left, right = st.columns([1.2, 1])

    with left:

        with st.container(border=True):

            st.markdown(
                "**Transaction classification**"
            )

            st.caption(
                "All records retained for lineage "
                "and classified by business rules."
            )

            st.dataframe(
                categories,
                hide_index=True,
                width="stretch",
                column_config={
                    "category": "Category",
                    "records":
                        st.column_config.NumberColumn(
                            "Records",
                            format='%,d',
                        ),
                    "share":
                        st.column_config.ProgressColumn(
                            "Record share",
                            format="percent",
                            min_value=0,
                            max_value=1,
                        ),
                },
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Recorded reconciliation checks**"
            )

            quality_checks = {
                "Financial reconciliation":
                    "financial_reconciliation",
                "Customer reconciliation":
                    "customer_reconciliation",
                "Product reconciliation":
                    "product_reconciliation",
                "Heatmap reconciliation":
                    "heatmap_reconciliation",
            }

            for label, field in (
                quality_checks.items()
            ):

                if quality.get(field) == "PASS":

                    st.success(f"{label}: Passed")

                else:

                    st.warning(
                        f"{label}: Requires review"
                    )

    st.caption(
        "Missing values are documented rather than "
        "silently removing transaction records."
    )

    # ==========================================
    # 6. AIRFLOW ORCHESTRATION
    # ==========================================

    st.subheader("Workflow orchestration")

    st.caption(
        "Recorded successful end-to-end execution "
        "on 18 December 2026 (UTC)."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Master DAG tasks",
        "5",
        border=True,
    )

    b.metric(
        "Data pipeline tasks",
        "9",
        border=True,
    )

    c.metric(
        "ML pipeline tasks",
        "6",
        border=True,
    )

    d.metric(
        "Recorded execution time",
        "6m 32s",
        border=True,
    )

    with st.container(border=True):

        st.markdown(
            "**End-to-end orchestration flow**"
        )

        fig = go.Figure(
            go.Scatter(
                x=list(range(5)),
                y=[0] * 5,
                mode="lines+markers+text",
                text=[
                    "Prepare run",
                    "Data pipeline",
                    "Validate data",
                    "ML pipeline",
                    "Run summary",
                ],
                textposition="top center",
                line=dict(
                    color=SECONDARY,
                    width=3,
                ),
                marker=dict(
                    size=22,
                    color=POSITIVE,
                    line=dict(
                        color="#FFFFFF",
                        width=2,
                    ),
                ),
                hoverinfo="text",
            )
        )

        fig.update_layout(
            height=180,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20,
            ),
            xaxis=dict(
                visible=False,
                range=[-0.6, 4.6],
            ),
            yaxis=dict(
                visible=False,
                range=[-0.5, 0.7],
            ),
        )

        display_chart(
            fig,
            "mlops_orchestration",
        )

        st.caption(
            "The recorded master workflow validated "
            "existing Gold tables before executing "
            "batch ML inference."
        )

    pipeline_evidence = pd.DataFrame([
        {
            "Workflow":
                "retailflow_data_pipeline",
            "Tasks": 9,
            "Recorded result": "Succeeded",
            "Purpose":
                "Ingestion, Silver processing "
                "and Gold validation",
        },
        {
            "Workflow":
                "retailflow_ml_pipeline",
            "Tasks": 6,
            "Recorded result": "Succeeded",
            "Purpose":
                "Feature extraction, validation "
                "and batch scoring",
        },
        {
            "Workflow":
                "retailflow_end_to_end_pipeline",
            "Tasks": 5,
            "Recorded result": "Succeeded",
            "Purpose":
                "Master orchestration and "
                "dependency quality gates",
        },
    ])

    st.dataframe(
        pipeline_evidence,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "A separate isolated dbt rebuild was tested. "
        "The recorded master workflow did not "
        "rebuild production Gold tables."
    )

    # ==========================================
    # 7. IDEMPOTENCY AND AUTOMATED TESTING
    # ==========================================

    st.subheader(
        "Reliability and continuous integration"
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown(
                "**Idempotent data publishing**"
            )

            a, b = st.columns(2)

            a.metric(
                "Bronze batches verified",
                "305",
            )

            b.metric(
                "Silver batches verified",
                "305",
            )

            st.metric(
                "New uploads on recorded rerun",
                "0",
            )

            st.caption(
                "Existing batches were verified "
                "and unnecessary uploads skipped."
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Automated test evidence**"
            )

            a, b = st.columns(2)

            a.metric(
                "Local pytest",
                "83 / 83",
            )

            b.metric(
                "dbt validation",
                "40 / 40",
            )

            st.markdown(
                "**Recorded hosted CI result:** "
                "Succeeded"
            )

            st.caption(
                "Ubuntu runner · Python 3.13 "
                "· Java 21"
            )

            st.link_button(
                "View GitHub Actions",
                GITHUB_URL
                + "/actions/workflows/ci.yml",
                icon=":material/code:",
                width="stretch",
            )

    test_groups = pd.DataFrame({
        "test_group": [
            "Source inspection",
            "Inference validation",
            "Prediction quality",
            "PySpark data quality",
            "Pipeline quality gates",
        ],
        "passed": [
            2,
            26,
            16,
            11,
            28,
        ],
    })

    with st.container(border=True):

        st.markdown(
            "**Recorded local tests passed by suite**"
        )

        fig = go.Figure(
            go.Bar(
                x=test_groups["passed"],
                y=test_groups["test_group"],
                orientation="h",
                marker_color=PRIMARY,
                text=test_groups["passed"],
                textposition="outside",
                cliponaxis=False,
            )
        )

        fig = format_figure(
            fig, height=300
        )

        fig.update_xaxes(
            title="Tests passed",
            range=[0, 35],
        )

        fig.update_yaxes(
            showgrid=False,
            automargin=True,
            autorange="reversed",
        )

        display_chart(
            fig,
            "mlops_test_groups",
        )

    # ==========================================
    # 8. MACHINE LEARNING LIFECYCLE
    # ==========================================

    st.subheader("Machine learning lifecycle")

    a, b, c, d = st.columns(4)

    a.metric(
        "Feature snapshots",
        "17,837",
        border=True,
    )

    b.metric(
        "Model version",
        evaluation["model_version"],
        border=True,
    )

    c.metric(
        "Inference features",
        "7",
        border=True,
    )

    d.metric(
        "Prediction horizon",
        "30 days",
        border=True,
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown(
                "**Chronological data splitting**"
            )

            fig = go.Figure(
                go.Bar(
                    x=[
                        "Training",
                        "Validation",
                        "Held-out test",
                    ],
                    y=[
                        13225,
                        2151,
                        2461,
                    ],
                    marker_color=[
                        PRIMARY,
                        SECONDARY,
                        ORANGE,
                    ],
                    text=[
                        "13,225",
                        "2,151",
                        "2,461",
                    ],
                    textposition="outside",
                    cliponaxis=False,
                )
            )

            fig = format_figure(
                fig, height=320
            )

            fig.update_yaxes(
                title="Customer snapshots",
                range=[0, 15000],
            )

            display_chart(
                fig,
                "mlops_temporal_split",
            )

            st.caption(
                "Repeated customer snapshots "
                "are separated chronologically."
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "**Model lifecycle controls**"
            )

            lifecycle = pd.DataFrame({
                "Control": [
                    "Feature engineering",
                    "Model selection",
                    "Hyperparameter optimization",
                    "Validation strategy",
                    "Probability transformation",
                    "Experiment tracking",
                    "Explainability",
                    "Model serving",
                ],
                "Implementation": [
                    "Point-in-time features",
                    "Random Forest",
                    "Optuna",
                    "Temporal cross-validation",
                    "Frozen sigmoid calibration",
                    "MLflow",
                    "TreeSHAP",
                    "Local batch and interactive inference",
                ],
            })

            st.dataframe(
                lifecycle,
                hide_index=True,
                width="stretch",
            )

    st.caption(
        "Calibration was frozen before final "
        "testing. It did not improve held-out "
        "Brier score or log loss."
    )

    # ==========================================
    # 9. APPLICATION ASSET CHECKS
    # ==========================================

    st.subheader("Deployment readiness")

    st.caption(
        "These checks inspect the application's "
        "currently available local or packaged "
        "deployment assets."
    )

    expected_data = [
        "executive_metrics.json",
        "data_quality_summary.json",
        "daily_sales.parquet",
        "monthly_sales.parquet",
        "period_kpis.parquet",
        "purchase_heatmap.parquet",
        "product_performance.parquet",
        "product_monthly.parquet",
        "rfm_segments.parquet",
        "rfm_scores.parquet",
        "heldout_metrics.json",
        "model_evaluation.json",
        "campaign_targeting.csv",
    ]

    expected_model = [
        "model.joblib",
        "model_config.json",
        "manifest.json",
    ]

    asset_records = []

    for group, directory, filenames in [
        ("Analytics / ML", data_dir, expected_data),
        ("Model bundle", model_dir, expected_model),
    ]:

        for filename in filenames:

            path = directory / filename

            exists = path.is_file()

            size = (
                path.stat().st_size
                if exists else 0
            )

            asset_records.append({
                "asset": filename,
                "group": group,
                "size_kb": size / 1024,
                "status": (
                    "Available"
                    if exists and size > 0
                    else "Missing or empty"
                ),
            })

    asset_table = pd.DataFrame(
        asset_records
    )

    available_count = int(
        asset_table["status"]
        .eq("Available")
        .sum()
    )

    total_assets = len(asset_table)

    bundle_size = float(
        asset_table["size_kb"].sum()
        / 1024
    )

    # Reconcile selected aggregates using
    # the currently loaded deployment data.

    daily = load_parquet(
        "daily_sales.parquet"
    )

    all_daily = daily.loc[
        daily["market"].eq("All markets")
    ]

    rfm = load_parquet(
        "rfm_segments.parquet"
    )

    products = load_parquet(
        "product_performance.parquet"
    )

    confusion = evaluation[
        "confusion_matrix"
    ]

    runtime_checks = {
        "Transaction count": (
            int(all_daily["transaction_lines"].sum())
            == executive["transaction_lines"]
        ),

        "Revenue reconciliation": (
            math.isclose(
                float(all_daily["net_sales_gbp"].sum()),
                executive["net_sales_gbp"],
                abs_tol=0.0001,
                rel_tol=0,
            )
        ),

        "RFM customer count": (
            int(rfm["customers"].sum())
            == executive["purchasing_customers"]
        ),

        "Sold product count": (
            int(products["sales_lines"].gt(0).sum())
            == executive["products_sold"]
        ),

        "Confusion matrix total": (
            sum(confusion.values())
            == evaluation["test_customers"]
        ),
    }

    passed_checks = sum(
        bool(value)
        for value in runtime_checks.values()
    )

    a, b, c = st.columns(3)

    a.metric(
        "Required assets available",
        f"{available_count} / {total_assets}",
        border=True,
    )

    b.metric(
        "Aggregate consistency checks",
        f"{passed_checks} / {len(runtime_checks)}",
        border=True,
    )

    c.metric(
        "Required asset size",
        f"{bundle_size:.2f} MiB",
        border=True,
    )

    if (
        available_count == total_assets
        and passed_checks == len(runtime_checks)
    ):

        st.success(
            "Current deployment asset checks passed."
        )

    else:

        st.warning(
            "Some deployment checks require review."
        )

    with st.expander(
        "View aggregate consistency checks"
    ):

        st.dataframe(
            pd.DataFrame([
                {
                    "Check": name,
                    "Result": (
                        "Passed"
                        if passed
                        else "Failed"
                    ),
                }
                for name, passed in
                runtime_checks.items()
            ]),
            hide_index=True,
            width="stretch",
        )

    with st.expander(
        "View deployment asset inventory"
    ):

        st.dataframe(
            asset_table,
            hide_index=True,
            width="stretch",
            column_config={
                "asset": "Asset",
                "group": "Group",
                "status": "Availability",
                "size_kb":
                    st.column_config.NumberColumn(
                        "Size (KiB)",
                        format="%.2f",
                    ),
            },
        )

    st.caption(
        "These checks do not replace the automated "
        "test suite, model integrity verification "
        "or cloud deployment testing."
    )

    # ==========================================
    # 10. SECURITY AND GOVERNANCE
    # ==========================================

    st.subheader("Security and governance")

    controls = [
        (
            "Cloud storage security",
            "S3 public access blocking and "
            "server-side encryption.",
        ),
        (
            "Identity and access management",
            "Dedicated IAM roles for ingestion, "
            "transformation and analytics.",
        ),
        (
            "Infrastructure as code",
            "Terraform-managed AWS infrastructure.",
        ),
        (
            "Model integrity",
            "Frozen inference bundle with "
            "checksum and dependency validation "
            "in ML Studio.",
        ),
        (
            "Customer privacy",
            "Aggregate analytics and hypothetical "
            "customer prediction scenarios.",
        ),
        (
            "Offline serving",
            "No live S3 or Athena calls from "
            "the Streamlit demonstration.",
        ),
        (
            "Controlled deployment",
            "Continuous integration enabled; "
            "automatic AWS deployment disabled.",
        ),
    ]

    with st.container(border=True):

        st.dataframe(
            pd.DataFrame(
                controls,
                columns=[
                    "Security control",
                    "Implementation",
                ],
            ),
            hide_index=True,
            width="stretch",
        )

    # ==========================================
    # 11. TECHNOLOGY STACK
    # ==========================================

    st.subheader("Technology stack")

    stack = {
        "Data engineering": [
            "Python",
            "SQL",
            "PySpark",
            "Apache Parquet",
            "dbt",
        ],
        "Cloud and infrastructure": [
            "AWS S3",
            "AWS Glue",
            "AWS Athena",
            "IAM",
            "Terraform",
        ],
        "Machine learning": [
            "scikit-learn",
            "Optuna",
            "SHAP",
            "MLflow",
            "NumPy",
        ],
        "Orchestration and DevOps": [
            "Apache Airflow",
            "Docker",
            "pytest",
            "GitHub Actions",
        ],
        "Analytics and visualization": [
            "Power BI",
            "DAX",
            "pandas",
            "Streamlit",
            "Plotly",
        ],
    }

    stack_items = list(stack.items())

    for start in range(0, len(stack_items), 2):

        columns = st.columns(2)

        for column, (category, technologies) in zip(
            columns,
            stack_items[start:start + 2],
        ):

            with column:

                with st.container(border=True):

                    st.markdown(f"**{category}**")

                    st.write(
                        "  ·  ".join(technologies)
                    )
    # ==========================================
    # 12. ENGINEERING DOCUMENTATION
    # ==========================================

    st.subheader("Engineering documentation")

    a, b, c = st.columns(3)

    a.link_button(
        "GitHub repository",
        GITHUB_URL,
        icon=":material/code:",
        width="stretch",
    )

    b.link_button(
        "Architecture documentation",
        GITHUB_URL
        + "/blob/main/docs/ARCHITECTURE.md",
        icon=":material/account_tree:",
        width="stretch",
    )

    c.link_button(
        "Cost and security",
        GITHUB_URL
        + "/blob/main/docs/COST_AND_SECURITY.md",
        icon=":material/shield:",
        width="stretch",
    )

    with st.expander(
        "Platform limitations and future improvements"
    ):

        st.markdown(
            """
            - Engineering execution results are
              previously recorded evidence, not
              live infrastructure monitoring.

            - Streamlit serves prepared analytics
              and a frozen machine learning model.

            - No live AWS queries, automatic
              retraining or continuous cloud
              deployment are performed.

            - Historical retail observations do not
              establish current business performance.

            - Additional production requirements
              would include drift monitoring,
              authentication, alerting, service-level
              objectives and operational monitoring.
            """
        )

    st.divider()

    st.caption(
        "RetailFlow · Architecture and MLOps "
        "· Engineering evidence and local asset checks"
    )
