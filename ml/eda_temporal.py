
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from validate_features import FEATURES, TARGET


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
PLOT_DIR = REPORT_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # 1. Load training data only
    df = pd.read_parquet(DATA_PATH)

    train = df.loc[
        df["dataset_split"] == "train"
    ].copy()

    train["snapshot_date"] = pd.to_datetime(
        train["snapshot_date"]
    )

    train[FEATURES] = (
        train[FEATURES]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    if not np.isfinite(train[FEATURES].to_numpy()).all():
        raise ValueError("Invalid numeric features")

    # 2. Analyze monthly repurchase rates
    monthly = train.groupby("snapshot_date").agg(
        samples=(TARGET, "size"),
        unique_customers=("customer_id", "nunique"),
        purchases=(TARGET, "sum"),
        repurchase_rate=(TARGET, "mean"),
        median_recency=("recency_days", "median"),
        mean_purchase_count=("purchase_count_90d", "mean"),
        median_gross_sales=("gross_sales_90d", "median"),
        median_net_sales=("net_sales_90d", "median")
    )

    monthly["repurchase_rate"] *= 100

    print("\n===== MONTHLY CUSTOMER BEHAVIOR =====")
    print(monthly.round(2).to_string())

    monthly.to_csv(
        REPORT_DIR / "monthly_customer_behavior.csv"
    )

    # 3. Monthly feature distribution summaries
    monthly_medians = train.groupby(
        "snapshot_date"
    )[FEATURES].median()

    monthly_means = train.groupby(
        "snapshot_date"
    )[FEATURES].mean()

    monthly_medians.to_csv(
        REPORT_DIR / "monthly_feature_medians.csv"
    )

    monthly_means.to_csv(
        REPORT_DIR / "monthly_feature_means.csv"
    )

    print("\n===== MONTHLY FEATURE MEDIANS =====")
    print(monthly_medians.round(2).to_string())

    # 4. Investigate cancellation confounding
    train["has_cancellation"] = (
        train["cancellation_lines_90d"] > 0
    ).astype(int)

    train["frequency_group"] = pd.cut(
        train["purchase_count_90d"],
        bins=[0, 1, 2, 4, np.inf],
        labels=[
            "1 purchase",
            "2 purchases",
            "3-4 purchases",
            "5+ purchases"
        ]
    )

    conditional = train.groupby(
        ["frequency_group", "has_cancellation"],
        observed=True
    ).agg(
        samples=(TARGET, "size"),
        purchases=(TARGET, "sum"),
        repurchase_rate=(TARGET, "mean")
    )

    conditional["repurchase_rate"] *= 100

    print("\n===== CANCELLATION AND PURCHASE FREQUENCY =====")
    print(conditional.round(2).to_string())

    conditional.to_csv(
        REPORT_DIR / "conditional_cancellation_analysis.csv"
    )

    # 5. Plot monthly repurchase rate
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        monthly.index,
        monthly["repurchase_rate"],
        marker="o",
        linewidth=2.5,
        color="#0D9488"
    )

    for snapshot, rate in monthly["repurchase_rate"].items():

        ax.annotate(
            f"{rate:.1f}%",
            (snapshot, rate),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center"
        )

    ax.axhline(
        train[TARGET].mean() * 100,
        color="#64748B",
        linestyle="--",
        label="Overall training rate"
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Repurchase rate (%)")
    ax.set_xlabel("Snapshot date")
    ax.set_title(
        "RetailFlow - Monthly Repurchase Rate",
        fontweight="bold"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "monthly_repurchase_rate.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 6. Plot temporal feature behavior
    selected_features = [
        "recency_days",
        "purchase_count_90d",
        "gross_sales_90d",
        "net_sales_90d"
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10)
    )

    for ax, feature in zip(
        axes.flatten(),
        selected_features
    ):

        ax.plot(
            monthly_medians.index,
            monthly_medians[feature],
            marker="o",
            color="#2563EB",
            linewidth=2
        )

        ax.set_title(feature)
        ax.set_ylabel("Monthly median")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.2)

    fig.suptitle(
        "RetailFlow - Temporal Feature Behavior",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(
        PLOT_DIR / "temporal_feature_behavior.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 7. Plot conditional cancellation relationship
    pivot = conditional["repurchase_rate"].unstack(
        "has_cancellation"
    )

    pivot = pivot.reindex(columns=[0, 1])

    pivot.columns = [
        "No cancellation",
        "Has cancellation"
    ]

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        color=["#64748B", "#0D9488"],
        rot=0
    )

    ax.set_ylabel("Repurchase rate (%)")
    ax.set_xlabel("Historical purchase frequency")
    ax.set_ylim(0, 100)

    ax.set_title(
        "Repurchase by Frequency and Cancellation History",
        fontweight="bold"
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)

    ax.grid(axis="y", alpha=0.2)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "conditional_cancellation.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 8. Calculate training target-rate variation
    minimum_rate = monthly["repurchase_rate"].min()
    maximum_rate = monthly["repurchase_rate"].max()

    print("\n===== TEMPORAL VARIATION =====")

    print(f"Minimum purchase rate: {minimum_rate:.2f}%")

    print(f"Maximum purchase rate: {maximum_rate:.2f}%")

    print(
        "Purchase rate range: "
        f"{maximum_rate - minimum_rate:.2f} "
        "percentage points"
    )

    # 9. Generate preliminary EDA documentation
    report = f"""# RetailFlow Exploratory Data Analysis

## Dataset

- Training snapshots: {len(train):,}
- Unique customers: {train['customer_id'].nunique():,}
- Candidate features: {len(FEATURES)}
- Positive target rate: {train[TARGET].mean() * 100:.2f}%

## Data quality

- All 13 extracted dataset checks passed.
- No missing values or duplicate customer snapshots.
- Reviewed Silver and dbt transformations show no
  observed future-dependent feature calculations.
- Bronze schema conversion and production data
  availability assumptions remain to be confirmed.

## Distribution findings

- Nine candidate features are highly skewed.
- Logarithmic transformations substantially reduce
  skewness for several features.
- Negative cancellation credits and net sales
  are meaningful financial observations.

## Outlier handling

- No observations were deleted.
- Statistical outliers are retained for baseline
  model development.
- Extreme transactions are not automatically errors.

## Relationship findings

- Purchase frequency has the strongest individual
  Spearman association with repurchase.
- Gross sales and net sales are highly correlated.
- Net sales is an exact accounting combination of
  gross sales and cancellation credits.
- Cancellation history has a positive association
  with repurchase, potentially confounded by frequency.

## Monthly behavior

- Minimum training purchase rate: {minimum_rate:.2f}%
- Maximum training purchase rate: {maximum_rate:.2f}%
- Range: {maximum_rate - minimum_rate:.2f} percentage points.

## Preprocessing plan

- Compare full and reduced feature sets.
- Compare raw and logarithmically transformed features.
- Standardize features for Logistic Regression.
- Retain raw numeric features for tree-based baselines.
- Fit all learned preprocessing using training data only.
- Evaluate class imbalance before applying resampling.

## Evaluation strategy

- Preserve chronological dataset splits.
- Use temporal folds within training for tuning.
- Use validation data for model selection.
- Reserve test data for final evaluation.

## Limitations

- EDA associations do not establish causality.
- Repeated customer snapshots are dependent observations.
- Model eligibility is restricted to recently active customers.
- Historical results may not generalize to modern retail data.
- Final preprocessing decisions require model validation.
"""

    report_path = REPORT_DIR / "eda_summary.md"

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n===== REPORTS SAVED =====")
    print(REPORT_DIR / "monthly_customer_behavior.csv")
    print(REPORT_DIR / "monthly_feature_medians.csv")
    print(REPORT_DIR / "monthly_feature_means.csv")
    print(REPORT_DIR / "conditional_cancellation_analysis.csv")
    print(report_path)

    print("\nTEMPORAL ANALYSIS COMPLETED")
    print("Preliminary EDA documentation generated.")
    print("Validation and test sets excluded from this analysis.")


if __name__ == "__main__":
    main()
