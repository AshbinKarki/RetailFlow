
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


def plot_correlation(matrix, title, filename):

    fig, ax = plt.subplots(figsize=(13, 11))

    image = ax.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))

    ax.set_xticklabels(
        matrix.columns,
        rotation=45,
        ha="right",
        fontsize=9
    )

    ax.set_yticklabels(
        matrix.index,
        fontsize=9
    )

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(value) > 0.6 else "black"
            )

    fig.colorbar(image, ax=ax, shrink=0.8)

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    # 1. Load training data only
    df = pd.read_parquet(DATA_PATH)

    train = df.loc[
        df["dataset_split"] == "train"
    ].copy()

    train[FEATURES] = (
        train[FEATURES]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    if not np.isfinite(train[FEATURES].to_numpy()).all():
        raise ValueError("Invalid numeric features")

    print("\n===== RELATIONSHIP ANALYSIS =====")
    print("Training samples:", len(train))

    # 2. Compare features across target classes
    group_means = train.groupby(TARGET)[FEATURES].mean()
    group_medians = train.groupby(TARGET)[FEATURES].median()

    comparison = pd.DataFrame({
        "mean_no_purchase": group_means.loc[0],
        "mean_purchase": group_means.loc[1],
        "median_no_purchase": group_medians.loc[0],
        "median_purchase": group_medians.loc[1]
    })

    print("\n===== FEATURE COMPARISON BY TARGET =====")
    print(comparison.round(2).to_string())

    comparison.to_csv(
        REPORT_DIR / "feature_target_comparison.csv"
    )

    # 3. Calculate correlation matrices
    analysis_columns = FEATURES + [TARGET]

    pearson = train[analysis_columns].corr(
        method="pearson"
    )

    spearman = train[analysis_columns].corr(
        method="spearman"
    )

    pearson.to_csv(
        REPORT_DIR / "pearson_correlation.csv"
    )

    spearman.to_csv(
        REPORT_DIR / "spearman_correlation.csv"
    )

    # 4. Rank features by target correlation
    target_corr = pd.DataFrame({
        "pearson": pearson.loc[FEATURES, TARGET],
        "spearman": spearman.loc[FEATURES, TARGET]
    })

    target_corr["absolute_spearman"] = (
        target_corr["spearman"].abs()
    )

    target_corr = target_corr.sort_values(
        "absolute_spearman",
        ascending=False
    )

    print("\n===== FEATURE CORRELATION WITH TARGET =====")
    print(target_corr.round(4).to_string())

    target_corr.to_csv(
        REPORT_DIR / "target_correlation.csv"
    )

    # 5. Identify strongly correlated feature pairs
    correlated_pairs = []

    for i, feature_1 in enumerate(FEATURES):

        for feature_2 in FEATURES[i + 1:]:

            p = pearson.loc[feature_1, feature_2]
            s = spearman.loc[feature_1, feature_2]

            if abs(p) >= 0.80 or abs(s) >= 0.80:

                correlated_pairs.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "pearson": p,
                    "spearman": s
                })

    pairs = pd.DataFrame(
        correlated_pairs,
        columns=[
            "feature_1",
            "feature_2",
            "pearson",
            "spearman"
        ]
    )

    print("\n===== HIGHLY CORRELATED FEATURE PAIRS =====")
    print(pairs.round(4).to_string(index=False))

    pairs.to_csv(
        REPORT_DIR / "highly_correlated_features.csv",
        index=False
    )

    # 6. Check the financial accounting relationship
    residual = (
        train["net_sales_90d"]
        - train["gross_sales_90d"]
        - train["cancellation_credit_90d"]
    )

    print("\n===== FINANCIAL FEATURE DEPENDENCY =====")
    print(
        "Maximum absolute reconciliation difference:",
        residual.abs().max()
    )

    print(
        "Net sales identity holds:",
        np.allclose(
            residual,
            0,
            atol=1e-8,
            rtol=0
        )
    )

    # 7. Repurchase rate by recency group
    train["recency_group"] = pd.cut(
        train["recency_days"],
        bins=[0, 15, 30, 45, 60, 90],
        labels=[
            "1-15 days",
            "16-30 days",
            "31-45 days",
            "46-60 days",
            "61-90 days"
        ]
    )

    recency_summary = train.groupby(
        "recency_group",
        observed=True
    ).agg(
        samples=(TARGET, "size"),
        purchases=(TARGET, "sum"),
        repurchase_rate=(TARGET, "mean")
    )

    recency_summary["repurchase_rate"] *= 100

    print("\n===== REPURCHASE RATE BY RECENCY =====")
    print(recency_summary.round(2).to_string())

    recency_summary.to_csv(
        REPORT_DIR / "recency_repurchase_rate.csv"
    )

    # 8. Repurchase rate by cancellation history
    train["has_cancellation"] = (
        train["cancellation_lines_90d"] > 0
    ).astype(int)

    cancellation_summary = train.groupby(
        "has_cancellation"
    ).agg(
        samples=(TARGET, "size"),
        purchases=(TARGET, "sum"),
        repurchase_rate=(TARGET, "mean")
    )

    cancellation_summary["repurchase_rate"] *= 100

    print("\n===== REPURCHASE RATE BY CANCELLATION =====")
    print(cancellation_summary.round(2).to_string())

    cancellation_summary.to_csv(
        REPORT_DIR / "cancellation_repurchase_rate.csv"
    )

    # 9. Generate correlation heatmaps
    plot_correlation(
        pearson,
        "RetailFlow - Pearson Correlation",
        "pearson_heatmap.png"
    )

    plot_correlation(
        spearman,
        "RetailFlow - Spearman Correlation",
        "spearman_heatmap.png"
    )

    # 10. Plot feature-target correlations
    ordered = target_corr.sort_values(
        "absolute_spearman"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = [
        "#0D9488" if value >= 0 else "#DC2626"
        for value in ordered["spearman"]
    ]

    ax.barh(
        ordered.index,
        ordered["spearman"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_xlim(-1, 1)

    ax.set_xlabel("Spearman correlation")

    ax.set_title(
        "RetailFlow - Feature Correlation with Repurchase",
        fontweight="bold"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "target_correlation.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 11. Plot repurchase rate by recency
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        recency_summary.index.astype(str),
        recency_summary["repurchase_rate"],
        color="#0D9488"
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Repurchase rate (%)")
    ax.set_xlabel("Customer recency")

    ax.set_title(
        "RetailFlow - Repurchase Rate by Recency",
        fontweight="bold"
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "recency_repurchase_rate.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n===== REPORTS SAVED =====")
    print("CSV reports:", REPORT_DIR)
    print("Visualizations:", PLOT_DIR)

    print("\nRELATIONSHIP ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
