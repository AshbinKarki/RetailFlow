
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

    # 1. Load training data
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

    # 2. Identify potential outliers using IQR
    results = []

    for feature in FEATURES:

        values = train[feature]

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        lower_mask = values < lower
        upper_mask = values > upper

        outlier_mask = lower_mask | upper_mask

        count = outlier_mask.sum()

        results.append({
            "feature": feature,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "lower_outliers": lower_mask.sum(),
            "upper_outliers": upper_mask.sum(),
            "total_outliers": count,
            "outlier_percentage": count / len(train) * 100,
            "unique_flagged_customers": train.loc[
                outlier_mask, "customer_id"
            ].nunique()
        })

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        "outlier_percentage",
        ascending=False
    )

    print("\n===== OUTLIER SUMMARY =====")

    print(summary.round(2).to_string(index=False))

    summary.to_csv(
        REPORT_DIR / "outlier_summary.csv",
        index=False
    )

    # 3. Investigate the largest average order values
    detail_columns = [
        "customer_id",
        "snapshot_date",
        "purchase_count_90d",
        "gross_sales_90d",
        "cancellation_credit_90d",
        "net_sales_90d",
        "average_order_value_90d",
        TARGET
    ]

    print("\n===== TOP 10 AVERAGE ORDER VALUES =====")

    print(
        train.nlargest(
            10, "average_order_value_90d"
        )[detail_columns]
        .round(2)
        .to_string(index=False)
    )

    # 4. Investigate the largest cancellation credits
    print("\n===== LARGEST CANCELLATION CREDITS =====")

    print(
        train.nsmallest(
            10, "cancellation_credit_90d"
        )[detail_columns]
        .round(2)
        .to_string(index=False)
    )

    # 5. Investigate negative net sales
    negative_net_sales = train.loc[
        train["net_sales_90d"] < 0
    ]

    print("\n===== NEGATIVE NET SALES =====")

    print("Total snapshots:", len(negative_net_sales))

    print(
        negative_net_sales.nsmallest(
            10, "net_sales_90d"
        )[detail_columns]
        .round(2)
        .to_string(index=False)
    )

    # 6. Create raw and transformed boxplots
    fig, axes = plt.subplots(
        nrows=10,
        ncols=2,
        figsize=(14, 26)
    )

    for i, feature in enumerate(FEATURES):

        values = train[feature]

        axes[i, 0].boxplot(
            values,
            orientation="horizontal",
            patch_artist=True,
            boxprops={"facecolor": "#0D9488"}
        )

        axes[i, 0].set_title(
            f"{feature} - Original"
        )

        if feature == "recency_days":
            transformed = values

        elif (values < 0).any():
            transformed = (
                np.sign(values) *
                np.log1p(np.abs(values))
            )

        else:
            transformed = np.log1p(values)

        axes[i, 1].boxplot(
            transformed,
            orientation="horizontal",
            patch_artist=True,
            boxprops={"facecolor": "#2563EB"}
        )

        axes[i, 1].set_title(
            f"{feature} - Transformed"
        )

        for ax in axes[i]:
            ax.set_yticks([])
            ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "RetailFlow - Feature Outlier Analysis",
        fontsize=20,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    output_path = PLOT_DIR / "outlier_boxplots.png"

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n===== REPORTS SAVED =====")
    print(REPORT_DIR / "outlier_summary.csv")
    print(output_path)

    print("\nOUTLIER ANALYSIS COMPLETED")
    print("No observations were removed or modified.")


if __name__ == "__main__":
    main()
