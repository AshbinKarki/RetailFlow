
from pathlib import Path

import pandas as pd
import numpy as np

from validate_features import FEATURES, TARGET


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # 2. Load the complete dataset
    df = pd.read_parquet(DATA_PATH)

    print("\n===== COMPLETE DATASET =====")
    print("Shape:", df.shape)

    # 3. Select training data only
    train = df.loc[
        df["dataset_split"] == "train"
    ].copy()

    print("\n===== TRAINING DATASET =====")
    print("Shape:", train.shape)
    print("Unique customers:", train["customer_id"].nunique())

    # 4. Convert candidate features into numeric types
    train[FEATURES] = (
        train[FEATURES]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    if not np.isfinite(train[FEATURES].to_numpy()).all():
        raise ValueError("Non-finite numeric features detected")

    # 5. Examine feature data types
    print("\n===== FEATURE DATA TYPES =====")
    print(train[FEATURES].dtypes)

    # 6. Generate descriptive statistics
    summary = train[FEATURES].describe(
        percentiles=[
            0.01,
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99
        ]
    ).T

    # 7. Additional statistical measurements
    summary["variance"] = train[FEATURES].var()

    summary["skewness"] = train[FEATURES].skew()

    summary["kurtosis"] = train[FEATURES].kurt()

    summary["unique_values"] = train[FEATURES].nunique()

    summary["zero_count"] = (
        train[FEATURES] == 0
    ).sum()

    summary["zero_percentage"] = (
        summary["zero_count"] / len(train) * 100
    )

    summary["negative_count"] = (
        train[FEATURES] < 0
    ).sum()

    # 8. Calculate the interquartile range
    summary["IQR"] = (
        summary["75%"] - summary["25%"]
    )

    print("\n===== DESCRIPTIVE STATISTICS =====")

    display_columns = [
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "95%",
        "99%",
        "max",
        "skewness",
        "zero_percentage"
    ]

    print(
        summary[display_columns]
        .round(2)
        .to_string()
    )

    # 9. Target variable distribution
    target_summary = (
        train[TARGET]
        .value_counts()
        .sort_index()
        .rename("count")
        .to_frame()
    )

    target_summary["percentage"] = (
        target_summary["count"] / len(train) * 100
    )

    print("\n===== TRAINING TARGET DISTRIBUTION =====")
    print(target_summary.round(2))

    # 10. Save reports
    summary.to_csv(
        REPORT_DIR / "descriptive_statistics.csv"
    )

    target_summary.to_csv(
        REPORT_DIR / "target_distribution.csv"
    )

    print("\n===== REPORTS SAVED =====")
    print(REPORT_DIR / "descriptive_statistics.csv")
    print(REPORT_DIR / "target_distribution.csv")

    print("\nDESCRIPTIVE STATISTICS COMPLETED")


if __name__ == "__main__":
    main()
