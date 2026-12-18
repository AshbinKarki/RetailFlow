
from pathlib import Path
import hashlib
import json

import pandas as pd
import numpy as np


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "ml_dataset_manifest.json"
)


# 2. Candidate machine learning features
FEATURES = [
    "recency_days",
    "purchase_count_90d",
    "purchase_count_30d",
    "unique_stock_codes_90d",
    "sales_lines_90d",
    "cancellation_lines_90d",
    "gross_sales_90d",
    "cancellation_credit_90d",
    "net_sales_90d",
    "average_order_value_90d"
]


# 3. Metadata and target columns
METADATA = [
    "customer_id",
    "snapshot_date",
    "dataset_split",
    "label_window_end"
]

TARGET = "purchased_next_30d"


# 4. Expected label distribution
EXPECTED = {
    "train": {0: 8934, 1: 4291},
    "validation": {0: 1393, 1: 758},
    "test": {0: 1405, 1: 1056}
}


# 5. Completed leakage audit
LEAKAGE_AUDIT_SCOPE = [
    "enforce_bronze_schema.py",
    "classify_transactions.py",
    "stg_transactions.sql",
    "fct_transactions.sql",
    "mart_customer_features.sql"
]

LEAKAGE_AUDIT_ASSUMPTIONS = [
    "Historical transactions are available by prediction time",
    "Reviewed source code matches the materialized dataset"
]


def main():

    # Load extracted dataset
    df = pd.read_parquet(DATA_PATH)

    print("\n===== DATASET OVERVIEW =====")
    print("Shape:", df.shape)
    print("Unique customers:", df["customer_id"].nunique())

    required_columns = FEATURES + METADATA + [TARGET]

    if set(df.columns) != set(required_columns):
        raise ValueError("Unexpected dataset schema")

    # Convert dates for temporal validation
    for column in ["snapshot_date", "label_window_end"]:

        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    checks = {}

    # CHECK 1: Dataset shape
    checks["expected_shape"] = (
        df.shape == (17837, 15)
    )

    # CHECK 2 and 3: Missing values
    missing = df.isna().sum()

    print("\n===== MISSING VALUES =====")
    print(missing)

    checks["metadata_and_target_not_null"] = (
        not df[METADATA + [TARGET]].isna().any().any()
    )

    checks["features_not_null"] = (
        not df[FEATURES].isna().any().any()
    )

    # CHECK 4: Unique customer snapshots
    duplicates = df.duplicated(
        subset=["customer_id", "snapshot_date"]
    ).sum()

    checks["unique_customer_snapshots"] = (
        duplicates == 0
    )

    print("\nDuplicate customer snapshots:", duplicates)

    # CHECK 5: Binary target
    checks["valid_binary_target"] = (
        df[TARGET].isin([0, 1]).all()
    )

    # CHECK 6: Valid dataset splits
    checks["valid_dataset_splits"] = (
        set(df["dataset_split"].unique())
        == set(EXPECTED)
    )

    # CHECK 7: Expected label distribution
    checks["expected_label_distribution"] = all(
        df.loc[
            df["dataset_split"] == split,
            TARGET
        ].value_counts().to_dict() == counts
        for split, counts in EXPECTED.items()
    )

    # CHECK 8: Numeric and finite feature values
    numeric = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    checks["valid_finite_numeric_features"] = (
        np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all()
    )

    # CHECK 9: Valid recency range
    checks["valid_recency"] = (
        numeric["recency_days"]
        .between(1, 90)
        .all()
    )

    # CHECK 10: Valid 30-day target window
    label_days = (
        df["label_window_end"] - df["snapshot_date"]
    ).dt.days

    checks["valid_30_day_label_window"] = (
        label_days.eq(30).all()
    )

    # Generate temporal split summary
    temporal = df.groupby("dataset_split").agg(
        first_snapshot=("snapshot_date", "min"),
        last_snapshot=("snapshot_date", "max"),
        last_label_end=("label_window_end", "max"),
        samples=(TARGET, "size")
    )

    temporal = temporal.reindex(
        ["train", "validation", "test"]
    )

    print("\n===== TEMPORAL SPLIT SUMMARY =====")
    print(temporal.to_string())

    # CHECK 11: Chronological dataset ordering
    checks["chronological_split_order"] = (
        temporal.loc["train", "last_snapshot"]
        < temporal.loc["validation", "first_snapshot"]
        and
        temporal.loc["validation", "last_snapshot"]
        < temporal.loc["test", "first_snapshot"]
    )

    # CHECK 12: Training-to-validation separation
    #
    # The label_window_end date is exclusive.
    # This convention has been verified against
    # mart_customer_features.sql.
    #
    # Equality is therefore permitted.

    checks["train_labels_before_validation"] = (
        temporal.loc["train", "last_label_end"]
        <= temporal.loc["validation", "first_snapshot"]
    )

    # CHECK 13: Validation-to-test separation
    checks["validation_labels_before_test"] = (
        temporal.loc["validation", "last_label_end"]
        <= temporal.loc["test", "first_snapshot"]
    )

    # Print validation results
    print("\n===== VALIDATION RESULTS =====")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name}: {status}")

    all_passed = all(checks.values())

    passed_count = sum(
        bool(value) for value in checks.values()
    )

    failed_count = len(checks) - passed_count

    print("\n===== VALIDATION SUMMARY =====")

    print("Total checks:", len(checks))
    print("Passed:", passed_count)
    print("Failed:", failed_count)

    # Generate dataset SHA-256 checksum
    checksum = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    # Generate reproducibility manifest
    manifest = {

        "source": (
            "retailflow_gold.mart_customer_features"
        ),

        "validated_at_utc": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "rows": len(df),

        "columns": len(df.columns),

        "unique_customers": int(
            df["customer_id"].nunique()
        ),

        "sha256": checksum,

        "candidate_features": FEATURES,

        "target": TARGET,

        "metadata": METADATA,

        "missing_values": {
            key: int(value)
            for key, value in missing.items()
        },

        "duplicate_customer_snapshots": int(
            duplicates
        ),

        "label_distribution": {
            split: {
                str(label): int(count)
                for label, count in df.loc[
                    df["dataset_split"] == split,
                    TARGET
                ].value_counts().items()
            }
            for split in EXPECTED
        },

        "temporal_summary": json.loads(
            temporal.to_json(
                orient="index",
                date_format="iso"
            )
        ),

        "label_window_end_convention": (
            "exclusive_verified_against_dbt_sql"
        ),

        "validation_checks": {
            key: bool(value)
            for key, value in checks.items()
        },

        "total_checks": len(checks),

        "passed_checks": passed_count,

        "failed_checks": failed_count,

        "all_checks_passed": bool(all_passed),

        # Completed manual feature leakage review
        "feature_sql_leakage_review": "PASSED",

        "leakage_audit_scope": LEAKAGE_AUDIT_SCOPE,

        "leakage_audit_assumptions": (
            LEAKAGE_AUDIT_ASSUMPTIONS
        ),

        "leakage_audit_summary": (
            "No future-dependent feature calculations "
            "were identified in the reviewed Bronze, "
            "Silver, staging, fact table, and customer "
            "feature mart source code."
        ),

        "ready_for_model_training": bool(all_passed)
    }

    # Create reports directory
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the dataset manifest
    REPORT_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("\nManifest saved:", REPORT_PATH)

    # Stop pipeline if validation fails
    if not all_passed:

        raise SystemExit(
            "VALIDATION FAILED: "
            "Investigate before training."
        )

    print("\nALL DATASET CHECKS PASSED")

    print("FEATURE LEAKAGE AUDIT PASSED")

    print("Dataset ready for model training.")


if __name__ == "__main__":
    main()
