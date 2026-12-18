
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)
from sklearn.pipeline import Pipeline

from validate_features import FEATURES, TARGET


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"
)


# 2. Define experimental feature sets
FULL_FEATURES = FEATURES.copy()

REDUCED_FEATURES = [
    "recency_days",
    "purchase_count_90d",
    "purchase_count_30d",
    "sales_lines_90d",
    "cancellation_lines_90d",
    "gross_sales_90d",
    "average_order_value_90d"
]


# 3. Define transformation groups
LOG_FEATURES = [
    "purchase_count_90d",
    "purchase_count_30d",
    "unique_stock_codes_90d",
    "sales_lines_90d",
    "cancellation_lines_90d",
    "gross_sales_90d",
    "average_order_value_90d"
]

SIGNED_LOG_FEATURES = [
    "cancellation_credit_90d",
    "net_sales_90d"
]

PASSTHROUGH_FEATURES = [
    "recency_days"
]


# 4. Signed logarithmic transformation
def signed_log_transform(values):

    return np.sign(values) * np.log1p(np.abs(values))


# 5. Load one dataset split
def load_split(split, features):

    df = pd.read_parquet(DATA_PATH)

    subset = df.loc[
        df["dataset_split"] == split
    ].copy()

    if subset.empty:
        raise ValueError(f"Dataset split is empty: {split}")

    X = (
        subset[features]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    y = subset[TARGET].astype("int64")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values")

    nonnegative = [
        feature for feature in LOG_FEATURES
        if feature in features
    ]

    if (X[nonnegative] < 0).any().any():
        raise ValueError(
            "Negative values found in nonnegative features"
        )

    if not y.isin([0, 1]).all():
        raise ValueError("Invalid target values")

    return X, y


# 6. Build Logistic Regression preprocessing
def build_logistic_preprocessor(
    features,
    use_log=True
):

    # Raw features with standardization only
    if not use_log:

        return Pipeline([
            ("scaler", StandardScaler())
        ])

    # Select transformation columns
    log_columns = [
        feature for feature in LOG_FEATURES
        if feature in features
    ]

    signed_log_columns = [
        feature for feature in SIGNED_LOG_FEATURES
        if feature in features
    ]

    passthrough_columns = [
        feature for feature in PASSTHROUGH_FEATURES
        if feature in features
    ]

    # Apply different transformations
    # to different feature groups
    transformer = ColumnTransformer(
        transformers=[
            (
                "log",
                FunctionTransformer(
                    np.log1p,
                    feature_names_out="one-to-one"
                ),
                log_columns
            ),
            (
                "signed_log",
                FunctionTransformer(
                    signed_log_transform,
                    feature_names_out="one-to-one"
                ),
                signed_log_columns
            ),
            (
                "unchanged",
                "passthrough",
                passthrough_columns
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    # Combine transformations and scaling
    return Pipeline([
        ("transformer", transformer),
        ("scaler", StandardScaler())
    ])


# 7. Build tree-based preprocessing
def build_tree_preprocessor():

    # Tree-based baselines use raw numeric features
    return FunctionTransformer(
        feature_names_out="one-to-one"
    )


# 8. Validate preprocessing output
def validate_transformed_data(
    X,
    expected_rows,
    expected_columns
):

    if X.shape != (expected_rows, expected_columns):

        raise ValueError(
            f"Unexpected transformed shape: {X.shape}"
        )

    if not np.isfinite(np.asarray(X)).all():

        raise ValueError(
            "Preprocessing generated invalid numeric values"
        )


# 9. Demonstrate and validate pipelines
def main():

    experiments = [
        ("full_raw_scaled", FULL_FEATURES, False),
        ("full_log_scaled", FULL_FEATURES, True),
        ("reduced_raw_scaled", REDUCED_FEATURES, False),
        ("reduced_log_scaled", REDUCED_FEATURES, True)
    ]

    print("\n===== PREPROCESSING VALIDATION =====")

    for name, features, use_log in experiments:

        X_train, y_train = load_split(
            "train", features
        )

        X_val, y_val = load_split(
            "validation", features
        )

        preprocessor = build_logistic_preprocessor(
            features,
            use_log=use_log
        )

        # Learn preprocessing parameters
        # exclusively from training data
        X_train_processed = (
            preprocessor.fit_transform(X_train)
        )

        # Reuse training parameters
        X_val_processed = (
            preprocessor.transform(X_val)
        )

        validate_transformed_data(
            X_train_processed,
            len(X_train),
            len(features)
        )

        validate_transformed_data(
            X_val_processed,
            len(X_val),
            len(features)
        )

        # Verify training standardization
        means = X_train_processed.mean(axis=0)

        stds = X_train_processed.std(axis=0)

        if not np.allclose(means, 0, atol=1e-8):
            raise ValueError("Training means are not zero")

        if not np.allclose(stds, 1, atol=1e-8):
            raise ValueError("Training stds are not one")

        print(f"\n--- {name.upper()} ---")

        print("Training shape:", X_train_processed.shape)
        print("Validation shape:", X_val_processed.shape)

        print(
            "Feature names:",
            preprocessor.get_feature_names_out()
        )

        print(
            "Maximum absolute training mean:",
            np.abs(means).max()
        )

        print(
            "Training standard deviations:",
            np.round(stds, 4)
        )

        print(
            "Validation means:",
            np.round(X_val_processed.mean(axis=0), 4)
        )

        print("[PASS] Preprocessing validation")

    # 10. Validate tree-based preprocessing
    X_train, y_train = load_split(
        "train", FULL_FEATURES
    )

    X_val, y_val = load_split(
        "validation", FULL_FEATURES
    )

    tree_preprocessor = build_tree_preprocessor()

    X_train_tree = tree_preprocessor.fit_transform(
        X_train
    )

    X_val_tree = tree_preprocessor.transform(
        X_val
    )

    validate_transformed_data(
        X_train_tree, len(X_train), len(FULL_FEATURES)
    )

    validate_transformed_data(
        X_val_tree, len(X_val), len(FULL_FEATURES)
    )

    print("\n--- TREE-BASED PREPROCESSING ---")

    print("Training shape:", X_train_tree.shape)
    print("Validation shape:", X_val_tree.shape)

    print("[PASS] Raw numeric feature validation")

    print("\nALL PREPROCESSING CHECKS PASSED")
    print("No models have been trained.")
    print("Test dataset was not used.")
    print("Original Parquet dataset remains unchanged.")


if __name__ == "__main__":
    main()
