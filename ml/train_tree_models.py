
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from preprocessing import (
    FULL_FEATURES,
    REDUCED_FEATURES,
    load_split,
    build_tree_preprocessor
)

from train_baseline import evaluate_model


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# 2. Random Forest configuration
def build_random_forest():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=2
    )


# 3. XGBoost configuration
def build_xgboost():

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",

        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,

        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,

        reg_alpha=0.0,
        reg_lambda=1.0,

        scale_pos_weight=1.0,

        tree_method="hist",
        device="cpu",

        random_state=RANDOM_STATE,
        n_jobs=2,
        verbosity=0
    )


# 4. Main training function
def main():

    results = []

    experiments = [
        (
            "random_forest_full",
            FULL_FEATURES,
            build_random_forest
        ),
        (
            "random_forest_reduced",
            REDUCED_FEATURES,
            build_random_forest
        ),
        (
            "xgboost_full",
            FULL_FEATURES,
            build_xgboost
        ),
        (
            "xgboost_reduced",
            REDUCED_FEATURES,
            build_xgboost
        )
    ]

    print("\n===== TREE-BASED MODEL TRAINING =====")

    # 5. Train each experiment
    for name, features, model_builder in experiments:

        print(f"\n--- {name.upper()} ---")

        X_train, y_train = load_split(
            "train",
            features
        )

        X_val, y_val = load_split(
            "validation",
            features
        )

        print("Training samples:", len(X_train))
        print("Validation samples:", len(X_val))
        print("Features:", len(features))

        # Combine preprocessing and classifier
        model = Pipeline([
            (
                "preprocessor",
                build_tree_preprocessor()
            ),
            (
                "classifier",
                model_builder()
            )
        ])

        # Train exclusively on training data
        model.fit(X_train, y_train)

        print("Model training completed")

        # 6. Evaluate training and validation
        for split, X, y in [
            ("train", X_train, y_train),
            ("validation", X_val, y_val)
        ]:

            metrics = evaluate_model(
                model,
                X,
                y
            )

            results.append({
                "model": name,
                "feature_count": len(features),
                "split": split,
                **metrics
            })

    # 7. Convert metrics into DataFrame
    results_df = pd.DataFrame(results)

    validation_results = results_df.loc[
        results_df["split"] == "validation"
    ].copy()

    validation_results = (
        validation_results.sort_values(
            ["average_precision", "roc_auc"],
            ascending=False
        )
    )

    display_columns = [
        "model",
        "feature_count",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "log_loss",
        "brier_score"
    ]

    print("\n===== TREE MODEL VALIDATION RESULTS =====")

    print(
        validation_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # 8. Examine confusion matrices
    print("\n===== VALIDATION CONFUSION MATRICES =====")

    print(
        validation_results[[
            "model",
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives"
        ]].to_string(index=False)
    )

    # 9. Analyze generalization
    generalization = results_df.pivot(
        index="model",
        columns="split",
        values="average_precision"
    )

    generalization["train_validation_gap"] = (
        generalization["train"]
        - generalization["validation"]
    )

    print("\n===== TREE MODEL GENERALIZATION =====")

    print(
        generalization.round(4).to_string()
    )

    # 10. Load previous baseline results
    baseline_path = (
        REPORT_DIR / "baseline_results.csv"
    )

    baseline_results = pd.read_csv(
        baseline_path
    )

    # Combine all nine model experiments
    combined = pd.concat(
        [
            baseline_results,
            results_df
        ],
        ignore_index=True
    )

    combined_validation = combined.loc[
        combined["split"] == "validation"
    ].copy()

    combined_validation = (
        combined_validation.sort_values(
            ["average_precision", "roc_auc"],
            ascending=False
        )
    )

    print("\n===== ALL MODEL COMPARISON =====")

    print(
        combined_validation[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # 11. Identify leading model
    best = combined_validation.iloc[0]

    print("\n===== LEADING MODEL =====")

    print("Model:", best["model"])

    print(
        "Average precision:",
        round(best["average_precision"], 4)
    )

    print(
        "ROC-AUC:",
        round(best["roc_auc"], 4)
    )

    print(
        "F1-score:",
        round(best["f1"], 4)
    )

    # 12. Save experiment results
    results_df.to_csv(
        REPORT_DIR / "tree_model_results.csv",
        index=False
    )

    validation_results.to_csv(
        REPORT_DIR / "tree_validation_results.csv",
        index=False
    )

    generalization.to_csv(
        REPORT_DIR / "tree_generalization.csv"
    )

    combined.to_csv(
        REPORT_DIR / "all_model_results.csv",
        index=False
    )

    combined_validation.to_csv(
        REPORT_DIR / "all_model_validation_results.csv",
        index=False
    )

    print("\n===== REPORTS SAVED =====")

    print(REPORT_DIR / "tree_model_results.csv")

    print(REPORT_DIR / "tree_validation_results.csv")

    print(REPORT_DIR / "tree_generalization.csv")

    print(REPORT_DIR / "all_model_results.csv")

    print(
        REPORT_DIR / "all_model_validation_results.csv"
    )

    print("\nTREE MODEL TRAINING COMPLETED")

    print("Test dataset was not used for modeling.")

    print("Hyperparameter optimization is pending.")

    print("No final production model selected.")


if __name__ == "__main__":
    main()
