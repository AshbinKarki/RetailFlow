
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix
)

from preprocessing import (
    FULL_FEATURES,
    REDUCED_FEATURES,
    load_split,
    build_logistic_preprocessor
)


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
THRESHOLD = 0.5


# 2. Reusable model evaluation function
def evaluate_model(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(
            y, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),

        "precision": precision_score(
            y, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y, predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision": average_precision_score(
            y, probabilities
        ),

        "log_loss": log_loss(
            y, probabilities,
            labels=[0, 1]
        ),

        "brier_score": brier_score_loss(
            y, probabilities
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "predicted_positive_rate": float(
            predictions.mean()
        )
    }


# 3. Main training function
def main():

    results = []

    print("\n===== BASELINE MODEL TRAINING =====")

    # 4. Load training and validation datasets
    X_train, y_train = load_split(
        "train",
        FULL_FEATURES
    )

    X_val, y_val = load_split(
        "validation",
        FULL_FEATURES
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    print(
        "Training positive rate:",
        round(y_train.mean(), 4)
    )

    print(
        "Validation positive rate:",
        round(y_val.mean(), 4)
    )

    # 5. Train DummyClassifier
    print("\n--- DUMMY CLASSIFIER ---")

    dummy = DummyClassifier(
        strategy="prior",
        random_state=RANDOM_STATE
    )

    dummy.fit(X_train, y_train)

    for split, X, y in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val)
    ]:

        metrics = evaluate_model(dummy, X, y)

        results.append({
            "model": "dummy",
            "feature_count": len(FULL_FEATURES),
            "split": split,
            **metrics
        })

    print("DummyClassifier training completed")

    # 6. Define Logistic Regression experiments
    experiments = [
        (
            "logistic_full_raw",
            FULL_FEATURES,
            False
        ),
        (
            "logistic_full_log",
            FULL_FEATURES,
            True
        ),
        (
            "logistic_reduced_raw",
            REDUCED_FEATURES,
            False
        ),
        (
            "logistic_reduced_log",
            REDUCED_FEATURES,
            True
        )
    ]

    # 7. Train each model
    for name, features, use_log in experiments:

        print(f"\n--- {name.upper()} ---")

        X_train, y_train = load_split(
            "train",
            features
        )

        X_val, y_val = load_split(
            "validation",
            features
        )

        preprocessor = build_logistic_preprocessor(
            features=features,
            use_log=use_log
        )

        # Combine preprocessing and model
        model = Pipeline([
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    alpha=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    class_weight=None,
                    random_state=RANDOM_STATE
                )
            )
        ])

        # Fit exclusively on training data
        model.fit(X_train, y_train)

        classifier = model.named_steps[
            "classifier"
        ]

        print("Features:", len(features))

        print(
            "Training iterations:",
            classifier.n_iter_
        )

        # 8. Evaluate train and validation
        for split, X, y in [
            ("train", X_train, y_train),
            ("validation", X_val, y_val)
        ]:

            metrics = evaluate_model(model, X, y)

            results.append({
                "model": name,
                "feature_count": len(features),
                "split": split,
                **metrics
            })

        print("Model training completed")

    # 9. Convert results into a DataFrame
    results_df = pd.DataFrame(results)

    # 10. Compare validation performance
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

    print("\n===== VALIDATION MODEL COMPARISON =====")

    print(
        validation_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # 11. Examine confusion matrices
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

    # 12. Compare train and validation performance
    generalization = results_df.pivot(
        index="model",
        columns="split",
        values="average_precision"
    )

    generalization["train_validation_gap"] = (
        generalization["train"]
        - generalization["validation"]
    )

    print("\n===== GENERALIZATION ANALYSIS =====")

    print(
        generalization.round(4).to_string()
    )

    # 13. Identify the leading baseline
    best = validation_results.iloc[0]

    print("\n===== LEADING VALIDATION BASELINE =====")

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

    # 14. Save experiment results
    results_df.to_csv(
        REPORT_DIR / "baseline_results.csv",
        index=False
    )

    validation_results.to_csv(
        REPORT_DIR / "baseline_validation_results.csv",
        index=False
    )

    generalization.to_csv(
        REPORT_DIR / "baseline_generalization.csv"
    )

    print("\n===== REPORTS SAVED =====")

    print(REPORT_DIR / "baseline_results.csv")
    print(REPORT_DIR / "baseline_validation_results.csv")
    print(REPORT_DIR / "baseline_generalization.csv")

    print("\nBASELINE MODEL TRAINING COMPLETED")
    print("Test dataset was not used for modeling.")
    print("No final production model selected.")


if __name__ == "__main__":
    main()
