
from pathlib import Path
import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit

from preprocessing import FULL_FEATURES, load_split

from tune_models import (
    build_candidate,
    verify_dataset_manifest
)

from evaluate_models import (
    calculate_metrics,
    evaluate_top_k,
    probability_to_logit
)


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml"
    / "customer_features.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

MODEL_DIR = PROJECT_ROOT / "models" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

PROVISIONAL_PATH = (
    REPORT_DIR / "provisional_model_config.json"
)

FROZEN_CONFIG_PATH = (
    REPORT_DIR / "final_model_config.json"
)

MODEL_PATH = (
    MODEL_DIR / "frozen_random_forest.joblib"
)

TEST_REPORT_PATH = (
    REPORT_DIR / "final_test_metrics.csv"
)


# 2. Calculate file checksum
def calculate_checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# 3. Apply frozen probability calibration
def predict_calibrated(model, X, calibration):

    raw_probabilities = model.predict_proba(X)[:, 1]

    logits = probability_to_logit(
        raw_probabilities
    ).ravel()

    slope = calibration["slope"]
    intercept = calibration["intercept"]

    return expit(
        slope * logits + intercept
    )


# 4. Freeze the selected model
def freeze_model():

    verify_dataset_manifest()

    if FROZEN_CONFIG_PATH.exists():

        raise RuntimeError(
            "A frozen model configuration already exists."
        )

    config = json.loads(
        PROVISIONAL_PATH.read_text(
            encoding="utf-8"
        )
    )

    if config["model_name"] != "optimized_random_forest":

        raise ValueError(
            "Unexpected selected model."
        )

    if config["probability_type"] != "calibrated":

        raise ValueError(
            "Expected calibrated probabilities."
        )

    if config["calibration"]["slope"] <= 0:

        raise ValueError(
            "Invalid calibration slope."
        )

    threshold = float(config["threshold"])

    if not 0 < threshold < 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    print("\n===== FREEZING FINAL MODEL =====")

    # Load training and validation only
    X_train, y_train = load_split(
        "train", FULL_FEATURES
    )

    X_val, y_val = load_split(
        "validation", FULL_FEATURES
    )

    # Reconstruct selected model
    model, features = build_candidate(
        config["family"],
        config["params"]
    )

    # Train exclusively on original training data
    model.fit(
        X_train[features],
        y_train
    )

    # Reuse the previously learned calibration
    # coefficients without fitting them again.
    probabilities = predict_calibrated(
        model,
        X_val[features],
        config["calibration"]
    )

    metrics = calculate_metrics(
        y_val,
        probabilities,
        threshold=threshold
    )

    # 5. Reproduce previous validation results
    previous = pd.read_csv(
        REPORT_DIR / "detailed_validation_metrics.csv"
    )

    previous = previous.loc[
        (
            previous["model"]
            == config["model_name"]
        )
        &
        (
            previous["probability_type"]
            == config["probability_type"]
        )
    ]

    if len(previous) != 1:

        raise RuntimeError(
            "Expected one matching validation result."
        )

    previous = previous.iloc[0]

    for metric in [
        "average_precision",
        "roc_auc",
        "log_loss",
        "brier_score"
    ]:

        if not np.isclose(
            metrics[metric],
            previous[metric],
            atol=1e-5,
            rtol=0
        ):

            raise RuntimeError(
                f"Validation reproduction failed: {metric}"
            )

    print("[PASS] Validation probability metrics reproduced")

    # Verify previously selected threshold results
    threshold_report = pd.read_csv(
        REPORT_DIR / "threshold_analysis.csv"
    )

    matching_rows = threshold_report.loc[
        np.isclose(
            threshold_report["threshold"],
            threshold,
            atol=1e-10,
            rtol=0
        )
    ]

    if len(matching_rows) != 1:

        raise RuntimeError(
            "Frozen threshold not found in validation report."
        )

    previous_threshold = matching_rows.iloc[0]

    # Allow tiny differences caused by floating-point
    # calculations at the exact decision boundary.
    for metric in [
        "true_positives",
        "false_positives",
        "true_negatives",
        "false_negatives"
    ]:

        difference = abs(
            metrics[metric]
            - previous_threshold[metric]
        )

        if difference > 2:

            raise RuntimeError(
                f"Threshold reproduction failed: {metric}"
            )

        if difference > 0:

            print(
                f"[WARNING] Boundary difference: "
                f"{metric} = {difference}"
            )

    # 6. Save fitted evaluation artifact
    joblib.dump(
        model,
        MODEL_PATH
    )

    # 7. Freeze configuration
    frozen = {
        "model_name": config["model_name"],

        "family": config["family"],

        "params": config["params"],

        "features": features,

        "feature_count": len(features),

        "probability_type": "calibrated",

        "calibration": config["calibration"],

        "threshold": threshold,

        "threshold_objective": "validation_f1",

        "selection_metric": "average_precision",

        "targeting_fraction": 0.20,

        "training_samples": len(X_train),

        "training_positive_rate": float(
            y_train.mean()
        ),

        "training_period": "2011-03 to 2011-09",

        "validation_period": "2011-10",

        "test_period": "2011-11",

        "validation_average_precision": float(
            metrics["average_precision"]
        ),

        "validation_roc_auc": float(
            metrics["roc_auc"]
        ),

        "validation_f1": float(
            metrics["f1"]
        ),

        "dataset_sha256": calculate_checksum(
            DATA_PATH
        ),

        "model_sha256": calculate_checksum(
            MODEL_PATH
        ),

        "frozen_at_utc": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "status": "FROZEN"
    }

    FROZEN_CONFIG_PATH.write_text(
        json.dumps(frozen, indent=4),
        encoding="utf-8"
    )

    print("\n===== FROZEN CONFIGURATION =====")

    print("Model:", frozen["model_name"])
    print("Features:", len(features))
    print("Threshold:", threshold)

    print(
        "Validation AP:",
        round(metrics["average_precision"], 4)
    )

    print(
        "Validation F1:",
        round(metrics["f1"], 4)
    )

    print("\n===== ARTIFACTS SAVED =====")

    print(MODEL_PATH)
    print(FROZEN_CONFIG_PATH)

    print("\nMODEL CONFIGURATION FROZEN")
    print("Test predictions have not been generated.")


# 8. Evaluate the frozen model
def evaluate_test():

    verify_dataset_manifest()

    if not FROZEN_CONFIG_PATH.exists():

        raise RuntimeError(
            "Freeze the model before test evaluation."
        )

    if TEST_REPORT_PATH.exists():

        raise RuntimeError(
            "Final test metrics already exist. "
            "Review the saved report."
        )

    config = json.loads(
        FROZEN_CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    if config["status"] != "FROZEN":

        raise RuntimeError(
            "Model configuration is not frozen."
        )

    # Verify that neither the dataset nor model
    # artifact changed after freezing.
    if calculate_checksum(DATA_PATH) != config["dataset_sha256"]:

        raise RuntimeError(
            "Dataset checksum mismatch."
        )

    if calculate_checksum(MODEL_PATH) != config["model_sha256"]:

        raise RuntimeError(
            "Frozen model checksum mismatch."
        )

    print("[PASS] Frozen artifacts verified")

    # Load our trusted, locally generated model
    model = joblib.load(MODEL_PATH)

    features = config["features"]
    threshold = config["threshold"]

    # First model evaluation on the test split
    X_test, y_test = load_split(
        "test", features
    )

    if len(X_test) != 2461:

        raise ValueError(
            "Unexpected test dataset size."
        )

    probabilities = predict_calibrated(
        model,
        X_test,
        config["calibration"]
    )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid predicted probabilities."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise ValueError(
            "Probabilities outside valid range."
        )

    print("\n===== FINAL TEST EVALUATION =====")

    print("Model:", config["model_name"])
    print("Test samples:", len(X_test))
    print("Frozen threshold:", threshold)

    print(
        "Test positive rate:",
        round(y_test.mean(), 4)
    )

    # 9. Final model performance
    metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold=threshold
    )

    print("\n===== FINAL TEST METRICS =====")

    print(
        pd.Series(metrics)
        .round(4)
        .to_string()
    )

    # 10. Dummy baseline comparison
    # Constant probabilities come from the
    # original training prevalence, not test.
    dummy_probabilities = np.full(
        len(y_test),
        config["training_positive_rate"]
    )

    dummy_metrics = calculate_metrics(
        y_test,
        dummy_probabilities,
        threshold=0.5
    )

    comparison = pd.DataFrame([
        {
            "model": "dummy_prior",
            **dummy_metrics
        },
        {
            "model": config["model_name"],
            **metrics
        }
    ])

    print("\n===== TEST BASELINE COMPARISON =====")

    print(
        comparison[[
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
            "log_loss",
            "brier_score"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # 11. Top-20% targeting performance
    targeting = evaluate_top_k(
        y_test,
        probabilities,
        fraction=config["targeting_fraction"]
    )

    print("\n===== TEST CUSTOMER TARGETING =====")

    print(
        pd.Series(targeting)
        .round(4)
        .to_string()
    )

    # 12. Compare validation and test
    generalization = pd.DataFrame({

        "metric": [
            "average_precision",
            "roc_auc",
            "f1"
        ],

        "validation": [
            config["validation_average_precision"],
            config["validation_roc_auc"],
            config["validation_f1"]
        ],

        "test": [
            metrics["average_precision"],
            metrics["roc_auc"],
            metrics["f1"]
        ]
    })

    generalization["difference"] = (
        generalization["test"]
        - generalization["validation"]
    )

    print("\n===== VALIDATION VS TEST =====")

    print(
        generalization
        .round(4)
        .to_string(index=False)
    )

    # 13. Save final reports
    comparison.to_csv(
        REPORT_DIR / "final_test_comparison.csv",
        index=False
    )

    pd.DataFrame([targeting]).to_csv(
        REPORT_DIR / "final_test_targeting.csv",
        index=False
    )

    generalization.to_csv(
        REPORT_DIR / "validation_test_comparison.csv",
        index=False
    )

    pd.DataFrame([{
        "model": config["model_name"],
        **metrics
    }]).to_csv(
        TEST_REPORT_PATH,
        index=False
    )

    print("\n===== FINAL REPORTS SAVED =====")

    print(REPORT_DIR / "final_test_metrics.csv")
    print(REPORT_DIR / "final_test_comparison.csv")
    print(REPORT_DIR / "final_test_targeting.csv")
    print(REPORT_DIR / "validation_test_comparison.csv")

    print("\nFINAL TEST EVALUATION COMPLETED")

    print("No hyperparameters were modified.")
    print("No threshold optimization on test data.")
    print("No calibration fitting on test data.")


# 14. Command-line interface
def main():

    parser = argparse.ArgumentParser(
        description="RetailFlow final model evaluation"
    )

    parser.add_argument(
        "action",
        choices=["freeze", "test"]
    )

    args = parser.parse_args()

    if args.action == "freeze":

        freeze_model()

    elif args.action == "test":

        evaluate_test()


if __name__ == "__main__":
    main()
