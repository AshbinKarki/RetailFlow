
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)

from preprocessing import (
    FULL_FEATURES,
    load_split
)

from tune_models import (
    BASELINE_PARAMS,
    build_candidate,
    build_temporal_folds,
    verify_dataset_manifest
)


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml"
    / "customer_features.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

PLOT_DIR = REPORT_DIR / "plots"

TUNING_DIR = REPORT_DIR / "tuning"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Convert probabilities to log-odds
def probability_to_logit(probabilities):

    p = np.clip(
        np.asarray(probabilities),
        1e-6,
        1 - 1e-6
    )

    return np.log(
        p / (1 - p)
    ).reshape(-1, 1)


# 3. Generate temporal out-of-fold predictions
def generate_oof_predictions(
    family, params, X, y, folds
):

    probabilities = []
    targets = []

    for train_idx, val_idx in folds:

        model, features = build_candidate(
            family, params
        )

        model.fit(
            X.iloc[train_idx][features],
            y.iloc[train_idx]
        )

        fold_probabilities = model.predict_proba(
            X.iloc[val_idx][features]
        )[:, 1]

        probabilities.extend(fold_probabilities)

        targets.extend(
            y.iloc[val_idx].to_numpy()
        )

    return (
        np.asarray(probabilities),
        np.asarray(targets)
    )


# 4. Fit sigmoid probability calibration
def fit_calibrator(probabilities, targets):

    calibrator = LogisticRegression(
        solver="lbfgs",
        max_iter=2000
    )

    calibrator.fit(
        probability_to_logit(probabilities),
        targets
    )

    return calibrator


def calibrate_probabilities(
    calibrator, probabilities
):

    return calibrator.predict_proba(
        probability_to_logit(probabilities)
    )[:, 1]


# 5. Evaluate predictions
def calculate_metrics(y, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),

        "accuracy": accuracy_score(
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


# 6. Find the threshold maximizing F1
def find_best_threshold(y, probabilities):

    precision, recall, thresholds = (
        precision_recall_curve(
            y,
            probabilities
        )
    )

    # The final precision-recall point
    # has no corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    # Prefer the higher threshold if F1 ties.
    best_indices = np.flatnonzero(
        f1 == f1.max()
    )

    best_idx = best_indices[-1]

    return float(thresholds[best_idx])


# 7. Analyze top 20% customer targeting
def evaluate_top_k(y, probabilities, fraction=0.20):

    y = np.asarray(y)

    count = max(
        1,
        int(np.ceil(len(y) * fraction))
    )

    ordered = np.argsort(
        -probabilities,
        kind="stable"
    )

    selected = ordered[:count]

    captured = int(y[selected].sum())

    response_rate = captured / count

    population_rate = y.mean()

    return {
        "targeted_customers": count,

        "actual_purchasers_captured": captured,

        "targeted_response_rate": response_rate,

        "population_response_rate": population_rate,

        "lift": response_rate / population_rate,

        "purchaser_capture_rate": (
            captured / y.sum()
        )
    }


# 8. Save visualization
def save_plot(fig, filename):

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# 9. Main evaluation workflow
def main():

    verify_dataset_manifest()

    print("\n===== DETAILED MODEL EVALUATION =====")

    X_train, y_train = load_split(
        "train", FULL_FEATURES
    )

    X_val, y_val = load_split(
        "validation", FULL_FEATURES
    )

    metadata = pd.read_parquet(
        DATA_PATH,
        columns=[
            "dataset_split",
            "snapshot_date",
            "label_window_end"
        ]
    )

    metadata = metadata.loc[
        metadata["dataset_split"] == "train"
    ].copy()

    if not X_train.index.equals(metadata.index):

        raise ValueError(
            "Metadata alignment failed"
        )

    if not X_train.index.equals(y_train.index):

        raise ValueError(
            "Training target alignment failed"
        )

    if not X_val.index.equals(y_val.index):

        raise ValueError(
            "Validation target alignment failed"
        )

    folds = build_temporal_folds(metadata)

    optimized = json.loads(
        (
            TUNING_DIR / "best_hyperparameters.json"
        ).read_text(encoding="utf-8")
    )

    # 10. Define six candidate configurations
    candidates = {}

    for family in BASELINE_PARAMS:

        candidates[f"original_{family}"] = {
            "family": family,
            "params": BASELINE_PARAMS[family]
        }

        candidates[f"optimized_{family}"] = {
            "family": family,
            "params": optimized[family]["best_params"]
        }

    results = []
    predictions = {}
    calibration_details = {}
    targeting_results = []

    # 11. Train and calibrate candidates
    for name, config in candidates.items():

        print(f"\n--- {name.upper()} ---")

        family = config["family"]
        params = config["params"]

        # Generate predictions from temporal folds
        oof_probs, oof_targets = (
            generate_oof_predictions(
                family,
                params,
                X_train,
                y_train,
                folds
            )
        )

        # Fit calibration using training-period
        # out-of-fold predictions only.
        calibrator = fit_calibrator(
            oof_probs,
            oof_targets
        )

        # Refit the base model on full training data
        model, features = build_candidate(
            family,
            params
        )

        model.fit(
            X_train[features],
            y_train
        )

        raw_probs = model.predict_proba(
            X_val[features]
        )[:, 1]

        calibrated_probs = calibrate_probabilities(
            calibrator,
            raw_probs
        )

        slope = float(
            calibrator.coef_[0, 0]
        )

        intercept = float(
            calibrator.intercept_[0]
        )

        calibration_details[name] = {
            "slope": slope,
            "intercept": intercept,
            "oof_samples": len(oof_targets)
        }

        predictions[name] = {
            "raw": raw_probs,
            "calibrated": calibrated_probs
        }

        for probability_type, probs in [
            ("raw", raw_probs),
            ("calibrated", calibrated_probs)
        ]:

            metrics = calculate_metrics(
                y_val,
                probs
            )

            results.append({
                "model": name,
                "probability_type": probability_type,
                "feature_count": len(features),
                **metrics
            })

        targeting_results.append({
            "model": name,
            **evaluate_top_k(y_val, raw_probs)
        })

        print("OOF samples:", len(oof_targets))
        print("Calibration slope:", round(slope, 4))
        print("[PASS] Evaluation completed")

    # 12. Compare probability quality
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "detailed_validation_metrics.csv",
        index=False
    )

    display_columns = [
        "model",
        "probability_type",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "log_loss",
        "brier_score"
    ]

    print("\n===== RAW VS CALIBRATED PROBABILITIES =====")

    print(
        results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # 13. Rank candidates using raw AP
    raw_results = results_df.loc[
        results_df["probability_type"] == "raw"
    ].sort_values(
        ["average_precision", "roc_auc"],
        ascending=False
    )

    leader = raw_results.iloc[0]["model"]

    print("\n===== LEADING CANDIDATE =====")

    print("Model:", leader)

    # Choose probability variant using validation
    # log loss, provided calibration preserves ranking.
    leader_results = results_df.loc[
        results_df["model"] == leader
    ].copy()

    if calibration_details[leader]["slope"] <= 0:

        selected_type = "raw"

    else:

        selected_type = (
            leader_results.sort_values("log_loss")
            .iloc[0]["probability_type"]
        )

    selected_probs = predictions[
        leader
    ][selected_type]

    print("Probability type:", selected_type)

    # 14. Compare classification thresholds
    best_threshold = find_best_threshold(
        y_val,
        selected_probs
    )

    threshold_values = sorted(
        set([
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
            best_threshold
        ])
    )

    threshold_results = pd.DataFrame([
        calculate_metrics(
            y_val,
            selected_probs,
            threshold=t
        )
        for t in threshold_values
    ])

    threshold_results.to_csv(
        REPORT_DIR / "threshold_analysis.csv",
        index=False
    )

    print("\n===== THRESHOLD ANALYSIS =====")

    print(
        threshold_results[[
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "true_positives",
            "false_positives",
            "false_negatives",
            "predicted_positive_rate"
        ]].round(4).to_string(index=False)
    )

    print("\n===== BEST VALIDATION F1 THRESHOLD =====")

    print(
        "Threshold:",
        round(best_threshold, 6)
    )

    best_metrics = calculate_metrics(
        y_val,
        selected_probs,
        best_threshold
    )

    print(
        pd.Series(best_metrics)
        .round(4)
        .to_string()
    )

    # 15. Customer targeting comparison
    targeting_df = pd.DataFrame(
        targeting_results
    ).sort_values(
        "lift",
        ascending=False
    )

    targeting_df.to_csv(
        REPORT_DIR / "customer_targeting.csv",
        index=False
    )

    print("\n===== TOP 20% CUSTOMER TARGETING =====")

    print(
        targeting_df.round(4)
        .to_string(index=False)
    )

    # 16. ROC curve
    fig, ax = plt.subplots(figsize=(10, 7))

    for name, variants in predictions.items():

        probs = variants["raw"]

        fpr, tpr, _ = roc_curve(y_val, probs)

        auc = roc_auc_score(y_val, probs)

        ax.plot(
            fpr, tpr,
            label=f"{name}: {auc:.3f}"
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        label="Random ranking"
    )

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("RetailFlow - ROC Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    save_plot(fig, "roc_curves.png")

    # 17. Precision-recall curves
    fig, ax = plt.subplots(figsize=(10, 7))

    for name, variants in predictions.items():

        probs = variants["raw"]

        precision, recall, _ = (
            precision_recall_curve(y_val, probs)
        )

        ap = average_precision_score(
            y_val, probs
        )

        ax.plot(
            recall,
            precision,
            label=f"{name}: AP={ap:.3f}"
        )

    ax.axhline(
        y_val.mean(),
        linestyle="--",
        color="gray",
        label="Positive-class prevalence"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("RetailFlow - Precision-Recall Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    save_plot(fig, "precision_recall_curves.png")

    # 18. Calibration curves for leading candidate
    fig, ax = plt.subplots(figsize=(8, 7))

    for probability_type, probs in (
        predictions[leader].items()
    ):

        actual, predicted = calibration_curve(
            y_val,
            probs,
            n_bins=10,
            strategy="quantile"
        )

        ax.plot(
            predicted,
            actual,
            marker="o",
            label=probability_type
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration"
    )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed purchase rate")
    ax.set_title(f"Calibration - {leader}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.2)

    save_plot(fig, "calibration_curve.png")

    # 19. Threshold performance curves
    plot_thresholds = np.linspace(
        0.01, 0.99, 99
    )

    plot_metrics = pd.DataFrame([
        calculate_metrics(
            y_val,
            selected_probs,
            threshold=t
        )
        for t in plot_thresholds
    ])

    fig, ax = plt.subplots(figsize=(10, 6))

    for metric in ["precision", "recall", "f1"]:

        ax.plot(
            plot_metrics["threshold"],
            plot_metrics[metric],
            label=metric
        )

    ax.axvline(
        best_threshold,
        linestyle="--",
        color="gray",
        label=f"Best F1: {best_threshold:.3f}"
    )

    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 1)
    ax.set_title("RetailFlow - Threshold Optimization")
    ax.legend()
    ax.grid(alpha=0.2)

    save_plot(fig, "threshold_optimization.png")

    # 20. Save provisional model configuration
    provisional = {
        "model_name": leader,

        "family": candidates[leader]["family"],

        "params": candidates[leader]["params"],

        "probability_type": selected_type,

        "calibration": calibration_details[leader],

        "threshold": best_threshold,

        "selection_metric": "average_precision",

        "threshold_objective": "validation_f1",

        "status": "PROVISIONAL",

        "test_evaluated": False
    }

    config_path = (
        REPORT_DIR / "provisional_model_config.json"
    )

    config_path.write_text(
        json.dumps(provisional, indent=4),
        encoding="utf-8"
    )

    print("\n===== REPORTS SAVED =====")

    print("Evaluation reports:", REPORT_DIR)
    print("Evaluation plots:", PLOT_DIR)
    print("Provisional configuration:", config_path)

    print("\nDETAILED MODEL EVALUATION COMPLETED")

    print("November test data excluded from evaluation.")

    print("Final model selection pending.")


if __name__ == "__main__":
    main()
