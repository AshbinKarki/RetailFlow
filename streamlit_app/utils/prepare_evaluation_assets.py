
"""Prepare aggregate held-out model evaluation assets."""

from pathlib import Path
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "ml"))

inference = importlib.import_module(
    "batch_inference"
)

BUILD_DIR = (
    Path(os.environ["LOCALAPPDATA"])
    / "RetailFlow"
    / "streamlit-build"
)

DATA_DIR = BUILD_DIR / "data"

FEATURE_DATA = (
    ROOT / "data" / "ml"
    / "customer_features.parquet"
)

print("=" * 65)
print("RETAILFLOW MODEL EVALUATION PREPARATION")
print("=" * 65)


# ==========================================
# 2. LOAD THE ORIGINAL FROZEN MODEL
# ==========================================

model, config, manifest = (
    inference.load_bundle()
)

features = config["features"]

threshold = float(config["threshold"])

if (
    inference.checksum(FEATURE_DATA)
    != manifest["dataset_sha256"]
):

    raise RuntimeError(
        "Feature dataset checksum mismatch."
    )

for filename in [
    "model.joblib",
    "model_config.json",
    "manifest.json",
]:

    original = (
        ROOT / "models"
        / "inference_bundle"
        / filename
    )

    candidate = (
        BUILD_DIR / "model" / filename
    )

    if (
        inference.checksum(original)
        != inference.checksum(candidate)
    ):

        raise RuntimeError(
            f"Deployment bundle mismatch: {filename}"
        )

print("[PASS] Deployment model identity verified")


# ==========================================
# 3. LOAD HELD-OUT TEST CUSTOMERS
# ==========================================

columns = [
    "customer_id",
    "snapshot_date",
    "purchased_next_30d",
] + features

test = pd.read_parquet(
    FEATURE_DATA,
    columns=columns,
    filters=[
        ("dataset_split", "==", "test")
    ],
).reset_index(drop=True)

if len(test) != 2461:

    raise RuntimeError(
        "Unexpected test dataset size."
    )

labels = test["purchased_next_30d"]

if not labels.isin([0, 1]).all():

    raise RuntimeError(
        "Invalid held-out labels."
    )

y = labels.to_numpy(dtype=int)

validated = inference.validate_input(
    test[
        ["customer_id", "snapshot_date"]
        + features
    ],
    features,
)

if (
    validated["snapshot_date"]
    .iloc[0].date().isoformat()
    != "2011-11-01"
):

    raise RuntimeError(
        "Unexpected test snapshot."
    )

X = validated[features]

positive_index = int(
    np.flatnonzero(model.classes_ == 1)[0]
)

raw = model.predict_proba(X)[
    :, positive_index
]

calibrated = (
    inference.calibrate_probabilities(
        raw,
        config,
    )
)

for probabilities in [raw, calibrated]:

    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Non-finite probabilities."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise RuntimeError(
            "Probabilities outside valid range."
        )

predictions = (
    calibrated >= threshold
).astype(int)

print("[PASS] Held-out predictions generated")


# ==========================================
# 4. EXACT MODEL PERFORMANCE METRICS
# ==========================================

metrics = {
    "roc_auc": float(
        roc_auc_score(y, calibrated)
    ),
    "average_precision": float(
        average_precision_score(y, calibrated)
    ),
    "accuracy": float(
        accuracy_score(y, predictions)
    ),
    "precision": float(
        precision_score(
            y, predictions, zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y, predictions, zero_division=0
        )
    ),
    "f1": float(
        f1_score(
            y, predictions, zero_division=0
        )
    ),
    "brier_score": float(
        brier_score_loss(y, calibrated)
    ),
    "log_loss": float(
        log_loss(y, calibrated)
    ),
}

reference = json.loads(
    (DATA_DIR / "heldout_metrics.json")
    .read_text(encoding="utf-8")
)

for name, value in metrics.items():

    if not np.isclose(
        value,
        reference[name],
        atol=1e-8,
        rtol=0,
    ):

        raise RuntimeError(
            f"Evaluation metric mismatch: {name}"
        )

print("[PASS] All eight metrics reconciled")


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    y,
    predictions,
    labels=[0, 1],
)

tn, fp, fn, tp = [
    int(value)
    for value in matrix.ravel()
]

if tn + fp + fn + tp != len(y):

    raise RuntimeError(
        "Confusion matrix reconciliation failed."
    )

confusion = {
    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn,
    "true_positive": tp,
}

print("[PASS] Confusion matrix validated")

print("\n===== CONFUSION MATRIX =====")

print(matrix)


# ==========================================
# 6. AGGREGATE ROC AND PR CURVE POINTS
# ==========================================

# Fixed probability thresholds avoid exporting
# individual customer prediction scores.
# Exact AUC and AP are calculated separately.

threshold_grid = np.concatenate(
    [
        [1.01],
        np.linspace(1, 0, 51),
    ]
)

curve_points = []

positive_total = int(y.sum())

negative_total = int(
    len(y) - positive_total
)

for cut in threshold_grid:

    selected = calibrated >= cut

    true_positive = int(
        ((y == 1) & selected).sum()
    )

    false_positive = int(
        ((y == 0) & selected).sum()
    )

    recall = (
        true_positive / positive_total
    )

    fpr = (
        false_positive / negative_total
    )

    selected_count = (
        true_positive + false_positive
    )

    precision = (
        true_positive / selected_count
        if selected_count
        else 1.0
    )

    curve_points.append({
        "false_positive_rate": fpr,
        "true_positive_rate": recall,
        "recall": recall,
        "precision": precision,
    })

print("[PASS] Aggregate curve points generated")


# ==========================================
# 7. CALIBRATION RELIABILITY DIAGRAM
# ==========================================

def calibration_bins(probabilities):

    bin_indices = np.minimum(
        (probabilities * 10).astype(int),
        9,
    )

    results = []

    for index in range(10):

        mask = bin_indices == index

        count = int(mask.sum())

        # Avoid publishing very small
        # calibration groups.

        if count < 20:
            continue

        results.append({
            "bin": index,
            "count": count,
            "mean_probability": float(
                probabilities[mask].mean()
            ),
            "observed_purchase_rate": float(
                y[mask].mean()
            ),
        })

    return results


calibration = {
    "raw": calibration_bins(raw),
    "calibrated": calibration_bins(
        calibrated
    ),
}

comparison = []

for name, probabilities in [
    ("Raw Random Forest", raw),
    ("Calibrated Random Forest", calibrated),
]:

    comparison.append({
        "model": name,
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y, probabilities
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y, probabilities
            )
        ),
        "log_loss": float(
            log_loss(y, probabilities)
        ),
    })

print("[PASS] Calibration analysis prepared")

print("\n===== PROBABILITY COMPARISON =====")

print(
    pd.DataFrame(comparison)
    .to_string(index=False)
)


# ==========================================
# 8. HISTORICAL ALGORITHM COMPARISON
# ==========================================

report_path = (
    ROOT / "reports" / "ml"
    / "final_test_comparison.csv"
)

historical_comparison = []

if report_path.is_file():

    report = pd.read_csv(report_path)

    report.columns = [
        str(column).strip().lower()
        .replace(" ", "_")
        for column in report.columns
    ]

    print("\nOriginal comparison columns:")

    print(report.columns.tolist())

    model_column = next(
        (
            column
            for column in [
                "model",
                "model_name",
                "algorithm",
            ]
            if column in report.columns
        ),
        None,
    )

    allowed_metrics = [
        column
        for column in [
            "roc_auc",
            "average_precision",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "brier_score",
            "log_loss",
        ]
        if column in report.columns
    ]

    if model_column and allowed_metrics:

        for _, row in report.iterrows():

            record = {
                "model": str(row[model_column])
            }

            for column in allowed_metrics:

                value = pd.to_numeric(
                    row[column],
                    errors="coerce",
                )

                if pd.notna(value) and np.isfinite(value):

                    record[column] = float(value)

            historical_comparison.append(
                record
            )

        print(
            "[PASS] Historical comparison prepared"
        )

    else:

        print(
            "[REVIEW] Historical comparison "
            "schema requires inspection."
        )


# ==========================================
# 9. EXPORT AGGREGATE RESULTS ONLY
# ==========================================

output = {
    "model_name": manifest["model_name"],
    "model_version": manifest["model_version"],
    "snapshot_date": "2011-11-01",
    "test_customers": int(len(y)),
    "positive_customers": positive_total,
    "prevalence": float(y.mean()),
    "threshold": threshold,
    "metrics": metrics,
    "confusion_matrix": confusion,
    "curve_points": curve_points,
    "calibration": calibration,
    "probability_comparison": comparison,
    "historical_comparison": historical_comparison,
    "model_retrained": False,
}

destination = (
    DATA_DIR / "model_evaluation.json"
)

destination.write_text(
    json.dumps(
        output,
        indent=2,
        allow_nan=False,
    ),
    encoding="utf-8",
)

print("\n[PASS] Evaluation assets exported")

print("Saved:", destination)

print(
    "Size (KB):",
    round(destination.stat().st_size / 1024, 2),
)

print("Customer-level predictions exported: No")
print("Model retrained: No")
print("AWS services accessed: No")

print("\nMODEL EVALUATION PREPARATION COMPLETED")
