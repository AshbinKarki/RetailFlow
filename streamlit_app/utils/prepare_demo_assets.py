"""Prepare local deployment candidates for the RetailFlow demo."""

from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss,
)


# ============================================
# 1. PROJECT CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "ml"))

import importlib

batch_module = importlib.import_module("batch_inference")

load_bundle = batch_module.load_bundle
validate_input = batch_module.validate_input
calibrate_probabilities = batch_module.calibrate_probabilities


SOURCE_MODEL_DIR = (
    ROOT / "models" / "inference_bundle"
)

FEATURE_DATA = (
    ROOT / "data" / "ml"
    / "customer_features.parquet"
)

BUILD_DIR = (
    Path(os.environ["LOCALAPPDATA"])
    / "RetailFlow"
    / "streamlit-build"
)

MODEL_DIR = BUILD_DIR / "model"

DATA_DIR = BUILD_DIR / "data"


def checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=" * 65)
print("RETAILFLOW STREAMLIT ASSET PREPARATION")
print("=" * 65)


# ============================================
# 2. LOAD AND VERIFY THE FROZEN MODEL
# ============================================

model, config, manifest = load_bundle()

features = config["features"]

threshold = float(config["threshold"])

if checksum(FEATURE_DATA) != manifest["dataset_sha256"]:

    raise RuntimeError(
        "Historical feature dataset checksum mismatch."
    )

print("[PASS] Frozen model verified")
print("[PASS] Historical dataset integrity verified")

print("\nModel:", manifest["model_name"])

print("Version:", manifest["model_version"])

print("Features:", len(features))

print("Threshold:", threshold)


# ============================================
# 3. LOAD ONLY THE HELD-OUT TEST DATA
# ============================================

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
    ]
).reset_index(drop=True)

if len(test) != 2461:

    raise RuntimeError(
        f"Unexpected test dataset size: {len(test)}"
    )

labels = pd.to_numeric(
    test["purchased_next_30d"],
    errors="raise"
)

if labels.isna().any():

    raise RuntimeError("Missing test labels.")

if not labels.isin([0, 1]).all():

    raise RuntimeError("Invalid test labels.")

y_test = labels.to_numpy(dtype=int)

inference_input = test[
    ["customer_id", "snapshot_date"] + features
].copy()

inference_input = validate_input(
    inference_input,
    features
)

if (
    inference_input["snapshot_date"]
    .iloc[0].date().isoformat()
    != "2011-11-01"
):

    raise RuntimeError(
        "Unexpected held-out snapshot date."
    )

X_test = inference_input[features]

print("\n[PASS] Held-out test dataset loaded")

print("Test samples:", len(test))

print("Snapshot date: 2011-11-01")


# ============================================
# 4. GENERATE CALIBRATED PREDICTIONS
# ============================================

positive_index = int(
    np.flatnonzero(model.classes_ == 1)[0]
)

raw_probabilities = model.predict_proba(
    X_test
)[:, positive_index]

probabilities = calibrate_probabilities(
    raw_probabilities,
    config
)

if not np.isfinite(probabilities).all():

    raise RuntimeError(
        "Non-finite prediction probabilities."
    )

if not (
    (probabilities >= 0)
    & (probabilities <= 1)
).all():

    raise RuntimeError(
        "Prediction probabilities outside valid range."
    )

predictions = (
    probabilities >= threshold
).astype(int)

print("[PASS] Calibrated predictions generated")

print("[PASS] No model retraining performed")


# ============================================
# 5. COMPUTE HELD-OUT MODEL METRICS
# ============================================

metrics = {
    "model_name": manifest["model_name"],
    "model_version": manifest["model_version"],
    "dataset_split": "test",
    "snapshot_date": "2011-11-01",
    "test_customers": int(len(test)),
    "actual_purchasers": int(y_test.sum()),
    "roc_auc": float(
        roc_auc_score(y_test, probabilities)
    ),
    "average_precision": float(
        average_precision_score(
            y_test, probabilities
        )
    ),
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "precision": float(
        precision_score(
            y_test, predictions, zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_test, predictions, zero_division=0
        )
    ),
    "f1": float(
        f1_score(
            y_test, predictions, zero_division=0
        )
    ),
    "brier_score": float(
        brier_score_loss(
            y_test, probabilities
        )
    ),
    "log_loss": float(
        log_loss(y_test, probabilities)
    ),
    "classification_threshold": threshold,
    "model_retrained": False,
}

# Reconcile against previously recorded metrics.

if not math.isclose(
    metrics["roc_auc"],
    0.7016,
    abs_tol=0.0001
):

    raise RuntimeError(
        "ROC-AUC differs from previous evaluation."
    )

if not math.isclose(
    metrics["average_precision"],
    0.6742,
    abs_tol=0.0001
):

    raise RuntimeError(
        "Average precision differs from previous evaluation."
    )

print("[PASS] Held-out performance reconciled")

print(
    "ROC-AUC:",
    round(metrics["roc_auc"], 4)
)

print(
    "Average precision:",
    round(metrics["average_precision"], 4)
)


# ============================================
# 6. GENERATE CAMPAIGN SIMULATION DATA
# ============================================

ranked = pd.DataFrame({
    "customer_id": (
        inference_input["customer_id"]
        .astype("string")
        .to_numpy()
    ),
    "purchase_probability": probabilities,
    "actual_purchase": y_test,
})

ranked = ranked.sort_values(
    ["purchase_probability", "customer_id"],
    ascending=[False, True]
).reset_index(drop=True)

total_customers = len(ranked)

total_purchasers = int(y_test.sum())

if total_purchasers == 0:

    raise RuntimeError(
        "No actual purchasers in test dataset."
    )

campaign_results = []

for percentage in range(5, 101, 5):

    fraction = percentage / 100

    target_count = math.ceil(
        total_customers * fraction
    )

    selected = ranked.head(target_count)

    captured = int(
        selected["actual_purchase"].sum()
    )

    actual_capture_rate = (
        captured / total_purchasers
    )

    random_capture_rate = (
        target_count / total_customers
    )

    expected_random_purchasers = (
        total_purchasers * random_capture_rate
    )

    lift = (
        actual_capture_rate
        / random_capture_rate
    )

    campaign_results.append({
        "target_percentage": percentage,
        "customers_targeted": target_count,
        "actual_purchasers_captured": captured,
        "expected_random_purchasers": round(
            expected_random_purchasers, 6
        ),
        "model_capture_rate": round(
            actual_capture_rate, 6
        ),
        "random_capture_rate": round(
            random_capture_rate, 6
        ),
        "targeting_precision": round(
            captured / target_count, 6
        ),
        "lift": round(lift, 6),
    })


campaign = pd.DataFrame(
    campaign_results
)

top20 = campaign.loc[
    campaign["target_percentage"] == 20
].iloc[0]

print("\n===== TOP 20% TARGETING =====")

print(
    "Customers targeted:",
    int(top20["customers_targeted"])
)

print(
    "Purchasers captured:",
    int(top20["actual_purchasers_captured"])
)

print(
    "Capture rate:",
    f'{top20["model_capture_rate"]:.2%}'
)

print(
    "Targeting lift:",
    f'{top20["lift"]:.4f}x'
)

if int(
    top20["actual_purchasers_captured"]
) != 361:

    print(
        "[REVIEW] Targeting result differs from "
        "previous evaluation. Check ranking "
        "and tie-breaking rules before publication."
    )


# ============================================
# 7. VALIDATE AGGREGATE RESULTS
# ============================================

if len(campaign) != 20:

    raise RuntimeError(
        "Unexpected campaign scenario count."
    )

if not campaign[
    "model_capture_rate"
].is_monotonic_increasing:

    raise RuntimeError(
        "Invalid cumulative capture rate."
    )

if not math.isclose(
    campaign.iloc[-1]["model_capture_rate"],
    1.0
):

    raise RuntimeError(
        "100% targeting must capture all purchasers."
    )

if not math.isclose(
    campaign.iloc[-1]["lift"],
    1.0
):

    raise RuntimeError(
        "Lift at 100% targeting must equal one."
    )

print("[PASS] Campaign simulation validated")


# ============================================
# 8. CREATE PRIVATE BUILD DIRECTORIES
# ============================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================
# 9. COPY VERIFIED MODEL ARTIFACTS
# ============================================

for filename in [
    "model.joblib",
    "model_config.json",
    "manifest.json",
]:

    source = SOURCE_MODEL_DIR / filename

    destination = MODEL_DIR / filename

    shutil.copy2(
        source,
        destination
    )

    if checksum(source) != checksum(destination):

        raise RuntimeError(
            f"Copy integrity failure: {filename}"
        )

    print("[PASS] Copied:", filename)


# ============================================
# 10. EXPORT AGGREGATE EVALUATION DATA
# ============================================

campaign.to_csv(
    DATA_DIR / "campaign_targeting.csv",
    index=False
)

(
    DATA_DIR / "heldout_metrics.json"
).write_text(
    json.dumps(
        metrics,
        indent=4,
        allow_nan=False
    ),
    encoding="utf-8"
)

print("[PASS] Aggregate campaign data exported")

print("[PASS] Held-out model metrics exported")

print("[PASS] No customer-level records exported")


# ============================================
# 11. FINAL SUMMARY
# ============================================

print("\n" + "=" * 65)

print("STREAMLIT ML BUNDLE SUMMARY")

print("=" * 65)

for folder in [MODEL_DIR, DATA_DIR]:

    for path in sorted(folder.iterdir()):

        if path.is_file():

            print(
                path.name,
                "|",
                round(
                    path.stat().st_size
                    / (1024 ** 2), 4
                ),
                "MB"
            )

print("\nBuild location:", BUILD_DIR)

print("\nModel retrained: No")

print("Customer identifiers exported: No")

print("AWS services accessed: No")

print("Files uploaded to GitHub: No")

print("\nML DEPLOYMENT PREPARATION COMPLETED")
