"""Quality gates for the RetailFlow October 2011 historical inference replay."""
import argparse
import json
import math
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from batch_inference import (
    BUNDLE_MANIFEST, BUNDLE_MODEL, BUNDLE_CONFIG, checksum, read_json,
    load_bundle, validate_input, calibrate_probabilities,
)

SNAPSHOT = "2011-10-01"
EXPECTED_ROWS = 2151
EXPECTED_MODEL_HASH = "3b54d97f128cf30ce4ce741a766da16da644b0507306e0a848d2b032c9611ae4"
KEYS = ["customer_id", "snapshot_date"]
PREDICTION_COLUMNS = KEYS + [
    "raw_probability", "purchase_probability", "predicted_purchase",
    "classification_threshold", "priority_rank", "top_20_percent",
    "model_name", "model_version", "model_sha256", "scored_at_utc",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_metadata():
    m, c = read_json(BUNDLE_MANIFEST), read_json(BUNDLE_CONFIG)
    require(m["model_version"] == "1.0.0", "Unexpected model version")
    require(m["model_sha256"] == EXPECTED_MODEL_HASH == c["model_sha256"] == checksum(BUNDLE_MODEL),
            "Unexpected frozen model identity")
    require(checksum(BUNDLE_CONFIG) == m["config_sha256"], "Configuration checksum mismatch")
    require(c["status"] == "FROZEN" and c["features"] == m["features"], "Invalid frozen config")
    require(m["model_retrained"] is False, "Unexpected retrained model")
    return m, c


def preflight():
    import boto3
    frozen_metadata()
    load_bundle(allow_python_patch_mismatch=True)
    identity = boto3.Session(profile_name="retailflow-analytics", region_name="us-east-2").client("sts").get_caller_identity()
    require(":assumed-role/RetailFlowAnalyticsRole/" in identity["Arn"], "Unexpected analytics role")
    print("[PASS] Frozen model, dependencies and analytics role verified")


def normalize_features(frame, features):
    # Preserve the original Arrow decimal/integer values for exact comparison.
    require(frame.columns.is_unique, "Duplicate feature columns")
    validate_input(frame, features)
    frame = frame.copy()
    frame["customer_id"] = frame["customer_id"].astype("string")
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="raise")
    require(len(frame) == EXPECTED_ROWS, "Unexpected historical customer count")
    require(frame["snapshot_date"].eq(pd.Timestamp(SNAPSHOT)).all(), "Wrong snapshot date")
    return frame.sort_values(KEYS).reset_index(drop=True)[KEYS + features]


def check_features(input_path, reference_path):
    _, c = frozen_metadata()
    a = normalize_features(pd.read_parquet(input_path), c["features"])
    b = normalize_features(pd.read_parquet(reference_path), c["features"])
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
    print(f"[PASS] All {len(a) * len(c['features']):,} reference feature values match")
    return a


def check_prediction_frame(pred, features, m, c):
    require(pred.columns.is_unique and set(pred.columns) == set(PREDICTION_COLUMNS), "Unexpected prediction schema")
    require(len(pred) == len(features) == EXPECTED_ROWS, "Prediction row count mismatch")
    require(not pred.isna().any().any(), "Missing prediction values")
    pred = pred.copy()
    pred["customer_id"] = pred["customer_id"].astype("string")
    pred["snapshot_date"] = pd.to_datetime(pred["snapshot_date"], errors="raise")
    require(not pred.duplicated(KEYS).any(), "Duplicate prediction keys")
    pd.testing.assert_frame_equal(pred[KEYS].sort_values(KEYS).reset_index(drop=True),
                                  features[KEYS].sort_values(KEYS).reset_index(drop=True), check_dtype=False)
    for col in ("raw_probability", "purchase_probability"):
        p = pred[col].to_numpy(dtype=float)
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), f"Invalid {col}")
    raw = pred["raw_probability"].to_numpy(dtype=float)
    calibrated = pred["purchase_probability"].to_numpy(dtype=float)
    np.testing.assert_allclose(calibrated, calibrate_probabilities(raw, c), rtol=0, atol=1e-12)
    threshold = float(c["threshold"])
    require(pred["classification_threshold"].eq(threshold).all(), "Threshold mismatch")
    np.testing.assert_array_equal(pred["predicted_purchase"].to_numpy(), (calibrated >= threshold).astype(int))
    ordered = pred.sort_values(["purchase_probability", "customer_id"], ascending=[False, True]).reset_index(drop=True)
    np.testing.assert_array_equal(ordered["priority_rank"].to_numpy(), np.arange(1, len(pred) + 1))
    n_top = math.ceil(len(pred) * float(c["targeting_fraction"]))
    require(pd.api.types.is_bool_dtype(pred["top_20_percent"]), "Targeting flag is not boolean")
    np.testing.assert_array_equal(ordered["top_20_percent"].to_numpy(), np.arange(1, len(pred) + 1) <= n_top)
    for column, expected in [("model_name", c["model_name"]), ("model_version", m["model_version"]), ("model_sha256", m["model_sha256"])]:
        require(pred[column].eq(expected).all(), f"{column} mismatch")
    timestamps = pd.to_datetime(pred["scored_at_utc"], utc=True, errors="raise", format="ISO8601")
    require(timestamps.nunique() == 1, "Expected a single batch scoring timestamp")
    positives = int(pred["predicted_purchase"].sum())
    require(positives == 1194 and n_top == 431, "Historical classification or targeting count differs")
    return {"customers_scored": len(pred), "predicted_purchasers": positives,
            "predicted_non_purchasers": len(pred) - positives, "top_ranked_customers": n_top,
            "mean_purchase_probability": float(calibrated.mean()), "threshold": threshold}


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".report-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def check_predictions(input_path, reference_path, prediction_path, report_path):
    m, c = frozen_metadata()
    features = check_features(input_path, reference_path)
    pred = pd.read_csv(prediction_path, dtype={"customer_id": "string", "model_version": "string"}, float_precision="round_trip")
    metrics = check_prediction_frame(pred, features, m, c)
    # Independently recompute the raw model scores in key order to check row-level
    # prediction identity, not just counts or aggregate metrics.
    model, _, _ = load_bundle(allow_python_patch_mismatch=True)
    validated = validate_input(features, c["features"])
    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
    expected = model.predict_proba(validated[c["features"]])[:, positive_index]
    sorted_pred = pred.assign(snapshot_date=pd.to_datetime(pred["snapshot_date"])).sort_values(KEYS)
    observed = sorted_pred["raw_probability"].to_numpy()
    np.testing.assert_allclose(expected, observed, rtol=0, atol=1e-12)
    report = {"status": "PASS", "snapshot_date": SNAPSHOT, **metrics,
              "feature_count": len(c["features"]), "reference_feature_values_matched": len(features) * len(c["features"]),
              "model_name": c["model_name"], "model_version": m["model_version"], "model_sha256": m["model_sha256"],
              "config_sha256": m["config_sha256"], "input_sha256": checksum(input_path), "predictions_sha256": checksum(prediction_path),
              "python_packaged": m["python_version"], "python_runtime": platform.python_version(),
              "raw_probability_max_difference": float(np.max(np.abs(expected - observed))),
              "target_labels_used": False, "model_retrained": False}
    atomic_json(report_path, report)
    print("[PASS] Prediction identity, calibration, classification, ranking and targeting verified")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("preflight")
    for name in ("features", "predictions"):
        p = sub.add_parser(name)
        p.add_argument("--input", required=True, type=Path)
        p.add_argument("--reference", required=True, type=Path)
        if name == "predictions":
            p.add_argument("--predictions", required=True, type=Path)
            p.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
    elif args.action == "features":
        check_features(args.input, args.reference)
    else:
        check_predictions(args.input, args.reference, args.predictions, args.report)


if __name__ == "__main__":
    main()
