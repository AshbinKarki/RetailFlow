
from pathlib import Path
from importlib.metadata import version

import argparse
import hashlib
import json
import platform
import shutil

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml"
    / "customer_features.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

SOURCE_MODEL = (
    PROJECT_ROOT / "models" / "evaluation"
    / "frozen_random_forest.joblib"
)

SOURCE_CONFIG = REPORT_DIR / "final_model_config.json"

BUNDLE_DIR = (
    PROJECT_ROOT / "models" / "inference_bundle"
)

BUNDLE_MODEL = BUNDLE_DIR / "model.joblib"

BUNDLE_CONFIG = BUNDLE_DIR / "model_config.json"

BUNDLE_MANIFEST = BUNDLE_DIR / "manifest.json"

DEMO_INPUT = (
    PROJECT_ROOT / "data" / "ml"
    / "inference_demo.parquet"
)

METADATA_COLUMNS = [
    "customer_id",
    "snapshot_date"
]

PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "pyarrow"
]


# 2. Utility functions
def checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def environment_versions():

    return {
        package: version(package)
        for package in PACKAGES
    }


# 3. Package the evaluated model
def package_model():

    print("\n===== PACKAGING FROZEN MODEL =====")

    if BUNDLE_MANIFEST.exists():

        raise RuntimeError(
            "Inference bundle already exists."
        )

    config = read_json(SOURCE_CONFIG)

    if config["status"] != "FROZEN":

        raise RuntimeError(
            "Expected a frozen model."
        )

    if checksum(SOURCE_MODEL) != config["model_sha256"]:

        raise RuntimeError(
            "Source model checksum mismatch."
        )

    if checksum(DATA_PATH) != config["dataset_sha256"]:

        raise RuntimeError(
            "Source dataset checksum mismatch."
        )

    if not (REPORT_DIR / "final_test_metrics.csv").is_file():

        raise RuntimeError(
            "Final test evaluation is missing."
        )

    if config["probability_type"] != "calibrated":

        raise RuntimeError(
            "Expected calibrated probabilities."
        )

    BUNDLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Copy the exact evaluated model.
    # Do not retrain or modify it.
    shutil.copy2(
        SOURCE_MODEL,
        BUNDLE_MODEL
    )

    shutil.copy2(
        SOURCE_CONFIG,
        BUNDLE_CONFIG
    )

    if checksum(BUNDLE_MODEL) != config["model_sha256"]:

        raise RuntimeError(
            "Packaged model identity mismatch."
        )

    packages = environment_versions()

    manifest = {

        "model_name": config["model_name"],

        "model_version": "1.0.0",

        "model_sha256": checksum(BUNDLE_MODEL),

        "config_sha256": checksum(BUNDLE_CONFIG),

        "dataset_sha256": config["dataset_sha256"],

        "features": config["features"],

        "python_version": platform.python_version(),

        "package_versions": packages,

        "created_at_utc": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "model_retrained": False
    }

    # Save dependencies for reproducibility
    requirements = "\n".join(
        f"{name}=={value}"
        for name, value in packages.items()
    )

    (
        BUNDLE_DIR / "requirements-inference.txt"
    ).write_text(
        requirements + "\n",
        encoding="utf-8"
    )

    write_json(
        BUNDLE_MANIFEST,
        manifest
    )

    print("[PASS] Model identity preserved")
    print("[PASS] Calibration configuration preserved")
    print("[PASS] Classification threshold preserved")

    print("\nBundle:", BUNDLE_DIR)

    print("\nMODEL PACKAGING COMPLETED")


# 4. Load and verify the inference bundle
def verify_python_runtime(packaged_version, allow_python_patch_mismatch=False):
    runtime_version = platform.python_version()

    if runtime_version == packaged_version:
        print(f"[PASS] Python runtime matches bundle: {runtime_version}")
        return

    # Narrow, explicit exception for RetailFlow's compatibility experiment.
    # It is not a blanket approval of cross-version model loading.
    if (
        allow_python_patch_mismatch
        and platform.system() == "Linux"
        and (packaged_version, runtime_version) == ("3.13.5", "3.13.18")
    ):
        print(
            "[WARNING] Explicit Python patch compatibility trial: "
            f"{packaged_version} -> {runtime_version}. "
            "Prediction parity must be verified separately."
        )
        return

    raise RuntimeError(
        f"Python version mismatch: packaged={packaged_version}, "
        f"runtime={runtime_version}."
    )


def load_bundle(allow_python_patch_mismatch=False):

    manifest = read_json(BUNDLE_MANIFEST)

    config = read_json(BUNDLE_CONFIG)

    if checksum(BUNDLE_MODEL) != manifest["model_sha256"]:

        raise RuntimeError(
            "Packaged model checksum mismatch."
        )

    if checksum(BUNDLE_CONFIG) != manifest["config_sha256"]:

        raise RuntimeError(
            "Packaged configuration checksum mismatch."
        )

    if config["model_sha256"] != manifest["model_sha256"]:

        raise RuntimeError(
            "Model and configuration identity mismatch."
        )

    if config["features"] != manifest["features"]:

        raise RuntimeError(
            "Feature configuration mismatch."
        )

    if config["status"] != "FROZEN":

        raise RuntimeError(
            "Model configuration is not frozen."
        )

    if config["probability_type"] != "calibrated":

        raise RuntimeError(
            "Expected calibrated model."
        )

    if not 0 < float(config["threshold"]) < 1:

        raise RuntimeError(
            "Invalid classification threshold."
        )

    if config["calibration"]["slope"] <= 0:

        raise RuntimeError(
            "Invalid calibration slope."
        )

    verify_python_runtime(
        manifest["python_version"],
        allow_python_patch_mismatch=allow_python_patch_mismatch
    )

    if environment_versions() != manifest["package_versions"]:

        raise RuntimeError(
            "Inference dependency versions differ "
            "from the packaged environment."
        )

    # Only load trusted, locally generated Joblib files.
    model = joblib.load(BUNDLE_MODEL)

    print("[PASS] Inference bundle verified")

    return model, config, manifest


# 5. Create a historical inference demonstration
def create_demo_input():

    config = read_json(BUNDLE_CONFIG)

    columns = (
        METADATA_COLUMNS
        + config["features"]
    )

    df = pd.read_parquet(
        DATA_PATH,
        columns=columns,
        filters=[
            ("dataset_split", "==", "validation")
        ]
    )

    if len(df) != 2151:

        raise RuntimeError(
            "Unexpected demonstration dataset size."
        )

    if DEMO_INPUT.exists():

        raise FileExistsError(DEMO_INPUT)

    df.to_parquet(
        DEMO_INPUT,
        index=False
    )

    print("\n===== DEMONSTRATION INPUT =====")

    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Target labels included: No")

    print("Saved:", DEMO_INPUT)


# 6. Validate incoming feature data
def validate_input(df, features):

    required = (
        METADATA_COLUMNS + features
    )

    if set(df.columns) != set(required):

        missing = set(required) - set(df.columns)

        extra = set(df.columns) - set(required)

        raise ValueError(
            f"Invalid input schema. "
            f"Missing: {missing}; Extra: {extra}"
        )

    if df.empty:

        raise ValueError(
            "Inference input is empty."
        )

    if df[required].isna().any().any():

        raise ValueError(
            "Missing values in inference input."
        )

    df = df.copy()

    df["customer_id"] = (
        df["customer_id"]
        .astype("string")
        .str.strip()
    )

    if df["customer_id"].eq("").any():

        raise ValueError(
            "Empty customer identifiers."
        )

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"],
        errors="raise"
    )

    if not df["snapshot_date"].eq(
        df["snapshot_date"].dt.normalize()
    ).all():

        raise ValueError(
            "Snapshot dates must be calendar dates."
        )

    if df["snapshot_date"].nunique() != 1:

        raise ValueError(
            "Each batch must contain one snapshot date."
        )

    if df.duplicated(
        subset=METADATA_COLUMNS
    ).any():

        raise ValueError(
            "Duplicate customer snapshots."
        )

    df[features] = (
        df[features]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    if not np.isfinite(
        df[features].to_numpy()
    ).all():

        raise ValueError(
            "Invalid numeric feature values."
        )

    if (df[features] < 0).any().any():

        raise ValueError(
            "Unexpected negative feature values."
        )

    if not df["recency_days"].between(1, 90).all():

        raise ValueError(
            "Recency must be between 1 and 90 days."
        )

    if (df["purchase_count_90d"] < 1).any():

        raise ValueError(
            "Customers must have purchased "
            "within the previous 90 days."
        )

    if (
        df["purchase_count_30d"]
        > df["purchase_count_90d"]
    ).any():

        raise ValueError(
            "Invalid historical purchase counts."
        )

    integer_features = [
        "recency_days",
        "purchase_count_90d",
        "purchase_count_30d",
        "sales_lines_90d",
        "cancellation_lines_90d"
    ]

    values = df[integer_features].to_numpy()

    if not np.equal(values, np.floor(values)).all():

        raise ValueError(
            "Count features must contain integers."
        )

    print("[PASS] Input schema validated")
    print("[PASS] Customer snapshots validated")
    print("[PASS] Numeric features validated")

    return df


# 7. Apply frozen sigmoid calibration
def calibrate_probabilities(probabilities, config):

    p = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-6,
        1 - 1e-6
    )

    logits = np.log(
        p / (1 - p)
    )

    calibration = config["calibration"]

    return expit(
        calibration["slope"] * logits
        + calibration["intercept"]
    )


# 8. Generate batch predictions
def score_batch(input_path, output_path, allow_python_patch_mismatch=False):

    print("\n===== RETAILFLOW BATCH INFERENCE =====")

    if output_path.exists():

        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    model, config, manifest = load_bundle(
        allow_python_patch_mismatch=allow_python_patch_mismatch
    )

    features = config["features"]

    threshold = float(config["threshold"])

    df = pd.read_parquet(input_path)

    df = validate_input(df, features)

    X = df[features]

    positive_index = int(
        np.flatnonzero(model.classes_ == 1)[0]
    )

    raw_probabilities = model.predict_proba(
        X
    )[:, positive_index]

    calibrated_probabilities = (
        calibrate_probabilities(
            raw_probabilities,
            config
        )
    )

    if not np.isfinite(
        calibrated_probabilities
    ).all():

        raise RuntimeError(
            "Invalid prediction probabilities."
        )

    if not (
        (calibrated_probabilities >= 0)
        & (calibrated_probabilities <= 1)
    ).all():

        raise RuntimeError(
            "Probabilities outside valid range."
        )

    # Apply the frozen classification threshold
    predictions = (
        calibrated_probabilities >= threshold
    ).astype(int)

    output = df[METADATA_COLUMNS].copy()

    output["raw_probability"] = (
        raw_probabilities
    )

    output["purchase_probability"] = (
        calibrated_probabilities
    )

    output["predicted_purchase"] = predictions

    output["classification_threshold"] = threshold

    # Rank customers by predicted propensity.
    # Customer ID provides deterministic tie-breaking.
    output = output.sort_values(
        ["purchase_probability", "customer_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    output["priority_rank"] = (
        np.arange(len(output)) + 1
    )

    # Capacity-limited customer targeting
    targeting_fraction = float(
        config["targeting_fraction"]
    )

    if not 0 < targeting_fraction <= 1:

        raise ValueError(
            "Invalid targeting fraction."
        )

    target_count = int(
        np.ceil(
            len(output) * targeting_fraction
        )
    )

    output["top_20_percent"] = (
        output["priority_rank"] <= target_count
    )

    output["model_name"] = config["model_name"]

    output["model_version"] = (
        manifest["model_version"]
    )

    output["model_sha256"] = (
        manifest["model_sha256"]
    )

    output["scored_at_utc"] = pd.Timestamp.now(
        tz="UTC"
    ).isoformat()

    # Save predictions
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output_path.suffix.lower() == ".csv":

        output.to_csv(
            output_path,
            index=False
        )

    elif output_path.suffix.lower() == ".parquet":

        output.to_parquet(
            output_path,
            index=False
        )

    else:

        raise ValueError(
            "Output must be CSV or Parquet."
        )

    # 9. Report inference results
    print("\n===== INFERENCE SUMMARY =====")

    print("Model:", config["model_name"])
    print("Model version:", manifest["model_version"])
    print("Customers scored:", len(output))

    print(
        "Snapshot:",
        output["snapshot_date"].iloc[0].date()
    )

    print("Frozen threshold:", threshold)

    print(
        "Predicted purchasers:",
        int(output["predicted_purchase"].sum())
    )

    print(
        "Predicted non-purchasers:",
        int(
            (output["predicted_purchase"] == 0).sum()
        )
    )

    print(
        "Top-ranked customers:",
        int(output["top_20_percent"].sum())
    )

    print(
        "Mean purchase probability:",
        round(
            output["purchase_probability"].mean(),
            4
        )
    )

    print("\n===== TOP 10 CUSTOMERS =====")

    print(
        output[[
            "customer_id",
            "purchase_probability",
            "predicted_purchase",
            "priority_rank",
            "top_20_percent"
        ]]
        .head(10)
        .round(6)
        .to_string(index=False)
    )

    print("\nPredictions saved:", output_path)

    print("\nBATCH INFERENCE COMPLETED")

    print("No target labels used.")
    print("No model retraining performed.")


# 10. Command-line interface
def main():

    parser = argparse.ArgumentParser(
        description="RetailFlow batch inference"
    )

    subparsers = parser.add_subparsers(
        dest="action",
        required=True
    )

    subparsers.add_parser("package")

    subparsers.add_parser("demo")

    score_parser = subparsers.add_parser(
        "score"
    )

    score_parser.add_argument(
        "--input",
        required=True,
        type=Path
    )

    score_parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    score_parser.add_argument(
        "--allow-python-patch-mismatch",
        action="store_true",
        help=(
            "Explicit compatibility trial for the RetailFlow model packaged "
            "with Python 3.13.5 on Linux Python 3.13.18 only. "
            "All other bundle checks remain mandatory."
        )
    )

    args = parser.parse_args()

    if args.action == "package":

        package_model()

    elif args.action == "demo":

        create_demo_input()

    elif args.action == "score":

        score_batch(
            args.input,
            args.output,
            allow_python_patch_mismatch=args.allow_python_patch_mismatch
        )


if __name__ == "__main__":
    main()
