
"""Audit RetailFlow deployment candidates before publication."""

from importlib.metadata import (
    version,
    requires,
    PackageNotFoundError,
)
from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import os
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

BUILD_DIR = (
    Path(os.environ["LOCALAPPDATA"])
    / "RetailFlow"
    / "streamlit-build"
)

DATA_DIR = BUILD_DIR / "data"
MODEL_DIR = BUILD_DIR / "model"


# ==========================================
# 1. APPROVED DEPLOYMENT FILE INVENTORY
# ==========================================

EXPECTED_DATA = {
    "executive_metrics.json",
    "data_quality_summary.json",
    "daily_sales.parquet",
    "monthly_sales.parquet",
    "period_kpis.parquet",
    "purchase_heatmap.parquet",
    "product_performance.parquet",
    "product_monthly.parquet",
    "rfm_segments.parquet",
    "rfm_scores.parquet",
    "heldout_metrics.json",
    "model_evaluation.json",
    "campaign_targeting.csv",
}

EXPECTED_MODEL = {
    "model.joblib",
    "model_config.json",
    "manifest.json",
}

EXPECTED_FILES = (
    {f"data/{name}" for name in EXPECTED_DATA}
    |
    {f"model/{name}" for name in EXPECTED_MODEL}
)

BLOCKED_FIELDS = {
    "customerid",
    "invoiceno",
    "invoiceid",
    "invoicenumber",
    "invoicedate",
    "invoicetimestamp",
    "transactionid",
    "sourcerowid",
    "email",
    "emailaddress",
    "phonenumber",
    "firstname",
    "lastname",
    "customername",
    "streetaddress",
    "password",
    "secretaccesskey",
    "awsaccesskeyid",
    "awssessiontoken",
    "accesstoken",
    "apikey",
    "privatekey",
}

issues = []
reviews = []


def normalize(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def check(condition, description):

    if condition:

        print(f"[PASS] {description}")

    else:

        issues.append(description)
        print(f"[FAIL] {description}")


def review(description):

    reviews.append(description)
    print(f"[REVIEW] {description}")


def json_keys(value):

    if isinstance(value, dict):

        for key, child in value.items():

            yield str(key)
            yield from json_keys(child)

    elif isinstance(value, list):

        for child in value:

            yield from json_keys(child)


# ==========================================
# 2. FILE INVENTORY
# ==========================================

print("=" * 65)
print("RETAILFLOW PRE-DEPLOYMENT SECURITY AUDIT")
print("=" * 65)

if not BUILD_DIR.is_dir():

    raise FileNotFoundError(
        "Deployment build directory missing."
    )

actual_files = {
    path.relative_to(BUILD_DIR).as_posix()
    for path in BUILD_DIR.rglob("*")
    if path.is_file()
}

missing = EXPECTED_FILES - actual_files
unexpected = actual_files - EXPECTED_FILES

check(
    not missing,
    "All 16 required deployment assets exist",
)

check(
    not unexpected,
    "No unexpected deployment files",
)

if missing:
    print("Missing files:", sorted(missing))

if unexpected:
    print("Unexpected files:", sorted(unexpected))

total_bytes = 0

for name in sorted(
    EXPECTED_FILES & actual_files
):

    path = BUILD_DIR / name

    size = path.stat().st_size

    total_bytes += size

    check(
        size > 0 and not path.is_symlink(),
        f"{name}: {size / 1024:.2f} KiB",
    )

print(
    "\nTotal required asset size:",
    f"{total_bytes / 1024**2:.3f} MiB",
)


# ==========================================
# 3. ANALYTICAL SCHEMA AND PRIVACY REVIEW
# ==========================================

print("\n===== ANALYTICAL DATA SCHEMAS =====")

for name in sorted(EXPECTED_DATA):

    path = DATA_DIR / name

    if not path.is_file():
        continue

    print(f"\n--- {name} ---")

    if path.suffix == ".parquet":

        frame = pd.read_parquet(path)

    elif path.suffix == ".csv":

        frame = pd.read_csv(path)

    else:

        payload = json.loads(
            path.read_text(
                encoding="utf-8-sig"
            )
        )

        keys = sorted(
            set(json_keys(payload))
        )

        blocked = [
            key
            for key in keys
            if normalize(key) in BLOCKED_FIELDS
        ]

        print("JSON field names:", keys)

        check(
            not blocked,
            f"{name}: no blocked JSON fields",
        )

        if blocked:
            print("Blocked fields:", blocked)

        continue

    print("Rows:", len(frame))

    print(
        "Columns:",
        frame.columns.tolist(),
    )

    blocked = [
        str(column)
        for column in frame.columns
        if normalize(column) in BLOCKED_FIELDS
    ]

    check(
        not blocked,
        f"{name}: no blocked identifier columns",
    )

    if blocked:
        print("Blocked fields:", blocked)

    # Identify sparse aggregate groups.
    # These are review flags, not proof of
    # customer identification or anonymity.

    count_columns = {
        "customers",
        "customercount",
        "purchasingcustomers",
        "salesinvoices",
        "saleslines",
        "transactionlines",
        "count",
        "purchases",
    }

    for column in frame.columns:

        if normalize(column) not in count_columns:
            continue

        values = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        positive = values[values > 0]

        sparse = int(
            positive.lt(5).sum()
        )

        print(
            f"Count field: {column} | "
            f"Positive groups: {len(positive):,} | "
            f"Groups with counts 1-4: {sparse:,}"
        )

        if sparse:

            review(
                f"{name}/{column}: "
                f"{sparse:,} sparse groups"
            )

    # Inspect text columns for email-like values
    # without printing the underlying values.

    email_pattern = (
        r"[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    )

    for column in frame.select_dtypes(
        include=["object", "string"]
    ).columns:

        matches = int(
            frame[column]
            .astype("string")
            .str.contains(
                email_pattern,
                regex=True,
                na=False,
            )
            .sum()
        )

        if matches:

            review(
                f"{name}/{column}: "
                f"{matches} email-like values"
            )


# ==========================================
# 4. MODEL BUNDLE INTEGRITY
# ==========================================

print("\n===== MODEL INTEGRITY =====")

for filename in sorted(EXPECTED_MODEL):

    original = (
        ROOT
        / "models"
        / "inference_bundle"
        / filename
    )

    candidate = MODEL_DIR / filename

    if not original.is_file():

        check(
            False,
            f"Original {filename} exists",
        )

        continue

    if not candidate.is_file():
        continue

    check(
        sha256(original) == sha256(candidate),
        f"{filename}: matches original SHA-256",
    )

# Examine metadata field names without
# deserializing the model binary.

for name in [
    "manifest.json",
    "model_config.json",
]:

    path = MODEL_DIR / name

    if not path.is_file():
        continue

    metadata = json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )

    keys = sorted(
        set(json_keys(metadata))
    )

    blocked = [
        key
        for key in keys
        if normalize(key) in BLOCKED_FIELDS
    ]

    print(f"\n{name} fields:", keys)

    check(
        not blocked,
        f"{name}: no blocked metadata fields",
    )


# ==========================================
# 5. CREDENTIAL PATTERN SCREENING
# ==========================================

print("\n===== TEXT ASSET SECURITY SCREEN =====")

patterns = {
    "AWS access key":
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",

    "Private key":
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",

    "GitHub token":
        r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",

    "GitHub fine-grained token":
        r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",

    "Windows user path":
        r"[A-Za-z]:[\\/]+Users[\\/]+",

    "AWS account identifier":
        r"arn:aws[a-z-]*:[^:\s]+:[^:\s]*:\d{12}:",
}

for path in sorted(
    BUILD_DIR.rglob("*")
):

    if not path.is_file():
        continue

    if path.suffix.lower() not in {
        ".json", ".csv", ".txt"
    }:
        continue

    text = path.read_text(
        encoding="utf-8-sig"
    )

    for label, pattern in patterns.items():

        matches = len(
            re.findall(pattern, text)
        )

        if matches:

            review(
                f"{path.name}: "
                f"{matches} {label} pattern(s)"
            )

print(
    "Text security screen completed. "
    "Pattern matches, if any, are not printed."
)


# ==========================================

# ==========================================
# 6. DEPENDENCY VERSION INVENTORY
# ==========================================


print("\n===== APPLICATION DEPENDENCIES =====")

required_packages = [
    "streamlit",
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "joblib",
    "pyarrow",
    "plotly",
    "shap",
]

additional_packages = [
    "numba",
    "llvmlite",
    "altair",
]

for package in required_packages:

    try:

        installed_version = version(package)

        print(
            f"[PASS] {package}=={installed_version}"
        )

    except PackageNotFoundError:

        check(
            False,
            f"Required package unavailable: {package}",
        )


print("\n===== ADDITIONAL DEPENDENCIES =====")

for package in additional_packages:

    try:

        installed_version = version(package)

        print(
            f"[INFO] {package}=={installed_version}"
        )

    except PackageNotFoundError:

        print(
            f"[INFO] {package}: Not installed"
        )


print("\n===== SHAP DECLARED REQUIREMENTS =====")

for requirement in requires("shap") or []:

    print(requirement)


print("\n[PASS] Dependency inventory completed")


# ==========================================
# 7. AUDIT SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("DEPLOYMENT AUDIT SUMMARY")
print("=" * 65)

print("Required assets:", len(EXPECTED_FILES))
print("Actual assets:", len(actual_files))
print("Failed checks:", len(issues))
print("Review flags:", len(reviews))

if issues:

    print("\nAUDIT CHECKS FAILED")

    raise SystemExit(1)

print("\n[PASS] Automated structural checks passed")

if reviews:

    print(
        "Manual review required before publication."
    )

else:

    print(
        "No review flags from automated screening."
    )

print("Files modified: No")
print("Files uploaded: No")
print("Model retrained: No")
print("AWS services accessed: No")

print("\nDEPLOYMENT AUDIT COMPLETED")
