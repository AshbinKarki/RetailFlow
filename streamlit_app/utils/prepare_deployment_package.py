
"""Prepare an isolated RetailFlow deployment candidate."""

from pathlib import Path
from datetime import datetime
from importlib.metadata import version
import hashlib
import json
import os
import shutil


ROOT = Path(__file__).resolve().parents[2]

APP_DIR = ROOT / "streamlit_app"

LOCAL_ROOT = (
    Path(os.environ["LOCALAPPDATA"])
    / "RetailFlow"
)

SOURCE_BUILD = (
    LOCAL_ROOT / "streamlit-build"
)

STAGING = (
    LOCAL_ROOT / "streamlit-deployment-staging"
)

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

EXPECTED_ASSETS = (
    {f"data/{name}" for name in EXPECTED_DATA}
    |
    {f"model/{name}" for name in EXPECTED_MODEL}
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def copy_verified(source, destination):

    if not source.is_file():
        raise FileNotFoundError(source)

    if source.is_symlink():
        raise RuntimeError(
            f"Symbolic link not permitted: {source.name}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source,
        destination,
    )

    if sha256(source) != sha256(destination):

        raise RuntimeError(
            f"Copy integrity failed: {source.name}"
        )


# ==========================================
# 1. VALIDATE SOURCE ASSETS
# ==========================================

print("=" * 65)
print("RETAILFLOW PORTABLE DEPLOYMENT PACKAGE")
print("=" * 65)

if not SOURCE_BUILD.is_dir():
    raise FileNotFoundError(SOURCE_BUILD)

actual_assets = {
    path.relative_to(SOURCE_BUILD).as_posix()
    for path in SOURCE_BUILD.rglob("*")
    if path.is_file()
}

if actual_assets != EXPECTED_ASSETS:

    raise RuntimeError(
        "Deployment inventory mismatch.\n"
        f"Missing: {EXPECTED_ASSETS - actual_assets}\n"
        f"Unexpected: {actual_assets - EXPECTED_ASSETS}"
    )

print("[PASS] Source deployment inventory verified")


# ==========================================
# 2. VERIFY DEPENDENCY VERSIONS
# ==========================================

requirements_path = (
    APP_DIR / "requirements.txt"
)

requirements = {}

for line in requirements_path.read_text(
    encoding="utf-8-sig"
).splitlines():

    line = line.strip()

    if not line or line.startswith("#"):
        continue

    name, expected = line.split("==", 1)

    installed = version(name)

    if installed != expected:

        raise RuntimeError(
            f"{name}: expected {expected}, "
            f"installed {installed}"
        )

    requirements[name] = expected

    print(f"[PASS] {name}=={installed}")


# Verify the model's original requirements.

manifest = json.loads(
    (
        SOURCE_BUILD
        / "model"
        / "manifest.json"
    ).read_text(encoding="utf-8-sig")
)

for name, expected in (
    manifest["package_versions"].items()
):

    if requirements.get(name) != expected:

        raise RuntimeError(
            f"Model dependency mismatch: {name}"
        )

print("[PASS] Requirements match model manifest")


# ==========================================
# 3. PREPARE ISOLATED STAGING DIRECTORY
# ==========================================

# Preserve any previous staging build.

if STAGING.exists():

    backup = (
        LOCAL_ROOT
        / (
            "deployment-staging-backup-"
            + datetime.now().strftime(
                "%Y%m%d-%H%M%S-%f"
            )
        )
    )

    STAGING.rename(backup)

    print(
        "Previous staging preserved:",
        backup,
    )

STAGING.mkdir(
    parents=True,
    exist_ok=False,
)

TARGET_APP = STAGING / "streamlit_app"

TARGET_ASSETS = TARGET_APP / "demo_assets"


# ==========================================
# 4. COPY APPLICATION SOURCE
# ==========================================

source_files = [
    Path("streamlit_app/app.py"),
    Path("streamlit_app/requirements.txt"),
    Path("ml/batch_inference.py"),
    Path(".streamlit/config.toml"),
]

for folder in [
    "components",
    "utils",
    "tests",
]:

    for path in sorted(
        (APP_DIR / folder).rglob("*.py")
    ):

        source_files.append(
            path.relative_to(ROOT)
        )

source_files.append(
    Path("streamlit_app/assets/retailflow_icon.svg")
)

source_files.append(
    Path(
        "docs/images/architecture/"
        "retailflow_architecture.svg"
    )
)

for relative_path in source_files:

    copy_verified(
        ROOT / relative_path,
        STAGING / relative_path,
    )

print(
    "[PASS] Application source files copied:",
    len(source_files),
)


# ==========================================
# 5. COPY EXACTLY 16 DEPLOYMENT ASSETS
# ==========================================

asset_hashes = {}
total_bytes = 0

for relative_path in sorted(EXPECTED_ASSETS):

    source = SOURCE_BUILD / relative_path

    destination = TARGET_ASSETS / relative_path

    copy_verified(source, destination)

    asset_hashes[relative_path] = (
        sha256(destination)
    )

    total_bytes += destination.stat().st_size

    print(
        f"[PASS] Copied and verified: {relative_path}"
    )


# ==========================================
# 6. VERIFY PACKAGED MODEL INTEGRITY
# ==========================================

packaged_model = (
    TARGET_ASSETS / "model"
)

if sha256(
    packaged_model / "model.joblib"
) != manifest["model_sha256"]:

    raise RuntimeError(
        "Packaged model checksum mismatch."
    )

if sha256(
    packaged_model / "model_config.json"
) != manifest["config_sha256"]:

    raise RuntimeError(
        "Packaged configuration checksum mismatch."
    )

print("[PASS] Packaged model integrity verified")


# ==========================================
# 7. VERIFY PACKAGED INVENTORY
# ==========================================

packaged_files = {
    path.relative_to(TARGET_ASSETS).as_posix()
    for path in TARGET_ASSETS.rglob("*")
    if path.is_file()
}

if packaged_files != EXPECTED_ASSETS:

    raise RuntimeError(
        "Unexpected packaged asset inventory."
    )

print("[PASS] Exactly 16 deployment assets packaged")


# ==========================================
# 8. VALIDATE PYTHON SYNTAX
# ==========================================

python_files = sorted(
    STAGING.rglob("*.py")
)

for path in python_files:

    compile(
        path.read_text(encoding="utf-8-sig"),
        str(path),
        "exec",
    )

print(
    "[PASS] Python files syntax validated:",
    len(python_files),
)


# ==========================================
# 9. CREATE LOCAL BUILD RECORD
# ==========================================

build_record = {
    "asset_count": len(asset_hashes),
    "asset_bytes": total_bytes,
    "asset_hashes": asset_hashes,
    "model_version": manifest["model_version"],
    "python_training_version": manifest["python_version"],
    "requirements": requirements,
    "publication_status": "local_candidate_only",
    "privacy_review_completed": False,
    "linux_compatibility_verified": False,
}

record_path = (
    LOCAL_ROOT
    / "streamlit-deployment-build-record.json"
)

record_path.write_text(
    json.dumps(
        build_record,
        indent=2,
    ),
    encoding="utf-8",
)


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("PORTABLE DEPLOYMENT PACKAGE SUMMARY")
print("=" * 65)

print("Deployment assets:", len(asset_hashes))

print(
    "Deployment asset size:",
    f"{total_bytes / 1024**2:.3f} MiB",
)

print(
    "Model version:",
    manifest["model_version"],
)

print(
    "Python training version:",
    manifest["python_version"],
)

print("Model modified: No")
print("Model retrained: No")
print("Original deployment assets modified: No")
print("Files uploaded to GitHub: No")
print("AWS services accessed: No")

print("\nStaging directory:", STAGING)

print("Build record:", record_path)

print("\n[PASS] PORTABLE PACKAGE PREPARED")
print("Publication approval: PENDING")
