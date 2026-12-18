import json
import hashlib
from pathlib import Path
from inspect_source import profile, REQUIRED

source_path = Path("data/raw/Online Retail.xlsx")

# Reuse our existing profiling function
result = profile(source_path)

# Columns that must contain values
required_nonnull = [
    "InvoiceNo",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "Country"
]

# Critical quality checks
checks = {
    "schema_valid":
        set(result["columns"]) == set(REQUIRED)
        and len(result["columns"]) == len(REQUIRED),

    "historical_row_count_valid":
        result["rows"] == 541909,

    "required_values_present":
        all(
            result["null_counts"][col] == 0
            for col in required_nonnull
        ),

    "quantity_format_valid":
        result["invalid_nonmissing_quantities"] == 0,

    "price_format_valid":
        result["invalid_nonmissing_prices"] == 0,

    "date_format_valid":
        result["invalid_nonmissing_dates"] == 0
}

# Non-critical observations
warnings = {
    "missing_customer_ids":
        result["null_counts"]["CustomerID"],

    "missing_descriptions":
        result["null_counts"]["Description"],

    "duplicate_looking_rows":
        result["identical_rows_beyond_first"],

    "nonpositive_prices":
        result["nonpositive_unit_price_lines"]
}

# Generate file fingerprint
sha256 = hashlib.sha256()

with source_path.open("rb") as file:
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        sha256.update(chunk)

# Determine validation status
status = "PASS" if all(checks.values()) else "FAIL"

report = {
    "status": status,
    "source_file": source_path.name,
    "source_sha256": sha256.hexdigest(),
    "checks": checks,
    "warnings": warnings
}

# Save validation report
output_path = Path("reports/source_validation.json")

output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

if status == "FAIL":
    raise SystemExit(1)

print("\nSOURCE VALIDATION PASSED")
