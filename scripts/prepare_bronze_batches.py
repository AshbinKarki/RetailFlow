
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country"
]


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def prepare_batches(source, output_dir, manifest_path):
    source_hash = calculate_sha256(source)

    print("Reading source dataset...")

    df = pd.read_excel(
        source,
        engine="openpyxl",
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "Description": "string",
            "CustomerID": "string",
            "Country": "string"
        },
        keep_default_na=False,
        na_values=[""]
    )

    if df.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError("Unexpected source schema")

    if len(df) != 541909:
        raise ValueError("Unexpected source row count")

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="raise"
    )

    if df["InvoiceDate"].isna().any():
        raise ValueError("Missing invoice dates")

    # Original Excel row number for traceability
    df.insert(0, "source_row_number", range(2, len(df) + 2))

    batch_dates = df["InvoiceDate"].dt.strftime("%Y-%m-%d")

    manifest = {
        "source_file": source.name,
        "source_sha256": source_hash,
        "source_rows": len(df),
        "batches": []
    }

    for batch_date, batch in df.groupby(batch_dates, sort=True):

        relative_path = (
            Path("online_retail")
            / f"source_sha256={source_hash}"
            / f"invoice_date={batch_date}"
            / "transactions.csv"
        )

        batch_path = output_dir / relative_path

        batch_path.parent.mkdir(parents=True, exist_ok=True)

        batch.to_csv(
            batch_path,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
            date_format="%Y-%m-%dT%H:%M:%S.%f"
        )

        manifest["batches"].append({
            "invoice_date": batch_date,
            "rows": len(batch),
            "relative_path": relative_path.as_posix(),
            "s3_key": f"bronze/{relative_path.as_posix()}",
            "sha256": calculate_sha256(batch_path),
            "size_bytes": batch_path.stat().st_size
        })

    total_rows = sum(
        batch["rows"] for batch in manifest["batches"]
    )

    if total_rows != len(df):
        raise RuntimeError("Row reconciliation failed")

    manifest["batch_count"] = len(manifest["batches"])
    manifest["total_batch_rows"] = total_rows

    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("\n--- BRONZE BATCH SUMMARY ---")
    print("Source rows:", len(df))
    print("Total batches:", manifest["batch_count"])
    print("Total batch rows:", total_rows)
    print("First batch:", manifest["batches"][0]["invoice_date"])
    print("Last batch:", manifest["batches"][-1]["invoice_date"])
    print("Manifest:", manifest_path)
    print("\n[PASS] Row reconciliation")
    print("BRONZE BATCH PREPARATION COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("source", type=Path)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/staged/bronze")
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/bronze_batch_manifest.json")
    )

    args = parser.parse_args()

    prepare_batches(
        args.source,
        args.output_dir,
        args.manifest
    )
