import argparse
import hashlib
import json
import os
import sys

from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from read_bronze_spark import MANIFEST
from enforce_bronze_schema import load_bronze, apply_schema
from classify_transactions import transform_transactions
from validate_silver import validate_silver


SILVER_ROOT = Path("data/staged/silver")
SILVER_MANIFEST = Path("reports/silver_batch_manifest.json")


def write_parquet(silver_df, output_dir, manifest):

    print("\nConverting Spark DataFrame to Arrow...")

    arrow_table = (
        silver_df
        .orderBy("invoice_date", "source_row_number")
        .toArrow()
    )

    if arrow_table.num_rows != manifest["source_rows"]:
        raise RuntimeError("Arrow row reconciliation failed")

    print("[PASS] Arrow conversion")

    parquet_format = ds.ParquetFileFormat()

    write_options = parquet_format.make_write_options(
        compression="snappy",
        coerce_timestamps="ms",
        allow_truncated_timestamps=False
    )

    partitioning = ds.partitioning(
        pa.schema([
            arrow_table.schema.field("invoice_date")
        ]),
        flavor="hive"
    )

    print("\nWriting partitioned Parquet files...")

    ds.write_dataset(
        data=arrow_table,
        base_dir=output_dir.resolve().as_posix(),
        format=parquet_format,
        file_options=write_options,
        partitioning=partitioning,
        basename_template="part-{i}.snappy.parquet",
        max_open_files=512,
        max_partitions=512,
        existing_data_behavior="error",
        use_threads=False
    )

    print("[PASS] Parquet files generated")


def read_existing_parquet(output_dir, manifest):

    expected_partitions = {
        batch["invoice_date"]: batch["rows"]
        for batch in manifest["batches"]
    }

    parquet_files = sorted(
        output_dir.rglob("*.parquet")
    )

    if len(parquet_files) != len(expected_partitions):
        raise RuntimeError(
            f"Expected {len(expected_partitions)} files, "
            f"found {len(parquet_files)}"
        )

    tables = []
    batches = []
    seen_dates = set()

    source_hash = manifest["source_sha256"]

    print("\nReading Parquet files with PyArrow...")

    for index, path in enumerate(parquet_files, start=1):

        if not path.parent.name.startswith("invoice_date="):
            raise RuntimeError(
                f"Unexpected partition path: {path}"
            )

        invoice_date = path.parent.name.split("=", 1)[1]

        if invoice_date in seen_dates:
            raise RuntimeError(
                f"Duplicate partition: {invoice_date}"
            )

        if invoice_date not in expected_partitions:
            raise RuntimeError(
                f"Unexpected partition: {invoice_date}"
            )

        seen_dates.add(invoice_date)

        # Read the physical Parquet file directly.

        parquet_file = pq.ParquetFile(path)

        try:
            table = parquet_file.read()
        finally:
            parquet_file.close()

        actual_rows = table.num_rows

        if actual_rows != expected_partitions[invoice_date]:
            raise RuntimeError(
                f"Row count mismatch: {invoice_date}"
            )

        # Restore the partition column from the directory name.

        partition_column = pa.array(
            [date.fromisoformat(invoice_date)] * actual_rows,
            type=pa.date32()
        )

        table = table.append_column(
            "invoice_date",
            partition_column
        )

        tables.append(table)

        payload = path.read_bytes()

        batches.append({
            "invoice_date": invoice_date,
            "rows": actual_rows,
            "relative_path": path.relative_to(
                SILVER_ROOT
            ).as_posix(),
            "s3_key": (
                f"silver/online_retail/"
                f"source_sha256={source_hash}/"
                f"invoice_date={invoice_date}/"
                "transactions.parquet"
            ),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload)
        })

        if index % 50 == 0 or index == len(parquet_files):
            print(
                f"Verified Parquet files: "
                f"{index}/{len(parquet_files)}"
            )

    if seen_dates != set(expected_partitions):
        raise RuntimeError("Partition inventory mismatch")

    combined_table = pa.concat_tables(tables)

    if combined_table.num_rows != manifest["source_rows"]:
        raise RuntimeError("Parquet row reconciliation failed")

    return combined_table, batches


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verify-existing",
        action="store_true"
    )

    args = parser.parse_args()

    os.environ["PYSPARK_PYTHON"] = sys.executable

    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    source_hash = manifest["source_sha256"]

    output_dir = (
        SILVER_ROOT
        / "online_retail"
        / f"source_sha256={source_hash}"
    )

    if args.verify_existing:

        if not output_dir.is_dir():
            raise FileNotFoundError(output_dir)

        print("Mode: VERIFY EXISTING FILES")

    elif output_dir.exists():

        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    spark = (
        SparkSession.builder
        .appName("RetailFlow-Silver-Parquet")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    try:

        spark.sparkContext.setLogLevel("ERROR")

        raw_df = load_bronze(spark, manifest)

        typed_df = apply_schema(raw_df).cache()

        silver_df = transform_transactions(
            typed_df,
            source_hash
        ).cache()

        report = validate_silver(
            silver_df,
            typed_df,
            manifest
        )

        if report["status"] != "PASS":
            raise RuntimeError("Silver validation failed")

        print("[PASS] Source quality validation")

        expected_schema = dict(silver_df.dtypes)

        if silver_df.filter(
            F.unix_micros("invoice_timestamp") % 1000 != 0
        ).limit(1).count():
            raise RuntimeError(
                "Sub-millisecond timestamps detected"
            )

        # Write data only when requested.

        if not args.verify_existing:

            write_parquet(
                silver_df,
                output_dir,
                manifest
            )

        else:

            print("[SKIP] Parquet generation")

        silver_df.unpersist()

        # Verify existing physical files using PyArrow.

        readback_table, batches = read_existing_parquet(
            output_dir,
            manifest
        )

        print("[PASS] Parquet file and row reconciliation")

        # Convert verified physical data back into Spark.

        verified_df = spark.createDataFrame(
            readback_table
        ).cache()

        del readback_table

        if dict(verified_df.dtypes) != expected_schema:

            print("Expected schema:", expected_schema)
            print("Actual schema:", dict(verified_df.dtypes))

            raise RuntimeError("Parquet schema mismatch")

        print("[PASS] Parquet schema verified")

        # Run all quality checks on the saved data.

        readback_report = validate_silver(
            verified_df,
            typed_df,
            manifest
        )

        for check, passed in readback_report["checks"].items():

            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {check}")

        if readback_report["status"] != "PASS":
            raise RuntimeError(
                "Parquet read-back validation failed"
            )

        total_bytes = sum(
            batch["size_bytes"] for batch in batches
        )

        bronze_bytes = sum(
            batch["size_bytes"]
            for batch in manifest["batches"]
        )

        total_rows = sum(
            batch["rows"] for batch in batches
        )

        silver_manifest = {
            "status": "PASS",
            "source_sha256": source_hash,
            "source_rows": manifest["source_rows"],
            "batch_count": len(batches),
            "total_batch_rows": total_rows,
            "total_size_bytes": total_bytes,
            "batches": batches
        }

        SILVER_MANIFEST.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        SILVER_MANIFEST.write_text(
            json.dumps(silver_manifest, indent=2),
            encoding="utf-8"
        )

        print("\n--- SILVER PARQUET SUMMARY ---")
        print(f"Parquet files: {len(batches)}")
        print(f"Records: {total_rows}")
        print(f"Bronze size: {bronze_bytes / 1e6:.2f} MB")
        print(f"Silver size: {total_bytes / 1e6:.2f} MB")

        print(
            f"Size reduction: "
            f"{(1 - total_bytes / bronze_bytes) * 100:.2f}%"
        )

        print(f"Manifest: {SILVER_MANIFEST}")

        print("SILVER PARQUET GENERATION PASSED")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
