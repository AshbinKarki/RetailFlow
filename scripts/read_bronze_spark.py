import argparse
import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path

import boto3
from pyspark.sql import SparkSession


MANIFEST = Path("reports/bronze_batch_manifest.json")
DOWNLOAD_DIR = Path("data/staged/bronze_s3")
PROFILE = "retailflow-transform"
REGION = "us-east-2"


def download_bronze(bucket, manifest):
    session = boto3.Session(
        profile_name=PROFILE,
        region_name=REGION
    )

    identity = session.client("sts").get_caller_identity()

    if "/RetailFlowTransformationRole/" not in identity["Arn"]:
        raise RuntimeError("Incorrect IAM role")

    print("[PASS] Transformation role authenticated")

    s3 = session.client("s3")
    paths = []

    batches = sorted(
        manifest["batches"],
        key=lambda batch: batch["invoice_date"]
    )

    total = len(batches)

    for index, batch in enumerate(batches, start=1):
        destination = DOWNLOAD_DIR / batch["relative_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)

        response = s3.get_object(
            Bucket=bucket,
            Key=batch["s3_key"],
            ExpectedBucketOwner=identity["Account"]
        )

        with closing(response["Body"]) as body:
            payload = body.read()

        checksum = hashlib.sha256(payload).hexdigest()

        if checksum != batch["sha256"]:
            raise RuntimeError(
                f"Checksum mismatch: {batch['invoice_date']}"
            )

        if len(payload) != batch["size_bytes"]:
            raise RuntimeError("File size mismatch")

        destination.write_bytes(payload)

        paths.append(destination.resolve().as_posix())

        if index % 50 == 0 or index == total:
            print(f"Verified downloads: {index}/{total}")

    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    args = parser.parse_args()

    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    paths = download_bronze(args.bucket, manifest)

    print("[PASS] Bronze file integrity verified")

    os.environ["PYSPARK_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("RetailFlow-Bronze-Reader")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("ERROR")

        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", False)
            .option("recursiveFileLookup", True)
            .option("multiLine", True)
            .option("escape", '"')
            .option("enforceSchema", False)
            .option("mode", "FAILFAST")
            .csv(paths)
        )

        print("\n--- BRONZE DATAFRAME SCHEMA ---")
        df.printSchema()

        print("\n--- SAMPLE TRANSACTIONS ---")
        df.show(5, truncate=40)

        row_count = df.count()

        print("\n--- BRONZE READ SUMMARY ---")
        print(f"Files: {len(paths)}")
        print(f"Columns: {len(df.columns)}")
        print(f"Spark rows: {row_count}")
        print(f"Expected rows: {manifest['source_rows']}")

        if row_count != manifest["source_rows"]:
            raise RuntimeError("Row reconciliation failed")

        print("[PASS] Row reconciliation")
        print("BRONZE SPARK READ SUCCESSFUL")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
