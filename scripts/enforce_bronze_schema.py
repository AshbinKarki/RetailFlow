import os
import sys
import json
import hashlib

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from read_bronze_spark import MANIFEST, DOWNLOAD_DIR


EXPECTED_COLUMNS = [
    "source_row_number",
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country"
]

REQUIRED_COLUMNS = [
    "source_row_number",
    "InvoiceNo",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "Country"
]


def load_bronze(spark, manifest):
    paths = []

    for batch in manifest["batches"]:
        path = DOWNLOAD_DIR / batch["relative_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        checksum = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if checksum != batch["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {path}")

        paths.append(path.resolve().as_posix())

    return (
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


def apply_schema(df):
    if df.columns != EXPECTED_COLUMNS:
        raise RuntimeError("Unexpected Bronze columns")

    return (
        df
        .withColumn(
            "source_row_number",
            F.col("source_row_number").try_cast("long")
        )
        .withColumn(
            "Quantity",
            F.col("Quantity").try_cast("int")
        )
        .withColumn(
            "InvoiceDate",
            F.try_to_timestamp(
                F.col("InvoiceDate"),
                F.lit("yyyy-MM-dd'T'HH:mm:ss.SSSSSS")
            )
        )
        .withColumn(
            "UnitPrice",
            F.when(
                F.col("UnitPrice").rlike(
                    r"^[+-]?[0-9]+(\.[0-9]{1,4})?$"
                ),
                F.col("UnitPrice").try_cast(
                    "decimal(18,4)"
                )
            )
        )
    )


def main():
    os.environ["PYSPARK_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("RetailFlow-Schema-Enforcement")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("ERROR")

        manifest = json.loads(
            MANIFEST.read_text(encoding="utf-8")
        )

        raw_df = load_bronze(spark, manifest)

        typed_df = apply_schema(raw_df)

        print("\n--- ENFORCED SCHEMA ---")
        typed_df.printSchema()

        print("\n--- SAMPLE TYPED RECORDS ---")
        typed_df.show(5, truncate=40)

        checks = typed_df.agg(
            F.count("*").alias("row_count"),
            *[
                F.count(
                    F.when(F.col(column).isNull(), 1)
                ).alias(f"{column}_nulls")
                for column in EXPECTED_COLUMNS
            ]
        ).first().asDict()

        print("\n--- SCHEMA VALIDATION ---")
        print(json.dumps(checks, indent=2))

        if checks["row_count"] != manifest["source_rows"]:
            raise RuntimeError("Row reconciliation failed")

        for column in REQUIRED_COLUMNS:
            if checks[f"{column}_nulls"] != 0:
                raise RuntimeError(
                    f"Missing or invalid values in {column}"
                )

        print("[PASS] Required fields validated")
        print("[PASS] Row reconciliation")
        print("SCHEMA ENFORCEMENT PASSED")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
