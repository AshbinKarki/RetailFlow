import json
import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from read_bronze_spark import MANIFEST
from enforce_bronze_schema import load_bronze, apply_schema


def clean_optional(column):
    cleaned = F.trim(F.col(column))

    return F.when(
        F.length(cleaned) > 0,
        cleaned
    )


def transform_transactions(df, source_sha256):

    df = df.select(
        "source_row_number",
        F.trim("InvoiceNo").alias("invoice_no"),
        F.trim("StockCode").alias("stock_code"),
        clean_optional("Description").alias("description"),
        F.col("Quantity").alias("quantity"),
        F.col("InvoiceDate").alias("invoice_timestamp"),
        F.col("UnitPrice").alias("unit_price_gbp"),
        clean_optional("CustomerID").alias("customer_id"),
        F.trim("Country").alias("country")
    )

    df = (
        df
        .withColumn(
            "source_sha256",
            F.lit(source_sha256)
        )
        .withColumn(
            "invoice_date",
            F.to_date("invoice_timestamp")
        )
        .withColumn(
            "line_value_gbp",
            (
                F.col("quantity") *
                F.col("unit_price_gbp")
            ).cast("decimal(29,4)")
        )
        .withColumn(
            "is_cancellation",
            F.upper(F.col("invoice_no")).startswith("C")
        )
        .withColumn(
            "has_customer_id",
            F.col("customer_id").isNotNull()
        )
        .withColumn(
            "has_description",
            F.col("description").isNotNull()
        )
        .withColumn(
            "transaction_category",

            F.when(
                F.col("unit_price_gbp") < 0,
                "negative_price"
            )
            .when(
                F.col("unit_price_gbp") == 0,
                "zero_price"
            )
            .when(
                F.col("is_cancellation") &
                (F.col("quantity") < 0) &
                (F.col("unit_price_gbp") > 0),
                "cancellation_credit"
            )
            .when(
                F.col("invoice_no").rlike(r"^[0-9]{6}$") &
                (F.col("quantity") > 0) &
                (F.col("unit_price_gbp") > 0),
                "candidate_sales"
            )
            .otherwise("review_other")
        )
    )

    return df


def main():
    os.environ["PYSPARK_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("RetailFlow-Transaction-Classification")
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

        silver_df = transform_transactions(
            typed_df,
            manifest["source_sha256"]
        ).cache()

        print("\n--- SILVER SCHEMA ---")
        silver_df.printSchema()

        print("\n--- TRANSACTION CATEGORY SUMMARY ---")

        silver_df.groupBy("transaction_category").agg(
            F.count("*").alias("records"),
            F.sum("line_value_gbp").alias("signed_value_gbp")
        ).orderBy(
            "transaction_category"
        ).show(truncate=False)

        print("\n--- TRANSACTIONS REQUIRING REVIEW ---")

        silver_df.filter(
            F.col("transaction_category") == "review_other"
        ).show(truncate=False)

        row_count = silver_df.count()

        if row_count != manifest["source_rows"]:
            raise RuntimeError("Row reconciliation failed")

        print(f"Total transformed rows: {row_count}")
        print("[PASS] Row reconciliation")
        print("TRANSACTION CLASSIFICATION PASSED")

        silver_df.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
