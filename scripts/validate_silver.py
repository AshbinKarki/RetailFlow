import json
import os
import sys
from functools import reduce
from operator import or_
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from read_bronze_spark import MANIFEST
from enforce_bronze_schema import load_bronze, apply_schema
from classify_transactions import transform_transactions


HISTORICAL_SHA256 = (
    "43465a06f2ccf7c8b5bd2892bc7defb52"
    "f97487934fe93b16ae4c3936424676d"
)

BASELINE = {
    "candidate_sales": (530103, "10655622.4840"),
    "cancellation_credit": (9288, "-896812.4900"),
    "negative_price": (2, "-22124.1200"),
    "review_other": (1, "11062.0600"),
    "zero_price": (2515, "0.0000")
}

REQUIRED_COLUMNS = [
    "source_row_number",
    "invoice_no",
    "stock_code",
    "quantity",
    "invoice_timestamp",
    "unit_price_gbp",
    "country",
    "source_sha256",
    "invoice_date",
    "line_value_gbp",
    "is_cancellation",
    "has_customer_id",
    "has_description",
    "transaction_category"
]


def validate_silver(df, typed_df, manifest):

    expected_rows = manifest["source_rows"]

    missing_required = reduce(
        or_,
        [F.col(c).isNull() for c in REQUIRED_COLUMNS]
        + [
            F.col(c) == ""
            for c in ["invoice_no", "stock_code", "country"]
        ]
    )

    expected_line_value = (
        F.col("quantity") * F.col("unit_price_gbp")
    ).cast("decimal(29,4)")

    stats = df.agg(
        F.count("*").alias("rows"),

        F.countDistinct("source_row_number")
        .alias("unique_source_rows"),

        F.min("source_row_number").alias("min_row"),
        F.max("source_row_number").alias("max_row"),

        F.count(
            F.when(missing_required, 1)
        ).alias("invalid_required_rows"),

        F.count(
            F.when(
                ~F.col("line_value_gbp").eqNullSafe(
                    expected_line_value
                ),
                1
            )
        ).alias("line_value_errors"),

        F.count(
            F.when(
                ~F.col("source_sha256").eqNullSafe(
                    F.lit(manifest["source_sha256"])
                ),
                1
            )
        ).alias("lineage_errors"),

        F.count(
            F.when(F.col("customer_id").isNull(), 1)
        ).alias("missing_customer_ids"),

        F.count(
            F.when(F.col("description").isNull(), 1)
        ).alias("missing_descriptions"),

        F.sum("line_value_gbp").alias("signed_value_gbp")

    ).first().asDict()

    # Compare daily row counts against the Bronze manifest.

    expected_partitions = {
        batch["invoice_date"]: batch["rows"]
        for batch in manifest["batches"]
    }

    actual_partitions = {
        str(row["invoice_date"]): row["count"]
        for row in df.groupBy("invoice_date").count().collect()
    }

    # Independently calculate financial totals from Bronze.

    source_stats = typed_df.agg(
        F.count("*").alias("rows"),
        F.sum(
            F.col("Quantity") * F.col("UnitPrice")
        ).alias("signed_value_gbp")
    ).first().asDict()

    # Reconcile transaction category counts and values.

    category_rows = df.groupBy("transaction_category").agg(
        F.count("*").alias("records"),
        F.sum("line_value_gbp").alias("signed_value_gbp")
    ).collect()

    category_results = {
        row["transaction_category"]: (
            row["records"],
            str(row["signed_value_gbp"])
        )
        for row in category_rows
    }

    checks = {
        "row_reconciliation": (
            stats["rows"]
            == source_stats["rows"]
            == expected_rows
        ),

        "unique_source_rows": (
            stats["unique_source_rows"] == expected_rows
            and stats["min_row"] == 2
            and stats["max_row"] == expected_rows + 1
        ),

        "required_fields_valid": (
            stats["invalid_required_rows"] == 0
        ),

        "partition_reconciliation": (
            expected_partitions == actual_partitions
        ),

        "financial_reconciliation": (
            stats["line_value_errors"] == 0
            and stats["signed_value_gbp"]
            == source_stats["signed_value_gbp"]
        ),

        "source_lineage_valid": (
            stats["lineage_errors"] == 0
        ),

        "transaction_categories_valid": (
            set(category_results).issubset(BASELINE)
        )
    }

    # Historical regression test for this dataset version.

    if manifest["source_sha256"] == HISTORICAL_SHA256:
        checks["historical_category_reconciliation"] = (
            category_results == BASELINE
        )

    # Report duplicate-looking rows without deleting them.

    distinct_business_rows = (
        typed_df.drop("source_row_number")
        .distinct()
        .count()
    )

    duplicate_looking_rows = (
        source_stats["rows"] - distinct_business_rows
    )

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "source_sha256": manifest["source_sha256"],
        "checks": checks,
        "metrics": stats,
        "verified_partitions": len(actual_partitions),
        "categories": category_results,
        "warnings": {
            "missing_customer_ids": stats["missing_customer_ids"],
            "missing_descriptions": stats["missing_descriptions"],
            "duplicate_looking_rows": duplicate_looking_rows
        }
    }

    return report


def main():
    os.environ["PYSPARK_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("RetailFlow-Silver-Quality")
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
        typed_df = apply_schema(raw_df).cache()

        silver_df = transform_transactions(
            typed_df,
            manifest["source_sha256"]
        ).cache()

        report = validate_silver(
            silver_df, typed_df, manifest
        )

        report_path = Path(
            "reports/silver_quality_report.json"
        )

        report_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        report_path.write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8"
        )

        print("\n--- SILVER DATA QUALITY RESULTS ---")

        for check, passed in report["checks"].items():
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {check}")

        print("\n--- QUALITY OBSERVATIONS ---")
        print(json.dumps(report["warnings"], indent=2))

        print(
            f"\nVerified partitions: "
            f"{report['verified_partitions']}"
        )

        print(f"Report saved to: {report_path}")

        if report["status"] != "PASS":
            raise RuntimeError("Silver quality gate failed")

        print("SILVER DATA QUALITY PASSED")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
