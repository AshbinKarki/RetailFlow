"""Extract one historical RetailFlow inference snapshot from Athena."""
import argparse
import time
from datetime import date
from pathlib import Path

import boto3
import pyarrow as pa
import pyarrow.parquet as pq

from batch_inference import (
    BUNDLE_CONFIG, BUNDLE_MANIFEST, METADATA_COLUMNS,
    checksum, read_json, validate_input,
)
from extract_features import SCHEMA as DEVELOPMENT_SCHEMA, convert_value

AWS_PROFILE = "retailflow-analytics"
REGION = "us-east-2"
WORKGROUP = "retailflow-analytics"
DATABASE = "retailflow_gold"
TABLE = "mart_customer_features"
FEATURES = [
    "recency_days", "purchase_count_90d", "purchase_count_30d",
    "sales_lines_90d", "cancellation_lines_90d", "gross_sales_90d",
    "average_order_value_90d",
]


def inference_schema():
    manifest = read_json(BUNDLE_MANIFEST)
    config = read_json(BUNDLE_CONFIG)
    if checksum(BUNDLE_CONFIG) != manifest["config_sha256"]:
        raise RuntimeError("Model configuration checksum mismatch")
    if config["status"] != "FROZEN" or config["features"] != manifest["features"]:
        raise RuntimeError("Frozen feature configuration mismatch")
    if config["features"] != FEATURES:
        raise RuntimeError("Unsupported inference feature list")
    return pa.schema([DEVELOPMENT_SCHEMA.field(name)
                      for name in METADATA_COLUMNS + FEATURES])


def build_query(snapshot, schema):
    # date.fromisoformat in the CLI ensures only an ISO calendar date is used.
    if type(snapshot) is not date:
        raise TypeError("Expected a calendar date")
    columns = ", ".join(schema.names)
    return (f"SELECT {columns}\n"
            f"FROM {DATABASE}.{TABLE}\n"
            f"WHERE snapshot_date = DATE '{snapshot.isoformat()}'\n"
            "ORDER BY customer_id")


def wait_for_query(athena, query_id, timeout=300):
    deadline = time.monotonic() + timeout
    while True:
        execution = athena.get_query_execution(QueryExecutionId=query_id)
        status = execution["QueryExecution"]["Status"]
        state = status["State"]
        if state == "SUCCEEDED":
            return execution["QueryExecution"]
        if state in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Athena query {state}: {status.get('StateChangeReason', 'Unknown')}")
        if time.monotonic() >= deadline:
            athena.stop_query_execution(QueryExecutionId=query_id)
            raise TimeoutError(f"Athena query exceeded {timeout} seconds")
        time.sleep(2)


def retrieve_rows(athena, query_id, schema):
    records = []
    first_row = True
    pages = athena.get_paginator("get_query_results").paginate(QueryExecutionId=query_id)
    for page in pages:
        result = page["ResultSet"]
        info = result.get("ResultSetMetadata", {}).get("ColumnInfo")
        if info is not None and [c["Name"] for c in info] != schema.names:
            raise ValueError("Unexpected Athena result metadata")
        for row in result["Rows"]:
            values = [item.get("VarCharValue") for item in row["Data"]]
            if first_row:
                first_row = False
                if values != schema.names:
                    raise ValueError("Unexpected Athena result header")
                continue
            if len(values) != len(schema):
                raise ValueError("Unexpected Athena row length")
            records.append({field.name: convert_value(value, field.type)
                            for field, value in zip(schema, values)})
    if first_row:
        raise ValueError("Missing Athena result header")
    return records


def extract(snapshot, output, expected_rows=None):
    if output.suffix.lower() != ".parquet":
        raise ValueError("Output must be a Parquet file")
    if output.exists():
        raise FileExistsError(output)
    if expected_rows is not None and expected_rows <= 0:
        raise ValueError("Expected rows must be positive")
    schema = inference_schema()
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=REGION)
    identity = session.client("sts").get_caller_identity()
    if ":assumed-role/RetailFlowAnalyticsRole/" not in identity["Arn"]:
        raise RuntimeError("Unexpected AWS analytics identity")
    print("[PASS] Analytics IAM role verified")
    athena = session.client("athena")
    response = athena.start_query_execution(
        QueryString=build_query(snapshot, schema),
        QueryExecutionContext={"Database": DATABASE, "Catalog": "AwsDataCatalog"},
        WorkGroup=WORKGROUP,
    )
    query_id = response["QueryExecutionId"]
    print("Athena query ID:", query_id)
    execution = wait_for_query(athena, query_id)
    table = pa.Table.from_pylist(retrieve_rows(athena, query_id, schema), schema=schema)
    if table.num_rows == 0:
        raise ValueError(f"No customers found for {snapshot}")
    if expected_rows is not None and table.num_rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {table.num_rows}")
    if any(value != snapshot for value in table["snapshot_date"].to_pylist()):
        raise ValueError("Unexpected snapshot date in result")
    # Validate using the original inference contract, but retain the exact
    # Arrow decimal/integer/date types rather than writing converted floats.
    validate_input(table.to_pandas(), FEATURES)
    output.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output.open("xb") as stream:
            created = True
            pq.write_table(table, stream, compression="snappy")
        stored = pq.read_table(output)
        if not stored.equals(table, check_metadata=False):
            raise RuntimeError("Parquet read-back mismatch")
    except Exception:
        if created:
            output.unlink(missing_ok=True)
        raise
    print("[PASS] Parquet read-back validated")
    print("Snapshot:", snapshot)
    print("Customers:", table.num_rows)
    print("Columns:", table.num_columns)
    print("Target labels included: No")
    print("Athena bytes scanned:", execution.get("Statistics", {}).get("DataScannedInBytes", "Unknown"))
    print("Output:", output)
    print("INFERENCE FEATURE EXTRACTION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int)
    args = parser.parse_args()
    extract(args.snapshot_date, args.output, args.expected_rows)


if __name__ == "__main__":
    main()
