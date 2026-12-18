
import time
from pathlib import Path
from datetime import date
from decimal import Decimal

import boto3
import pyarrow as pa
import pyarrow.parquet as pq


# 1. AWS configuration
AWS_PROFILE = "retailflow-analytics"
AWS_REGION = "us-east-2"
WORKGROUP = "retailflow-analytics"
DATABASE = "retailflow_gold"
TABLE = "mart_customer_features"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"


# 2. Define the dataset schema
SCHEMA = pa.schema([
    ("customer_id", pa.string()),
    ("snapshot_date", pa.date32()),
    ("dataset_split", pa.string()),
    ("recency_days", pa.int64()),
    ("purchase_count_90d", pa.int64()),
    ("purchase_count_30d", pa.int64()),
    ("unique_stock_codes_90d", pa.int64()),
    ("sales_lines_90d", pa.int64()),
    ("cancellation_lines_90d", pa.int64()),
    ("gross_sales_90d", pa.decimal128(38, 4)),
    ("cancellation_credit_90d", pa.decimal128(38, 4)),
    ("net_sales_90d", pa.decimal128(38, 4)),
    ("average_order_value_90d", pa.decimal128(18, 2)),
    ("label_window_end", pa.date32()),
    ("purchased_next_30d", pa.int32()),
])


# 3. Convert Athena values into Python data types
def convert_value(value, data_type):

    if value is None:
        return None

    if pa.types.is_integer(data_type):
        return int(value)

    if pa.types.is_decimal(data_type):
        return Decimal(value)

    if pa.types.is_date(data_type):
        return date.fromisoformat(value)

    return value


# 4. Execute the extraction
def main():

    session = boto3.Session(
        profile_name=AWS_PROFILE,
        region_name=AWS_REGION
    )

    athena = session.client("athena")

    columns = ", ".join(SCHEMA.names)

    query = f"""
        SELECT {columns}
        FROM {DATABASE}.{TABLE}
        ORDER BY snapshot_date, customer_id
    """

    print("Submitting Athena query...")

    response = athena.start_query_execution(
        QueryString=query,
        QueryExecutionContext={
            "Database": DATABASE,
            "Catalog": "AwsDataCatalog"
        },
        WorkGroup=WORKGROUP
    )

    query_id = response["QueryExecutionId"]

    print(f"Query execution ID: {query_id}")

    # 5. Wait for query completion
    deadline = time.monotonic() + 300

    while True:

        execution = athena.get_query_execution(
            QueryExecutionId=query_id
        )

        status = execution["QueryExecution"]["Status"]
        state = status["State"]

        print(f"Query status: {state}")

        if state == "SUCCEEDED":
            break

        if state in ("FAILED", "CANCELLED"):
            reason = status.get("StateChangeReason", "Unknown")
            raise RuntimeError(f"Athena query {state}: {reason}")

        if time.monotonic() >= deadline:
            athena.stop_query_execution(
                QueryExecutionId=query_id
            )
            raise TimeoutError("Athena query exceeded 300 seconds")

        time.sleep(2)

    # 6. Retrieve all pages of results
    paginator = athena.get_paginator("get_query_results")

    records = []
    first_row = True

    for page in paginator.paginate(
        QueryExecutionId=query_id
    ):

        for row in page["ResultSet"]["Rows"]:

            values = [
                item.get("VarCharValue")
                for item in row["Data"]
            ]

            # Skip the header row once
            if first_row:
                first_row = False

                if values != SCHEMA.names:
                    raise ValueError("Unexpected Athena columns")

                continue

            if len(values) != len(SCHEMA):
                raise ValueError("Unexpected row length")

            record = {
                field.name: convert_value(value, field.type)
                for field, value in zip(SCHEMA, values)
            }

            records.append(record)

        print(f"Retrieved {len(records):,} rows")

    # 7. Convert records into an Arrow table
    table = pa.Table.from_pylist(
        records,
        schema=SCHEMA
    )

    # 8. Basic validation
    if table.num_rows != 17837:
        raise ValueError(
            f"Expected 17837 rows, received {table.num_rows}"
        )

    if table.num_columns != 15:
        raise ValueError("Unexpected number of columns")

    # 9. Save the Parquet dataset
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pq.write_table(
        table,
        OUTPUT_PATH,
        compression="snappy"
    )

    print("\nExtraction completed successfully")
    print(f"Total rows: {table.num_rows:,}")
    print(f"Total columns: {table.num_columns}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
