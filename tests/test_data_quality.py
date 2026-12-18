
"""Offline tests for RetailFlow transaction transformations."""

import os
import sys
from decimal import Decimal

import pytest
from pyspark.sql import SparkSession

from classify_transactions import transform_transactions


SOURCE_HASH = "a" * 64


@pytest.fixture(scope="module")
def spark():

    os.environ["PYSPARK_PYTHON"] = sys.executable

    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("RetailFlow-Unit-Tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )

    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()


@pytest.fixture(scope="module")
def transformed(spark):

    # Synthetic transactions, not actual customer records.

    source = spark.sql("""
        SELECT
            CAST(id AS BIGINT) AS source_row_number,
            invoice AS InvoiceNo,
            ' TEST01 ' AS StockCode,
            description AS Description,
            quantity AS Quantity,
            TIMESTAMP '2011-10-01 09:00:00' AS InvoiceDate,
            CAST(price AS DECIMAL(18,4)) AS UnitPrice,
            customer AS CustomerID,
            ' United Kingdom ' AS Country
        FROM VALUES
            (1, ' 123456 ', ' Product A ', 2, 2.50, ' 10001 '),
            (2, 'C123457', 'Product B', -2, 2.50, '10002'),
            (3, 'C123458', '', -1, 0.00, NULL),
            (4, 'C123459', 'Product D', -1, -2.00, '10004'),
            (5, '123460', 'Product E', -1, 3.00, '10005'),
            (6, 'C123461', 'Product F', 1, 3.00, '10006'),
            (7, 'c123462', 'Product G', -1, 1.25, '10007'),
            (8, 'A123463', 'Product H', 1, 4.00, '10008')
        AS t(id, invoice, description, quantity, price, customer)
    """)

    result = transform_transactions(
        source,
        SOURCE_HASH
    )

    rows = result.collect()

    return {
        row.source_row_number: row.asDict()
        for row in rows
    }


@pytest.mark.parametrize("row_id, expected", [

    (1, "candidate_sales"),
    (2, "cancellation_credit"),
    (3, "zero_price"),
    (4, "negative_price"),
    (5, "review_other"),
    (6, "review_other"),
    (7, "cancellation_credit"),
    (8, "review_other"),

])
def test_transaction_classification(
    transformed, row_id, expected
):

    assert (
        transformed[row_id]["transaction_category"]
        == expected
    )


def test_financial_calculations(transformed):

    expected = {
        1: Decimal("5.0000"),
        2: Decimal("-5.0000"),
        3: Decimal("0.0000"),
        4: Decimal("2.0000"),
        5: Decimal("-3.0000"),
        6: Decimal("3.0000"),
        7: Decimal("-1.2500"),
        8: Decimal("4.0000"),
    }

    for row_id, value in expected.items():

        assert (
            transformed[row_id]["line_value_gbp"]
            == value
        )

    assert sum(
        row["line_value_gbp"]
        for row in transformed.values()
    ) == Decimal("4.7500")


def test_missing_values_and_whitespace(transformed):

    first = transformed[1]

    assert first["invoice_no"] == "123456"
    assert first["stock_code"] == "TEST01"
    assert first["description"] == "Product A"
    assert first["customer_id"] == "10001"
    assert first["country"] == "United Kingdom"

    assert first["has_customer_id"] is True
    assert first["has_description"] is True

    missing = transformed[3]

    assert missing["customer_id"] is None
    assert missing["description"] is None
    assert missing["has_customer_id"] is False
    assert missing["has_description"] is False


def test_row_reconciliation_and_lineage(transformed):

    assert len(transformed) == 8

    assert set(transformed) == set(range(1, 9))

    for row in transformed.values():

        assert row["source_sha256"] == SOURCE_HASH

        assert str(row["invoice_date"]) == "2011-10-01"

    assert transformed[2]["is_cancellation"] is True

    assert transformed[7]["is_cancellation"] is True

    assert transformed[1]["is_cancellation"] is False
