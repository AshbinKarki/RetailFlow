{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

SELECT
    CONCAT(
        source_sha256,
        ':',
        CAST(source_row_number AS VARCHAR)
    ) AS transaction_line_id,

    source_row_number,
    source_sha256,

    invoice_no,
    stock_code,
    customer_id,
    invoice_date,
    invoice_timestamp,
    country,

    quantity,
    unit_price_gbp,
    line_value_gbp,

    transaction_category,
    is_cancellation,
    has_customer_id,

    CASE
        WHEN transaction_category = 'candidate_sales'
        THEN line_value_gbp
        ELSE CAST(0 AS DECIMAL(29,4))
    END AS gross_sales_gbp,

    CASE
        WHEN transaction_category = 'cancellation_credit'
        THEN line_value_gbp
        ELSE CAST(0 AS DECIMAL(29,4))
    END AS cancellation_credit_gbp,

    CASE
        WHEN transaction_category IN (
            'candidate_sales',
            'cancellation_credit'
        )
        THEN line_value_gbp
        ELSE CAST(0 AS DECIMAL(29,4))
    END AS net_sales_gbp

FROM {{ ref('stg_transactions') }}