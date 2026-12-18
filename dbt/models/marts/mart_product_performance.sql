{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH product_activity AS (

    SELECT
        stock_code,

        COUNT(*) AS transaction_lines,

        COUNT_IF(
            transaction_category = 'candidate_sales'
        ) AS sales_lines,

        COUNT_IF(
            transaction_category = 'cancellation_credit'
        ) AS cancellation_lines,

        COUNT(DISTINCT CASE
            WHEN transaction_category = 'candidate_sales'
            THEN invoice_no
        END) AS sales_invoices,

        SUM(CASE
            WHEN transaction_category = 'candidate_sales'
            THEN CAST(quantity AS BIGINT)
            ELSE 0
        END) AS sold_quantity,

        SUM(CASE
            WHEN transaction_category = 'cancellation_credit'
            THEN -CAST(quantity AS BIGINT)
            ELSE 0
        END) AS credited_quantity,

        SUM(gross_sales_gbp) AS gross_sales_gbp,

        SUM(cancellation_credit_gbp)
            AS cancellation_credit_gbp,

        SUM(net_sales_gbp) AS net_sales_gbp

    FROM {{ ref('fct_transactions') }}

    GROUP BY stock_code

)

SELECT
    p.stock_code,
    p.product_description,
    p.has_description,

    a.transaction_lines,
    a.sales_lines,
    a.cancellation_lines,
    a.sales_invoices,

    a.sold_quantity,
    a.credited_quantity,

    a.sold_quantity - a.credited_quantity
        AS net_quantity,

    a.gross_sales_gbp,
    a.cancellation_credit_gbp,
    a.net_sales_gbp,

    CAST(
        100.0 * ABS(
            CAST(a.cancellation_credit_gbp AS DOUBLE)
        )
        / NULLIF(
            CAST(a.gross_sales_gbp AS DOUBLE), 0
        )
        AS DECIMAL(18,2)
    ) AS credit_to_gross_pct

FROM product_activity a

INNER JOIN {{ ref('dim_products') }} p
    ON a.stock_code = p.stock_code