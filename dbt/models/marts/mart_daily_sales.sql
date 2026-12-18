{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH daily_transactions AS (

    SELECT
        invoice_date,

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

        COUNT(DISTINCT CASE
            WHEN transaction_category = 'candidate_sales'
            THEN customer_id
        END) AS identified_purchasing_customers,

        SUM(gross_sales_gbp) AS gross_sales_gbp,

        SUM(cancellation_credit_gbp)
            AS cancellation_credit_gbp,

        SUM(net_sales_gbp) AS net_sales_gbp

    FROM {{ ref('fct_transactions') }}

    GROUP BY invoice_date

)

SELECT
    d.invoice_date,
    d.calendar_year,
    d.calendar_quarter,
    d.month_number,
    d.month_name,
    d.day_name,
    d.year_month,
    d.is_weekend,

    COALESCE(t.transaction_lines, 0)
        AS transaction_lines,

    COALESCE(t.sales_lines, 0)
        AS sales_lines,

    COALESCE(t.cancellation_lines, 0)
        AS cancellation_lines,

    COALESCE(t.sales_invoices, 0)
        AS sales_invoices,

    COALESCE(t.identified_purchasing_customers, 0)
        AS identified_purchasing_customers,

    COALESCE(t.gross_sales_gbp, 0)
        AS gross_sales_gbp,

    COALESCE(t.cancellation_credit_gbp, 0)
        AS cancellation_credit_gbp,

    COALESCE(t.net_sales_gbp, 0)
        AS net_sales_gbp,

    CAST(
        CAST(t.gross_sales_gbp AS DECIMAL(24,4))
        / NULLIF(t.sales_invoices, 0)
        AS DECIMAL(18,2)
    ) AS average_order_value_gbp

FROM {{ ref('dim_date') }} d

LEFT JOIN daily_transactions t
    ON d.invoice_date = t.invoice_date

WHERE d.is_within_observation_window = TRUE