{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH snapshots AS (

    SELECT *
    FROM (
        VALUES
            (DATE '2011-03-01', 'train'),
            (DATE '2011-04-01', 'train'),
            (DATE '2011-05-01', 'train'),
            (DATE '2011-06-01', 'train'),
            (DATE '2011-07-01', 'train'),
            (DATE '2011-08-01', 'train'),
            (DATE '2011-09-01', 'train'),
            (DATE '2011-10-01', 'validation'),
            (DATE '2011-11-01', 'test')
    ) AS t(snapshot_date, dataset_split)

),

historical_features AS (

    SELECT
        s.snapshot_date,
        s.dataset_split,
        f.customer_id,

        DATE_DIFF(
            'day',
            MAX(CASE
                WHEN f.transaction_category = 'candidate_sales'
                THEN f.invoice_date
            END),
            s.snapshot_date
        ) AS recency_days,

        COUNT(DISTINCT CASE
            WHEN f.transaction_category = 'candidate_sales'
            THEN f.invoice_no
        END) AS purchase_count_90d,

        COUNT(DISTINCT CASE
            WHEN f.transaction_category = 'candidate_sales'
                AND f.invoice_date >= DATE_ADD(
                    'day', -30, s.snapshot_date
                )
            THEN f.invoice_no
        END) AS purchase_count_30d,

        COUNT(DISTINCT CASE
            WHEN f.transaction_category = 'candidate_sales'
            THEN f.stock_code
        END) AS unique_stock_codes_90d,

        COUNT_IF(
            f.transaction_category = 'candidate_sales'
        ) AS sales_lines_90d,

        COUNT_IF(
            f.transaction_category = 'cancellation_credit'
        ) AS cancellation_lines_90d,

        SUM(f.gross_sales_gbp)
            AS gross_sales_90d,

        SUM(f.cancellation_credit_gbp)
            AS cancellation_credit_90d,

        SUM(f.net_sales_gbp)
            AS net_sales_90d

    FROM snapshots s

    INNER JOIN {{ ref('fct_transactions') }} f
        ON f.invoice_date >= DATE_ADD(
            'day', -90, s.snapshot_date
        )
        AND f.invoice_date < s.snapshot_date

    WHERE f.customer_id IS NOT NULL

    GROUP BY
        s.snapshot_date,
        s.dataset_split,
        f.customer_id

    HAVING COUNT_IF(
        f.transaction_category = 'candidate_sales'
    ) > 0

),

future_purchases AS (

    SELECT
        s.snapshot_date,
        f.customer_id

    FROM snapshots s

    INNER JOIN {{ ref('fct_transactions') }} f
        ON f.invoice_date >= s.snapshot_date
        AND f.invoice_date < DATE_ADD(
            'day', 30, s.snapshot_date
        )

    WHERE
        f.customer_id IS NOT NULL
        AND f.transaction_category = 'candidate_sales'

    GROUP BY
        s.snapshot_date,
        f.customer_id

)

SELECT
    h.customer_id,
    CAST(h.snapshot_date AS DATE) AS snapshot_date,
    h.dataset_split,

    h.recency_days,
    h.purchase_count_90d,
    h.purchase_count_30d,
    h.unique_stock_codes_90d,
    h.sales_lines_90d,
    h.cancellation_lines_90d,
    h.gross_sales_90d,
    h.cancellation_credit_90d,
    h.net_sales_90d,

    CAST(
        CAST(h.gross_sales_90d AS DECIMAL(24,4))
        / NULLIF(h.purchase_count_90d, 0)
        AS DECIMAL(18,2)
    ) AS average_order_value_90d,

    CAST(
        DATE_ADD('day', 30, h.snapshot_date)
        AS DATE
    ) AS label_window_end,

    CASE
        WHEN p.customer_id IS NOT NULL THEN 1
        ELSE 0
    END AS purchased_next_30d

FROM historical_features h

LEFT JOIN future_purchases p
    ON h.customer_id = p.customer_id
    AND h.snapshot_date = p.snapshot_date