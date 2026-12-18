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

windowed_transactions AS (

    SELECT
        s.snapshot_date,
        s.dataset_split,
        f.customer_id,
        f.invoice_date,
        f.invoice_no,
        f.stock_code,
        f.gross_sales_gbp,
        f.cancellation_credit_gbp,
        f.net_sales_gbp,

        f.invoice_date < s.snapshot_date
            AS in_history,

        f.invoice_date >= DATE_ADD(
            'day', -30, s.snapshot_date
        ) AS in_recent_window,

        f.transaction_category = 'candidate_sales'
            AS is_sale,

        f.transaction_category = 'cancellation_credit'
            AS is_credit

    FROM snapshots s

    INNER JOIN {{ ref('fct_transactions') }} f
        ON f.invoice_date >= DATE_ADD(
            'day', -90, s.snapshot_date
        )
        AND f.invoice_date < DATE_ADD(
            'day', 30, s.snapshot_date
        )

    WHERE f.customer_id IS NOT NULL

),

expected AS (

    SELECT
        customer_id,
        snapshot_date,
        dataset_split,

        DATE_DIFF(
            'day',
            MAX(invoice_date) FILTER (
                WHERE in_history AND is_sale
            ),
            snapshot_date
        ) AS recency_days,

        COUNT(DISTINCT invoice_no) FILTER (
            WHERE in_history AND is_sale
        ) AS purchase_count_90d,

        COUNT(DISTINCT invoice_no) FILTER (
            WHERE in_history
                AND in_recent_window
                AND is_sale
        ) AS purchase_count_30d,

        COUNT(DISTINCT stock_code) FILTER (
            WHERE in_history AND is_sale
        ) AS unique_stock_codes_90d,

        COUNT_IF(in_history AND is_sale)
            AS sales_lines_90d,

        COUNT_IF(in_history AND is_credit)
            AS cancellation_lines_90d,

        SUM(gross_sales_gbp) FILTER (
            WHERE in_history
        ) AS gross_sales_90d,

        SUM(cancellation_credit_gbp) FILTER (
            WHERE in_history
        ) AS cancellation_credit_90d,

        SUM(net_sales_gbp) FILTER (
            WHERE in_history
        ) AS net_sales_90d,

        MAX(CASE
            WHEN NOT in_history AND is_sale
            THEN 1
            ELSE 0
        END) AS purchased_next_30d

    FROM windowed_transactions

    GROUP BY
        customer_id,
        snapshot_date,
        dataset_split

    HAVING COUNT_IF(in_history AND is_sale) > 0

)

SELECT
    COALESCE(e.customer_id, a.customer_id) AS customer_id,
    COALESCE(e.snapshot_date, a.snapshot_date) AS snapshot_date

FROM expected e

FULL OUTER JOIN {{ ref('mart_customer_features') }} a
    ON e.customer_id = a.customer_id
    AND e.snapshot_date = a.snapshot_date

WHERE
    e.customer_id IS NULL
    OR a.customer_id IS NULL
    OR a.dataset_split IS DISTINCT FROM e.dataset_split
    OR a.recency_days IS DISTINCT FROM e.recency_days
    OR a.recency_days NOT BETWEEN 1 AND 90
    OR a.purchase_count_90d IS DISTINCT FROM e.purchase_count_90d
    OR a.purchase_count_30d IS DISTINCT FROM e.purchase_count_30d
    OR a.unique_stock_codes_90d IS DISTINCT FROM e.unique_stock_codes_90d
    OR a.sales_lines_90d IS DISTINCT FROM e.sales_lines_90d
    OR a.cancellation_lines_90d IS DISTINCT FROM e.cancellation_lines_90d
    OR a.gross_sales_90d IS DISTINCT FROM e.gross_sales_90d
    OR a.cancellation_credit_90d IS DISTINCT FROM e.cancellation_credit_90d
    OR a.net_sales_90d IS DISTINCT FROM e.net_sales_90d
    OR a.average_order_value_90d IS DISTINCT FROM
        CAST(
            CAST(e.gross_sales_90d AS DECIMAL(24,4))
            / NULLIF(e.purchase_count_90d, 0)
            AS DECIMAL(18,2)
        )
    OR a.purchased_next_30d IS DISTINCT FROM e.purchased_next_30d
    OR a.label_window_end IS DISTINCT FROM
        CAST(DATE_ADD('day', 30, e.snapshot_date) AS DATE)