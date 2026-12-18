WITH expected AS (

    SELECT
        COUNT(*) AS total_lines,

        SUM(CASE
            WHEN transaction_category = 'candidate_sales'
            THEN line_value_gbp
            ELSE DECIMAL '0.0000'
        END) AS gross_sales,

        SUM(CASE
            WHEN transaction_category = 'cancellation_credit'
            THEN line_value_gbp
            ELSE DECIMAL '0.0000'
        END) AS credits,

        SUM(CASE
            WHEN transaction_category IN (
                'candidate_sales',
                'cancellation_credit'
            )
            THEN line_value_gbp
            ELSE DECIMAL '0.0000'
        END) AS net_sales

    FROM {{ source('silver', 'transactions') }}

),

actual AS (

    SELECT
        'fct_transactions' AS model_name,
        COUNT(*) AS total_lines,
        SUM(gross_sales_gbp) AS gross_sales,
        SUM(cancellation_credit_gbp) AS credits,
        SUM(net_sales_gbp) AS net_sales
    FROM {{ ref('fct_transactions') }}

    UNION ALL

    SELECT
        'mart_daily_sales',
        SUM(transaction_lines),
        SUM(gross_sales_gbp),
        SUM(cancellation_credit_gbp),
        SUM(net_sales_gbp)
    FROM {{ ref('mart_daily_sales') }}

    UNION ALL

    SELECT
        'mart_product_performance',
        SUM(transaction_lines),
        SUM(gross_sales_gbp),
        SUM(cancellation_credit_gbp),
        SUM(net_sales_gbp)
    FROM {{ ref('mart_product_performance') }}

)

SELECT
    a.*,
    e.total_lines AS expected_lines,
    e.gross_sales AS expected_gross_sales,
    e.credits AS expected_credits,
    e.net_sales AS expected_net_sales

FROM actual a
CROSS JOIN expected e

WHERE
    e.total_lines = 0
    OR a.total_lines IS DISTINCT FROM e.total_lines
    OR a.gross_sales IS DISTINCT FROM e.gross_sales
    OR a.credits IS DISTINCT FROM e.credits
    OR a.net_sales IS DISTINCT FROM e.net_sales