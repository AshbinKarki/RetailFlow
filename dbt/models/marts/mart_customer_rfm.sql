{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH snapshot AS (

    SELECT
        CAST(
            DATE_ADD('day', 1, MAX(invoice_date))
            AS DATE
        ) AS as_of_date

    FROM {{ ref('fct_transactions') }}

),

customer_activity AS (

    SELECT
        customer_id,

        MAX(CASE
            WHEN transaction_category = 'candidate_sales'
            THEN invoice_date
        END) AS last_purchase_date,

        COUNT(DISTINCT CASE
            WHEN transaction_category = 'candidate_sales'
            THEN invoice_no
        END) AS frequency,

        SUM(gross_sales_gbp) AS gross_sales_gbp,

        SUM(cancellation_credit_gbp)
            AS cancellation_credit_gbp,

        SUM(net_sales_gbp) AS monetary_gbp

    FROM {{ ref('fct_transactions') }}

    WHERE customer_id IS NOT NULL

    GROUP BY customer_id

    HAVING COUNT_IF(
        transaction_category = 'candidate_sales'
    ) > 0

),

rfm_metrics AS (

    SELECT
        c.*,
        s.as_of_date,

        DATE_DIFF(
            'day',
            c.last_purchase_date,
            s.as_of_date
        ) AS recency_days

    FROM customer_activity c

    CROSS JOIN snapshot s

),

rfm_scores AS (

    SELECT
        *,

        CAST(
            CEIL(5 * CUME_DIST() OVER (
                ORDER BY recency_days DESC
            )) AS INTEGER
        ) AS r_score,

        CAST(
            CEIL(5 * CUME_DIST() OVER (
                ORDER BY frequency ASC
            )) AS INTEGER
        ) AS f_score,

        CAST(
            CEIL(5 * CUME_DIST() OVER (
                ORDER BY monetary_gbp ASC
            )) AS INTEGER
        ) AS m_score

    FROM rfm_metrics

)

SELECT
    *,

    r_score + f_score + m_score AS total_rfm_score,

    CASE
        WHEN r_score >= 4
            AND f_score >= 4
            AND m_score >= 4
        THEN 'Champions'

        WHEN r_score >= 3
            AND f_score >= 4
        THEN 'Loyal Customers'

        WHEN r_score <= 2
            AND (f_score >= 3 OR m_score >= 4)
        THEN 'At Risk'

        WHEN r_score >= 4
            AND f_score <= 2
        THEN 'Recent Low Frequency'

        WHEN r_score <= 2
        THEN 'Dormant'

        ELSE 'Regular Customers'

    END AS customer_segment

FROM rfm_scores