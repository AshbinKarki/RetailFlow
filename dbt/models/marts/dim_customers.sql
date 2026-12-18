{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH ranked_customers AS (

    SELECT
        customer_id,
        country,

        MIN(invoice_date) OVER (
            PARTITION BY customer_id
        ) AS first_observed_date,

        MAX(invoice_date) OVER (
            PARTITION BY customer_id
        ) AS last_observed_date,

        ROW_NUMBER() OVER (
            PARTITION BY customer_id
            ORDER BY
                invoice_timestamp DESC,
                source_sha256 DESC,
                source_row_number DESC
        ) AS row_num

    FROM {{ ref('fct_transactions') }}

    WHERE customer_id IS NOT NULL

)

SELECT
    customer_id,
    country AS latest_observed_country,
    first_observed_date,
    last_observed_date

FROM ranked_customers

WHERE row_num = 1