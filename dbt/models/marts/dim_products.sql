{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH cleaned_products AS (

    SELECT
        stock_code,
        NULLIF(TRIM(description), '') AS clean_description,
        invoice_date,
        invoice_timestamp,
        source_sha256,
        source_row_number

    FROM {{ ref('stg_transactions') }}

    WHERE stock_code IS NOT NULL

),

ranked_products AS (

    SELECT
        stock_code,
        clean_description,

        MIN(invoice_date) OVER (
            PARTITION BY stock_code
        ) AS first_observed_date,

        MAX(invoice_date) OVER (
            PARTITION BY stock_code
        ) AS last_observed_date,

        ROW_NUMBER() OVER (
            PARTITION BY stock_code
            ORDER BY
                CASE
                    WHEN clean_description IS NULL THEN 1
                    ELSE 0
                END,
                invoice_timestamp DESC,
                source_sha256 DESC,
                source_row_number DESC
        ) AS row_num

    FROM cleaned_products

)

SELECT
    stock_code,

    COALESCE(
        clean_description,
        'Unknown description'
    ) AS product_description,

    clean_description IS NOT NULL AS has_description,

    first_observed_date,
    last_observed_date

FROM ranked_products

WHERE row_num = 1