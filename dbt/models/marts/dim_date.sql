{{ config(
    materialized='table',
    table_type='hive',
    format='parquet'
) }}

WITH date_bounds AS (

    SELECT
        CAST(MIN(invoice_date) AS DATE) AS first_observed_date,
        CAST(MAX(invoice_date) AS DATE) AS last_observed_date

    FROM {{ ref('fct_transactions') }}

),

calendar AS (

    SELECT
        CAST(calendar_day AS DATE) AS invoice_date,
        first_observed_date,
        last_observed_date

    FROM date_bounds

    CROSS JOIN UNNEST(
        SEQUENCE(
            CAST(
                DATE_TRUNC('year', first_observed_date)
                AS DATE
            ),
            CAST(
                DATE_ADD(
                    'day',
                    -1,
                    DATE_ADD(
                        'year',
                        1,
                        DATE_TRUNC('year', last_observed_date)
                    )
                )
                AS DATE
            ),
            INTERVAL '1' DAY
        )
    ) AS t(calendar_day)

)

SELECT
    CAST(invoice_date AS DATE) AS invoice_date,

    YEAR(invoice_date) AS calendar_year,
    QUARTER(invoice_date) AS calendar_quarter,
    MONTH(invoice_date) AS month_number,

    DATE_FORMAT(
        CAST(invoice_date AS TIMESTAMP),
        '%M'
    ) AS month_name,

    DAY(invoice_date) AS day_of_month,

    DAY_OF_WEEK(invoice_date) AS day_of_week,

    DATE_FORMAT(
        CAST(invoice_date AS TIMESTAMP),
        '%W'
    ) AS day_name,

    DATE_FORMAT(
        CAST(invoice_date AS TIMESTAMP),
        '%Y-%m'
    ) AS year_month,

    CAST(
        DATE_TRUNC('month', invoice_date)
        AS DATE
    ) AS month_start,

    DAY_OF_WEEK(invoice_date) IN (6, 7) AS is_weekend,

    invoice_date BETWEEN first_observed_date
        AND last_observed_date AS is_within_observation_window

FROM calendar