SELECT
    customer_id,
    snapshot_date,
    COUNT(*) AS duplicate_count

FROM {{ ref('mart_customer_features') }}

GROUP BY
    customer_id,
    snapshot_date

HAVING COUNT(*) > 1