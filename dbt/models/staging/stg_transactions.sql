SELECT
    source_row_number,
    source_sha256,
    invoice_no,
    stock_code,
    description,
    quantity,
    invoice_timestamp,
    CAST(invoice_date AS DATE) AS invoice_date,
    unit_price_gbp,
    line_value_gbp,
    customer_id,
    country,
    is_cancellation,
    has_customer_id,
    has_description,
    transaction_category

FROM {{ source('silver', 'transactions') }}