SELECT *
FROM {{ ref('mart_customer_rfm') }}

WHERE
    recency_days IS NULL
    OR recency_days < 1
    OR frequency IS NULL
    OR frequency < 1
    OR last_purchase_date IS NULL
    OR as_of_date IS NULL
    OR last_purchase_date >= as_of_date
    OR recency_days IS DISTINCT FROM
        DATE_DIFF('day', last_purchase_date, as_of_date)
    OR total_rfm_score IS DISTINCT FROM
        r_score + f_score + m_score
    OR gross_sales_gbp IS NULL
    OR gross_sales_gbp <= 0
    OR cancellation_credit_gbp IS NULL
    OR cancellation_credit_gbp > 0
    OR monetary_gbp IS DISTINCT FROM
        gross_sales_gbp + cancellation_credit_gbp