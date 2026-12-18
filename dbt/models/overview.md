{% docs __overview__ %}

# RetailFlow — Retail Intelligence Platform

An end-to-end retail analytics and machine learning
platform built by Ashbin Karki.

## Architecture

UCI Online Retail Dataset → AWS S3 Bronze → PySpark
→ S3 Silver → Athena and dbt → Gold Analytics
→ Business Intelligence and Machine Learning

## Dataset Overview

- Original transaction lines: 541,909
- Identified customers: 4,372
- Unique stock codes: 4,070
- Transaction dates: 305
- Historical period: December 2010 to December 2011

## Business Metrics

- Gross sales: GBP 10,655,622.4840
- Cancellation credits: GBP -896,812.4900
- Net sales: GBP 9,758,809.9940

Net sales excludes exceptional accounting adjustments.
Net sales should not be interpreted as profit.

## Gold Data Models

| Model | Grain |
|---|---|
| fct_transactions | One transaction line |
| dim_customers | One identified customer |
| dim_products | One stock code |
| dim_date | One calendar day |
| mart_daily_sales | One observation day |
| mart_customer_rfm | One eligible customer |
| mart_product_performance | One stock code |
| mart_customer_features | One customer per snapshot |

## Data Quality

RetailFlow implements 40 automated dbt data tests,
including financial reconciliation, referential integrity,
composite key uniqueness and temporal feature validation.

## Machine Learning

The machine learning dataset contains 17,837 historical
customer snapshots. Features use a 90-day historical window
and labels describe purchases during the following 30 days.

Training, validation and testing are separated chronologically.

{% enddocs %}