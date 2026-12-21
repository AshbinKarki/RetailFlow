
"""Prepare aggregate business analytics for the Streamlit demo."""

from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================
# 1. PROJECT CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = ROOT / "data" / "staged"

BUILD_DIR = (
    Path(os.environ["LOCALAPPDATA"])
    / "RetailFlow"
    / "streamlit-build"
    / "data"
)

MONEY_SCALE = 10_000

ALL_MARKETS = "All markets"

EXPECTED_ROWS = 541909

EXPECTED_CATEGORIES = {
    "candidate_sales": 530103,
    "cancellation_credit": 9288,
    "zero_price": 2515,
    "negative_price": 2,
    "review_other": 1,
}

REQUIRED_COLUMNS = [
    "source_row_number",
    "source_sha256",
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_timestamp",
    "customer_id",
    "country",
    "line_value_gbp",
    "transaction_category",
]

print("=" * 65)
print("RETAILFLOW BUSINESS ANALYTICS PREPARATION")
print("=" * 65)


# ============================================
# 2. READ LOCAL SILVER PARQUET
# ============================================

files = sorted(
    SOURCE_DIR.rglob("*.parquet")
)

if not files:

    raise FileNotFoundError(
        "No local Silver Parquet files found."
    )

frames = []

for path in files:

    parquet = pq.ParquetFile(path)

    missing = (
        set(REQUIRED_COLUMNS)
        - set(parquet.schema_arrow.names)
    )

    if missing:

        raise RuntimeError(
            f"Missing columns in {path.name}: {missing}"
        )

    frames.append(
        parquet.read(
            columns=REQUIRED_COLUMNS
        ).to_pandas()
    )

df = pd.concat(
    frames,
    ignore_index=True
)

del frames

print("\nParquet files:", len(files))
print("Transaction records:", len(df))

if len(df) != EXPECTED_ROWS:

    raise RuntimeError(
        "Historical transaction row count mismatch."
    )

if df["source_row_number"].isna().any():

    raise RuntimeError(
        "Missing source row identifiers."
    )

if not df["source_row_number"].is_unique:

    raise RuntimeError(
        "Duplicate source row identifiers."
    )

if df["source_sha256"].nunique(dropna=False) != 1:

    raise RuntimeError(
        "Unexpected source dataset lineage."
    )

if df[
    [
        "invoice_no",
        "stock_code",
        "country",
        "invoice_timestamp",
        "quantity",
        "line_value_gbp",
        "transaction_category",
    ]
].isna().any().any():

    raise RuntimeError(
        "Missing required transaction values."
    )

category_counts = (
    df["transaction_category"]
    .value_counts()
    .to_dict()
)

if category_counts != EXPECTED_CATEGORIES:

    raise RuntimeError(
        f"Transaction category mismatch: {category_counts}"
    )

print("[PASS] Historical row count verified")
print("[PASS] Source row uniqueness verified")
print("[PASS] Transaction categories verified")


# ============================================
# 3. PREPARE ANALYTICAL COLUMNS
# ============================================

for column in [
    "invoice_no",
    "stock_code",
    "customer_id",
    "country",
    "description",
]:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

df["timestamp"] = pd.to_datetime(
    df["invoice_timestamp"],
    utc=True,
    errors="raise"
).dt.tz_convert(None)

df["date"] = (
    df["timestamp"].dt.normalize()
)

df["month"] = (
    df["date"]
    .dt.to_period("M")
    .astype(str)
)

df["weekday"] = (
    df["timestamp"].dt.dayofweek
)

df["hour"] = (
    df["timestamp"].dt.hour
)

df["market"] = df["country"]

if ALL_MARKETS in df["market"].unique():

    raise RuntimeError(
        "Reserved market name already exists."
    )

# Preserve the original four-decimal
# financial precision using scaled integers.

df["line_scaled"] = (
    df["line_value_gbp"]
    .map(lambda value: int(value * MONEY_SCALE))
    .astype("int64")
)

is_sale = df[
    "transaction_category"
].eq("candidate_sales")

is_credit = df[
    "transaction_category"
].eq("cancellation_credit")

df["sales_line"] = is_sale.astype(int)

df["credit_line"] = is_credit.astype(int)

df["gross_scaled"] = df[
    "line_scaled"
].where(is_sale, 0)

df["credit_scaled"] = df[
    "line_scaled"
].where(is_credit, 0)

df["net_scaled"] = (
    df["gross_scaled"]
    + df["credit_scaled"]
)

df["sale_invoice"] = df[
    "invoice_no"
].where(is_sale)

df["purchasing_customer"] = df[
    "customer_id"
].where(is_sale)

df["sold_product"] = df[
    "stock_code"
].where(is_sale)

df["purchase_date"] = df[
    "date"
].where(is_sale)

df["sold_quantity"] = df[
    "quantity"
].where(is_sale, 0).astype("int64")

df["credited_quantity"] = (
    -df["quantity"].where(is_credit, 0)
).astype("int64")

print("[PASS] Analytical columns prepared")


# ============================================
# 4. EXECUTIVE KPI CALCULATIONS
# ============================================

gross_sales = int(
    df["gross_scaled"].sum()
) / MONEY_SCALE

cancellation_credit = int(
    df["credit_scaled"].sum()
) / MONEY_SCALE

net_sales = int(
    df["net_scaled"].sum()
) / MONEY_SCALE

orders = int(
    df["sale_invoice"].nunique()
)

customers = int(
    df["purchasing_customer"].nunique()
)

products = int(
    df["sold_product"].nunique()
)

average_order_value = (
    gross_sales / orders
)

cancellation_rate = (
    abs(cancellation_credit)
    / gross_sales
    * 100
)

metrics = {
    "transaction_lines": int(len(df)),
    "sales_lines": int(is_sale.sum()),
    "cancellation_lines": int(is_credit.sum()),
    "gross_sales_gbp": gross_sales,
    "cancellation_credit_gbp": cancellation_credit,
    "net_sales_gbp": net_sales,
    "sales_invoices": orders,
    "purchasing_customers": customers,
    "products_sold": products,
    "average_order_value_gbp": round(
        average_order_value, 2
    ),
    "cancellation_rate_pct": round(
        cancellation_rate, 2
    ),
    "start_date": (
        df["date"].min().date().isoformat()
    ),
    "end_date": (
        df["date"].max().date().isoformat()
    ),
    "country_count": int(
        df["country"].nunique()
    ),
    "historical_data": True,
}

print("\n===== EXECUTIVE METRICS =====")

for name, value in metrics.items():

    print(f"{name}: {value}")

# Compare against previously verified results.

expected = {
    "gross_sales_gbp": 10655622.484,
    "cancellation_credit_gbp": -896812.49,
    "sales_invoices": 19959,
    "purchasing_customers": 4338,
    "products_sold": 3921,
}

for key, expected_value in expected.items():

    if not np.isclose(
        metrics[key],
        expected_value,
        rtol=0,
        atol=0.0001
    ):

        raise RuntimeError(
            f"KPI mismatch for {key}: "
            f"{metrics[key]} != {expected_value}"
        )

print("[PASS] Executive KPIs reconciled")


# ============================================
# 5. REUSABLE AGGREGATION FUNCTIONS
# ============================================

def convert_money(frame):

    result = frame.copy()

    for source, target in [
        ("gross_scaled", "gross_sales_gbp"),
        ("credit_scaled", "cancellation_credit_gbp"),
        ("net_scaled", "net_sales_gbp"),
    ]:

        if source in result.columns:

            result[target] = (
                result.pop(source) / MONEY_SCALE
            )

    return result


def aggregate_sales(frame, keys):

    result = (
        frame.groupby(
            keys,
            observed=True,
            dropna=False
        )
        .agg(
            transaction_lines=("invoice_no", "size"),
            sales_lines=("sales_line", "sum"),
            cancellation_lines=("credit_line", "sum"),
            sales_invoices=("sale_invoice", "nunique"),
            purchasing_customers=(
                "purchasing_customer",
                "nunique"
            ),
            products_sold=("sold_product", "nunique"),
            gross_scaled=("gross_scaled", "sum"),
            credit_scaled=("credit_scaled", "sum"),
            net_scaled=("net_scaled", "sum"),
            sold_quantity=("sold_quantity", "sum"),
            credited_quantity=(
                "credited_quantity",
                "sum"
            ),
        )
        .reset_index()
    )

    result = convert_money(result)

    result["average_order_value_gbp"] = (
        result["gross_sales_gbp"]
        / result["sales_invoices"].replace(0, np.nan)
    )

    result["cancellation_rate_pct"] = (
        100
        * result["cancellation_credit_gbp"].abs()
        / result["gross_sales_gbp"].replace(0, np.nan)
    )

    return result


def aggregate_by_market(frame, keys):

    country_results = aggregate_sales(
        frame,
        keys + ["market"]
    )

    all_market_results = aggregate_sales(
        frame.assign(market=ALL_MARKETS),
        keys + ["market"]
    )

    return pd.concat(
        [country_results, all_market_results],
        ignore_index=True
    )


# ============================================
# 6. DAILY AND MONTHLY SALES
# ============================================

daily_sales = aggregate_by_market(
    df,
    ["date"]
)

monthly_sales = aggregate_by_market(
    df,
    ["month"]
)

print("\n[PASS] Daily sales prepared")
print("[PASS] Monthly sales prepared")


# ============================================
# 7. PERIOD AND COUNTRY KPI SNAPSHOTS
# ============================================

# Distinct customer and invoice counts cannot
# safely be calculated by summing daily counts.

# Calculate exact KPIs for each supported
# time window and individual market.

last_date = df["date"].max()

first_date = df["date"].min()

last_month = last_date.replace(day=1)

period_frames = []

for period, months in [
    ("3M", 3),
    ("6M", 6),
    ("12M", 12),
    ("All", None),
]:

    if months is None:

        start_date = first_date

    else:

        start_date = max(
            first_date,
            last_month - pd.DateOffset(
                months=months - 1
            )
        )

    period_data = df.loc[
        df["date"].between(
            start_date,
            last_date
        )
    ]

    summary = aggregate_by_market(
        period_data,
        []
    )

    summary["period"] = period

    summary["start_date"] = start_date

    summary["end_date"] = last_date

    period_frames.append(summary)

period_kpis = pd.concat(
    period_frames,
    ignore_index=True
)

print("[PASS] Exact period KPIs prepared")


# ============================================
# 8. PURCHASING ACTIVITY HEATMAP
# ============================================

sales_only = df.loc[is_sale].copy()

heatmap_keys = [
    "month",
    "market",
    "weekday",
    "hour",
]

heatmap_country = (
    sales_only.groupby(
        heatmap_keys,
        observed=True
    )
    .size()
    .reset_index(name="sales_lines")
)

heatmap_all = (
    sales_only.assign(market=ALL_MARKETS)
    .groupby(
        heatmap_keys,
        observed=True
    )
    .size()
    .reset_index(name="sales_lines")
)

heatmap = pd.concat(
    [heatmap_country, heatmap_all],
    ignore_index=True
)

print("[PASS] Purchasing heatmap prepared")


# ============================================
# 9. PRODUCT PERFORMANCE
# ============================================

# Match the existing dbt dim_products rule:
# prefer the latest available non-null
# product description.

product_descriptions = (
    df.assign(
        has_description=df["description"].notna()
    )
    .sort_values(
        [
            "stock_code",
            "has_description",
            "timestamp",
            "source_row_number",
        ],
        ascending=[
            True,
            False,
            False,
            False,
        ]
    )
    .drop_duplicates(
        subset=["stock_code"],
        keep="first"
    )
    [["stock_code", "description"]]
    .rename(
        columns={
            "description": "product_description"
        }
    )
)

product_descriptions[
    "product_description"
] = product_descriptions[
    "product_description"
].fillna("Unknown description")


def aggregate_products(frame, keys):

    result = (
        frame.groupby(
            keys,
            observed=True
        )
        .agg(
            transaction_lines=("invoice_no", "size"),
            sales_lines=("sales_line", "sum"),
            cancellation_lines=("credit_line", "sum"),
            sales_invoices=("sale_invoice", "nunique"),
            sold_quantity=("sold_quantity", "sum"),
            credited_quantity=(
                "credited_quantity",
                "sum"
            ),
            gross_scaled=("gross_scaled", "sum"),
            credit_scaled=("credit_scaled", "sum"),
            net_scaled=("net_scaled", "sum"),
        )
        .reset_index()
    )

    result = convert_money(result)

    result["net_quantity"] = (
        result["sold_quantity"]
        - result["credited_quantity"]
    )

    result["cancellation_rate_pct"] = (
        100
        * result["cancellation_credit_gbp"].abs()
        / result["gross_sales_gbp"].replace(0, np.nan)
    )

    return result


product_performance = aggregate_products(
    df,
    ["stock_code"]
)

product_performance = (
    product_performance.merge(
        product_descriptions,
        on="stock_code",
        how="left",
        validate="one_to_one"
    )
    .sort_values(
        "net_sales_gbp",
        ascending=False
    )
    .reset_index(drop=True)
)

product_monthly = aggregate_products(
    df,
    ["stock_code", "month"]
)

print("[PASS] Product performance prepared")

print("[PASS] Product monthly trends prepared")


# ============================================
# 10. RFM CUSTOMER SEGMENTATION
# ============================================

# Reproduce the existing Gold RFM business
# rules at the full historical snapshot date.

as_of_date = (
    last_date + pd.Timedelta(days=1)
)

rfm = (
    df.loc[df["customer_id"].notna()]
    .groupby(
        "customer_id",
        observed=True
    )
    .agg(
        last_purchase_date=(
            "purchase_date",
            "max"
        ),
        frequency=("sale_invoice", "nunique"),
        gross_scaled=("gross_scaled", "sum"),
        credit_scaled=("credit_scaled", "sum"),
        net_scaled=("net_scaled", "sum"),
    )
    .reset_index()
)

rfm = rfm.loc[
    rfm["frequency"] > 0
].copy()

rfm["recency_days"] = (
    as_of_date - rfm["last_purchase_date"]
).dt.days


def cumulative_score(series, ascending):

    # Equivalent to CEIL(5 * CUME_DIST()).
    # Maximum rank handles tied values.

    ranks = series.rank(
        method="max",
        ascending=ascending
    ).astype("int64")

    n = len(series)

    return (5 * ranks + n - 1) // n


rfm["r_score"] = cumulative_score(
    rfm["recency_days"],
    ascending=False
)

rfm["f_score"] = cumulative_score(
    rfm["frequency"],
    ascending=True
)

rfm["m_score"] = cumulative_score(
    rfm["net_scaled"],
    ascending=True
)

r = rfm["r_score"]
f = rfm["f_score"]
m = rfm["m_score"]

conditions = [
    (r >= 4) & (f >= 4) & (m >= 4),
    (r >= 3) & (f >= 4),
    (r <= 2) & ((f >= 3) | (m >= 4)),
    (r >= 4) & (f <= 2),
    (r <= 2),
]

segments = [
    "Champions",
    "Loyal Customers",
    "At Risk",
    "Recent Low Frequency",
    "Dormant",
]

rfm["customer_segment"] = np.select(
    conditions,
    segments,
    default="Regular Customers"
)

rfm["monetary_gbp"] = (
    rfm["net_scaled"] / MONEY_SCALE
)

# Export segment-level statistics only.
# Never export the customer_id column.

rfm_summary = (
    rfm.groupby(
        "customer_segment",
        observed=True
    )
    .agg(
        customers=("customer_id", "size"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary_gbp=("monetary_gbp", "mean"),
        median_monetary_gbp=("monetary_gbp", "median"),
        gross_scaled=("gross_scaled", "sum"),
        credit_scaled=("credit_scaled", "sum"),
        net_scaled=("net_scaled", "sum"),
    )
    .reset_index()
)

rfm_summary = convert_money(rfm_summary)

rfm_summary["customer_share_pct"] = (
    100
    * rfm_summary["customers"]
    / len(rfm)
)

rfm_summary["as_of_date"] = as_of_date

rfm_scores = (
    rfm.groupby(
        [
            "r_score",
            "f_score",
            "m_score",
            "customer_segment"
        ],
        observed=True
    )
    .size()
    .reset_index(name="customers")
)

print("[PASS] RFM segmentation prepared")

print("\n===== RFM SEGMENTS =====")

print(
    rfm_summary[
        ["customer_segment", "customers"]
    ].to_string(index=False)
)


# ============================================
# 11. VALIDATE ANALYTICAL OUTPUTS
# ============================================

if len(rfm) != customers:

    raise RuntimeError(
        "RFM customer count mismatch."
    )

if int(rfm_summary["customers"].sum()) != customers:

    raise RuntimeError(
        "RFM segment reconciliation failed."
    )

if len(product_performance) != 4070:

    raise RuntimeError(
        "Product dimension count mismatch."
    )

if not np.isclose(
    product_performance["net_sales_gbp"].sum(),
    net_sales,
    rtol=0,
    atol=0.0001
):

    raise RuntimeError(
        "Product revenue reconciliation failed."
    )

all_daily = daily_sales.loc[
    daily_sales["market"] == ALL_MARKETS
]

all_monthly = monthly_sales.loc[
    monthly_sales["market"] == ALL_MARKETS
]

for frame in [all_daily, all_monthly]:

    if int(
        frame["transaction_lines"].sum()
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            "Aggregated row count mismatch."
        )

    if not np.isclose(
        frame["net_sales_gbp"].sum(),
        net_sales,
        rtol=0,
        atol=0.0001
    ):

        raise RuntimeError(
            "Aggregated revenue mismatch."
        )

all_heatmap = heatmap.loc[
    heatmap["market"] == ALL_MARKETS
]

if int(
    all_heatmap["sales_lines"].sum()
) != int(is_sale.sum()):

    raise RuntimeError(
        "Heatmap sales line reconciliation failed."
    )

full_period = period_kpis.loc[
    period_kpis["period"].eq("All")
    & period_kpis["market"].eq(ALL_MARKETS)
]

if len(full_period) != 1:

    raise RuntimeError(
        "Full-period KPI record missing."
    )

if int(
    full_period["purchasing_customers"].iloc[0]
) != customers:

    raise RuntimeError(
        "Full-period customer reconciliation failed."
    )

print("\n[PASS] Revenue reconciled")

print("[PASS] Customer segments reconciled")

print("[PASS] Product metrics reconciled")

print("[PASS] Heatmap reconciled")

print("[PASS] Period KPIs reconciled")


# ============================================
# 12. EXPORT AGGREGATED DATASETS
# ============================================

assets = {
    "daily_sales.parquet": daily_sales,
    "monthly_sales.parquet": monthly_sales,
    "period_kpis.parquet": period_kpis,
    "purchase_heatmap.parquet": heatmap,
    "product_performance.parquet": product_performance,
    "product_monthly.parquet": product_monthly,
    "rfm_segments.parquet": rfm_summary,
    "rfm_scores.parquet": rfm_scores,
}

restricted_columns = {
    "customer_id",
    "invoice_no",
    "source_row_number",
    "source_sha256",
    "purchasing_customer",
    "sale_invoice",
}

for filename, frame in assets.items():

    restricted = (
        restricted_columns & set(frame.columns)
    )

    if restricted:

        raise RuntimeError(
            f"Restricted columns in {filename}: "
            f"{restricted}"
        )

BUILD_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for filename, frame in assets.items():

    destination = BUILD_DIR / filename

    frame.to_parquet(
        destination,
        index=False,
        compression="snappy"
    )

    print(
        "[PASS] Exported:",
        filename,
        "| Rows:",
        len(frame)
    )

(
    BUILD_DIR / "executive_metrics.json"
).write_text(
    json.dumps(
        metrics,
        indent=4,
        allow_nan=False
    ),
    encoding="utf-8"
)

quality_summary = {
    "source_records": len(df),
    "local_parquet_files": len(files),
    "unique_source_rows": int(
        df["source_row_number"].nunique()
    ),
    "missing_customer_ids": int(
        df["customer_id"].isna().sum()
    ),
    "missing_descriptions": int(
        df["description"].isna().sum()
    ),
    "transaction_categories": {
        key: int(value)
        for key, value in category_counts.items()
    },
    "financial_reconciliation": "PASS",
    "customer_reconciliation": "PASS",
    "product_reconciliation": "PASS",
    "heatmap_reconciliation": "PASS",
    "customer_identifiers_exported": False,
    "aws_accessed": False,
}

(
    BUILD_DIR / "data_quality_summary.json"
).write_text(
    json.dumps(
        quality_summary,
        indent=4
    ),
    encoding="utf-8"
)


# ============================================
# 13. FINAL SUMMARY
# ============================================

print("\n" + "=" * 65)

print("BUSINESS ANALYTICS BUNDLE SUMMARY")

print("=" * 65)

for path in sorted(BUILD_DIR.iterdir()):

    if path.is_file():

        print(
            path.name,
            "|",
            round(
                path.stat().st_size / (1024 ** 2),
                4
            ),
            "MB"
        )

print("\nBuild location:", BUILD_DIR)

print("Customer identifiers exported: No")

print("Original transactions exported: No")

print("AWS services accessed: No")

print("Files uploaded to GitHub: No")

print("\nBUSINESS ANALYTICS PREPARATION COMPLETED")
