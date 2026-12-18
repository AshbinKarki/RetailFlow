import pandas as pd
from decimal import Decimal

df = pd.read_excel(
    "data/raw/Online Retail.xlsx",
    engine="openpyxl",
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
        "CustomerID": "string"
    }
)

df["is_cancellation"] = (
    df["InvoiceNo"].str.upper().str.startswith("C", na=False)
)

df["is_negative_quantity"] = df["Quantity"] < 0

print("\n--- CANCELLATION AND QUANTITY ANALYSIS ---")

print(pd.crosstab(
    df["is_cancellation"],
    df["is_negative_quantity"]
))

print("\n--- UNIT PRICE ANALYSIS ---")

print("Zero prices:", (df["UnitPrice"] == 0).sum())
print("Negative prices:", (df["UnitPrice"] < 0).sum())
print("Positive prices:", (df["UnitPrice"] > 0).sum())

df["line_value"] = [
    Decimal(str(price)) * int(quantity)
    for price, quantity in zip(
        df["UnitPrice"],
        df["Quantity"]
    )
]

print("\n--- TRANSACTION VALUE EXAMPLES ---")

print(df[
    ["InvoiceNo", "Quantity", "UnitPrice", "line_value"]
].head(10))

positive_price = df["UnitPrice"] > 0

standard_invoice = df["InvoiceNo"].str.fullmatch(
    r"\d{6}", na=False
)

df["category"] = "review_other"

df.loc[
    standard_invoice &
    (df["Quantity"] > 0) &
    positive_price,
    "category"
] = "candidate_sales"

df.loc[
    df["is_cancellation"] &
    (df["Quantity"] < 0) &
    positive_price,
    "category"
] = "cancellation_credit"

df.loc[
    ~df["is_cancellation"] &
    (df["Quantity"] < 0) &
    positive_price,
    "category"
] = "other_negative_quantity"

df.loc[
    df["UnitPrice"] == 0,
    "category"
] = "zero_price"

df.loc[
    df["UnitPrice"] < 0,
    "category"
] = "negative_price"

print("\n--- TRANSACTION CATEGORY SUMMARY ---")

summary = df.groupby("category").agg(
    records=("category", "size"),
    signed_value_gbp=("line_value", "sum")
)

print(summary)

print("\nTotal classified records:", summary["records"].sum())
