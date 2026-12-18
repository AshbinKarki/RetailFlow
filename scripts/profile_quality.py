import pandas as pd

df = pd.read_excel(
    "data/raw/Online Retail.xlsx",
    engine="openpyxl",
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
        "CustomerID": "string"
    }
)

# 1. Calculate missing values
print("\n--- MISSING VALUE REPORT ---")

missing_report = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": (
        df.isna().sum() / len(df) * 100
    ).round(2)
})

print(missing_report)

# 2. Investigate missing customer IDs
print("\n--- MISSING CUSTOMER ID EXAMPLES ---")

missing_customers = df[df["CustomerID"].isna()]

print(missing_customers.head(5).to_string(index=False))

# 3. Investigate identical records
print("\n--- DUPLICATE ANALYSIS ---")

print("Duplicate rows beyond first:", df.duplicated().sum())

duplicates = df[df.duplicated(keep=False)]

print("All rows involved in duplicates:", len(duplicates))

print(duplicates.head(10).to_string(index=False))

# 4. Investigate repeated invoice-product combinations
print("\n--- REPEATED INVOICE-PRODUCT PAIRS ---")

repeated_pairs = df.groupby(
    ["InvoiceNo", "StockCode"]

).size().reset_index(name="line_count")

repeated_pairs = repeated_pairs[
    repeated_pairs["line_count"] > 1
]

print(repeated_pairs.head(10))
print("Number of repeated pairs:", len(repeated_pairs))
