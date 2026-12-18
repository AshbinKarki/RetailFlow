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

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- DATA GRAIN ---")
print("Total transaction lines:", len(df))
print("Unique invoice identifiers:", df["InvoiceNo"].nunique())

first_invoice = df["InvoiceNo"].iloc[0]

print("\n--- RECORDS FOR FIRST INVOICE ---")
print(df[df["InvoiceNo"] == first_invoice].to_string(index=False))
