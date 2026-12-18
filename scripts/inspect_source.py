"""Read and profile the UCI Online Retail source without modifying it."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

REQUIRED = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
ID_TYPES = {column: "string" for column in ["InvoiceNo", "StockCode", "CustomerID"]}


def profile(path: Path) -> dict:
    df = pd.read_excel(path, sheet_name=0, dtype=ID_TYPES, engine="openpyxl")
    missing_columns = sorted(set(REQUIRED) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    quantities = pd.to_numeric(df["Quantity"], errors="coerce")
    prices = pd.to_numeric(df["UnitPrice"], errors="coerce")
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce", format="mixed")
    invoices = df["InvoiceNo"].astype("string")
    valid_dates = dates.dropna()
    return {
        "source_file": path.name,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "standard_uci_row_count_matches": len(df) == 541909,
        "null_counts": {str(c): int(n) for c, n in df.isna().sum().items()},
        "identical_rows_beyond_first": int(df.duplicated().sum()),
        "unique_invoice_identifiers": int(invoices.nunique()),
        "cancellation_prefix_lines": int(invoices.str.upper().str.startswith("C", na=False).sum()),
        "negative_quantity_lines": int((quantities < 0).sum()),
        "nonpositive_unit_price_lines": int((prices <= 0).sum()),
        "invalid_nonmissing_quantities": int((quantities.isna() & df["Quantity"].notna()).sum()),
        "invalid_nonmissing_prices": int((prices.isna() & df["UnitPrice"].notna()).sum()),
        "invalid_nonmissing_dates": int((dates.isna() & df["InvoiceDate"].notna()).sum()),
        "min_invoice_date": None if valid_dates.empty else valid_dates.min().isoformat(),
        "max_invoice_date": None if valid_dates.empty else valid_dates.max().isoformat(),
        "note": "Quality observations only; no rows are changed or dropped. Duplicate-looking lines may be legitimate.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = profile(args.path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Source check failed: {exc}\n")
    report = json.dumps(result, indent=2, ensure_ascii=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
        print(f"Profile saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
