# RetailFlow Power BI

Open [RetailFlow.pbip](RetailFlow.pbip) in Power BI Desktop.

The three-page report includes Executive Overview, Customer Intelligence and Product Performance, a registered enterprise theme, and repeatable generation.

See [REPORT_GUIDE.md](REPORT_GUIDE.md) for architecture, metric definitions, regeneration, completed validation and remaining runtime checks.

## Final display refinements

The stable generator now runs [refine_report.cjs](scripts/refine_report.cjs). Product charts, slicer and detail rows use an imported `product_display_label` (stock code + description). Power Query groups stock codes with `Comparer.OrdinalIgnoreCase` before model encoding, sorts their original hexadecimal keys ordinally and adds `[case variant N]` for collisions. It neither filters nor aggregates the returned dimension rows, and checks row preservation and case-insensitive label uniqueness. Existing product_key generation and relationships remain unchanged; the transaction table is untouched.

**Reopen the project and refresh the product dimension before using the new label column.** The expected counts remain 4,070 products and 541,909 transaction lines; no live refresh/count query was performed in this refinement pass. Validate these totals after refresh. The new query has not yet been executed against Athena here.

AOV and Cancellation Value Rate display two decimal places. The latter uses its full name. Country labels use full GBP values with two decimal places instead of millions; sales trend interpolation is explicitly linear. Layout, theme and navigation are preserved.

Validation: entire model deserialized with Microsoft TmdlSerializer (13 tables, 10 relationships, 22 measures); report CLI returned zero errors and the two previously documented schema warnings. These refinements have not yet been visually verified in Desktop.
