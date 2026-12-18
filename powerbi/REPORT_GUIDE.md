# RetailFlow enterprise analytics

## Open the report

Open **[RetailFlow.pbip](RetailFlow.pbip)** in current Power BI Desktop. Close any existing instance of this project without overwriting externally edited files, then reopen. Do not open the original PBIX expecting these changes: it is an unchanged recovery copy.

## Implemented pages

1. **Executive Overview:** six KPI cards; shared-axis gross/net monthly trend; Top 10 countries; monthly cancellation rate; country and date slicers; preserved observation-window filter and partial December 2011 note.
2. **Customer Intelligence:** six snapshot KPIs; segment counts, net sales and contribution; customer-grain recency/frequency bubble chart; customer detail matrix; segment slicer; retention recommendations. This is the historical snapshot as of 10 December 2011, not a date-responsive re-segmentation.
3. **Product Performance:** six KPIs; Top 10 net sales and qualifying quantity; Top 10 absolute cancellation credits; revenue contribution and performance detail; product-key, country and date slicers. Product keys deliberately retain case-safe identity. Description is a second detail hierarchy level.

All pages use a 1600 × 1000 canvas, navy header, teal/navy/amber/red semantic palette, Segoe UI typography, white cards on slate canvas, and page navigation. Detail matrices intentionally scroll for thousands of records; charts are restricted to relevant segment counts or Top 10.

## Architecture and business definitions

Enhanced PBIR (definition.pbir 4.0) with TMDL import model. Existing financial measures, Athena connection and Power Query partitions, date configuration, relationships and original table definitions are preserved. Fourteen supplementary measures are inserted into the existing fact and RFM tables under `RetailFlow Analytics`; no tables or relationships are added.

- Gross/net sales and cancellation credits retain existing definitions. AOV remains **gross sales / qualifying sales orders**, not net sales / orders.
- RFM analyzed customers use distinct customer IDs; averages use customer-level snapshot rows. Cohort net sales sum monetary_gbp. Revenue contribution uses the selected segment cohort as denominator.
- Scatter bubbles group by customer ID and segment. Size clips negative net sales to zero; negative customers remain in the detail view but may not appear as visible bubbles. This is explicitly a positive-value size encoding, not a sign or profitability classification.
- Stock-code records count dimension product keys (catalog scope); products with sales count fact keys with candidate_sales qualification and respond to dates/countries. Single-direction relationships mean catalog count does not shrink with fact-only filters.
- Quantity uses candidate_sales only. Cancellation magnitude uses absolute credits, not a rate ranking.
- Detail cancellation rate is blank below **£1,000 gross sales**, an explicit presentation materiality rule rather than a validated business policy.
- Product revenue share uses all selected product dimension members while preserving date and country context.
- Stock codes include merchandise, postage, services, accounting and adjustments. No trusted merchandise classification exists in the inspected model, so nothing is silently excluded or reclassified.

## Regeneration

Requires Node.js 20+ and Microsoft `@microsoft/powerbi-report-authoring-cli` (installed version 0.5.0).

```powershell
node powerbi/scripts/build_report.cjs
powerbi-report-author validate powerbi/RetailFlow.Report
```

[build_report.cjs](scripts/build_report.cjs) is the stable entry point; [build_enterprise.cjs](scripts/build_enterprise.cjs) generates all pages, registers the reusable theme, inserts only missing supplemental measures, checks field references and layout. Stable identifiers prevent duplicates. Existing template files preserve schema versions. Rerunning replaces managed page visual definitions, so preserve manual edits separately. Make an external backup before regeneration and close Desktop first.

Theme is registered under `RetailFlow.Report/StaticResources/RegisteredResources/`, with a deterministic content-hash filename for cache invalidation. The base theme template is adapted from Microsoft's MIT-licensed skills-for-fabric repository. Theme registration, type-specific safeguards and explicit card formatting are validated using CLI metadata.

## Validation

### TMDL repair verification

The original generator inserted supplemental measures before table-level lineageTag properties. TMDL properties must belong to the current object's property section; child declarations must not interrupt it. Both fct_transactions and mart_customer_rfm were repaired by moving only their table lineageTag back immediately below the table declaration. Existing measure expressions and their indentation were not changed.

The generator now inserts missing measures before the first child declaration, after the table properties. Microsoft TmdlSerializer from the installed Power BI Desktop assembly successfully deserializes the entire repaired model: **13 tables, 10 relationships, 22 measures**. The original backup independently passes with 8 measures. Original content comparisons (ignoring blank-line separators) and recovery PBIX/relationship/model hashes pass.

Run supported model parsing separately from report JSON checks:

```powershell
./powerbi/scripts/validate_model.ps1
```

This verifies TMDL parsing and object-model construction, not DAX query results, source refresh, or rendered visuals. No successful Power BI rendering is claimed by this repair.

- CLI: **0 errors, 2 schema-unavailable warning groups**.
- Three ordered pages; 43 visuals; 73 direct semantic model references checked.
- All visual bounds and pairwise non-overlap checks pass.
- Generator rerun succeeds without duplicate pages, visuals or measures.
- Original PBIX, relationships and model metadata match external backup hashes. All pre-existing content in 13 TMDL table files remains unchanged; supplemental measures are additive.
- No AWS changes, service publishing, Git pushes or recovery-file modification.
- Local cache/settings ignore rules retained.

Full JSON Schema validation is limited: project declares report **3.4.0** and visualContainer **2.15.0**; Microsoft's published repository currently lists report through **3.3.0** and visualContainer through **2.13.0**. No schema declarations were downgraded. CLI metadata validation covers supported roles, formatting and references despite these missing schemas. See [cli-validation.json](cli-validation.json) and [validation-summary.json](validation-summary.json).

**Runtime status:** Desktop loading, new DAX execution, rendered text clipping, interactions and numerical totals are not established by static validation. The agent attempts the official local preview workflow after generation; consult the final chat result for that attempt. Final runtime verification must check the original total baselines: Gross £10,655,622.4840; Credits -£896,812.4900; Net £9,758,809.9940; Orders 19,959; Active Customers 4,338; AOV £533.8756; Cancellation Rate ~8.42%; Lines 541,909. These are user-provided expected values, not newly queried results.

## Official references

- [Microsoft report CLI skill](https://github.com/microsoft/skills-for-fabric/tree/main/skills/powerbi-report-cli)
- [PBIR schemas](https://github.com/microsoft/json-schemas/tree/main/fabric/item/report/definition)
- [Theme schemas](https://github.com/microsoft/powerbi-desktop-samples/tree/main/Report%20Theme%20JSON%20Schema)
