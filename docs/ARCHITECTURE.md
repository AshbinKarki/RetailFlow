# Architecture and technology selection

## Business goal

Reliable answers to retail revenue, order, cancellation, customer and product questions with reproducible analytical models and optional predictive outputs in the same platform.

## Component responsibilities

| Layer | Technology | Responsibility |
|---|---|---|
| Source | UCI historical workbook | Real retail transaction lines, replayed as simulated batches |
| Ingestion | Python, Boto3 | Validate source format, create deterministic batch manifests, upload files |
| Bronze | Amazon S3 | Immutable raw batches and manifests |
| Silver | PySpark | Cast types, set quality flags, handle malformed values, partition and write Parquet |
| Catalog | AWS Glue Data Catalog | Register explicit table schemas and partitions |
| Query | Amazon Athena | Run serverless SQL over S3 |
| Gold | dbt-athena, S3 | Fact and dimension models, reconciled KPI marts, point-in-time features, tests, lineage |
| Orchestrate | Apache Airflow | Schedule replay, manage dependencies, retries and backfills |
| Analytics | Power BI | Revenue, product, geography, customer and cancellation views |
| ML | scikit-learn | Customer segmentation, purchase-risk proxy and constrained forecasting experiment |
| Infrastructure | Terraform | Repeatable cloud configuration and reviewable plans |
| DevOps | Docker, GitHub Actions | Reproducible local environments and offline/CI validation |
| Governance | IAM, S3 encryption/access controls, AWS billing | Least privilege, confidentiality, cost monitoring and bounded resource use |

## Explicit architecture decision

The project ingests files directly into S3; there is no mandatory simulated transactional database. This reduces complexity and concentrates effort on the actual file-based source. Introducing an additional database or a streaming platform would require a separate justified use case.

dbt and PySpark solve different problems: the former builds and tests analytical SQL models on Athena; the latter processes source data into optimized, typed Parquet. This avoids redundant transformation logic.

Local development is still important: ingest and test fixture data before any AWS run; use a local Spark process initially, not a continuously running cluster. If applicable, a short, controlled AWS Glue job can later validate managed Spark execution under the account's available credits. No Redshift or Snowflake is required.

## Evidence to collect

- Source attribution, counts, quality issues, deterministic manifests and reconciliation
- Idempotent batch reruns and clear exception handling
- S3 partition layout, Athena query data scanned, bounded cost evidence
- dbt tests and lineage, business KPI definitions
- Airflow DAG and failed-task retry/backfill demonstration
- Power BI pages with validated values, exportable screenshots
- ML evaluation with time-aware separation and business interpretation
- Reproducible setup, tested CI, limitations and clear separation of real data from synthetic benchmarks
