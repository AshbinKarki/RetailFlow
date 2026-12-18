# RetailFlow — 49-task roadmap

## 1. Environment and source setup (3)
- 1.1 Python virtual environment and dependency verification
- 1.2 Download and check the real retail workbook
- 1.3 Run the offline automated tests

## 2. Understand the data (4)
- 2.1 Grain, schema, data dictionary
- 2.2 Nulls, type anomalies, repeated-looking lines
- 2.3 Cancellations, credits, quantities, prices, metric definitions
- 2.4 Data quality profile and acceptance criteria

## 3. AWS foundations (5)
- 3.1 Verify Free Plan availability, remaining credit and cost controls
- 3.2 AWS CLI, region, secure authentication and least privilege
- 3.3 Terraform architecture and reviewed infrastructure plan
- 3.4 Create private S3 storage and controlled Athena workgroup
- 3.5 Verify Glue Catalog, IAM and a limited query; document costs

## 4. Python incremental ingestion (5)
- 4.1 Historical batch replay design and deterministic source identity
- 4.2 Local extraction and raw batch manifests
- 4.3 Upload bronze batches with Boto3
- 4.4 Retry, deduplication, idempotency and audit metadata
- 4.5 Source-to-bronze reconciliation and integration tests

## 5. PySpark processing (5)
- 5.1 Compatible Java and PySpark environment
- 5.2 Explicit schema, validation and typed columns
- 5.3 Business quality flags and quarantine policy
- 5.4 Partitioned Parquet to S3 silver and catalog registration
- 5.5 Incremental processing, local scale benchmark and optional short AWS Glue run

## 6. dbt foundations (5)
- 6.1 Install the compatible Athena adapter in an isolated environment
- 6.2 Declare and validate silver sources
- 6.3 Intermediate models and reference dependencies
- 6.4 Data tests, custom checks and business rules
- 6.5 Model build, lineage and documentation

## 7. Gold modeling and advanced dbt (4)
- 7.1 Transaction fact and dimensions with explicit grain
- 7.2 Revenue, customer, country, product and cancellations marts
- 7.3 Incremental models, late-arriving data and backfill
- 7.4 Reconcile metrics; create point-in-time customer features

## 8. Airflow orchestration (4)
- 8.1 Local Airflow environment (Docker or Linux/WSL)
- 8.2 DAG: ingest, transform, dbt build and validate
- 8.3 Retries, timeouts, logging and failure handling
- 8.4 Repeatability, backfills and end-to-end validation

## 9. Business intelligence (3)
- 9.1 KPIs, model connection or approved local export
- 9.2 Power BI report and validated charts
- 9.3 Business insights, caveats and recommendations

## 10. Data science (5)
- 10.1 Time-aware feature extraction and validation
- 10.2 RFM segmentation with scikit-learn and cluster evaluation
- 10.3 Future purchase/non-purchase classification with time-aware holdout
- 10.4 Revenue forecasting experiment with temporal baselines
- 10.5 Model evaluation, batch inference and reproducible outputs (MLflow/Optuna where justified)

## 11. Production engineering (4)
- 11.1 Reproducible Python and Docker environments
- 11.2 CI for source tests, Spark tests and dbt validation without exposing credentials
- 11.3 AWS access, audit logs, cost metrics and infrastructure review
- 11.4 Reliability, scalability benchmark and final validation

## 12. GitHub portfolio (2)
- 12.1 Technical README, architecture, dashboard and model evidence
- 12.2 Reproducibility demonstration, cost teardown checklist and interview talking points

The 49 tasks are planned milestones, not a claim of implementation. We will complete and verify each in sequence. Advanced managed services and ML tooling are included only when practical and justified.
