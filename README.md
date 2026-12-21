
# RetailFlow — End-to-End Retail Intelligence & ML Platform
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retailflow-ashbin.streamlit.app)
[![GitHub](https://img.shields.io/badge/Source_Code-GitHub-181717?logo=github)](https://github.com/AshbinKarki/RetailFlow)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-Cloud-FF9900)
![PySpark](https://img.shields.io/badge/PySpark-4.3-E25A1C?logo=apachespark&logoColor=white)
![dbt](https://img.shields.io/badge/dbt-Analytics_Engineering-FF694B?logo=dbt&logoColor=white)
![Airflow](https://img.shields.io/badge/Airflow-3.4-017CEE?logo=apacheairflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-IaC-844FBA?logo=terraform&logoColor=white)
![Power BI](https://img.shields.io/badge/Power_BI-Business_Intelligence-F2C811)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2)
![Tests](https://img.shields.io/badge/Local_Tests-83_Passed-brightgreen)
[![RetailFlow CI](https://github.com/AshbinKarki/RetailFlow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AshbinKarki/RetailFlow/actions/workflows/ci.yml)

## Live Interactive Demo

**[Launch RetailFlow](https://retailflow-ashbin.streamlit.app)**

Explore seven interactive dashboards covering executive KPIs, sales analytics, customer segmentation, product performance, machine learning predictions, campaign targeting, and MLOps.

The application includes real-time model inference, calibrated customer purchase probabilities, and SHAP-based feature explanations using hypothetical customer scenarios.

No installation or AWS credentials are required to explore the demonstration. The application may take a moment to start after inactivity.

## Project Overview

RetailFlow is an end-to-end retail analytics and machine learning platform that transforms raw transactional data into business intelligence, customer behavioral insights, and actionable purchase propensity predictions.

The project simulates a production-oriented retail data platform by integrating cloud infrastructure, distributed data processing, analytics engineering, statistical analysis, machine learning, business intelligence, and automated workflow orchestration.

RetailFlow processes 541,909 historical retail transactions using a Bronze-Silver-Gold data architecture on AWS and delivers analytical data marts, interactive Power BI dashboards, and calibrated customer-level purchase probabilities.

The platform emphasizes reproducibility, data quality, temporal leakage prevention, model governance, secure cloud access, and defensive pipeline orchestration.

## Business Problem

Retail businesses generate large volumes of transactional data but often face challenges converting that information into actionable decisions.

RetailFlow addresses four business questions:

1. How is the business performing across revenue, orders, products, and customer segments?
2. Which customers are most valuable based on historical purchasing behavior?
3. Which customers are likely to purchase within the next 30 days?
4. How can marketing teams prioritize a limited customer outreach budget using predictive analytics?

The platform connects descriptive, diagnostic, predictive, and decision-support analytics within a unified workflow.

## Key Results

| Metric | Result |
|---|---:|
| Historical transaction records | 541,909 |
| Daily Bronze batches | 305 |
| Daily Silver batches | 305 |
| Bronze-to-Silver storage reduction | Approximately 72.6% |
| dbt models | 9 |
| Physical Gold tables | 8 |
| dbt data quality tests | 40 passed |
| Historical ML feature snapshots | 17,837 |
| Operational model features | 7 |
| Historical inference customers | 2,151 |
| Predicted purchasers | 1,194 |
| High-priority customers | 431 |
| Automated pytest tests | 83 passed |
| End-to-end orchestrated tasks | 20 |
| Observed end-to-end execution time | 6 minutes 32 seconds |
| Existing S3 objects safely verified during publishing | 610 |
| New objects uploaded during idempotency test | 0 |

Execution times are observed results from the local development environment and are not production performance guarantees.

## System Architecture

RetailFlow integrates cloud data infrastructure, distributed processing, analytics engineering, business intelligence, machine learning, and automated workflow orchestration.

### Final RetailFlow Architecture

<p align="center">
  <img src="docs/images/architecture/retailflow_architecture.svg" alt="RetailFlow System Architecture" width="850">
</p>

### Architecture at a Glance

| Component | Result |
|---|---:|
| Historical transactions | 541,909 |
| Bronze CSV batches | 305 |
| Silver Parquet batches | 305 |
| Storage reduction | 72.6% |
| Gold analytical tables | 8 |
| dbt quality tests | 40 |
| ML feature snapshots | 17,837 |
| Customers scored | 2,151 |
| Priority customers | 431 |
| Orchestrated tasks | 20 |
| Automated pytest tests | 83 passed locally |

### High-Level Architecture

The following diagram illustrates the complete data flow from raw retail transactions to analytical dashboards and customer purchase predictions.

```mermaid
flowchart TD
    A[UCI Online Retail Dataset] --> B[Python Ingestion]
    B --> C[AWS S3 Bronze Layer]
    C --> D[PySpark Transformation]
    D --> E[AWS S3 Silver Layer]
    E --> F[AWS Glue Data Catalog]
    F --> G[Amazon Athena and dbt]
    G --> H[Gold Analytical Tables]

    H --> I[Power BI Dashboards]
    H --> J[Point-in-Time ML Features]
    J --> K[Model Development]
    K --> L[Optuna and MLflow]
    L --> M[Frozen Random Forest Model]
    M --> N[Calibrated Batch Inference]
    J --> N
    N --> O[Customer Purchase Predictions]

    P[Apache Airflow] -. Orchestration .-> B
    P -. Orchestration .-> D
    P -. Quality Gates .-> G
    P -. Orchestration .-> N

    Q[Terraform] -. Infrastructure .-> C
    Q -. Infrastructure .-> F
    Q -. Infrastructure .-> G

    R[GitHub Actions] --> S[Pytest and Syntax Validation]
```

<details>
<summary><b>View Detailed Technical Architecture</b></summary>

The detailed architecture covers infrastructure, data processing, analytical models, machine learning, batch inference, orchestration, security, and testing.

```mermaid
flowchart TD

    subgraph SOURCE["Data Source"]
        A["UCI Online Retail<br/>541,909 Transactions"]
    end

    subgraph PROCESSING["Local Data Processing"]

        B["Python Ingestion<br/>Batch Manifests and SHA-256"]

        D["PySpark Transformation<br/>Schema Enforcement<br/>Business Rules and Validation"]

    end

    subgraph AWS["AWS Cloud Data Platform"]

        C[("S3 Bronze Layer<br/>305 CSV Batches")]

        E[("S3 Silver Layer<br/>305 Parquet Batches<br/>72.6% Storage Reduction")]

        F["AWS Glue Data Catalog"]

        G["Amazon Athena and dbt<br/>9 Models and 40 Tests"]

        H[("S3 Gold Layer<br/>8 Physical Tables")]

        E --> G --> H

        F -. Metadata .-> E
        F -. Metadata .-> H
        F -. Catalog .-> G

    end

    A --> B
    B --> C
    C --> D
    D --> E

    subgraph BI["Business Intelligence"]

        I["Power BI and DAX"]

        I --> I1["Executive Overview"]
        I --> I2["Customer Intelligence"]
        I --> I3["Product Performance"]

    end

    H --> I

    subgraph ML["Machine Learning and MLOps"]

        J["Point-in-Time Feature Snapshots<br/>17,837 Samples"]

        K["Exploratory Data Analysis"]

        L["Model Development<br/>Logistic Regression - RF - XGBoost"]

        M["Optuna<br/>Temporal Cross-Validation"]

        N["Probability Calibration<br/>and Threshold Selection"]

        O["Held-Out Model Evaluation<br/>ROC-AUC: 0.7016<br/>Average Precision: 0.6742"]

        P["SHAP Model Explainability"]

        Q["MLflow Experiment Tracking"]

        R["Frozen Random Forest<br/>Version 1.0.0"]

        J --> K --> L --> M --> N --> O --> R

        O --> P
        M --> Q
        O --> Q

    end

    H --> J

    subgraph INFERENCE["Historical Batch Inference"]

        S["Athena Feature Extraction<br/>7 Operational Model Features"]

        T["Feature Schema and Quality Validation"]

        U["Calibrated Batch Scoring"]

        V["Prediction Quality Validation"]

        W["2,151 Customers Scored<br/>1,194 Predicted Purchasers<br/>431 Priority Customers"]

        S --> T --> U --> V --> W

    end

    H --> S
    R --> U

    subgraph ORCHESTRATION["Apache Airflow and Docker"]

        X["Master End-to-End DAG"]

        Y["Data Engineering DAG<br/>9 Tasks"]

        Z["Gold Quality Gate"]

        AA["Machine Learning DAG<br/>6 Tasks"]

        X --> Y --> Z --> AA

    end

    Y -. Orchestrates .-> B
    Y -. Orchestrates .-> D
    Z -. Validates Existing Gold .-> H
    AA -. Orchestrates .-> S

    subgraph INFRA["Infrastructure and Security"]

        AB["Terraform Infrastructure as Code"]

        AC["IAM Roles<br/>Temporary Credentials"]

        AD["S3 Encryption<br/>Public Access Blocking"]

        AE["Isolated Gold Rebuild Test<br/>8 Tables and 40 Tests"]

        AB --> AC
        AB --> AD
        AB --> AE

    end

    AB -. Provisions .-> C
    AB -. Provisions .-> F
    AB -. Provisions .-> G

    E --> AE

    subgraph CI["Software Quality and Continuous Integration"]

        AF["GitHub Actions"]

        AG["Python 3.13 and Java 21"]

        AH["83 Automated Pytest Tests<br/>All Passed Locally"]

        AF --> AG --> AH

    end

    classDef source fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef processing fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef bronze fill:#92400E,stroke:#78350F,color:#FFFFFF
    classDef silver fill:#475569,stroke:#334155,color:#FFFFFF
    classDef gold fill:#CA8A04,stroke:#A16207,color:#FFFFFF
    classDef ml fill:#EDE9FE,stroke:#7C3AED,color:#3B0764
    classDef bi fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef airflow fill:#CFFAFE,stroke:#0891B2,color:#164E63
    classDef infra fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef ci fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A source
    class B,D processing
    class C bronze
    class E silver
    class H gold
    class J,K,L,M,N,O,P,Q,R,S,T,U,V,W ml
    class I,I1,I2,I3 bi
    class X,Y,Z,AA airflow
    class AB,AC,AD,AE infra
    class AF,AG,AH ci
```

</details>

### Architectural Design Decisions

| Design decision | Implementation |
|---|---|
| Medallion Architecture | Bronze, Silver and Gold data layers |
| Distributed Processing | PySpark schema enforcement and transformations |
| Cloud Analytics | Amazon Athena, AWS Glue and dbt |
| Data Quality | 40 dbt tests and transaction reconciliation |
| Temporal Integrity | Point-in-time features and chronological validation |
| Model Governance | Frozen model, checksums and calibrated inference |
| Explainable AI | SHAP feature importance and individual explanations |
| Experiment Tracking | MLflow and Optuna |
| Defensive Orchestration | Airflow dependencies and quality gates |
| Infrastructure Isolation | Dedicated Gold rebuild test environment |
| Cloud Security | IAM roles, encryption and temporary credentials |
| Continuous Integration | GitHub Actions and 83 locally passing pytest tests |

The operational Airflow workflow validates existing Gold tables
before machine learning inference. Gold rebuilding is tested
separately in an isolated environment.


GitHub Actions CI has been successfully executed on an Ubuntu runner with Python 3.13 and Java 21, confirming cross-platform automated testing.

Automatic AWS deployment is intentionally disabled.



## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, SQL, PowerShell |
| Cloud infrastructure | AWS S3, Athena, Glue, IAM |
| Infrastructure as Code | Terraform |
| Distributed data processing | Apache Spark, PySpark |
| Data storage | CSV, Apache Parquet |
| Analytics engineering | dbt, SQL |
| Statistical analysis | pandas, NumPy, SciPy |
| Machine learning | scikit-learn, Random Forest, XGBoost |
| Hyperparameter optimization | Optuna |
| Model explainability | SHAP |
| Experiment tracking | MLflow |
| Business intelligence | Power BI, DAX, TMDL |
| Workflow orchestration | Apache Airflow |
| Containerization | Docker, Docker Compose |
| Automated testing | pytest |
| Continuous integration | GitHub Actions |
| Version control | Git, GitHub |

## Dataset

RetailFlow uses the publicly available UCI Online Retail dataset containing transactions from a UK-based online retailer between December 2010 and December 2011.

Dataset source:

https://archive.ics.uci.edu/dataset/352/online+retail

| Column | Description |
|---|---|
| InvoiceNo | Transaction invoice identifier |
| StockCode | Product identifier |
| Description | Product description |
| Quantity | Number of items |
| InvoiceDate | Transaction timestamp |
| UnitPrice | Unit price in British pounds |
| CustomerID | Customer identifier |
| Country | Customer country |

The original dataset is not committed to this repository. Users must obtain it separately from the original source and review its applicable usage terms.

## Data Engineering

### Bronze Layer — Raw Data Ingestion

- Preserves the original transactional records.
- Splits historical transactions into 305 daily batches.
- Generates batch manifests and SHA-256 checksums.
- Uses conditional S3 writes to prevent accidental overwrites.
- Supports safe historical replay and integrity verification.

### Silver Layer — Data Transformation

PySpark is used to perform:

- Schema enforcement and explicit data type conversion.
- Missing-value handling and string normalization.
- Transaction and cancellation classification.
- Financial calculations using decimal data types.
- Data lineage and source checksum preservation.
- Date-based partitioning.
- Conversion from CSV to Apache Parquet.
- Row reconciliation and data quality validation.

The transformation preserves all 541,909 transaction records while classifying records according to their business meaning.

Missing customer identifiers are retained for transaction-level analytics but excluded where customer-level modeling requires a valid identifier.

### Gold Layer — Analytics Engineering

dbt transforms Silver data into business-ready dimensional models and analytical data marts using Amazon Athena.

The Gold layer contains eight physical tables and one ephemeral staging model.

| Model | Purpose |
|---|---|
| stg_transactions | Standardized staging model |
| dim_customers | Customer dimension |
| dim_products | Product dimension |
| dim_date | Calendar dimension |
| fct_transactions | Transaction fact table |
| mart_customer_rfm | Customer RFM analytics |
| mart_customer_features | Point-in-time ML feature snapshots |
| mart_daily_sales | Daily business performance |
| mart_product_performance | Product-level analytics |

Forty dbt tests validate schema integrity, business rules, financial reconciliation, customer snapshot grain, and temporal consistency.

## Business Intelligence

RetailFlow includes a Power BI project with three analytical pages.

### Executive Overview

- Revenue and net sales
- Order volume
- Average order value
- Revenue trends
- Geographic performance
- Cancellation analysis

![Executive Overview](docs/screenshots/powerbi/executive_overview.png)

### Customer Intelligence

- Customer segmentation
- Recency, Frequency, and Monetary analysis
- Purchasing behavior
- Customer contribution to revenue

![Customer Intelligence](docs/screenshots/powerbi/customer_intelligence.png)

### Product Performance

- Product-level sales performance
- Revenue contribution
- Product demand
- Cancellation patterns

![Product Performance](docs/screenshots/powerbi/product_performance.png)

The Power BI report and semantic model are maintained in source-controlled PBIP, PBIR, and TMDL formats.

## Machine Learning

### Objective

Predict whether an eligible customer will make a qualifying purchase within the next 30 days using only information available before the prediction snapshot.

This is formulated as a binary classification problem.

### Feature Engineering

The final model uses seven historical behavioral features:

| Feature | Description |
|---|---|
| recency_days | Days since the most recent qualifying purchase |
| purchase_count_90d | Historical purchase count over 90 days |
| purchase_count_30d | Historical purchase count over 30 days |
| sales_lines_90d | Historical sales transaction lines |
| cancellation_lines_90d | Historical cancellation transaction lines |
| gross_sales_90d | Historical gross customer spending |
| average_order_value_90d | Historical average order value |

### Temporal Validation Strategy

A chronological split is used instead of a random train-test split.

| Dataset | Snapshot period | Samples |
|---|---|---:|
| Training | March–September 2011 | 13,225 |
| Validation | October 2011 | 2,151 |
| Held-out testing | November 2011 | 2,461 |
| Total | | 17,837 |

Features are calculated using historical information preceding each snapshot. Target labels are derived from the subsequent 30-day outcome window.

Model tuning uses temporal validation folds to reduce future-information leakage.

### Model Development

The model development process includes:

- Exploratory data analysis.
- Feature distribution and relationship analysis.
- Baseline model comparison.
- Logistic Regression.
- Random Forest.
- XGBoost.
- Optuna hyperparameter optimization.
- Temporal cross-validation.
- Sigmoid probability calibration.
- Validation-based classification threshold selection.
- Held-out evaluation.
- SHAP model explainability.
- MLflow experiment tracking.

An optimized Random Forest was selected and frozen as model version 1.0.0.

### Held-Out Model Performance

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7016 |
| Average precision | 0.6742 |
| Accuracy | 0.6115 |
| Precision | 0.5340 |
| Recall | 0.7434 |
| F1-score | 0.6215 |
| Brier score | 0.2216 |
| Log loss | 0.6353 |
| Frozen classification threshold | 0.238361 |

Model performance reflects historical held-out data and does not guarantee future predictive performance.

### Business Targeting Strategy

Rather than treating classification accuracy as the sole measure of success, RetailFlow also evaluates customer prioritization.

On the held-out test dataset:

- The top 20% of ranked customers consisted of 493 customers.
- This group contained 361 actual purchasers.
- The strategy captured approximately 34.19% of all actual purchasers.
- Purchaser capture lift was approximately 1.71x relative to random targeting.

This is an observed ranking improvement on historical data, not an experimentally measured increase in campaign revenue or causal marketing impact.

### Model Explainability

SHAP is used to investigate the contribution of behavioral features to model predictions.

![SHAP Global Feature Importance](docs/images/shap/shap_global_importance.png)

![SHAP Summary Plot](docs/images/shap/shap_beeswarm.png)

SHAP explanations support model interpretation but do not establish causal relationships.

<details>
<summary>Explore individual predictions and feature relationships</summary>

![SHAP Feature Dependence](docs/images/shap/shap_dependence.png)

![High Purchase Propensity](docs/images/shap/shap_high_propensity_waterfall.png)

![Low Purchase Propensity](docs/images/shap/shap_low_propensity_waterfall.png)

![Classification Decision Boundary](docs/images/shap/shap_decision_boundary_waterfall.png)


</details>


### Model Governance and Batch Inference

The operational inference workflow includes:

- Frozen model and configuration checksums.
- Dependency version verification.
- Strict feature schema validation.
- Missing-value and duplicate-customer rejection.
- Historical feature consistency checks.
- Calibrated probability generation.
- Deterministic customer ranking.
- Top-20-percent customer targeting.
- Prediction quality validation.
- Model version and scoring timestamp metadata.

Windows and Linux inference outputs were compared and matched within numerical floating-point tolerance.

The historical replay scored 2,151 customers without using target labels or retraining the model.

The serialized model binary is intentionally excluded from Git. Local model-generation and artifact preparation are required before executing operational inference.

## Workflow Orchestration

Apache Airflow coordinates three primary workflows.

### Data Engineering Pipeline

`retailflow_data_pipeline`

Handles environment validation, Bronze preparation, protected ingestion, Silver transformation, publishing verification, and Gold data quality testing.

![Data Engineering Pipeline](docs/screenshots/airflow_data_pipeline_success.png)

Successfully processed 541,909 historical transactions across nine orchestrated tasks.

### Machine Learning Pipeline

`retailflow_ml_pipeline`

Extracts historical inference features from Athena, validates feature consistency, scores customers using the frozen model, and verifies prediction quality.

![Machine Learning Pipeline](docs/screenshots/airflow_ml_pipeline_success.png)

Successfully scored 2,151 customers using the frozen and calibrated Random Forest model.


### End-to-End Pipeline

`retailflow_end_to_end_pipeline`

Coordinates the Data Engineering and Machine Learning pipelines using explicit dependency and quality gates.

Machine learning inference is triggered only after successful upstream data validation.

![Airflow End-to-End Pipeline](docs/screenshots/airflow_end_to_end_success.png)

The observed end-to-end execution completed 20 tasks across three DAGs in approximately 6 minutes and 32 seconds.

Automatic scheduling is intentionally disabled because this project uses historical data, temporary AWS credentials, and a local Docker deployment.

## Reliability and Data Quality

RetailFlow implements several production-oriented engineering practices.

| Practice | Implementation |
|---|---|
| Idempotency | Conditional S3 writes |
| Data integrity | SHA-256 checksums and manifests |
| Data reconciliation | Source and transformed row-count comparisons |
| Data quality | PySpark checks and dbt tests |
| Temporal integrity | Point-in-time ML features |
| Reproducibility | Pinned dependencies and frozen model configuration |
| Failure handling | Airflow upstream task protection |
| Retry handling | Bounded task retries |
| Execution isolation | Separate runtime workspaces |
| Model governance | Model versioning and checksums |
| Infrastructure isolation | Dedicated Gold rebuild test environment |

### Protected Publishing

A repeated historical publishing run verified 305 Bronze and 305 Silver batches without creating or overwriting existing data objects.

### Isolated Gold Rebuild

A separate Glue database, Athena workgroup, IAM role, and S3 prefix were created using Terraform.

Eight test tables were rebuilt successfully, and all 40 dbt tests passed.

Before-and-after inventory comparisons confirmed that existing Gold table metadata and the observed S3 object inventory remained unchanged.

This isolated rebuild test is separate from the main Airflow historical verification workflow.

<details>
<summary>View protected publishing and failure-handling evidence</summary>

![Protected Publishing](docs/screenshots/airflow_publish_success.png)

![Failure Handling](docs/screenshots/airflow_failure_handling.png)

![Retry Validation](docs/screenshots/airflow_retry_validation.png)


</details>


## Automated Testing and Continuous Integration

The repository includes 83 automated pytest tests.

| Test suite | Tests |
|---|---:|
| Source data inspection | 2 |
| Inference input validation | 26 |
| Prediction quality validation | 16 |
| Data Engineering transformations | 11 |
| Orchestration quality gates | 28 |
| Total | 83 |

The complete suite passed locally.

GitHub Actions CI successfully executes Python syntax validation, dependency checks, and the automated test suite on an Ubuntu runner with Python 3.13 and Java 21.

The workflow operates independently of AWS credentials, the original dataset, serialized model binaries, and a running Airflow installation.

All 83 automated pytest tests passed in both the local Windows environment and the GitHub Actions Linux environment, demonstrating cross-platform compatibility and reproducibility.

The successful hosted CI workflow completed in approximately 1 minute and 35 seconds.

Continuous deployment to AWS is intentionally disabled to maintain infrastructure control, security, and cost management.

## Repository Structure

```text
RetailFlow/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   └── raw/
├── dbt/
│   ├── models/
│   └── tests/
├── docs/
│   ├── images/
│   ├── results/
│   └── screenshots/
├── infra/
│   └── terraform/
├── ml/
├── models/
│   └── inference_bundle/
├── orchestration/
│   └── airflow/
│       ├── dags/
│       ├── Dockerfile
│       └── docker-compose.yaml
├── powerbi/
├── scripts/
├── tests/
├── pytest.ini
├── requirements.txt
├── requirements-ci.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.13
- Java 21
- Git
- Docker Desktop or a compatible Docker environment
- Terraform
- AWS CLI
- An AWS account for optional cloud execution
- Power BI Desktop for interactive report development

### Local Test Environment — Windows PowerShell

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements-ci.txt

python -m pytest -q
```

Expected result:

```text
83 passed
```

A working Java installation is required for the PySpark tests.

### Cloud and Orchestration Setup

Full cloud execution requires additional local preparation, including:

1. Downloading the original UCI dataset.
2. Configuring AWS authentication.
3. Reviewing and deploying Terraform infrastructure.
4. Configuring dbt profiles and least-privilege IAM access.
5. Generating the required ML datasets and model artifacts.
6. Configuring local Docker and Airflow environment variables.
7. Exporting temporary AWS credentials into the local runtime environment.
8. Starting Airflow and triggering the historical verification workflow.

Review the infrastructure and security documentation before creating AWS resources.

Cloud resources may incur charges. Do not deploy infrastructure without reviewing the Terraform plan.

## Security and Cost Management

- S3 public access blocking.
- Server-side encryption.
- Scoped IAM roles.
- Temporary AWS credentials.
- Separate Athena workgroups.
- Query scan limits.
- Athena results lifecycle configuration.
- Read-only container mounts for source code and model artifacts.
- Git exclusions for credentials, Terraform state, binary plans, raw datasets, and generated runtime files.

No live AWS credentials or trained model binaries are intentionally distributed with this repository.

## Documentation

- [Architecture documentation](docs/ARCHITECTURE.md)
- [Cost and security documentation](docs/COST_AND_SECURITY.md)
- [Project roadmap](docs/ROADMAP.md)
- [Power BI documentation](powerbi/README.md)
- [End-to-end execution results](docs/results/end_to_end_summary.json)
- [Machine learning execution results](docs/results/ml_pipeline_summary.json)
- [Gold rebuild validation](docs/results/gold_rebuild_summary.json)

## Data Privacy and Dataset Attribution

RetailFlow uses the publicly available UCI Online Retail dataset for educational and portfolio demonstration purposes.

**Dataset:** Chen, D. (2015). Online Retail. UCI Machine Learning Repository.

**Source:** https://doi.org/10.24432/C5BW33

**Dataset License:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The original dataset has been cleaned, transformed, aggregated, and used to train a customer purchase propensity model.

### Deployment Security and Privacy

- The public Streamlit application uses precomputed analytical aggregates and a frozen machine learning model.
- Raw transactions and direct customer identifiers are excluded from the deployment package.
- Interactive predictions are intended for hypothetical customer scenarios.
- AWS credentials, Terraform state, and Streamlit secrets are excluded from version control.
- The frozen model and analytical assets are verified using SHA-256 integrity checks.
- The application operates without requiring live AWS connectivity.


## Limitations and Future Improvements

RetailFlow is a production-oriented portfolio project built using a historical retail dataset, rather than a live commercial deployment.

Potential future improvements include:

- Incremental ingestion of newly arriving transactions.
- Automated credential management.
- Model drift and feature drift monitoring.
- Independent calibration and model selection datasets.
- Automated model registration and deployment.
- Customer targeting experiments to measure incremental business impact.
- Infrastructure integration testing.
- Cloud-native orchestration and monitoring.

## Author

**Ashbin Karki**

Graduate Student — Data Science and Artificial Intelligence

Interests: Data Science, Machine Learning Engineering, Data Engineering, Cloud Computing, and Applied Analytics.

## Acknowledgments

The UCI Machine Learning Repository for providing the Online Retail dataset, and the open-source communities behind the technologies used in RetailFlow.
