# Cloud cost and security guardrails

No AWS resources are required for Stage 1 or Stage 2. Nothing in the starter accesses an AWS account or changes the account plan.

Before creating any AWS resource:
1. Sign in to the official AWS Billing and Cost Management console and confirm current Free Plan status, remaining credits, expiry date and supported services in your region.
2. Do not upgrade to a paid plan as part of this project.
3. Set appropriate budget notifications and check actual credit use; notifications are not guaranteed hard spending caps.
4. Use one region and configure least-privilege permissions and secure, preferably temporary AWS credentials outside the repository. Never paste access keys, session tokens or billing identifiers into chat or commit them.
5. Review infrastructure plans before applying, including the cost implications of services and feature eligibility.

Keep S3 private with Block Public Access and default server-side encryption. Use a dedicated project prefix/bucket and IAM permissions scoped to it. Set appropriate Athena workgroup query scan limits, and use partitioned Parquet to reduce scans. Prefer local Spark and Airflow and avoid always-on cloud clusters. Use short managed Glue jobs only if permitted and justified.

Track bytes scanned and credits used; stop unnecessary resources after each verified milestone. Save reproducible code, configuration examples without secrets, documented evidence, and required non-sensitive outputs before the plan expires. Never assume the initial advertised credit balance is the current balance.

Official references:
- https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html
- https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html
- https://docs.getdbt.com/docs/local/connect-data-platform/athena-setup

Service availability and account-specific limits can change. Confirm them again during the cloud setup stage.
