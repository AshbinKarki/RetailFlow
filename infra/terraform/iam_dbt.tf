data "aws_caller_identity" "dbt" {}

locals {
  dbt_account_id  = data.aws_caller_identity.dbt.account_id
  dbt_glue_arn    = "arn:aws:glue:us-east-2:${local.dbt_account_id}"
  dbt_lake_arn    = aws_s3_bucket.retailflow["lake"].arn
  dbt_results_arn = aws_s3_bucket.retailflow["athena-results"].arn
}

resource "aws_iam_role" "dbt" {
  name                 = "RetailFlowDbtRole"
  max_session_duration = 3600

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = "sts:AssumeRole"
        Principal = {
          AWS = data.aws_iam_role.project_admin.arn
        }
      }
    ]
  })

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Purpose   = "Silver to Gold dbt transformations"
  }
}

resource "aws_iam_role_policy" "dbt" {
  name = "RetailFlowDbtAccess"
  role = aws_iam_role.dbt.name

  policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Sid    = "BucketMetadata"
        Effect = "Allow"
        Action = [
          "s3:GetBucketLocation",
          "s3:ListBucketMultipartUploads"
        ]
        Resource = [
          local.dbt_lake_arn,
          local.dbt_results_arn
        ]
      },
      {
        Sid      = "ListSilverAndGold"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = local.dbt_lake_arn

        Condition = {
          StringLike = {
            "s3:prefix" = [
              "silver/",
              "silver/*",
              "gold/",
              "gold/*"
            ]
          }
        }
      },
      {
        Sid      = "ReadSilver"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${local.dbt_lake_arn}/silver/*"
      },
      {
        Sid    = "ManageGold"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]
        Resource = "${local.dbt_lake_arn}/gold/*"
      },
      {
        Sid      = "ListResultsBucket"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = local.dbt_results_arn
      },
      {
        Sid    = "ManageDbtStaging"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]
        Resource = "${local.dbt_results_arn}/dbt-staging/*"
      },
      {
        Sid    = "AthenaTransformQueries"
        Effect = "Allow"
        Action = [
          "athena:StartQueryExecution",
          "athena:StopQueryExecution",
          "athena:GetQueryExecution",
          "athena:GetQueryResults",
          "athena:BatchGetQueryExecution",
          "athena:GetWorkGroup"
        ]
        Resource = aws_athena_workgroup.transform.arn
      },
      {
        Sid    = "AthenaCatalogMetadata"
        Effect = "Allow"
        Action = [
          "athena:GetDataCatalog",
          "athena:GetDatabase",
          "athena:ListDatabases",
          "athena:GetTableMetadata",
          "athena:ListTableMetadata"
        ]
        Resource = "arn:aws:athena:us-east-2:${local.dbt_account_id}:datacatalog/AwsDataCatalog"
      },
      {
        Sid    = "ReadGlueMetadata"
        Effect = "Allow"
        Action = [
          "glue:GetDatabase",
          "glue:GetDatabases",
          "glue:GetTable",
          "glue:GetTables",
          "glue:GetPartition",
          "glue:GetPartitions",
          "glue:BatchGetPartition",
          "glue:GetTableVersion",
          "glue:GetTableVersions"
        ]
        Resource = [
          "${local.dbt_glue_arn}:catalog",
          "${local.dbt_glue_arn}:database/retailflow_silver",
          "${local.dbt_glue_arn}:database/retailflow_gold",
          "${local.dbt_glue_arn}:table/retailflow_silver/*",
          "${local.dbt_glue_arn}:table/retailflow_gold/*"
        ]
      },
      {
        Sid    = "ManageGoldTables"
        Effect = "Allow"
        Action = [
          "glue:CreateTable",
          "glue:UpdateTable",
          "glue:DeleteTable",
          "glue:CreatePartition",
          "glue:BatchCreatePartition",
          "glue:UpdatePartition",
          "glue:DeletePartition",
          "glue:BatchDeletePartition"
        ]
        Resource = [
          "${local.dbt_glue_arn}:catalog",
          "${local.dbt_glue_arn}:database/retailflow_gold",
          "${local.dbt_glue_arn}:table/retailflow_gold/*"
        ]
      }
    ]
  })
}

output "dbt_role_arn" {
  description = "IAM role for RetailFlow dbt transformations"
  value       = aws_iam_role.dbt.arn
}