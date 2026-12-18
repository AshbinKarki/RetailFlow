# Additive RetailFlow Gold rebuild test infrastructure.
# Depends on existing s3.tf, iam_dbt.tf and project_admin data source.
# Does not change production Gold resources.

resource "aws_glue_catalog_database" "gold_test" {
  name         = "retailflow_gold_test"
  description  = "Isolated RetailFlow Gold rebuild tests"
  location_uri = "s3://${aws_s3_bucket.retailflow["lake"].id}/gold-test/"

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Layer     = "GoldTest"
  }
}

resource "aws_athena_workgroup" "transform_test" {
  name          = "retailflow-transform-test"
  description   = "Isolated RetailFlow dbt rebuild testing"
  state         = "ENABLED"
  force_destroy = false

  configuration {
    enforce_workgroup_configuration    = false
    publish_cloudwatch_metrics_enabled = false
    bytes_scanned_cutoff_per_query     = 104857600
  }

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Purpose   = "GoldTest"
  }
}

resource "aws_iam_role" "dbt_test" {
  name                 = "RetailFlowDbtTestRole"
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
    Purpose   = "Isolated Gold rebuild testing"
  }
}

resource "aws_iam_role_policy" "dbt_test" {
  name = "RetailFlowDbtTestAccess"
  role = aws_iam_role.dbt_test.name

  policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Sid    = "DenyProductionGoldObjectWrites"
        Effect = "Deny"
        Action = [
          "s3:PutObject*",
          "s3:DeleteObject*",
          "s3:AbortMultipartUpload",
          "s3:RestoreObject"
        ]
        Resource = "${local.dbt_lake_arn}/gold/*"
      },
      {
        Sid    = "DenyProductionGoldCatalogChanges"
        Effect = "Deny"
        Action = [
          "glue:CreateTable",
          "glue:UpdateTable",
          "glue:DeleteTable",
          "glue:BatchDeleteTable",
          "glue:CreatePartition",
          "glue:BatchCreatePartition",
          "glue:UpdatePartition",
          "glue:BatchUpdatePartition",
          "glue:DeletePartition",
          "glue:BatchDeletePartition",
          "glue:UpdateDatabase",
          "glue:DeleteDatabase"
        ]
        Resource = [
          "${local.dbt_glue_arn}:database/retailflow_gold",
          "${local.dbt_glue_arn}:table/retailflow_gold/*"
        ]
      },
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
        Sid      = "ListSilverAndTestGold"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = local.dbt_lake_arn

        Condition = {
          StringLike = {
            "s3:prefix" = [
              "silver/",
              "silver/*",
              "gold-test/",
              "gold-test/*"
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
        Sid    = "ManageTestGold"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]
        Resource = "${local.dbt_lake_arn}/gold-test/*"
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
        Resource = "${local.dbt_results_arn}/dbt-staging-test/*"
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
        Resource = aws_athena_workgroup.transform_test.arn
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
          "${local.dbt_glue_arn}:database/${aws_glue_catalog_database.gold_test.name}",
          "${local.dbt_glue_arn}:table/retailflow_silver/*",
          "${local.dbt_glue_arn}:table/${aws_glue_catalog_database.gold_test.name}/*"
        ]
      },
      {
        Sid    = "ManageTestGoldTables"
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
          "${local.dbt_glue_arn}:database/${aws_glue_catalog_database.gold_test.name}",
          "${local.dbt_glue_arn}:table/${aws_glue_catalog_database.gold_test.name}/*"
        ]
      }
    ]
  })
}

output "dbt_test_role_arn" {
  description = "IAM role for isolated RetailFlow Gold testing"
  value       = aws_iam_role.dbt_test.arn
}
output "gold_test_database_name" {
  value = aws_glue_catalog_database.gold_test.name
}

output "athena_transform_test_workgroup" {
  value = aws_athena_workgroup.transform_test.name
}
