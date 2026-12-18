data "aws_caller_identity" "analytics" {}

locals {
  analytics_account_id = data.aws_caller_identity.analytics.account_id

  analytics_glue_arn = "arn:aws:glue:us-east-2:${local.analytics_account_id}"

  analytics_catalog_arn = "arn:aws:athena:us-east-2:${local.analytics_account_id}:datacatalog/AwsDataCatalog"
}

resource "aws_iam_role" "analytics" {
  name = "RetailFlowAnalyticsRole"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Effect = "Allow"

        Principal = {
          AWS = data.aws_iam_role.project_admin.arn
        }

        Action = "sts:AssumeRole"
      }
    ]
  })

  max_session_duration = 3600

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Purpose   = "Business intelligence and ML data access"
  }
}

resource "aws_iam_role_policy" "analytics" {
  name = "RetailFlowAnalyticsAccess"
  role = aws_iam_role.analytics.id

  policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Sid    = "GetBucketLocation"
        Effect = "Allow"
        Action = "s3:GetBucketLocation"
        Resource = [
          aws_s3_bucket.retailflow["lake"].arn,
          aws_s3_bucket.retailflow["athena-results"].arn
        ]
      },
      {
        Sid      = "ListGold"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.retailflow["lake"].arn

        Condition = {
          StringLike = {
            "s3:prefix" = [
              "gold/",
              "gold/*"
            ]
          }
        }
      },
      {
        Sid      = "ReadGold"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.retailflow["lake"].arn}/gold/*"
      },
      {
        Sid    = "AnalyticsWorkgroup"
        Effect = "Allow"

        Action = [
          "athena:StartQueryExecution",
          "athena:StopQueryExecution",
          "athena:GetQueryExecution",
          "athena:GetQueryResults",
          "athena:GetQueryResultsStream",
          "athena:GetWorkGroup"
        ]

        Resource = aws_athena_workgroup.analytics.arn
      },
      {
        Sid    = "ReadAthenaCatalog"
        Effect = "Allow"

        Action = [
          "athena:GetDataCatalog",
          "athena:GetDatabase",
          "athena:ListDatabases",
          "athena:GetTableMetadata",
          "athena:ListTableMetadata"
        ]

        Resource = local.analytics_catalog_arn
      },
      {
        Sid    = "DiscoverAthenaResources"
        Effect = "Allow"

        Action = [
          "athena:ListDataCatalogs",
          "athena:ListWorkGroups"
        ]

        Resource = "*"
      },
      {
        Sid    = "ReadGoldMetadata"
        Effect = "Allow"

        Action = [
          "glue:GetDatabase",
          "glue:GetDatabases",
          "glue:GetTable",
          "glue:GetTables",
          "glue:GetPartition",
          "glue:GetPartitions",
          "glue:BatchGetPartition"
        ]

        Resource = [
          "${local.analytics_glue_arn}:catalog",
          "${local.analytics_glue_arn}:database/retailflow_gold",
          "${local.analytics_glue_arn}:table/retailflow_gold/*"
        ]
      },
      {
        Sid    = "ListResultsBucket"
        Effect = "Allow"

        Action = [
          "s3:ListBucket",
          "s3:ListBucketMultipartUploads"
        ]

        Resource = aws_s3_bucket.retailflow["athena-results"].arn
      },
      {
        Sid    = "ReadWriteQueryResults"
        Effect = "Allow"

        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]

        Resource = "${aws_s3_bucket.retailflow["athena-results"].arn}/query-results/*"
      }
    ]
  })
}

output "analytics_role_arn" {
  description = "IAM role ARN for RetailFlow analytics"
  value       = aws_iam_role.analytics.arn
}