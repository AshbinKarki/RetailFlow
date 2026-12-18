
# Retrieve the existing AWS project administrator role
data "aws_iam_role" "project_admin" {
  name = "AccountFullAccessRole"
}

# Create a restricted ingestion role
resource "aws_iam_role" "ingestion" {
  name = "RetailFlowIngestionRole"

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

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Purpose   = "Bronze ingestion"
  }
}

# Restrict the ingestion role to Bronze data
resource "aws_iam_role_policy" "ingestion" {
  name = "RetailFlowBronzeAccess"
  role = aws_iam_role.ingestion.name

  policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Effect   = "Allow"
        Action   = "s3:GetBucketLocation"
        Resource = aws_s3_bucket.retailflow["lake"].arn
      },
      {
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.retailflow["lake"].arn
        Condition = {
          StringLike = {
            "s3:prefix" = ["bronze/", "bronze/*"]
          }
        }
      },
      {
        Effect = "Allow"
        Action = [
          "s3:PutObject",
          "s3:GetObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]
        Resource = "${aws_s3_bucket.retailflow["lake"].arn}/bronze/*"
      }
    ]
  })
}

output "ingestion_role_arn" {
  value = aws_iam_role.ingestion.arn
}

resource "aws_iam_role" "transformation" {
  name = "RetailFlowTransformationRole"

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

  tags = {
    Project   = "RetailFlow"
    Purpose   = "Bronze to Silver transformation"
    ManagedBy = "Terraform"
  }
}

resource "aws_iam_role_policy" "transformation" {
  name = "RetailFlowTransformationAccess"
  role = aws_iam_role.transformation.name

  policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Sid      = "GetBucketLocation"
        Effect   = "Allow"
        Action   = "s3:GetBucketLocation"
        Resource = aws_s3_bucket.retailflow["lake"].arn
      },
      {
        Sid      = "ListBronzeAndSilver"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.retailflow["lake"].arn

        Condition = {
          StringLike = {
            "s3:prefix" = [
              "bronze/",
              "bronze/*",
              "silver/",
              "silver/*"
            ]
          }
        }
      },
      {
        Sid      = "ReadBronze"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.retailflow["lake"].arn}/bronze/*"
      },
      {
        Sid    = "ReadWriteSilver"
        Effect = "Allow"

        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]

        Resource = "${aws_s3_bucket.retailflow["lake"].arn}/silver/*"
      }
    ]
  })
}

output "transformation_role_arn" {
  value = aws_iam_role.transformation.arn
} 