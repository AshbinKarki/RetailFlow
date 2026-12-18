
locals {
  bucket_types = toset(["lake", "athena-results"])
}

# Create two S3 buckets
resource "aws_s3_bucket" "retailflow" {
  for_each = local.bucket_types

  bucket_prefix = "retailflow-${each.key}-"
  force_destroy = false

  tags = {
    Project     = "RetailFlow"
    Environment = "Development"
    ManagedBy   = "Terraform"
    Purpose     = each.key
  }
}

# Block all public access
resource "aws_s3_bucket_public_access_block" "retailflow" {
  for_each = aws_s3_bucket.retailflow

  bucket = each.value.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Enable server-side encryption
resource "aws_s3_bucket_server_side_encryption_configuration" "retailflow" {
  for_each = aws_s3_bucket.retailflow

  bucket = each.value.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Enable versioning for the data lake
resource "aws_s3_bucket_versioning" "lake" {
  bucket = aws_s3_bucket.retailflow["lake"].id

  versioning_configuration {
    status = "Enabled"
  }
}

# Expire Athena query results after seven days
resource "aws_s3_bucket_lifecycle_configuration" "athena_results" {
  bucket = aws_s3_bucket.retailflow["athena-results"].id

  rule {
    id     = "expire-query-results"
    status = "Enabled"

    filter {}

    expiration {
      days = 7
    }
  }
}

# Display bucket names after deployment
output "lake_bucket_name" {
  value = aws_s3_bucket.retailflow["lake"].id
}

output "athena_results_bucket_name" {
  value = aws_s3_bucket.retailflow["athena-results"].id
}
