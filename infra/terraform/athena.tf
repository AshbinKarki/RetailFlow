
# Workgroup for analytics and reporting
resource "aws_athena_workgroup" "analytics" {
  name          = "retailflow-analytics"
  description   = "RetailFlow SQL analytics"
  state         = "ENABLED"
  force_destroy = false

  configuration {
    enforce_workgroup_configuration    = true
    publish_cloudwatch_metrics_enabled = false
    bytes_scanned_cutoff_per_query     = 104857600

    result_configuration {
      output_location = "s3://${aws_s3_bucket.retailflow["athena-results"].id}/query-results/"

      encryption_configuration {
        encryption_option = "SSE_S3"
      }
    }
  }

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Purpose   = "Analytics"
  }
}

# Workgroup for dbt transformations
resource "aws_athena_workgroup" "transform" {
  name          = "retailflow-transform"
  description   = "RetailFlow dbt transformations"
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
    Purpose   = "Transformation"
  }
}

output "athena_analytics_workgroup" {
  value = aws_athena_workgroup.analytics.name
}

output "athena_transform_workgroup" {
  value = aws_athena_workgroup.transform.name
}
