
resource "aws_glue_catalog_database" "silver" {
  name        = "retailflow_silver"
  description = "Cleaned and validated retail transactions"

  location_uri = "s3://${aws_s3_bucket.retailflow["lake"].id}/silver/"

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Layer     = "Silver"
  }
}

resource "aws_glue_catalog_database" "gold" {
  name        = "retailflow_gold"
  description = "Business analytics and ML feature tables"

  location_uri = "s3://${aws_s3_bucket.retailflow["lake"].id}/gold/"

  tags = {
    Project   = "RetailFlow"
    ManagedBy = "Terraform"
    Layer     = "Gold"
  }
}

output "silver_database_name" {
  value = aws_glue_catalog_database.silver.name
}

output "gold_database_name" {
  value = aws_glue_catalog_database.gold.name
}
