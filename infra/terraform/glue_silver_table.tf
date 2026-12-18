locals {
  silver_source_sha256 = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"

  silver_location = "s3://${aws_s3_bucket.retailflow["lake"].bucket}/silver/online_retail/source_sha256=${local.silver_source_sha256}/"

  silver_columns = [
    { name = "source_row_number", type = "bigint" },
    { name = "invoice_no", type = "string" },
    { name = "stock_code", type = "string" },
    { name = "description", type = "string" },
    { name = "quantity", type = "int" },
    { name = "invoice_timestamp", type = "timestamp" },
    { name = "unit_price_gbp", type = "decimal(18,4)" },
    { name = "customer_id", type = "string" },
    { name = "country", type = "string" },
    { name = "source_sha256", type = "string" },
    { name = "line_value_gbp", type = "decimal(29,4)" },
    { name = "is_cancellation", type = "boolean" },
    { name = "has_customer_id", type = "boolean" },
    { name = "has_description", type = "boolean" },
    { name = "transaction_category", type = "string" }
  ]
}

resource "aws_glue_catalog_table" "silver_transactions" {

  name          = "transactions"
  database_name = aws_glue_catalog_database.silver.name

  description = "Validated RetailFlow transaction lines"

  table_type = "EXTERNAL_TABLE"

  parameters = {
    "EXTERNAL"                              = "TRUE"
    "classification"                        = "parquet"
    "projection.enabled"                    = "true"
    "projection.invoice_date.type"          = "date"
    "projection.invoice_date.range"         = "2010-12-01,2011-12-09"
    "projection.invoice_date.format"        = "yyyy-MM-dd"
    "projection.invoice_date.interval"      = "1"
    "projection.invoice_date.interval.unit" = "DAYS"

    "storage.location.template" = "${local.silver_location}invoice_date=$${invoice_date}/"
  }

  partition_keys {
    name = "invoice_date"
    type = "string"
  }

  storage_descriptor {

    location = local.silver_location

    input_format = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat"

    output_format = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat"

    compressed = true

    ser_de_info {
      serialization_library = "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"
    }

    dynamic "columns" {

      for_each = local.silver_columns

      content {
        name = columns.value.name
        type = columns.value.type
      }
    }
  }
}

output "silver_table_name" {
  value = aws_glue_catalog_table.silver_transactions.name
}