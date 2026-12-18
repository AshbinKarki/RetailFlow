import os
import sys
from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable

spark = (
    SparkSession.builder
    .appName("RetailFlow-Spark-Verification")
    .master("local[2]")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

try:
    spark.sparkContext.setLogLevel("ERROR")

    print(f"Spark Version: {spark.version}")
    print(f"Spark Master: {spark.sparkContext.master}")

    df = spark.range(1, 6)

    df.show()

    assert df.count() == 5, "Unexpected row count"

    print("[PASS] Spark session initialized")
    print("[PASS] DataFrame created")
    print("[PASS] Row count verified")
    print("PYSPARK VERIFICATION PASSED")

finally:
    spark.stop()
