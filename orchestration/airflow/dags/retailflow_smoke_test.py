
from datetime import datetime, timezone, timedelta
import platform

from airflow.sdk import dag, task


# 1. Default task configuration
default_args = {
    "owner": "retailflow",
    "retries": 1,
    "retry_delay": timedelta(seconds=30)
}


# 2. Define the DAG
@dag(
    dag_id="retailflow_smoke_test",
    description="RetailFlow Airflow infrastructure smoke test",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    default_args=default_args,
    max_active_runs=1,
    tags=["retailflow", "smoke-test"]
)
def retailflow_smoke_test():

    # 3. Check the execution environment
    @task
    def check_environment():

        information = {
            "operating_system": platform.system(),
            "python_version": platform.python_version(),
            "architecture": platform.machine(),
            "hostname": platform.node()
        }

        print("===== EXECUTION ENVIRONMENT =====")

        for key, value in information.items():
            print(f"{key}: {value}")

        return information

    # 4. Validate the environment
    @task
    def validate_environment(information):

        if information["operating_system"] != "Linux":
            raise RuntimeError("Expected a Linux environment.")

        if information["architecture"] != "x86_64":
            raise RuntimeError("Unexpected processor architecture.")

        print("[PASS] Linux environment verified")
        print("[PASS] Processor architecture verified")
        print("[PASS] Task data transfer verified")

        return True

    # 5. Confirm pipeline completion
    @task
    def complete_pipeline(validated):

        if not validated:
            raise RuntimeError("Environment validation failed.")

        print("==============================")
        print("RETAILFLOW SMOKE TEST PASSED")
        print("==============================")

        print("Airflow worker execution successful.")
        print("Task dependencies verified.")
        print("Ready for further integration testing.")

    # 6. Define task dependencies
    environment = check_environment()

    validated = validate_environment(environment)

    complete_pipeline(validated)


# 7. Register the DAG
retailflow_smoke_test()
