"""RetailFlow historical replay: verification first, optional protected S3 writes."""
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.sdk import Param, dag, get_current_context, task

ROOT = Path("/opt/retailflow")
SCRIPTS = ROOT / "scripts"
SOURCE = ROOT / "input" / "Online Retail.xlsx"
RUNS = ROOT / "workspace" / "runs"
PYTHON_DATA = "/opt/airflow/venv-data/bin/python"
PYTHON_DBT = "/opt/airflow/venv-dbt/bin/python"
DBT = "/opt/airflow/venv-dbt/bin/dbt"
LOG = logging.getLogger(__name__)


def run_command(args, cwd):
    """Stream subprocess output to the Airflow task log and fail on nonzero exit."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with subprocess.Popen([str(a) for a in args], cwd=cwd, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as proc:
        try:
            for line in proc.stdout:
                LOG.info("%s", line.rstrip())
            code = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if code != 0:
            raise subprocess.CalledProcessError(code, args)


def run_script(name, workspace, *args):
    run_command([PYTHON_DATA, SCRIPTS / name, *args], workspace)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dag(
    dag_id="retailflow_data_pipeline",
    description="Historical retail replay with verification and optional conditional publishing",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=45),
                  "execution_timeout": timedelta(minutes=30)},
    params={
        "lake_bucket": Param("", type="string", description="Existing RetailFlow lake bucket name (not s3:// URI)"),
        "mode": Param("verify", type="string", enum=["verify", "publish"],
                      description="verify: no Bronze/Silver S3 writes; publish: protected conditional uploads"),
    },
    tags=["retailflow", "data-engineering", "historical-replay"],
)
def retailflow_data_pipeline():
    @task
    def validate_environment():
        context = get_current_context()
        bucket = context["params"]["lake_bucket"]
        mode = context["params"]["mode"]
        if not re.fullmatch(r"retailflow-lake-[a-z0-9-]+", bucket) or not 3 <= len(bucket) <= 63:
            raise ValueError("Enter the existing RetailFlow lake bucket name in the trigger form")
        if mode not in {"verify", "publish"}:
            raise ValueError("Invalid replay mode")
        required = [SOURCE, Path(PYTHON_DATA), Path(PYTHON_DBT), Path(DBT),
                    ROOT / "dbt/dbt_project.yml", ROOT / "dbt-profile/profiles.yml"]
        required += [SCRIPTS / name for name in (
            "prepare_bronze_batches.py", "replay_bronze_batches.py", "read_bronze_spark.py",
            "enforce_bronze_schema.py", "generate_silver_parquet.py", "upload_silver_batches.py",
            "verify_cloud_batches.py", "classify_transactions.py", "validate_silver.py", "upload_bronze_batch.py")]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        RUNS.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="run-", dir=RUNS))
        # The two Python environments are independent. Check AWS through each.
        check = ("import boto3,sys; p=sys.argv[1]; role=sys.argv[2]; "
                 "arn=boto3.Session(profile_name=p,region_name='us-east-2').client('sts').get_caller_identity()['Arn']; "
                 "assert ((':assumed-role/'+role+'/') in arn if role else ':assumed-role/' in arn), 'Unexpected IAM identity'; "
                 "print('[PASS] '+p+' authenticated')")
        for python, profile, role in [(PYTHON_DATA, "retailflow-ingestion", "RetailFlowIngestionRole"),
                                      (PYTHON_DATA, "retailflow-transform", "RetailFlowTransformationRole"),
                                      (PYTHON_DBT, "retailflow-dbt", "")]:
            run_command([python, "-c", check, profile, role], workspace)
        config = {"workspace": str(workspace), "bucket": bucket, "mode": mode, "run_id": context["run_id"]}
        LOG.info("Run workspace: %s; mode: %s", workspace, mode)
        return config

    @task
    def prepare_bronze(config):
        run_script("prepare_bronze_batches.py", config["workspace"], SOURCE)

    @task
    def ingest_bronze(config):
        if config["mode"] == "publish":
            run_script("replay_bronze_batches.py", config["workspace"], "--bucket", config["bucket"])
        else:
            run_script("verify_cloud_batches.py", config["workspace"], "--bucket", config["bucket"], "--layer", "bronze")

    @task
    def download_bronze(config):
        run_script("read_bronze_spark.py", config["workspace"], "--bucket", config["bucket"])

    @task
    def enforce_schema(config):
        run_script("enforce_bronze_schema.py", config["workspace"])

    @task
    def generate_silver(config):
        # A fresh directory per attempt avoids partial Parquet output on retry.
        workspace = Path(config["workspace"])
        attempt = Path(tempfile.mkdtemp(prefix="silver-", dir=workspace))
        (attempt / "reports").mkdir()
        shutil.copy2(workspace / "reports/bronze_batch_manifest.json", attempt / "reports/bronze_batch_manifest.json")
        shutil.copytree(workspace / "data/staged/bronze_s3", attempt / "data/staged/bronze_s3")
        run_script("generate_silver_parquet.py", attempt)
        return str(attempt)

    @task
    def publish_silver(config, silver_workspace):
        if config["mode"] == "publish":
            run_script("upload_silver_batches.py", silver_workspace, "--bucket", config["bucket"])
        else:
            run_script("verify_cloud_batches.py", silver_workspace, "--bucket", config["bucket"], "--layer", "silver")

    @task
    def validate_gold(config):
        workspace = Path(config["workspace"])
        run_command([DBT, "test", "--project-dir", ROOT / "dbt", "--profiles-dir", ROOT / "dbt-profile",
                     "--target-path", workspace / "dbt/target", "--log-path", workspace / "dbt/logs", "--target", "dev"], workspace)
        results = read_json(workspace / "dbt/target/run_results.json")["results"]
        if len(results) != 40 or any(r["status"] != "pass" for r in results):
            raise RuntimeError("Expected all 40 historical dbt tests to pass")

    @task
    def pipeline_summary(config, silver_workspace):
        workspace = Path(config["workspace"])
        silver = Path(silver_workspace)
        bronze_manifest = read_json(workspace / "reports/bronze_batch_manifest.json")
        silver_manifest = read_json(silver / "reports/silver_batch_manifest.json")
        publish = config["mode"] == "publish"
        bronze_report = read_json(workspace / "reports" / ("bronze_replay_report.json" if publish else "bronze_verification_report.json"))
        silver_report = read_json(silver / "reports" / ("silver_upload_report.json" if publish else "silver_verification_report.json"))
        results = read_json(workspace / "dbt/target/run_results.json")
        if bronze_report["status"] != "SUCCESS" or silver_report["status"] != "SUCCESS":
            raise RuntimeError("Cloud reconciliation failed")
        if not (bronze_manifest["source_sha256"] == silver_manifest["source_sha256"] and
                bronze_manifest["source_rows"] == silver_manifest["source_rows"] ==
                bronze_report["verified_rows"] == silver_report["verified_rows"] == 541909):
            raise RuntimeError("Pipeline reconciliation failed")
        if silver_manifest["status"] != "PASS" or not (bronze_manifest["batch_count"] == silver_manifest["batch_count"] == 305):
            raise RuntimeError("Unexpected historical batch inventory")
        summary = {"status": "SUCCESS", "run_id": config["run_id"], "mode": config["mode"],
                   "workspace": str(workspace), "silver_workspace": str(silver),
                   "rows": silver_manifest["source_rows"], "bronze_batches": bronze_manifest["batch_count"],
                   "silver_batches": silver_manifest["batch_count"],
                   "bronze_uploaded": bronze_report["uploaded_batches"], "silver_uploaded": silver_report["uploaded_batches"],
                   "gold_tests_passed": sum(r["status"] == "pass" for r in results["results"]),
                   "gold_rebuilt": False, "finished_at": datetime.now(timezone.utc).isoformat()}
        (workspace / "reports/pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        LOG.info("Pipeline summary: %s", json.dumps(summary, indent=2))
        return summary

    config = validate_environment()
    prepared = prepare_bronze(config)
    ingested = ingest_bronze(config)
    downloaded = download_bronze(config)
    enforced = enforce_schema(config)
    generated = generate_silver(config)
    published = publish_silver(config, generated)
    gold = validate_gold(config)
    summary = pipeline_summary(config, generated)
    prepared >> ingested >> downloaded >> enforced >> generated >> published >> gold >> summary


retailflow_data_pipeline()
