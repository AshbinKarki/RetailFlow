"""RetailFlow historical batch inference DAG; no training or Gold table writes."""
import json
import logging
import os
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.sdk import dag, task, get_current_context

ROOT = Path("/opt/retailflow")
ML = ROOT / "ml"
PYTHON = "/opt/airflow/venv-data/bin/python"
REFERENCE = ROOT / "input/inference_demo.parquet"
BUNDLE = ROOT / "models/inference_bundle"
RUNS = ROOT / "workspace/ml_runs"
SNAPSHOT = "2011-10-01"
ROWS = 2151
LOG = logging.getLogger(__name__)


def run_script(name, cwd, *args):
    command = [PYTHON, str(ML / name), *map(str, args)]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Use the pinned data environment; never import ML libraries at DAG parse time.
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as proc:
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
        if code:
            raise subprocess.CalledProcessError(code, command)


@dag(
    dag_id="retailflow_ml_pipeline",
    description="Historical October 2011 batch inference with frozen Random Forest and quality gates",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=45),
                  "execution_timeout": timedelta(minutes=10)},
    tags=["retailflow", "machine-learning", "historical-replay"],
)
def retailflow_ml_pipeline():
    @task
    def validate_environment():
        required = [Path(PYTHON), REFERENCE]
        required += [BUNDLE / n for n in ("model.joblib", "model_config.json", "manifest.json", "requirements-inference.txt")]
        required += [ML / n for n in ("extract_features.py", "extract_inference_features.py", "batch_inference.py", "validate_ml_inference.py")]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        RUNS.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="ml-run-", dir=RUNS))
        run_script("validate_ml_inference.py", workspace, "preflight")
        return {"workspace": str(workspace), "run_id": get_current_context()["run_id"], "snapshot_date": SNAPSHOT}

    @task
    def extract_inference_features(config):
        # Each retry receives a fresh attempt directory; never overwrite inputs.
        attempt = Path(tempfile.mkdtemp(prefix="extract-", dir=config["workspace"]))
        output = attempt / "inference_input.parquet"
        run_script("extract_inference_features.py", attempt, "--snapshot-date", config["snapshot_date"], "--output", output, "--expected-rows", ROWS)
        return str(output)

    @task
    def validate_features(config, input_path):
        run_script("validate_ml_inference.py", config["workspace"], "features", "--input", input_path, "--reference", REFERENCE)
        return input_path

    @task
    def score_customers(config, input_path):
        attempt = Path(tempfile.mkdtemp(prefix="score-", dir=config["workspace"]))
        output = attempt / "predictions.csv"
        run_script("batch_inference.py", attempt, "score", "--input", input_path, "--output", output,
                   "--allow-python-patch-mismatch")
        return str(output)

    @task
    def validate_predictions(config, input_path, prediction_path):
        attempt = Path(tempfile.mkdtemp(prefix="quality-", dir=config["workspace"]))
        report = attempt / "prediction_quality.json"
        run_script("validate_ml_inference.py", attempt, "predictions", "--input", input_path,
                   "--reference", REFERENCE, "--predictions", prediction_path, "--report", report)
        return str(report)

    @task
    def inference_summary(config, input_path, prediction_path, quality_path):
        quality = json.loads(Path(quality_path).read_text(encoding="utf-8"))
        if quality["status"] != "PASS" or quality["customers_scored"] != ROWS:
            raise RuntimeError("Prediction quality gate did not pass")
        summary = {**quality, "status": "SUCCESS", "run_id": config["run_id"],
                   "mode": "historical_replay", "workspace": config["workspace"],
                   "input_path": input_path, "predictions_path": prediction_path,
                   "quality_report_path": quality_path, "finished_at": datetime.now(timezone.utc).isoformat()}
        reports = Path(config["workspace"]) / "reports"
        reports.mkdir(exist_ok=True)
        path = reports / "ml_pipeline_summary.json"
        fd, tmp = tempfile.mkstemp(prefix=".summary-", dir=reports)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, allow_nan=False)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        LOG.info("ML pipeline summary: %s", json.dumps(summary, indent=2))
        return summary

    config = validate_environment()
    extracted = extract_inference_features(config)
    validated = validate_features(config, extracted)
    scored = score_customers(config, validated)
    checked = validate_predictions(config, validated, scored)
    inference_summary(config, validated, scored, checked)


retailflow_ml_pipeline()
