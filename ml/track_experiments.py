
from pathlib import Path
import hashlib
import json
import math

import pandas as pd
import mlflow

from mlflow.tracking import MlflowClient


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

TUNING_DIR = REPORT_DIR / "tuning"

MODEL_PATH = (
    PROJECT_ROOT / "models" / "evaluation"
    / "frozen_random_forest.joblib"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "reports"
    / "ml_dataset_manifest.json"
)

DATABASE_PATH = PROJECT_ROOT / "mlflow.db"

ARTIFACT_ROOT = PROJECT_ROOT / "mlflow_artifacts"

ARTIFACT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

TRACKING_URI = (
    "sqlite:///" + DATABASE_PATH.as_posix()
)

DEVELOPMENT_EXPERIMENT = "RetailFlow-Development"

FINAL_EXPERIMENT = "RetailFlow-Final-Evaluation"


# 2. Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)

client = MlflowClient()


# 3. Utility functions
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def require_files(paths):

    for path in paths:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required file not found: {path}"
            )


# 4. Create or retrieve an experiment
def get_experiment_id(name):

    experiment = client.get_experiment_by_name(
        name
    )

    if experiment is not None:

        return experiment.experiment_id

    artifact_location = (
        ARTIFACT_ROOT / name
    )

    artifact_location.mkdir(
        parents=True,
        exist_ok=True
    )

    return client.create_experiment(
        name=name,
        artifact_location=artifact_location.as_uri()
    )


# 5. Log numerical metrics
def log_numeric_metrics(row, prefix):

    metrics = {}

    for key, value in row.items():

        if key in [
            "model",
            "split",
            "feature_count",
            "probability_type"
        ]:

            continue

        try:

            number = float(value)

        except (ValueError, TypeError):

            continue

        if math.isfinite(number):

            metrics[f"{prefix}_{key}"] = number

    mlflow.log_metrics(metrics)


# 6. Original model parameters
def original_parameters(name):

    if name == "dummy":

        return {
            "algorithm": "DummyClassifier",
            "strategy": "prior",
            "random_state": 42,
            "features_used_for_learning": False
        }

    feature_set = (
        "reduced"
        if "reduced" in name
        else "full"
    )

    if name.startswith("logistic"):

        return {
            "algorithm": "LogisticRegression",
            "feature_set": feature_set,
            "use_log": name.endswith("_log"),
            "alpha": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "class_weight": "none",
            "random_state": 42
        }

    if name.startswith("random_forest"):

        return {
            "algorithm": "RandomForestClassifier",
            "feature_set": feature_set,
            "n_estimators": 300,
            "max_depth": 8,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "bootstrap": True,
            "class_weight": "none",
            "random_state": 42,
            "n_jobs": 2
        }

    if name.startswith("xgboost"):

        return {
            "algorithm": "XGBClassifier",
            "feature_set": feature_set,
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "scale_pos_weight": 1.0,
            "tree_method": "hist",
            "objective": "binary:logistic",
            "device": "cpu",
            "random_state": 42,
            "n_jobs": 2
        }

    raise ValueError(
        f"Unknown model: {name}"
    )


# 7. Log development experiments
def log_development_runs(
    experiment_id,
    manifest,
    optimized
):

    results = pd.read_csv(
        REPORT_DIR / "final_model_comparison.csv"
    )

    run_records = []

    for name, group in results.groupby(
        "model",
        sort=False
    ):

        print(f"\nLogging: {name}")

        if name.startswith("optimized_"):

            family = name.removeprefix(
                "optimized_"
            )

            params = optimized[family][
                "best_params"
            ].copy()

            params["algorithm"] = family

            stage = "optimized"

        else:

            params = original_parameters(
                name
            )

            stage = "baseline"

        params["feature_count"] = int(
            group["feature_count"].iloc[0]
        )

        params["classification_threshold"] = 0.5

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=name
        ) as run:

            mlflow.set_tags({

                "project": "RetailFlow",

                "stage": stage,

                "run_origin": "historical_import",

                "dataset_sha256": manifest[
                    "sha256"
                ],

                "target": manifest["target"],

                "training_period": "2011-03 to 2011-09",

                "validation_period": "2011-10",

                "test_evaluated": "false"
            })

            mlflow.log_params(params)

            # Log train and validation metrics
            # under separate metric names.
            for _, row in group.iterrows():

                log_numeric_metrics(
                    row,
                    prefix=row["split"]
                )

            mlflow.log_dict(
                group.to_dict(orient="records"),
                "reports/experiment_metrics.json"
            ) if not group.isna().any().any() else None

            # Save individual model result rows
            mlflow.log_text(
                group.to_csv(index=False),
                "reports/experiment_metrics.csv"
            )

            mlflow.log_artifact(
                str(MANIFEST_PATH),
                artifact_path="dataset"
            )

            # Save Optuna details where applicable
            if stage == "optimized":

                mlflow.log_dict(
                    optimized[family],
                    "tuning/selected_configuration.json"
                )

                mlflow.log_artifact(
                    str(
                        TUNING_DIR
                        / f"{family}_trials.csv"
                    ),
                    artifact_path="tuning"
                )

            run_records.append({

                "experiment": DEVELOPMENT_EXPERIMENT,

                "model": name,

                "run_id": run.info.run_id
            })

            print("Run ID:", run.info.run_id)

            print("[PASS] Experiment logged")

    return run_records


# 8. Log the frozen final model
def log_final_run(
    experiment_id,
    manifest,
    config
):

    test = pd.read_csv(
        REPORT_DIR / "final_test_metrics.csv"
    ).iloc[0]

    targeting = pd.read_csv(
        REPORT_DIR / "final_test_targeting.csv"
    ).iloc[0]

    print("\n===== LOGGING FINAL MODEL =====")

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="retailflow_final_calibrated_rf"
    ) as run:

        mlflow.set_tags({

            "project": "RetailFlow",

            "stage": "final_evaluation",

            "model_status": "frozen_and_tested",

            "run_origin": "historical_import",

            "dataset_sha256": manifest["sha256"],

            "model_sha256": config["model_sha256"],

            "target": manifest["target"],

            "test_evaluated": "true",

            "test_period": "2011-11"
        })

        params = config["params"].copy()

        params.update({

            "algorithm": "RandomForestClassifier",

            "feature_count": config[
                "feature_count"
            ],

            "probability_type": config[
                "probability_type"
            ],

            "calibration_method": "sigmoid",

            "calibration_slope": config[
                "calibration"
            ]["slope"],

            "calibration_intercept": config[
                "calibration"
            ]["intercept"],

            "classification_threshold": config[
                "threshold"
            ],

            "selection_metric": config[
                "selection_metric"
            ],

            "threshold_objective": config[
                "threshold_objective"
            ],

            "targeting_fraction": config[
                "targeting_fraction"
            ],

            "training_samples": config[
                "training_samples"
            ],

            "random_state": 42
        })

        mlflow.log_params(params)

        # Log frozen validation metrics
        mlflow.log_metrics({

            "validation_average_precision": config[
                "validation_average_precision"
            ],

            "validation_roc_auc": config[
                "validation_roc_auc"
            ],

            "validation_f1": config[
                "validation_f1"
            ]
        })

        # Log final held-out metrics
        log_numeric_metrics(
            test,
            prefix="test"
        )

        log_numeric_metrics(
            targeting,
            prefix="test_targeting"
        )

        # Save the frozen model artifact.
        # The separate JSON contains the
        # calibration and threshold parameters.
        mlflow.log_artifact(
            str(MODEL_PATH),
            artifact_path="model"
        )

        mlflow.log_artifact(
            str(
                REPORT_DIR
                / "final_model_config.json"
            ),
            artifact_path="model"
        )

        mlflow.log_artifact(
            str(MANIFEST_PATH),
            artifact_path="dataset"
        )

        # Log supporting evaluation reports
        report_files = [

            "final_test_metrics.csv",

            "final_test_comparison.csv",

            "final_test_targeting.csv",

            "validation_test_comparison.csv",

            "detailed_validation_metrics.csv",

            "threshold_analysis.csv",

            "customer_targeting.csv",

            "final_validation_comparison.csv"
        ]

        for filename in report_files:

            mlflow.log_artifact(
                str(REPORT_DIR / filename),
                artifact_path="reports"
            )

        # Log evaluation visualizations
        mlflow.log_artifacts(
            str(REPORT_DIR / "plots"),
            artifact_path="plots"
        )

        # Log best hyperparameters
        mlflow.log_artifact(
            str(
                TUNING_DIR
                / "best_hyperparameters.json"
            ),
            artifact_path="tuning"
        )

        # Save exact feature list
        mlflow.log_dict(
            {
                "features": config["features"]
            },
            "model/features.json"
        )

        # Save model limitation notes
        mlflow.log_text(
            """
RetailFlow Final Model

Model: Calibrated Random Forest

Evaluation:
Independent November 2011 temporal test split.

Limitations:
- Historical retail data from 2010-2011.
- Eligible customers purchased in the prior 90 days.
- Temporal changes can affect probability calibration.
- Customer propensity does not measure causal uplift.
- Classification threshold optimized on validation F1.
- Marketing capacity of 20% is hypothetical.

Deployment requirement:
Apply the saved sigmoid calibration and frozen
classification threshold to the raw model output.

The Joblib artifact alone returns raw probabilities.
""",
            "documentation/model_notes.txt"
        )

        print("Final model run ID:", run.info.run_id)

        print("[PASS] Final model artifact logged")

        return {

            "experiment": FINAL_EXPERIMENT,

            "model": "retailflow_final_calibrated_rf",

            "run_id": run.info.run_id
        }


# 9. Main workflow
def main():

    print("\n===== RETAILFLOW MLFLOW TRACKING =====")

    print("MLflow version:", mlflow.__version__)

    print("Tracking URI:", TRACKING_URI)

    config_path = (
        REPORT_DIR / "final_model_config.json"
    )

    hyperparameter_path = (
        TUNING_DIR / "best_hyperparameters.json"
    )

    require_files([

        MANIFEST_PATH,

        MODEL_PATH,

        config_path,

        hyperparameter_path,

        REPORT_DIR / "final_model_comparison.csv",

        REPORT_DIR / "final_test_metrics.csv",

        REPORT_DIR / "final_test_targeting.csv",

        REPORT_DIR / "final_test_comparison.csv",

        REPORT_DIR / "validation_test_comparison.csv",

        REPORT_DIR / "detailed_validation_metrics.csv",

        REPORT_DIR / "threshold_analysis.csv",

        REPORT_DIR / "customer_targeting.csv",

        REPORT_DIR / "final_validation_comparison.csv",

        TUNING_DIR / "logistic_trials.csv",

        TUNING_DIR / "random_forest_trials.csv",

        TUNING_DIR / "xgboost_trials.csv"
    ])

    manifest = read_json(MANIFEST_PATH)

    config = read_json(config_path)

    optimized = read_json(hyperparameter_path)

    # Verify dataset and model identity
    if not manifest["ready_for_model_training"]:

        raise RuntimeError(
            "Dataset validation is incomplete"
        )

    if config["status"] != "FROZEN":

        raise RuntimeError(
            "Model has not been frozen"
        )

    if (
        config["dataset_sha256"]
        != manifest["sha256"]
    ):

        raise RuntimeError(
            "Dataset identity mismatch"
        )

    if (
        checksum(MODEL_PATH)
        != config["model_sha256"]
    ):

        raise RuntimeError(
            "Model checksum mismatch"
        )

    print("[PASS] Model and dataset identity verified")

    # Prevent accidental repeated imports
    index_path = (
        REPORT_DIR / "mlflow_run_index.csv"
    )

    if index_path.exists():

        raise RuntimeError(
            "MLflow run index already exists. "
            "Open the existing MLflow dashboard."
        )

    development_id = get_experiment_id(
        DEVELOPMENT_EXPERIMENT
    )

    final_id = get_experiment_id(
        FINAL_EXPERIMENT
    )

    records = log_development_runs(
        development_id,
        manifest,
        optimized
    )

    records.append(
        log_final_run(
            final_id,
            manifest,
            config
        )
    )

    index = pd.DataFrame(records)

    index.to_csv(
        index_path,
        index=False
    )

    print("\n===== MLFLOW RUN SUMMARY =====")

    print(index.to_string(index=False))

    print("\nTotal logged runs:", len(index))

    print("Database:", DATABASE_PATH)

    print("Artifacts:", ARTIFACT_ROOT)

    print("Run index:", index_path)

    print("\nMLFLOW EXPERIMENT TRACKING COMPLETED")

    print("No models were retrained.")

    print("Frozen model remains unchanged.")


if __name__ == "__main__":
    main()
