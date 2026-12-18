
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import optuna

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier

from preprocessing import (
    FULL_FEATURES,
    REDUCED_FEATURES,
    load_split,
    build_logistic_preprocessor,
    build_tree_preprocessor
)

from train_baseline import evaluate_model


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

TUNING_DIR = REPORT_DIR / "tuning"

TUNING_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

N_TRIALS = 20

FAMILIES = [
    "logistic",
    "random_forest",
    "xgboost"
]


# 2. Verify dataset readiness
def verify_dataset_manifest():

    manifest_path = (
        PROJECT_ROOT
        / "reports"
        / "ml_dataset_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if not manifest.get("ready_for_model_training"):

        raise RuntimeError(
            "Dataset manifest is not ready for training. "
            "Run validate_features.py first."
        )

    checksum = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    if checksum != manifest["sha256"]:

        raise RuntimeError(
            "Dataset changed after validation."
        )

    print("[PASS] Dataset manifest verified")


# 3. Create temporal cross-validation folds
def build_temporal_folds(metadata):

    snapshot_dates = pd.to_datetime(
        metadata["snapshot_date"]
    )

    label_ends = pd.to_datetime(
        metadata["label_window_end"]
    )

    unique_dates = sorted(
        snapshot_dates.unique()
    )

    if len(unique_dates) != 7:

        raise ValueError(
            "Expected seven training snapshot dates."
        )

    folds = []

    print("\n===== TEMPORAL CROSS-VALIDATION =====")

    # Use the final four training months
    # as internal validation folds
    for fold_number, validation_date in enumerate(
        unique_dates[3:],
        start=1
    ):

        train_mask = (
            (snapshot_dates < validation_date)
            &
            (label_ends <= validation_date)
        )

        validation_mask = (
            snapshot_dates == validation_date
        )

        train_indices = np.flatnonzero(
            train_mask.to_numpy()
        )

        validation_indices = np.flatnonzero(
            validation_mask.to_numpy()
        )

        if (
            len(train_indices) == 0
            or len(validation_indices) == 0
        ):

            raise ValueError("Empty temporal fold")

        max_label_end = label_ends.iloc[
            train_indices
        ].max()

        if max_label_end > validation_date:

            raise ValueError(
                "Temporal label leakage detected."
            )

        folds.append((
            train_indices,
            validation_indices
        ))

        print(f"\nFold {fold_number}")

        print(
            "Training start:",
            snapshot_dates.iloc[
                train_indices
            ].min().date()
        )

        print(
            "Training end:",
            snapshot_dates.iloc[
                train_indices
            ].max().date()
        )

        print(
            "Validation date:",
            pd.Timestamp(validation_date).date()
        )

        print(
            "Training samples:",
            len(train_indices)
        )

        print(
            "Validation samples:",
            len(validation_indices)
        )

        print("[PASS] Temporal leakage check")

    return folds


# 4. Define Optuna search spaces
def suggest_parameters(trial, family):

    params = {
        "feature_set": trial.suggest_categorical(
            "feature_set",
            ["full", "reduced"]
        )
    }

    if family == "logistic":

        params.update({

            "use_log": trial.suggest_categorical(
                "use_log",
                [True, False]
            ),

            "alpha": trial.suggest_float(
                "alpha",
                0.001,
                100.0,
                log=True
            ),

            "class_weight": trial.suggest_categorical(
                "class_weight",
                ["none", "balanced"]
            )
        })

    elif family == "random_forest":

        params.update({

            "n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                300,
                step=50
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                3,
                10
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                5,
                50
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                3,
                30
            ),

            "max_features": trial.suggest_categorical(
                "max_features",
                ["sqrt", 0.7, 1.0]
            ),

            "class_weight": trial.suggest_categorical(
                "class_weight",
                ["none", "balanced"]
            )
        })

    elif family == "xgboost":

        params.update({

            "n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                500,
                step=50
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                2,
                6
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.15,
                log=True
            ),

            "min_child_weight": trial.suggest_int(
                "min_child_weight",
                3,
                25
            ),

            "subsample": trial.suggest_float(
                "subsample",
                0.6,
                1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha",
                0.00001,
                10.0,
                log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                0.1,
                30.0,
                log=True
            ),

            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight",
                1.0,
                3.0
            )
        })

    else:

        raise ValueError(
            f"Unknown model family: {family}"
        )

    return params


# 5. Build reusable model pipelines
def build_candidate(family, params):

    config = params.copy()

    feature_set = config.pop("feature_set")

    features = (
        FULL_FEATURES
        if feature_set == "full"
        else REDUCED_FEATURES
    )

    if family == "logistic":

        use_log = config.pop("use_log")

        if config["class_weight"] == "none":
            config["class_weight"] = None

        preprocessor = build_logistic_preprocessor(
            features,
            use_log=use_log
        )

        classifier = LogisticRegression(
            **config,
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_STATE
        )

    elif family == "random_forest":

        if config["class_weight"] == "none":
            config["class_weight"] = None

        preprocessor = build_tree_preprocessor()

        classifier = RandomForestClassifier(
            **config,
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=2
        )

    elif family == "xgboost":

        preprocessor = build_tree_preprocessor()

        classifier = XGBClassifier(
            **config,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=0
        )

    else:

        raise ValueError(
            f"Unknown model family: {family}"
        )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    return model, features


# 6. Evaluate one configuration across folds
def cross_validate_candidate(
    family,
    params,
    X,
    y,
    folds
):

    fold_scores = []

    for train_idx, val_idx in folds:

        # A new model is created for every fold
        model, features = build_candidate(
            family,
            params
        )

        X_train = X.iloc[
            train_idx
        ][features]

        y_train = y.iloc[train_idx]

        X_val = X.iloc[
            val_idx
        ][features]

        y_val = y.iloc[val_idx]

        if (
            y_train.nunique() != 2
            or y_val.nunique() != 2
        ):

            raise ValueError(
                "Both target classes are required."
            )

        # Preprocessing and training use
        # only the current fold's training data
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(
            X_val
        )[:, 1]

        score = average_precision_score(
            y_val,
            probabilities
        )

        fold_scores.append(float(score))

    return fold_scores


# 7. Define the Optuna objective
def objective(trial, family, X, y, folds):

    params = suggest_parameters(
        trial,
        family
    )

    fold_scores = cross_validate_candidate(
        family,
        params,
        X,
        y,
        folds
    )

    mean_score = float(
        np.mean(fold_scores)
    )

    std_score = float(
        np.std(fold_scores)
    )

    trial.set_user_attr(
        "fold_scores",
        fold_scores
    )

    trial.set_user_attr(
        "cv_std",
        std_score
    )

    return mean_score


# 8. Previous best configurations
# Evaluate them on the same temporal folds.
BASELINE_PARAMS = {

    "logistic": {
        "feature_set": "reduced",
        "use_log": False,
        "alpha": 1.0,
        "class_weight": "none"
    },

    "random_forest": {
        "feature_set": "reduced",
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "class_weight": "none"
    },

    "xgboost": {
        "feature_set": "reduced",
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "scale_pos_weight": 1.0
    }
}


# 9. Main optimization workflow
def main():

    verify_dataset_manifest()

    print("\n===== OPTUNA MODEL OPTIMIZATION =====")

    # Load training observations
    X_train, y_train = load_split(
        "train",
        FULL_FEATURES
    )

    metadata = pd.read_parquet(
        DATA_PATH,
        columns=[
            "dataset_split",
            "snapshot_date",
            "label_window_end"
        ]
    )

    metadata = metadata.loc[
        metadata["dataset_split"] == "train"
    ].copy()

    if not X_train.index.equals(metadata.index):

        raise ValueError(
            "Feature and metadata row alignment failed."
        )

    if not y_train.index.equals(X_train.index):

        raise ValueError(
            "Feature and target alignment failed."
        )

    folds = build_temporal_folds(metadata)

    print("\nTraining observations:", len(X_train))
    print("Number of temporal folds:", len(folds))
    print("Trials per model family:", N_TRIALS)

    best_configs = {}

    cv_results = []

    # 10. Optimize each algorithm family
    for family in FAMILIES:

        print(
            f"\n===== OPTIMIZING "
            f"{family.upper()} ====="
        )

        # Re-evaluate the existing baseline
        # on identical temporal folds
        baseline_scores = cross_validate_candidate(
            family,
            BASELINE_PARAMS[family],
            X_train,
            y_train,
            folds
        )

        baseline_mean = float(
            np.mean(baseline_scores)
        )

        print(
            "Original baseline CV AP:",
            round(baseline_mean, 4)
        )

        sampler = optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=5
        )

        study = optuna.create_study(
            study_name=f"retailflow_{family}",
            direction="maximize",
            sampler=sampler
        )

        study.optimize(
            lambda trial: objective(
                trial,
                family,
                X_train,
                y_train,
                folds
            ),
            n_trials=N_TRIALS,
            n_jobs=1,
            show_progress_bar=True
        )

        best_trial = study.best_trial

        tuned_cv_ap = float(
            best_trial.value
        )

        tuned_params = dict(
            best_trial.params
        )

        # Save every trial
        study.trials_dataframe().to_csv(
            TUNING_DIR / f"{family}_trials.csv",
            index=False
        )

        # Retain the original baseline if
        # tuning fails to beat its mean CV AP
        if tuned_cv_ap > baseline_mean:

            selected_params = tuned_params

            selected_scores = (
                best_trial.user_attrs["fold_scores"]
            )

            selected_source = "optuna"

        else:

            selected_params = BASELINE_PARAMS[
                family
            ].copy()

            selected_scores = baseline_scores

            selected_source = "original_baseline"

        selected_cv_ap = float(
            np.mean(selected_scores)
        )

        selected_cv_std = float(
            np.std(selected_scores)
        )

        best_configs[family] = {

            "selected_source": selected_source,

            "best_params": selected_params,

            "cv_mean_ap": selected_cv_ap,

            "cv_std_ap": selected_cv_std,

            "cv_fold_scores": selected_scores,

            "baseline_cv_ap": baseline_mean,

            "baseline_fold_scores": baseline_scores,

            "optuna_best_cv_ap": tuned_cv_ap,

            "optuna_best_params": tuned_params,

            "optuna_best_trial": best_trial.number
        }

        cv_results.append({

            "model": family,

            "baseline_cv_ap": baseline_mean,

            "optuna_best_cv_ap": tuned_cv_ap,

            "selected_cv_ap": selected_cv_ap,

            "selected_cv_std": selected_cv_std,

            "selected_source": selected_source
        })

        print("\n===== OPTIMIZATION RESULT =====")

        print("Model:", family)

        print(
            "Baseline CV AP:",
            round(baseline_mean, 4)
        )

        print(
            "Optuna best CV AP:",
            round(tuned_cv_ap, 4)
        )

        print(
            "Selected CV AP:",
            round(selected_cv_ap, 4)
        )

        print("Selected source:", selected_source)

        print(
            "Fold scores:",
            np.round(selected_scores, 4)
        )

        print(
            "Best parameters:",
            json.dumps(selected_params, indent=2)
        )

    # 11. Save optimization results
    config_path = (
        TUNING_DIR / "best_hyperparameters.json"
    )

    config_path.write_text(
        json.dumps(best_configs, indent=4),
        encoding="utf-8"
    )

    cv_results_df = pd.DataFrame(cv_results)

    cv_results_df.to_csv(
        TUNING_DIR / "cross_validation_results.csv",
        index=False
    )

    print("\n===== CROSS-VALIDATION COMPARISON =====")

    print(
        cv_results_df.round(4).to_string(
            index=False
        )
    )

    # 12. October validation is accessed
    # only after all tuning is completed
    X_val, y_val = load_split(
        "validation",
        FULL_FEATURES
    )

    results = []

    for family, config in best_configs.items():

        print(
            f"\n===== FINAL REFIT: "
            f"{family.upper()} ====="
        )

        model, features = build_candidate(
            family,
            config["best_params"]
        )

        # Refit on all seven training months
        model.fit(
            X_train[features],
            y_train
        )

        model_name = f"optimized_{family}"

        for split, X, y in [

            ("train", X_train, y_train),

            ("validation", X_val, y_val)

        ]:

            metrics = evaluate_model(
                model,
                X[features],
                y
            )

            results.append({

                "model": model_name,

                "feature_count": len(features),

                "split": split,

                "cv_mean_ap": config[
                    "cv_mean_ap"
                ],

                "cv_std_ap": config[
                    "cv_std_ap"
                ],

                **metrics
            })

    # 13. Save optimized model metrics
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "optimized_model_results.csv",
        index=False
    )

    validation_results = results_df.loc[
        results_df["split"] == "validation"
    ].copy()

    validation_results = (
        validation_results.sort_values(
            ["average_precision", "roc_auc"],
            ascending=False
        )
    )

    validation_results.to_csv(
        REPORT_DIR / "optimized_validation_results.csv",
        index=False
    )

    display_columns = [
        "model",
        "feature_count",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "log_loss",
        "brier_score"
    ]

    print("\n===== OPTIMIZED MODEL VALIDATION =====")

    print(
        validation_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # 14. Compare original and optimized models
    original_results = pd.read_csv(
        REPORT_DIR / "all_model_results.csv"
    )

    combined = pd.concat(
        [
            original_results,
            results_df
        ],
        ignore_index=True
    )

    combined_validation = combined.loc[
        combined["split"] == "validation"
    ].copy()

    combined_validation = (
        combined_validation.sort_values(
            ["average_precision", "roc_auc"],
            ascending=False
        )
    )

    combined.to_csv(
        REPORT_DIR / "final_model_comparison.csv",
        index=False
    )

    combined_validation.to_csv(
        REPORT_DIR / "final_validation_comparison.csv",
        index=False
    )

    print("\n===== ALL MODEL COMPARISON =====")

    print(
        combined_validation[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # 15. Generalization analysis
    generalization = results_df.pivot(
        index="model",
        columns="split",
        values="average_precision"
    )

    generalization["train_validation_gap"] = (
        generalization["train"]
        - generalization["validation"]
    )

    generalization.to_csv(
        REPORT_DIR / "optimized_generalization.csv"
    )

    print("\n===== OPTIMIZED GENERALIZATION =====")

    print(
        generalization.round(4).to_string()
    )

    print("\n===== REPORTS SAVED =====")

    print("Tuning reports:", TUNING_DIR)
    print("Model metrics:", REPORT_DIR)
    print("Best hyperparameters:", config_path)

    print("\nHYPERPARAMETER OPTIMIZATION COMPLETED")

    print("Test dataset was not used for modeling.")

    print("Threshold optimization is pending.")

    print("No final production model selected.")


if __name__ == "__main__":
    main()
