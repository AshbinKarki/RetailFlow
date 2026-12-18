
from preprocessing import load_split
from scipy.special import expit
import matplotlib.pyplot as plt
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib

matplotlib.use("Agg")


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml"
    / "customer_features.parquet"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "evaluation"
    / "frozen_random_forest.joblib"
)

CONFIG_PATH = (
    PROJECT_ROOT / "reports" / "ml"
    / "final_model_config.json"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "ml" / "shap"
)

PLOT_DIR = REPORT_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# 2. Calculate file checksum
def checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# 3. Verify frozen model identity
def load_frozen_model():

    config = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    if config["status"] != "FROZEN":

        raise RuntimeError(
            "Model configuration is not frozen."
        )

    if checksum(MODEL_PATH) != config["model_sha256"]:

        raise RuntimeError(
            "Frozen model checksum mismatch."
        )

    if checksum(DATA_PATH) != config["dataset_sha256"]:

        raise RuntimeError(
            "Dataset checksum mismatch."
        )

    if config["probability_type"] != "calibrated":

        raise RuntimeError(
            "Expected calibrated model configuration."
        )

    model = joblib.load(MODEL_PATH)

    print("[PASS] Frozen model identity verified")

    return model, config


# 4. Apply the frozen sigmoid calibration
def calibrate_probabilities(
    probabilities,
    calibration
):

    p = np.clip(
        np.asarray(probabilities),
        1e-6,
        1 - 1e-6
    )

    logits = np.log(
        p / (1 - p)
    )

    return expit(
        calibration["slope"] * logits
        + calibration["intercept"]
    )


# 5. Save SHAP visualizations
def save_plot(filename):

    fig = plt.gcf()

    fig.savefig(
        PLOT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# 6. Main explanation workflow
def main():

    np.random.seed(RANDOM_STATE)

    print("\n===== RETAILFLOW SHAP EXPLAINABILITY =====")

    print("SHAP version:", shap.__version__)

    model, config = load_frozen_model()

    features = config["features"]

    threshold = float(config["threshold"])

    # 7. Load October validation features
    X, _ = load_split(
        "validation",
        features
    )

    X = X.reset_index(drop=True)

    print("\n===== EXPLANATION DATASET =====")

    print("Dataset split: validation")
    print("Samples:", len(X))
    print("Features:", len(features))

    print("\nSelected features:")

    for feature in features:

        print("-", feature)

    # 8. Extract fitted pipeline components
    preprocessor = model.named_steps[
        "preprocessor"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    transformed = preprocessor.transform(X)

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    X_model = pd.DataFrame(
        np.asarray(transformed),
        columns=feature_names
    )

    if X_model.shape != X.shape:

        raise RuntimeError(
            "Unexpected preprocessing output shape."
        )

    if not np.isfinite(X_model.to_numpy()).all():

        raise RuntimeError(
            "Invalid transformed feature values."
        )

    positive_index = int(
        np.flatnonzero(
            classifier.classes_ == 1
        )[0]
    )

    # 9. Generate frozen model predictions
    raw_probabilities = model.predict_proba(
        X
    )[:, positive_index]

    calibrated_probabilities = (
        calibrate_probabilities(
            raw_probabilities,
            config["calibration"]
        )
    )

    predictions = (
        calibrated_probabilities >= threshold
    ).astype(int)

    # 10. Initialize Tree SHAP
    print("\n===== CALCULATING SHAP VALUES =====")

    explainer = shap.TreeExplainer(
        classifier,
        model_output="raw",
        feature_perturbation="tree_path_dependent"
    )

    explanations = explainer(
        X_model,
        check_additivity=True
    )

    # Random Forest binary classification
    # normally produces:
    # samples x features x classes
    print(
        "Original SHAP shape:",
        explanations.values.shape
    )

    if explanations.values.ndim == 3:

        positive_explanations = (
            explanations[:, :, positive_index]
        )

    else:

        raise RuntimeError(
            "Unexpected SHAP output dimensions."
        )

    shap_values = np.asarray(
        positive_explanations.values
    )

    base_values = np.asarray(
        positive_explanations.base_values
    ).reshape(-1)

    print(
        "Positive-class SHAP shape:",
        shap_values.shape
    )

    # 11. Verify SHAP additivity
    reconstructed = (
        base_values + shap_values.sum(axis=1)
    )

    errors = np.abs(
        reconstructed - raw_probabilities
    )

    max_error = float(errors.max())

    print("\n===== SHAP ADDITIVITY CHECK =====")

    print(
        "Maximum reconstruction error:",
        max_error
    )

    if not np.allclose(
        reconstructed,
        raw_probabilities,
        atol=1e-5,
        rtol=0
    ):

        raise RuntimeError(
            "SHAP values do not reconstruct "
            "raw model probabilities."
        )

    print("[PASS] SHAP additivity verified")

    # 12. Global SHAP feature importance
    importance = pd.DataFrame({

        "feature": feature_names,

        "mean_absolute_shap": (
            np.abs(shap_values).mean(axis=0)
        ),

        "mean_signed_shap": (
            shap_values.mean(axis=0)
        )
    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    ).reset_index(drop=True)

    importance["importance_percentage"] = (

        importance["mean_absolute_shap"]

        / importance["mean_absolute_shap"].sum()

        * 100
    )

    importance["rank"] = (
        importance.index + 1
    )

    print("\n===== GLOBAL SHAP FEATURE IMPORTANCE =====")

    print(
        importance.round(6)
        .to_string(index=False)
    )

    importance.to_csv(
        REPORT_DIR / "shap_feature_importance.csv",
        index=False
    )

    # 13. SHAP global importance bar plot
    shap.plots.bar(
        positive_explanations,
        max_display=len(features),
        show=False
    )

    plt.title(
        "RetailFlow - Global SHAP Feature Importance"
    )

    save_plot("shap_global_importance.png")

    # 14. SHAP beeswarm plot
    shap.plots.beeswarm(
        positive_explanations,
        max_display=len(features),
        show=False
    )

    plt.title(
        "RetailFlow - SHAP Summary"
    )

    save_plot("shap_beeswarm.png")

    # 15. Select three representative predictions
    high_index = int(
        np.argmax(calibrated_probabilities)
    )

    low_index = int(
        np.argmin(calibrated_probabilities)
    )

    boundary_index = int(
        np.argmin(
            np.abs(
                calibrated_probabilities - threshold
            )
        )
    )

    cases = {

        "high_propensity": high_index,

        "low_propensity": low_index,

        "decision_boundary": boundary_index
    }

    local_results = []

    print("\n===== INDIVIDUAL CUSTOMER EXPLANATIONS =====")

    for case_name, idx in cases.items():

        print(f"\n--- {case_name.upper()} ---")

        print("Observation index:", idx)

        print(
            "Raw probability:",
            round(raw_probabilities[idx], 6)
        )

        print(
            "Calibrated probability:",
            round(
                calibrated_probabilities[idx],
                6
            )
        )

        print(
            "Predicted class:",
            predictions[idx]
        )

        print(
            "SHAP base value:",
            round(base_values[idx], 6)
        )

        # Individual feature contributions
        detail = pd.DataFrame({

            "feature": feature_names,

            "feature_value": (
                X_model.iloc[idx].to_numpy()
            ),

            "shap_value": shap_values[idx]
        })

        detail["absolute_shap"] = (
            detail["shap_value"].abs()
        )

        detail = detail.sort_values(
            "absolute_shap",
            ascending=False
        )

        print(
            detail.round(6).to_string(
                index=False
            )
        )

        detail["case"] = case_name

        detail["observation_index"] = idx

        detail["raw_probability"] = (
            raw_probabilities[idx]
        )

        detail["calibrated_probability"] = (
            calibrated_probabilities[idx]
        )

        detail["base_value"] = (
            base_values[idx]
        )

        detail["predicted_class"] = (
            predictions[idx]
        )

        local_results.append(detail)

        # Individual waterfall visualization
        shap.plots.waterfall(
            positive_explanations[idx],
            max_display=len(features),
            show=False
        )

        plt.title(
            f"RetailFlow - {case_name.replace('_', ' ').title()}"
        )

        save_plot(
            f"shap_{case_name}_waterfall.png"
        )

    # 16. Save individual explanations
    local_df = pd.concat(
        local_results,
        ignore_index=True
    )

    local_df.to_csv(
        REPORT_DIR / "shap_local_explanations.csv",
        index=False
    )

    # 17. SHAP dependence plot
    top_feature = importance.iloc[0]["feature"]

    top_idx = feature_names.index(
        top_feature
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.scatter(

        X_model[top_feature],

        shap_values[:, top_idx],

        alpha=0.4,

        s=18,

        color="#0D9488"
    )

    ax.axhline(
        0,
        linestyle="--",
        color="gray"
    )

    ax.set_xlabel(top_feature)

    ax.set_ylabel(
        "SHAP contribution to raw probability"
    )

    ax.set_title(
        f"RetailFlow - SHAP Dependence: {top_feature}"
    )

    ax.grid(alpha=0.2)

    fig.tight_layout()

    save_plot("shap_dependence.png")

    # 18. Save explanation values
    values_df = pd.DataFrame(

        shap_values,

        columns=[
            f"shap_{feature}"
            for feature in feature_names
        ]
    )

    values_df["base_value"] = base_values

    values_df["raw_probability"] = (
        raw_probabilities
    )

    values_df["calibrated_probability"] = (
        calibrated_probabilities
    )

    values_df["predicted_class"] = predictions

    values_df.to_csv(
        REPORT_DIR / "shap_values.csv",
        index=False
    )

    # 19. Save reproducibility metadata
    summary = {

        "model_name": config["model_name"],

        "model_sha256": config["model_sha256"],

        "dataset_sha256": config["dataset_sha256"],

        "dataset_split": "validation",

        "explained_samples": len(X),

        "feature_count": len(features),

        "features": feature_names,

        "explainer": "TreeExplainer",

        "feature_perturbation": (
            "tree_path_dependent"
        ),

        "explained_output": (
            "raw_positive_class_probability"
        ),

        "shap_version": shap.__version__,

        "mean_base_value": float(
            base_values.mean()
        ),

        "max_additivity_error": max_error,

        "most_important_feature": top_feature,

        "classification_threshold": threshold,

        "calibration": config["calibration"],

        "example_observations": cases,

        "model_retrained": False
    }

    summary_path = (
        REPORT_DIR / "shap_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # 20. Verify frozen artifact remains unchanged
    if checksum(MODEL_PATH) != config["model_sha256"]:

        raise RuntimeError(
            "Frozen model changed during explanation."
        )

    print("\n===== SHAP REPORTS SAVED =====")

    print(
        REPORT_DIR / "shap_feature_importance.csv"
    )

    print(
        REPORT_DIR / "shap_local_explanations.csv"
    )

    print(
        REPORT_DIR / "shap_values.csv"
    )

    print(summary_path)

    print("Plots:", PLOT_DIR)

    print("\nSHAP EXPLAINABILITY COMPLETED")

    print("[PASS] Frozen model remains unchanged")

    print("No models were retrained.")

    print("November test data was not used.")


if __name__ == "__main__":
    main()
