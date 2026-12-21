
"""Verified model inference service for RetailFlow Streamlit."""

from logging import config
from pathlib import Path
from importlib.util import (
    spec_from_file_location,
    module_from_spec,
)
from threading import RLock

import numpy as np
import pandas as pd
import shap
import streamlit as st
import platform


ROOT = Path(__file__).resolve().parents[2]

INFERENCE_SOURCE = (
    ROOT / "ml" / "batch_inference.py"
)

FEATURE_LABELS = {
    "recency_days": "Recency (days)",
    "purchase_count_90d": "Purchases — 90 days",
    "purchase_count_30d": "Purchases — 30 days",
    "sales_lines_90d": "Sales lines — 90 days",
    "cancellation_lines_90d": "Cancellation lines",
    "gross_sales_90d": "Gross sales — 90 days",
    "average_order_value_90d": "Average order value",
}


# ==========================================
# 1. LOAD THE EXISTING INFERENCE MODULE
# ==========================================

def load_inference_module(model_dir):

    model_dir = Path(model_dir).resolve()

    if not INFERENCE_SOURCE.is_file():

        raise FileNotFoundError(
            "Original inference module is missing."
        )

    spec = spec_from_file_location(
        "retailflow_demo_inference",
        INFERENCE_SOURCE,
    )

    if spec is None or spec.loader is None:

        raise RuntimeError(
            "Cannot load inference module."
        )

    module = module_from_spec(spec)

    spec.loader.exec_module(module)

    # Redirect only this isolated module instance
    # to the Streamlit deployment bundle.

    module.BUNDLE_DIR = model_dir

    module.BUNDLE_MODEL = (
        model_dir / "model.joblib"
    )

    module.BUNDLE_CONFIG = (
        model_dir / "model_config.json"
    )

    module.BUNDLE_MANIFEST = (
        model_dir / "manifest.json"
    )

    return module


# ==========================================
# 2. LOAD AND CACHE THE VERIFIED MODEL
# ==========================================

@st.cache_resource(show_spinner=False)
def get_model_resources(model_dir):

    inference = load_inference_module(
        model_dir
    )

    # Preserve all original integrity,
    # dependency and runtime checks.

    # Permit only the explicitly supported
    # Linux Python patch compatibility trial.

    allow_patch_trial = (
        platform.system() == "Linux"
        and platform.python_version() == "3.13.18"
    )

    model, config, manifest = (
        inference.load_bundle(
            allow_python_patch_mismatch=allow_patch_trial,
        )
    )
    features = config["features"]

    if set(features) != set(FEATURE_LABELS):

        raise RuntimeError(
            "Unexpected model feature configuration."
        )

    if list(model.feature_names_in_) != features:

        raise RuntimeError(
            "Model feature order mismatch."
        )

    positive_indices = np.flatnonzero(
        model.classes_ == 1
    )

    if len(positive_indices) != 1:

        raise RuntimeError(
            "Positive class is unavailable."
        )

    return {
        "model": model,
        "config": config,
        "manifest": manifest,
        "inference": inference,
        "positive_index": int(
            positive_indices[0]
        ),
        "lock": RLock(),
        "explainer": None,
    }


# ==========================================
# 3. VALIDATE HYPOTHETICAL CUSTOMER FEATURES
# ==========================================

def prepare_customer_input(
    customer_features,
    resources,
):

    features = resources[
        "config"
    ]["features"]

    if set(customer_features) != set(features):

        raise ValueError(
            "Unexpected customer feature schema."
        )

    row = {
        "customer_id": "SYNTHETIC-DEMO",
        "snapshot_date": "2011-11-01",
        **customer_features,
    }

    frame = pd.DataFrame([row])

    validated = resources[
        "inference"
    ].validate_input(
        frame,
        features,
    )

    X = validated[features]

    values = X.iloc[0]

    recency = values["recency_days"]

    count90 = values["purchase_count_90d"]

    count30 = values["purchase_count_30d"]

    sales_lines = values["sales_lines_90d"]

    gross = values["gross_sales_90d"]

    aov = values["average_order_value_90d"]

    if recency <= 30 and count30 < 1:

        raise ValueError(
            "Recency within 30 days requires at "
            "least one purchase in the last 30 days."
        )

    if recency > 30 and count30 > 0:

        raise ValueError(
            "Recency above 30 days requires zero "
            "purchases in the last 30 days."
        )

    if sales_lines < count90:

        raise ValueError(
            "Sales lines cannot be fewer than "
            "qualifying purchase invoices."
        )

    if gross <= 0:

        raise ValueError(
            "Gross sales must be positive."
        )

    if not np.isclose(
        aov,
        gross / count90,
        atol=0.01,
        rtol=0,
    ):

        raise ValueError(
            "Average order value does not "
            "reconcile with gross sales."
        )

    return X


# ==========================================
# 4. GENERATE CALIBRATED PREDICTION
# ==========================================

def predict_customer(
    customer_features,
    model_dir,
):

    resources = get_model_resources(
        str(model_dir)
    )

    X = prepare_customer_input(
        customer_features,
        resources,
    )

    model = resources["model"]

    config = resources["config"]

    positive_index = resources[
        "positive_index"
    ]

    with resources["lock"]:

        raw = float(
            model.predict_proba(X)[
                0, positive_index
            ]
        )

        calibrated = float(
            resources["inference"]
            .calibrate_probabilities(
                [raw],
                config,
            )[0]
        )

    if not np.isfinite(calibrated):

        raise RuntimeError(
            "Non-finite purchase probability."
        )

    if not 0 <= calibrated <= 1:

        raise RuntimeError(
            "Invalid purchase probability."
        )

    threshold = float(
        config["threshold"]
    )

    return {
        "raw_probability": raw,
        "purchase_probability": calibrated,
        "threshold": threshold,
        "predicted_purchase": int(
            calibrated >= threshold
        ),
        "model_version": resources[
            "manifest"
        ]["model_version"],
        "features": dict(
            customer_features
        ),
    }


# ==========================================
# 5. GENERATE LOCAL SHAP EXPLANATIONS
# ==========================================

def explain_customer(
    customer_features,
    model_dir,
):

    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier

    resources = get_model_resources(
        str(model_dir)
    )

    X = prepare_customer_input(
        customer_features,
        resources,
    )

    model = resources["model"]

    positive_index = resources["positive_index"]

    with resources["lock"]:

        # Extract the actual fitted classifier.

        if isinstance(model, Pipeline):

            forest = model.steps[-1][1]

            # Apply the existing fitted preprocessing.
            # Do not fit or retrain anything.

            if len(model.steps) > 1:

                preprocessing = model[:-1]

                X_transformed = preprocessing.transform(X)

                transformed_names = list(
                    preprocessing.get_feature_names_out(
                        X.columns.tolist()
                    )
                )

                if transformed_names != X.columns.tolist():

                    raise RuntimeError(
                        "Preprocessing changed feature names "
                        "or order. SHAP mapping requires review."
                    )

            else:

                X_transformed = X

        else:

            forest = model

            X_transformed = X

        if not isinstance(
            forest,
            RandomForestClassifier
        ):

            raise RuntimeError(
                "Expected a fitted Random Forest."
            )

        if X_transformed.shape[1] != len(X.columns):

            raise RuntimeError(
                "Preprocessed feature count mismatch."
            )

        forest_indices = np.flatnonzero(
            forest.classes_ == 1
        )

        if len(forest_indices) != 1:

            raise RuntimeError(
                "Random Forest positive class unavailable."
            )

        forest_positive_index = int(
            forest_indices[0]
        )

        # Verify that the extracted forest produces
        # the same probability as the full pipeline.

        raw_probability = float(
            model.predict_proba(X)[
                0, positive_index
            ]
        )

        forest_probability = float(
            forest.predict_proba(X_transformed)[
                0, forest_positive_index
            ]
        )

        if not np.isclose(
            raw_probability,
            forest_probability,
            atol=1e-10,
            rtol=0,
        ):

            raise RuntimeError(
                "Pipeline and Random Forest predictions "
                "do not match."
            )

        # Explain the Random Forest, not the Pipeline.

        if resources["explainer"] is None:

            resources["explainer"] = (
                shap.TreeExplainer(
                    forest,
                    feature_perturbation=(
                        "tree_path_dependent"
                    ),
                    model_output="raw",
                )
            )

        explainer = resources["explainer"]

        shap_values = explainer.shap_values(
            X_transformed
        )

        # Handle old and new SHAP output formats.

        if isinstance(shap_values, list):

            contributions = np.asarray(
                shap_values[forest_positive_index]
            )[0]

        else:

            values = np.asarray(shap_values)

            if values.ndim == 3:

                contributions = values[
                    0, :, forest_positive_index
                ]

            else:

                raise RuntimeError(
                    f"Unexpected SHAP shape: {values.shape}"
                )

        baseline = float(
            np.asarray(
                explainer.expected_value
            ).reshape(-1)[forest_positive_index]
        )

    if len(contributions) != len(X.columns):

        raise RuntimeError(
            "SHAP feature count mismatch."
        )

    if not np.isfinite(contributions).all():

        raise RuntimeError(
            "Invalid SHAP contributions."
        )

    reconstructed = float(
        baseline + contributions.sum()
    )

    # Verify SHAP additivity against the original
    # complete inference pipeline.

    if not np.isclose(
        reconstructed,
        raw_probability,
        atol=1e-6,
        rtol=0,
    ):

        raise RuntimeError(
            "SHAP additivity reconciliation failed."
        )

    explanation = pd.DataFrame({
        "feature": X.columns.tolist(),

        "feature_label": [
            FEATURE_LABELS[name]
            for name in X.columns
        ],

        "feature_value": (
            X.iloc[0].to_numpy()
        ),

        "shap_value": contributions,
    })

    explanation["absolute_impact"] = (
        explanation["shap_value"].abs()
    )

    explanation = explanation.sort_values(
        "absolute_impact",
        ascending=False,
    ).reset_index(drop=True)

    print("[PASS] Pipeline preprocessing applied")
    print("[PASS] Random Forest estimator extracted")
    print("[PASS] Pipeline and forest probabilities match")
    print("[PASS] SHAP additivity reconciled")

    return {
        "baseline": baseline,
        "raw_probability": raw_probability,
        "reconstructed_probability": reconstructed,
        "explanation": explanation,
    }
