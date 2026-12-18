
"""Synthetic prediction contract tests.

No AWS services or serialized model required.
"""

from validate_ml_inference import (
    check_prediction_frame,
    EXPECTED_MODEL_HASH
)
from batch_inference import calibrate_probabilities
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))


@pytest.fixture
def batch():

    # Synthetic data matching our historical validation contract.
    # These are not actual customer records.

    n = 2151
    positive = 1194
    top = 431

    config = {
        "model_name": "optimized_random_forest",
        "calibration": {
            "slope": 0.9392959874021699,
            "intercept": -0.734687116426286
        },
        "threshold": 0.23836148948864996,
        "targeting_fraction": 0.2,
    }

    manifest = {
        "model_version": "1.0.0",
        "model_sha256": EXPECTED_MODEL_HASH
    }

    raw = np.r_[
        np.full(positive, 0.8),
        np.full(n - positive, 0.1)
    ]

    p = calibrate_probabilities(raw, config)

    features = pd.DataFrame({

        "customer_id": [
            f"synthetic-{i:05d}"
            for i in range(n)
        ],

        "snapshot_date": pd.to_datetime(
            ["2011-10-01"] * n
        ),

    })

    pred = features.copy()

    pred["raw_probability"] = raw

    pred["purchase_probability"] = p

    pred["predicted_purchase"] = (
        p >= config["threshold"]
    ).astype(int)

    pred["classification_threshold"] = config["threshold"]

    pred["priority_rank"] = np.arange(1, n + 1)

    pred["top_20_percent"] = np.arange(1, n + 1) <= top

    pred["model_name"] = config["model_name"]

    pred["model_version"] = manifest["model_version"]

    pred["model_sha256"] = manifest["model_sha256"]

    pred["scored_at_utc"] = "2026-01-01T00:00:00Z"

    return pred, features, manifest, config


def test_valid_predictions_and_tie_breaking(batch):

    pred, features, manifest, config = batch

    # Shuffling rows should not change assigned ranks.

    metrics = check_prediction_frame(
        pred.sample(frac=1, random_state=7),
        features,
        manifest,
        config
    )

    assert metrics["customers_scored"] == 2151

    assert metrics["predicted_purchasers"] == 1194

    assert metrics["predicted_non_purchasers"] == 957

    assert metrics["top_ranked_customers"] == 431


@pytest.mark.parametrize("column, value, error", [

    ("raw_probability", 1.1, ValueError),

    ("purchase_probability", -0.1, ValueError),

    ("purchase_probability", 0.5, AssertionError),

    ("predicted_purchase", 0, AssertionError),

    ("classification_threshold", 0.5, ValueError),

    ("priority_rank", 2, AssertionError),

    ("top_20_percent", False, AssertionError),

    ("model_name", "wrong-model", ValueError),

    ("model_version", "2.0.0", ValueError),

    ("model_sha256", "0" * 64, ValueError),

    ("customer_id", "unknown-customer", AssertionError),

    ("scored_at_utc", "2026-01-02T00:00:00Z", ValueError),

])
def test_corrupted_predictions_rejected(
    batch, column, value, error
):

    pred, features, manifest, config = batch

    pred.loc[0, column] = value

    with pytest.raises(error):

        check_prediction_frame(
            pred,
            features,
            manifest,
            config
        )


def test_duplicate_customer_rejected(batch):

    pred, features, manifest, config = batch

    pred.loc[1, "customer_id"] = pred.loc[0, "customer_id"]

    with pytest.raises(
        ValueError,
        match="Duplicate prediction keys"
    ):

        check_prediction_frame(
            pred,
            features,
            manifest,
            config
        )


def test_missing_prediction_row_rejected(batch):

    pred, features, manifest, config = batch

    with pytest.raises(
        ValueError,
        match="Prediction row count mismatch"
    ):

        check_prediction_frame(
            pred.iloc[:-1],
            features,
            manifest,
            config
        )


def test_unexpected_prediction_column_rejected(batch):

    pred, features, manifest, config = batch

    with pytest.raises(
        ValueError,
        match="Unexpected prediction schema"
    ):

        check_prediction_frame(
            pred.assign(unexpected=1),
            features,
            manifest,
            config
        )
