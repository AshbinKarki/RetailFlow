
"""Offline tests of the RetailFlow batch-inference input contract."""

from batch_inference import calibrate_probabilities, validate_input
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))


FEATURES = [
    "recency_days",
    "purchase_count_90d",
    "purchase_count_30d",
    "sales_lines_90d",
    "cancellation_lines_90d",
    "gross_sales_90d",
    "average_order_value_90d",
]


@pytest.fixture
def valid_input():
    return pd.DataFrame({
        "customer_id": [" 10001 ", "10002"],
        "snapshot_date": ["2011-10-01", "2011-10-01"],
        "recency_days": [1, 90],
        "purchase_count_90d": [3, 1],
        "purchase_count_30d": [1, 0],
        "sales_lines_90d": [8, 2],
        "cancellation_lines_90d": [0, 1],
        "gross_sales_90d": [120.5, 30.0],
        "average_order_value_90d": [40.17, 30.0],
    })


def test_valid_input_normalized_without_mutating_source(valid_input):

    before = valid_input.copy(deep=True)

    result = validate_input(valid_input, FEATURES)

    pd.testing.assert_frame_equal(valid_input, before)

    assert result["customer_id"].tolist() == ["10001", "10002"]

    assert pd.api.types.is_datetime64_any_dtype(
        result["snapshot_date"]
    )

    assert all(
        str(result[c].dtype) == "float64"
        for c in FEATURES
    )


@pytest.mark.parametrize("column", FEATURES)
def test_missing_required_feature_rejected(valid_input, column):

    with pytest.raises(ValueError, match="Invalid input schema"):
        validate_input(
            valid_input.drop(columns=column),
            FEATURES
        )


@pytest.mark.parametrize("column", [
    "purchased_next_30d",
    "dataset_split",
    "label_window_end"
])
def test_future_label_or_metadata_rejected(valid_input, column):

    with pytest.raises(ValueError, match="Invalid input schema"):
        validate_input(
            valid_input.assign(**{column: 1}),
            FEATURES
        )


@pytest.mark.parametrize("column, values, message", [

    ("customer_id", ["", "10002"],
     "Empty customer identifiers"),

    ("customer_id", [None, "10002"],
     "Missing values"),

    ("customer_id", ["10001", " 10001 "],
     "Duplicate customer snapshots"),

    ("snapshot_date", ["2011-10-01", "2011-10-02"],
     "one snapshot date"),

    ("snapshot_date", ["2011-10-01 12:00", "2011-10-01 00:00"],
     "calendar dates"),

    ("recency_days", [0, 90],
     "Recency must be"),

    ("recency_days", [91, 90],
     "Recency must be"),

    ("purchase_count_90d", [0, 1],
     "Customers must have purchased"),

    ("purchase_count_30d", [4, 0],
     "Invalid historical purchase counts"),

    ("sales_lines_90d", [1.5, 2],
     "Count features must contain integers"),

    ("cancellation_lines_90d", [-1, 1],
     "Unexpected negative feature values"),

    ("gross_sales_90d", [np.inf, 30.0],
     "Invalid numeric feature values"),

    ("average_order_value_90d", [np.nan, 30.0],
     "Missing values"),

])
def test_invalid_input_rejected(
    valid_input, column, values, message
):

    with pytest.raises(ValueError, match=message):
        validate_input(
            valid_input.assign(**{column: values}),
            FEATURES
        )


def test_empty_batch_rejected(valid_input):

    with pytest.raises(ValueError, match="Inference input is empty"):
        validate_input(valid_input.iloc[:0], FEATURES)


def test_sigmoid_calibration_identity_and_finite_endpoints():

    p = np.array([0.0, 0.2, 0.5, 0.8, 1.0])

    config = {
        "calibration": {
            "slope": 1.0,
            "intercept": 0.0
        }
    }

    result = calibrate_probabilities(p, config)

    np.testing.assert_allclose(
        result,
        np.clip(p, 1e-6, 1 - 1e-6),
        atol=1e-12,
        rtol=0
    )

    assert np.isfinite(result).all()
    assert np.all(np.diff(result) > 0)
