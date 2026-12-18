
"""Offline tests for RetailFlow orchestration quality gates."""

import json

import pytest

from retailflow_quality_gates import (
    check_data,
    check_ml,
    matching_report,
)


@pytest.fixture
def data_report():

    return {
        "status": "SUCCESS",
        "mode": "verify",
        "rows": 541909,
        "bronze_batches": 305,
        "silver_batches": 305,
        "bronze_uploaded": 0,
        "silver_uploaded": 0,
        "gold_tests_passed": 40,
        "gold_rebuilt": False,
    }


@pytest.fixture
def ml_report():

    return {
        "status": "SUCCESS",
        "snapshot_date": "2011-10-01",
        "customers_scored": 2151,
        "predicted_purchasers": 1194,
        "predicted_non_purchasers": 957,
        "top_ranked_customers": 431,
        "feature_count": 7,
        "reference_feature_values_matched": 15057,
        "model_name": "optimized_random_forest",
        "model_version": "1.0.0",
        "model_sha256": (
            "3b54d97f128cf30ce4ce741a766da16da"
            "644b0507306e0a848d2b032c9611ae4"
        ),
        "config_sha256": (
            "e9e65b20ce7aeb9567fa7b79c6b17b23"
            "dfced76f51c5f28a36b02aa55d454033"
        ),
        "target_labels_used": False,
        "model_retrained": False,
    }


def test_valid_data_report(data_report):

    check_data(data_report, "verify")


def test_valid_publish_report(data_report):

    data_report["mode"] = "publish"
    data_report["bronze_uploaded"] = 1
    data_report["silver_uploaded"] = 1

    check_data(data_report, "publish")


@pytest.mark.parametrize("field, value, message", [

    ("mode", "publish", "Unexpected DE mode"),

    ("rows", 541908, "Unexpected transaction count"),

    ("bronze_batches", 304, "Unexpected batch counts"),

    ("silver_batches", 304, "Unexpected batch counts"),

    ("gold_tests_passed", 39, "Gold quality gate failed"),

    ("gold_rebuilt", True, "Unexpected Gold rebuild"),

    ("bronze_uploaded", 1, "Unexpected uploads"),

    ("silver_uploaded", 1, "Unexpected uploads"),

])
def test_invalid_data_report(
    data_report, field, value, message
):

    data_report[field] = value

    with pytest.raises(RuntimeError, match=message):

        check_data(data_report, "verify")


def test_valid_ml_report(ml_report):

    check_ml(ml_report)


@pytest.mark.parametrize("field, value", [

    ("snapshot_date", "2011-11-01"),

    ("customers_scored", 2150),

    ("predicted_purchasers", 1193),

    ("predicted_non_purchasers", 956),

    ("top_ranked_customers", 430),

    ("feature_count", 8),

    ("reference_feature_values_matched", 15056),

    ("model_name", "wrong_model"),

    ("model_version", "2.0.0"),

    ("model_sha256", "0" * 64),

    ("config_sha256", "0" * 64),

    ("target_labels_used", True),

    ("model_retrained", True),

])
def test_invalid_ml_report(ml_report, field, value):

    ml_report[field] = value

    with pytest.raises(RuntimeError):

        check_ml(ml_report)


def write_report(root, directory, run_id, status):

    path = (
        root
        / directory
        / "reports"
        / "pipeline_summary.json"
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps({
            "run_id": run_id,
            "status": status,
        }),
        encoding="utf-8"
    )

    return path


PATTERN = "run-*/reports/pipeline_summary.json"


def test_exact_child_report_selected(tmp_path):

    write_report(
        tmp_path, "run-other", "other-run", "SUCCESS"
    )

    expected = write_report(
        tmp_path, "run-correct", "expected-run", "SUCCESS"
    )

    path, report = matching_report(
        tmp_path,
        PATTERN,
        "expected-run"
    )

    assert path == expected
    assert report["run_id"] == "expected-run"


def test_missing_child_report_rejected(tmp_path):

    with pytest.raises(
        RuntimeError,
        match="Expected exactly one report"
    ):

        matching_report(
            tmp_path,
            PATTERN,
            "missing-run"
        )


def test_duplicate_child_reports_rejected(tmp_path):

    write_report(
        tmp_path, "run-one", "same-run", "SUCCESS"
    )

    write_report(
        tmp_path, "run-two", "same-run", "SUCCESS"
    )

    with pytest.raises(
        RuntimeError,
        match="Expected exactly one report"
    ):

        matching_report(
            tmp_path,
            PATTERN,
            "same-run"
        )


def test_failed_child_report_rejected(tmp_path):

    write_report(
        tmp_path, "run-failed", "failed-run", "FAILED"
    )

    with pytest.raises(
        RuntimeError,
        match="Child report is not successful"
    ):

        matching_report(
            tmp_path,
            PATTERN,
            "failed-run"
        )
