
"""RetailFlow application smoke tests."""

from pathlib import Path
import sys
import time

import streamlit as st
from streamlit.testing.v1 import AppTest


APP_DIR = Path(__file__).resolve().parents[1]
APP_PATH = APP_DIR / "app.py"

sys.path.insert(0, str(APP_DIR))


def check(condition, description):

    if not condition:
        raise AssertionError(description)

    print(f"[PASS] {description}")


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("RETAILFLOW APPLICATION SMOKE TEST")
    print("=" * 65)

    print("Python version:", sys.version.split()[0])
    print("Streamlit version:", st.__version__)

    check(
        APP_PATH.is_file(),
        "Application entrypoint exists",
    )

    # ==========================================
    # 1. APPLICATION STARTUP
    # ==========================================

    print("\n===== APPLICATION STARTUP =====")

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=120,
    ).run()

    if len(app.exception) > 0:

        print("\nAPPLICATION EXCEPTIONS:")

        for error in app.exception:
            print(error.message)

        raise RuntimeError(
            "RetailFlow application startup failed"
        )

    check(
        len(app.exception) == 0,
        "Application started without exceptions",
    )

    check(
        len(app.error) == 0,
        "No application error messages",
    )

    # ==========================================
    # 2. OVERVIEW METRICS
    # ==========================================

    print("\n===== OVERVIEW KPI VALIDATION =====")

    metrics = {
        metric.label: str(metric.value)
        for metric in app.metric
    }

    expected_metrics = {
        "Net revenue": "£9.76M",
        "Sales invoices": "19,959",
        "Customers": "4,338",
        "Average order value": "£533.88",
    }

    for label, expected in expected_metrics.items():

        actual = metrics.get(label)

        check(
            actual == expected,
            f"{label}: expected {expected}, "
            f"received {actual}",
        )

    # ==========================================
    # 3. FILTER WIDGET AVAILABILITY
    # ==========================================

    print("\n===== FILTER VALIDATION =====")

    market_widgets = [
        widget
        for widget in app.selectbox
        if widget.label == "Market"
    ]

    check(
        len(market_widgets) == 1,
        "Market filter available",
    )

    market = market_widgets[0]

    check(
        market.value == "All markets",
        "Default market selection is All markets",
    )

    check(
        "United Kingdom" in market.options,
        "United Kingdom market available",
    )

    # ==========================================
    # 4. MARKET FILTER INTERACTION
    # ==========================================

    print("\n===== MARKET INTERACTION TEST =====")

    market.select("United Kingdom").run()

    check(
        len(app.exception) == 0,
        "Market filter rerun completed",
    )

    filtered_metrics = {
        metric.label: str(metric.value)
        for metric in app.metric
    }

    check(
        "Net revenue" in filtered_metrics,
        "Filtered net revenue available",
    )

    check(
        filtered_metrics["Net revenue"]
        != expected_metrics["Net revenue"],
        "Net revenue responds to market selection",
    )

    print(
        "UK net revenue:",
        filtered_metrics["Net revenue"],
    )

    # ==========================================
    # 5. RESTORE DEFAULT FILTER
    # ==========================================

    print("\n===== FILTER RESET TEST =====")

    market = next(
        widget
        for widget in app.selectbox
        if widget.label == "Market"
    )

    market.select("All markets").run()

    check(
        len(app.exception) == 0,
        "Default market restored without errors",
    )

    restored_metrics = {
        metric.label: str(metric.value)
        for metric in app.metric
    }

    for label, expected in expected_metrics.items():

        check(
            restored_metrics.get(label) == expected,
            f"Original {label} restored",
        )

    # ==========================================
    # 6. FINAL SUMMARY
    # ==========================================

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 65)
    print("RETAILFLOW SMOKE TEST SUMMARY")
    print("=" * 65)

    print("Application startup: PASSED")
    print("Overview KPI regression: PASSED")
    print("Market filter availability: PASSED")
    print("Market filter interaction: PASSED")
    print("Filter reset: PASSED")

    print(f"Execution time: {elapsed:.2f} seconds")

    print("\nALL OVERVIEW SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
