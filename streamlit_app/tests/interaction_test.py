
"""Automated interaction tests for RetailFlow Streamlit."""

import math
import re
import time

from multipage_smoke_test import create_page_test


PASSED_CHECKS = 0


# ==========================================
# 1. SHARED TEST UTILITIES
# ==========================================

def check(condition, description):

    global PASSED_CHECKS

    if not condition:
        raise AssertionError(description)

    PASSED_CHECKS += 1

    print(f"[PASS] {description}")


def normalize(value):

    return (
        str(value)
        .replace(" ", "")
        .replace("\u00a0", "")
        .replace("×", "x")
    )


def numeric(value):

    text = normalize(value)

    text = (
        text.replace("£", "")
        .replace(",", "")
        .replace("%", "")
        .replace("x", "")
    )

    multiplier = 1

    if text.endswith("M"):
        multiplier = 1_000_000
        text = text[:-1]

    elif text.endswith("K"):
        multiplier = 1_000
        text = text[:-1]

    return float(text) * multiplier


def get_widget(widgets, label):

    matches = [
        widget
        for widget in widgets
        if widget.label == label
    ]

    if len(matches) != 1:

        available = [
            widget.label
            for widget in widgets
        ]

        raise AssertionError(
            f"Expected one widget named {label!r}. "
            f"Found {len(matches)}. "
            f"Available widgets: {available}"
        )

    return matches[0]


def get_metrics(app):

    metrics = {}

    for metric in app.metric:

        metrics.setdefault(
            metric.label,
            str(metric.value),
        )

    return metrics


def expect_metric(app, label, expected):

    metrics = get_metrics(app)

    actual = metrics.get(label)

    check(
        normalize(actual) == normalize(expected),
        f"{label}: expected {expected}, "
        f"received {actual}",
    )


def expect_numeric(app, label, expected, tolerance=0.01):

    metrics = get_metrics(app)

    if label not in metrics:

        raise AssertionError(
            f"Missing metric: {label}"
        )

    actual = numeric(metrics[label])

    check(
        math.isclose(
            actual,
            expected,
            rel_tol=0,
            abs_tol=tolerance,
        ),
        f"{label}: expected {expected}, "
        f"received {actual}",
    )


def clean(app):

    exceptions = [
        error.message
        for error in app.exception
    ]

    errors = [
        str(error.value)
        for error in app.error
    ]

    if exceptions or errors:

        raise AssertionError(
            f"Exceptions: {exceptions}; "
            f"Application errors: {errors}"
        )

    return app


def start_page(title):

    print(f"\n===== {title.upper()} =====")

    app = create_page_test(title).run()

    clean(app)

    check(True, f"{title} initialized successfully")

    return app


# ==========================================
# 2. OVERVIEW INTERACTIONS
# ==========================================

def test_overview():

    app = start_page("Overview")

    expect_metric(
        app,
        "Net revenue",
        "£9.76M",
    )

    expect_metric(
        app,
        "Sales invoices",
        "19,959",
    )

    period = get_widget(
        app.segmented_control,
        "Reporting period",
    )

    period.set_value("3M").run()

    clean(app)

    metrics = get_metrics(app)

    check(
        0 < numeric(metrics["Sales invoices"]) < 19959,
        "Three-month period reduces invoice count",
    )

    check(
        numeric(metrics["Net revenue"]) < 9_760_000,
        "Revenue responds to reporting period",
    )

    get_widget(
        app.segmented_control,
        "Reporting period",
    ).set_value("All").run()

    clean(app)

    expect_metric(
        app,
        "Net revenue",
        "£9.76M",
    )

    expect_metric(
        app,
        "Sales invoices",
        "19,959",
    )


# ==========================================
# 3. SALES INTERACTIONS
# ==========================================

def test_sales():

    app = start_page("Sales")

    expect_metric(
        app,
        "Gross sales",
        "£10.66M",
    )

    expect_metric(
        app,
        "Cancellation value rate",
        "8.42%",
    )

    get_widget(
        app.segmented_control,
        "Reporting period",
    ).set_value("12M").run()

    clean(app)

    expect_metric(
        app,
        "Gross sales",
        "£9.83M",
    )

    expect_metric(
        app,
        "Net revenue",
        "£9.01M",
    )

    expect_metric(
        app,
        "Cancellation value rate",
        "8.36%",
    )

    get_widget(
        app.segmented_control,
        "Reporting period",
    ).set_value("All").run()

    clean(app)

    expect_metric(
        app,
        "Gross sales",
        "£10.66M",
    )

    expect_metric(
        app,
        "Net revenue",
        "£9.76M",
    )


# ==========================================
# 4. CUSTOMER INTERACTIONS
# ==========================================

def test_customers():

    app = start_page("Customers")

    expect_metric(
        app,
        "Purchasing customers",
        "4,338",
    )

    segments = get_widget(
        app.multiselect,
        "Customer segments",
    )

    segments.set_value(
        ["Champions"]
    ).run()

    clean(app)

    expect_metric(
        app,
        "Purchasing customers",
        "1,009",
    )

    expect_metric(
        app,
        "Average frequency",
        "10.68",
    )

    get_widget(
        app.multiselect,
        "Customer segments",
    ).set_value(
        ["Champions", "At Risk"]
    ).run()

    clean(app)

    expect_metric(
        app,
        "Purchasing customers",
        "1,826",
    )

    get_widget(
        app.button,
        "Reset filters",
    ).click().run()

    clean(app)

    expect_metric(
        app,
        "Purchasing customers",
        "4,338",
    )


# ==========================================
# 5. PRODUCT INTERACTIONS
# ==========================================

def has_product_code(options, code):

    pattern = (
        r"^" + re.escape(code) + r"(?:\s|$)"
        + r"|\[" + re.escape(code) + r"\]"
    )

    return any(
        re.search(
            pattern,
            str(option),
            flags=re.IGNORECASE,
        )
        for option in options
    )


def test_products():

    app = start_page("Products")

    toggle_label = (
        "Exclude known non-merchandise codes"
    )

    deep_dive_label = (
        "Select a product to explore"
    )

    get_widget(
        app.toggle,
        toggle_label,
    ).set_value(True).run()

    clean(app)

    captions = [
        str(item.value)
        for item in app.caption
    ]

    check(
        any(
            "13 known non-merchandise" in text
            for text in captions
        ),
        "13 non-merchandise stock codes excluded",
    )

    selector = get_widget(
        app.selectbox,
        deep_dive_label,
    )

    check(
        not has_product_code(
            selector.options,
            "DOT",
        ),
        "DOTCOM POSTAGE excluded from product selector",
    )

    check(
        has_product_code(
            selector.options,
            "22423",
        ),
        "Regency Cakestand remains available",
    )

    expect_metric(
        app,
        "Gross sales",
        "£10.66M",
    )

    expect_metric(
        app,
        "Products sold",
        "3,921",
    )

    get_widget(
        app.toggle,
        toggle_label,
    ).set_value(False).run()

    clean(app)

    selector = get_widget(
        app.selectbox,
        deep_dive_label,
    )

    check(
        has_product_code(
            selector.options,
            "DOT",
        ),
        "Disabling filter restores DOTCOM POSTAGE",
    )

    expect_metric(
        app,
        "Gross sales",
        "£10.66M",
    )

    get_widget(
        app.toggle,
        toggle_label,
    ).set_value(True).run()

    clean(app)

    get_widget(
        app.text_input,
        "Search products",
    ).set_value("22423").run()

    clean(app)

    selector = get_widget(
        app.selectbox,
        deep_dive_label,
    )

    check(
        len(selector.options) == 1
        and has_product_code(
            selector.options,
            "22423",
        ),
        "Exact stock-code search returns one product",
    )

    get_widget(
        app.text_input,
        "Search products",
    ).set_value("").run()

    clean(app)

    expect_metric(
        app,
        "Net revenue",
        "£9.76M",
    )


# ==========================================
# 6. ML STUDIO INTERACTIONS
# ==========================================

def test_ml_studio():

    app = start_page("ML Studio")

    scenario = get_widget(
        app.selectbox,
        "Customer scenario",
    )

    index = scenario.options.index(
        "Frequent recent shopper"
    )

    scenario.select_index(index).run()

    clean(app)

    get_widget(
        app.button,
        "Predict purchase probability",
    ).click().run()

    clean(app)

    expect_numeric(
        app,
        "Calibrated probability",
        93.77,
    )

    expect_numeric(
        app,
        "Raw probability",
        97.51,
    )

    expect_numeric(
        app,
        "Decision threshold",
        23.84,
    )

    expect_numeric(
        app,
        "Average order value",
        200.00,
    )

    success_messages = [
        str(item.value)
        for item in app.success
    ]

    check(
        any(
            "SHAP additivity verified"
            in message
            for message in success_messages
        ),
        "SHAP additivity verification displayed",
    )

    expect_metric(
        app,
        "ROC-AUC",
        "0.7016",
    )

    expect_metric(
        app,
        "Average precision",
        "0.6742",
    )


# ==========================================
# 7. CAMPAIGN INTERACTIONS
# ==========================================

def test_campaigns():

    app = start_page("Campaigns")

    slider_label = (
        "Percentage of customers to target"
    )

    cost_label = (
        "Contact cost per customer (£)"
    )

    expect_metric(
        app,
        "Customers targeted",
        "493",
    )

    expect_metric(
        app,
        "Purchasers captured",
        "361",
    )

    get_widget(
        app.slider,
        slider_label,
    ).set_value(5).run()

    clean(app)

    expect_metric(
        app,
        "Customers targeted",
        "124",
    )

    expect_metric(
        app,
        "Purchasers captured",
        "116",
    )

    expect_numeric(
        app,
        "Targeting lift",
        2.18,
    )

    get_widget(
        app.slider,
        slider_label,
    ).set_value(100).run()

    clean(app)

    expect_metric(
        app,
        "Customers targeted",
        "2,461",
    )

    expect_metric(
        app,
        "Purchasers captured",
        "1,056",
    )

    expect_numeric(
        app,
        "Purchaser capture rate",
        100,
    )

    expect_numeric(
        app,
        "Targeting lift",
        1.0,
    )

    get_widget(
        app.slider,
        slider_label,
    ).set_value(20).run()

    clean(app)

    get_widget(
        app.number_input,
        cost_label,
    ).set_value(1.0).run()

    clean(app)

    expect_numeric(
        app,
        "Illustrative campaign cost",
        493.00,
    )

    expect_numeric(
        app,
        "Model cost per purchaser captured",
        round(493 / 361, 2),
    )

    expect_numeric(
        app,
        "Targeting lift",
        1.71,
    )

    # Restore original cost.

    get_widget(
        app.number_input,
        cost_label,
    ).set_value(0.50).run()

    clean(app)

    expect_numeric(
        app,
        "Illustrative campaign cost",
        246.50,
    )


# ==========================================
# 8. MLOPS VALIDATION
# ==========================================

def test_mlops():

    app = start_page("MLOps")

    expect_metric(
        app,
        "Required assets available",
        "16/16",
    )

    expect_metric(
        app,
        "Aggregate consistency checks",
        "5/5",
    )

    expect_metric(
        app,
        "Transaction records",
        "541,909",
    )

    expect_metric(
        app,
        "Storage reduction",
        "72.6%",
    )

    expect_metric(
        app,
        "dbt tests passed",
        "40/40",
    )

    expect_metric(
        app,
        "Local pytest tests",
        "83/83",
    )


# ==========================================
# 9. EXECUTE ALL TEST GROUPS
# ==========================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("RETAILFLOW APPLICATION INTERACTION TEST")
    print("=" * 65)

    tests = {
        "Overview": test_overview,
        "Sales": test_sales,
        "Customers": test_customers,
        "Products": test_products,
        "ML Studio": test_ml_studio,
        "Campaigns": test_campaigns,
        "MLOps": test_mlops,
    }

    results = {}

    for name, test in tests.items():

        group_started = time.perf_counter()

        try:

            test()

            results[name] = "PASSED"

        except Exception as error:

            results[name] = f"FAILED: {error}"

            print(f"[FAIL] {name}: {error}")

        print(
            "Execution time:",
            f"{time.perf_counter() - group_started:.2f}s",
        )

    print("\n" + "=" * 65)
    print("INTERACTION TEST SUMMARY")
    print("=" * 65)

    for name, result in results.items():

        print(f"{name:<15} {result}")

    passed = sum(
        result == "PASSED"
        for result in results.values()
    )

    failed = len(results) - passed

    print("\nTest groups:", len(results))
    print("Groups passed:", passed)
    print("Groups failed:", failed)
    print("Successful checks:", PASSED_CHECKS)

    print(
        "Total execution time:",
        f"{time.perf_counter() - started:.2f}s",
    )

    if failed:
        raise SystemExit(1)

    print("\nALL APPLICATION INTERACTION TESTS PASSED")


if __name__ == "__main__":
    main()
