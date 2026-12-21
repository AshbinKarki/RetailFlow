
"""RetailFlow multipage application smoke tests."""

from pathlib import Path
import ast
import sys
import time

import streamlit as st
from streamlit.testing.v1 import AppTest


APP_DIR = Path(__file__).resolve().parents[1]
APP_PATH = APP_DIR / "app.py"

sys.path.insert(0, str(APP_DIR))


# ==========================================
# 1. EXPECTED DASHBOARD METRICS
# ==========================================

EXPECTED_METRICS = {

    "Overview": {
        "Net revenue": "£9.76M",
        "Sales invoices": "19,959",
        "Customers": "4,338",
        "Average order value": "£533.88",
    },

    "Sales": {
        "Gross sales": None,
        "Net revenue": None,
        "Cancellation credits": None,
        "Cancellation value rate": None,
    },

    "Customers": {
        "Purchasing customers": "4,338",
        "Average frequency": "4.27",
        "Average recency": "93.1 days",
        "Average monetary value": "£1,915.74",
    },

    "Products": {
        "Products sold": "3,921",
        "Gross sales": "£10.66M",
        "Net revenue": "£9.76M",
        "Units sold": "5,588,375",
    },

    "ML Studio": {
        "ROC-AUC": "0.7016",
        "Average precision": "0.6742",
        "F1 score": "0.6215",
        "Test customers": "2,461",
    },

    "Campaigns": {
        "Customers targeted": "493",
        "Purchasers captured": "361",
        "Purchaser capture rate": "34.19%",
        "Targeting lift": "1.71x",
    },

    "MLOps": {
        "Transaction records": "541,909",
        "Storage reduction": "72.6%",
        "dbt tests passed": "40/40",
        "Local pytest tests": "83/83",
        "Required assets available": "16/16",
        "Aggregate consistency checks": "5/5",
    },
}


# ==========================================
# 2. DISCOVER REGISTERED PAGE FUNCTIONS
# ==========================================

def discover_pages(source):

    tree = ast.parse(source)

    pages = {}

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Attribute):
            continue

        if node.func.attr != "Page":
            continue

        if not node.args:
            continue

        if not isinstance(node.args[0], ast.Name):
            continue

        title = next(
            (
                keyword.value.value
                for keyword in node.keywords
                if keyword.arg == "title"
                and isinstance(
                    keyword.value,
                    ast.Constant,
                )
            ),
            None,
        )

        if title:
            pages[title] = node.args[0].id

    return pages


# ==========================================
# 3. CREATE ISOLATED PAGE TEST
# ==========================================

def create_page_test(page_title):

    source = APP_PATH.read_text(
        encoding="utf-8-sig"
    )

    registered_pages = discover_pages(source)

    if page_title not in registered_pages:

        raise ValueError(
            f"Page not registered: {page_title}"
        )

    page_function = registered_pages[page_title]

    tree = ast.parse(source)

    replacements = 0

    # Replace navigation.run() only in the
    # temporary in-memory test source.

    for index, node in enumerate(tree.body):

        if not isinstance(node, ast.Expr):
            continue

        call = node.value

        if not isinstance(call, ast.Call):
            continue

        if not isinstance(call.func, ast.Attribute):
            continue

        if not isinstance(call.func.value, ast.Name):
            continue

        if (
            call.func.value.id == "navigation"
            and call.func.attr == "run"
        ):

            replacement = ast.parse(
                f"{page_function}()"
            ).body[0]

            tree.body[index] = replacement

            replacements += 1

    if replacements != 1:

        raise RuntimeError(
            "Expected exactly one "
            "navigation.run() statement."
        )

    ast.fix_missing_locations(tree)

    test_source = ast.unparse(tree)

    # Preserve original file location for
    # application-relative asset resolution.

    wrapper = (
        "import sys\n"
        f"sys.path.insert(0, {str(APP_DIR)!r})\n"
        f"__file__ = {str(APP_PATH)!r}\n"
        f"exec(compile({test_source!r}, "
        "__file__, 'exec'), globals())\n"
    )

    return AppTest.from_string(
        wrapper,
        default_timeout=120,
    )


# ==========================================
# 4. VALIDATION HELPERS
# ==========================================

def normalize(value):

    return (
        str(value)
        .replace(" ", "")
        .replace("×", "x")
        .replace("\u00a0", "")
    )


def validate_page(page_title, expected):

    started = time.perf_counter()

    print(f"\n===== {page_title.upper()} =====")

    app = create_page_test(page_title).run()

    if len(app.exception):

        messages = [
            error.message
            for error in app.exception
        ]

        raise AssertionError(
            "Application exceptions: "
            + "; ".join(messages)
        )

    print("[PASS] Page rendered without exceptions")

    if len(app.error):

        messages = [
            str(error.value)
            for error in app.error
        ]

        raise AssertionError(
            "Application error messages: "
            + "; ".join(messages)
        )

    print("[PASS] No application error messages")

    # Preserve the first occurrence of each metric.
    # Portfolio KPIs appear before detailed metrics.

    metrics = {}

    for metric in app.metric:

        label = metric.label
        value = str(metric.value)

        if label in metrics:

            print(
                f"[INFO] Duplicate metric: {label} | "
                f"Keeping {metrics[label]} | "
                f"Detailed value: {value}"
            )

        metrics.setdefault(label, value)

    for label, expected_value in expected.items():

        if label not in metrics:

            raise AssertionError(
                f"Missing metric: {label}"
            )

        actual = metrics[label]

        if expected_value is not None:

            if (
                normalize(actual)
                != normalize(expected_value)
            ):

                raise AssertionError(
                    f"{label}: expected "
                    f"{expected_value}, "
                    f"received {actual}"
                )

        print(f"[PASS] {label}: {actual}")

    elapsed = time.perf_counter() - started

    print(f"Execution time: {elapsed:.2f}s")

    return elapsed


# ==========================================
# 5. RUN ALL SEVEN DASHBOARDS
# ==========================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("RETAILFLOW MULTIPAGE SMOKE TEST")
    print("=" * 65)

    print("Python:", sys.version.split()[0])
    print("Streamlit:", st.__version__)

    source = APP_PATH.read_text(
        encoding="utf-8-sig"
    )

    registered_pages = discover_pages(source)

    print("\n===== REGISTERED PAGES =====")

    for title, function in registered_pages.items():

        print(f"{title}: {function}")

    if set(registered_pages) != set(EXPECTED_METRICS):

        raise AssertionError(
            "Registered pages differ from "
            "the expected seven dashboards."
        )

    results = {}

    for title, expected in EXPECTED_METRICS.items():

        try:

            elapsed = validate_page(
                title,
                expected,
            )

            results[title] = {
                "status": "PASSED",
                "seconds": elapsed,
            }

        except Exception as error:

            results[title] = {
                "status": "FAILED",
                "error": str(error),
            }

            print(f"[FAIL] {title}: {error}")

    print("\n" + "=" * 65)
    print("MULTIPAGE TEST SUMMARY")
    print("=" * 65)

    for title, result in results.items():

        print(f"{title:<15} {result['status']}")

        if result["status"] == "FAILED":

            print("  Reason:", result["error"])

    passed = sum(
        result["status"] == "PASSED"
        for result in results.values()
    )

    failed = len(results) - passed

    print("\nPages tested:", len(results))
    print("Pages passed:", passed)
    print("Pages failed:", failed)

    print(
        f"Total execution time: "
        f"{time.perf_counter() - started:.2f}s"
    )

    if failed:

        raise SystemExit(1)

    print("\nALL SEVEN PAGE SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
