
"""RetailFlow regression and edge-case tests."""

from pathlib import Path
import hashlib
import math
import os
import time

import interaction_test as t


APP_DIR = Path(__file__).resolve().parents[1]

PACKAGED_BUILD = APP_DIR / "demo_assets"

LOCAL_BUILD = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    / "RetailFlow"
    / "streamlit-build"
)

BUILD_DIR = (
    PACKAGED_BUILD
    if PACKAGED_BUILD.is_dir()
    else LOCAL_BUILD
)

# ==========================================
# 1. DEPLOYMENT ASSET INTEGRITY
# ==========================================


def asset_hashes():

    if not BUILD_DIR.is_dir():
        raise FileNotFoundError(BUILD_DIR)

    hashes = {}

    for path in sorted(BUILD_DIR.rglob("*")):

        if path.is_file():

            hashes[str(path.relative_to(BUILD_DIR))] = (
                hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            )

    if not hashes:
        raise AssertionError("No deployment assets found")

    return hashes


def visible_messages(app):

    return " ".join(
        str(element.value)
        for group in [
            app.info,
            app.warning,
            app.caption,
            app.markdown,
        ]
        for element in group
    ).lower()


# ==========================================
# 2. EMPTY PRODUCT SEARCH
# ==========================================

def test_empty_product_search():

    app = t.start_page("Products")

    search_label = "Search products"
    selector_label = "Select a product to explore"

    t.get_widget(
        app.text_input,
        search_label,
    ).set_value(
        "ZZZ_NONEXISTENT_PRODUCT_999999"
    ).run()

    t.clean(app)

    selectors = [
        widget
        for widget in app.selectbox
        if widget.label == selector_label
    ]

    options = [
        option
        for selector in selectors
        for option in selector.options
    ]

    t.check(
        not t.has_product_code(options, "22423"),
        "Nonexistent search removes matching products",
    )

    messages = visible_messages(app)

    t.check(
        any(
            phrase in messages
            for phrase in [
                "no products",
                "no matching",
                "no stock codes",
                "no results",
                "0 matching",
                "no items",
                "no records",
            ]
        ),
        "Empty product search displays an empty-state message",
    )

    t.expect_metric(
        app,
        "Gross sales",
        "£10.66M",
    )

    t.get_widget(
        app.text_input,
        search_label,
    ).set_value("").run()

    t.clean(app)

    selector = t.get_widget(
        app.selectbox,
        selector_label,
    )

    t.check(
        t.has_product_code(
            selector.options,
            "22423",
        ),
        "Clearing search restores product selection",
    )

    t.expect_metric(
        app,
        "Products sold",
        "3,921",
    )


# ==========================================
# 3. EMPTY CUSTOMER SEGMENT SELECTION
# ==========================================

def test_empty_customer_selection():

    app = t.start_page("Customers")

    t.get_widget(
        app.multiselect,
        "Customer segments",
    ).set_value([]).run()

    t.clean(app)

    metrics = t.get_metrics(app)

    customer_count = metrics.get(
        "Purchasing customers"
    )

    messages = visible_messages(app)

    explicit_empty_state = any(
        phrase in messages
        for phrase in [
            "select at least",
            "select one",
            "no segments",
            "no customer",
            "no matching",
            "no data",
        ]
    )

    zero_customers = (
        customer_count is not None
        and t.numeric(customer_count) == 0
    )

    t.check(
        explicit_empty_state or zero_customers,
        "Empty segment selection handled gracefully",
    )

    t.get_widget(
        app.button,
        "Reset filters",
    ).click().run()

    t.clean(app)

    t.expect_metric(
        app,
        "Purchasing customers",
        "4,338",
    )


# ==========================================
# 4. INVALID ML FEATURE COMBINATION
# ==========================================

def find_purchase_input(app, period):

    matches = [
        widget
        for widget in app.number_input
        if "purchase" in widget.label.lower()
        and f"{period} days" in widget.label.lower()
    ]

    if len(matches) != 1:

        raise AssertionError(
            f"Could not uniquely identify "
            f"{period}-day purchase input. "
            f"Available labels: "
            f"{[w.label for w in app.number_input]}"
        )

    return matches[0]


def test_invalid_ml_input():

    app = t.start_page("ML Studio")

    scenario = t.get_widget(
        app.selectbox,
        "Customer scenario",
    )

    scenario.select_index(
        scenario.options.index(
            "Frequent recent shopper"
        )
    ).run()

    t.clean(app)

    # Impossible combination:
    # More purchases in 30 days than in 90 days.

    find_purchase_input(
        app, 90
    ).set_value(1)

    find_purchase_input(
        app, 30
    ).set_value(2)

    t.get_widget(
        app.button,
        "Predict purchase probability",
    ).click().run()

    t.check(
        len(app.exception) == 0,
        "Invalid input does not crash application",
    )

    validation_messages = [
        str(element.value)
        for element in [
            *app.error,
            *app.warning,
        ]
    ]

    print(
        "Validation messages:",
        validation_messages,
    )

    t.check(
        any(
            any(
                word in message.lower()
                for word in [
                    "purchase",
                    "invalid",
                    "validation",
                    "30",
                    "90",
                ]
            )
            for message in validation_messages
        ),
        "Invalid feature combination rejected",
    )

    # Restore the original valid customer.

    find_purchase_input(
        app, 90
    ).set_value(12)

    find_purchase_input(
        app, 30
    ).set_value(5)

    t.get_widget(
        app.button,
        "Predict purchase probability",
    ).click().run()

    t.clean(app)

    t.expect_numeric(
        app,
        "Calibrated probability",
        93.77,
    )

    t.expect_numeric(
        app,
        "Raw probability",
        97.51,
    )

    t.expect_numeric(
        app,
        "Average order value",
        200.00,
    )

    t.check(
        any(
            "SHAP additivity verified"
            in str(message.value)
            for message in app.success
        ),
        "SHAP explanation restored after valid input",
    )


# ==========================================
# 5. ALL 20 CAMPAIGN CAPACITIES
# ==========================================

def test_campaign_boundaries():

    app = t.start_page("Campaigns")

    population = 2461
    total_purchasers = 1056

    previous_captured = 0
    previous_targeted = 0

    contact_cost = float(
        t.get_widget(
            app.number_input,
            "Contact cost per customer (£)",
        ).value
    )

    for capacity in range(5, 101, 5):

        t.get_widget(
            app.slider,
            "Percentage of customers to target",
        ).set_value(capacity).run()

        t.clean(app)

        metrics = t.get_metrics(app)

        targeted = int(
            t.numeric(
                metrics["Customers targeted"]
            )
        )

        captured = int(
            t.numeric(
                metrics["Purchasers captured"]
            )
        )

        coverage = t.numeric(
            metrics["Purchaser capture rate"]
        )

        lift = t.numeric(
            metrics["Targeting lift"]
        )

        campaign_cost = t.numeric(
            metrics["Illustrative campaign cost"]
        )

        expected_targeted = math.ceil(
            population * capacity / 100
        )

        expected_coverage = (
            captured / total_purchasers * 100
        )

        expected_random = (
            targeted
            * total_purchasers
            / population
        )

        expected_lift = (
            captured / expected_random
        )

        expected_cost = (
            targeted * contact_cost
        )

        t.check(
            targeted == expected_targeted
            and targeted >= previous_targeted
            and previous_captured <= captured
            and captured <= min(
                targeted, total_purchasers
            )
            and math.isclose(
                coverage,
                expected_coverage,
                rel_tol=0,
                abs_tol=0.011,
            )
            and math.isclose(
                lift,
                expected_lift,
                rel_tol=0,
                abs_tol=0.011,
            )
            and math.isclose(
                campaign_cost,
                expected_cost,
                rel_tol=0,
                abs_tol=0.011,
            ),
            f"{capacity}% capacity | "
            f"Targeted: {targeted:,} | "
            f"Captured: {captured:,} | "
            f"Lift: {lift:.2f}x",
        )

        previous_captured = captured
        previous_targeted = targeted

    t.expect_metric(
        app,
        "Customers targeted",
        "2,461",
    )

    t.expect_metric(
        app,
        "Purchasers captured",
        "1,056",
    )

    t.expect_numeric(
        app,
        "Targeting lift",
        1.0,
    )

    # Restore standard campaign scenario.

    t.get_widget(
        app.slider,
        "Percentage of customers to target",
    ).set_value(20).run()

    t.clean(app)

    t.expect_metric(
        app,
        "Customers targeted",
        "493",
    )

    t.expect_metric(
        app,
        "Purchasers captured",
        "361",
    )


# ==========================================
# 6. EXECUTE REGRESSION TEST SUITE
# ==========================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("RETAILFLOW FINAL REGRESSION TEST")
    print("=" * 65)

    before = asset_hashes()

    print(
        "Deployment files inventoried:",
        len(before),
    )

    tests = {
        "Empty product search":
            test_empty_product_search,

        "Empty customer selection":
            test_empty_customer_selection,

        "Invalid ML input and recovery":
            test_invalid_ml_input,

        "All campaign capacities":
            test_campaign_boundaries,
    }

    results = {}

    for name, test in tests.items():

        print(f"\n===== {name.upper()} =====")

        try:

            test()
            results[name] = "PASSED"

        except Exception as error:

            results[name] = "FAILED"

            print(
                f"[FAIL] {name}: {error}"
            )

    print("\n===== ASSET INTEGRITY =====")

    try:

        after = asset_hashes()

        t.check(
            before == after,
            "Deployment file inventory and SHA-256 hashes unchanged",
        )

        results["Asset integrity"] = "PASSED"

    except Exception as error:

        results["Asset integrity"] = "FAILED"

        print("[FAIL]", error)

    print("\n" + "=" * 65)
    print("REGRESSION TEST SUMMARY")
    print("=" * 65)

    for name, result in results.items():

        print(f"{name:<35} {result}")

    passed = sum(
        result == "PASSED"
        for result in results.values()
    )

    failed = len(results) - passed

    print("\nTest groups:", len(results))
    print("Groups passed:", passed)
    print("Groups failed:", failed)
    print("Successful checks:", t.PASSED_CHECKS)

    print(
        "Execution time:",
        f"{time.perf_counter() - started:.2f}s",
    )

    if failed:
        raise SystemExit(1)

    print("\nALL REGRESSION TESTS PASSED")


if __name__ == "__main__":
    main()
