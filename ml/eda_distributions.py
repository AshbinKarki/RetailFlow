
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from validate_features import FEATURES


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "ml" / "customer_features.parquet"
)

PLOT_DIR = PROJECT_ROOT / "reports" / "eda" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Signed logarithmic transformation
def signed_log_transform(values):

    return np.sign(values) * np.log1p(np.abs(values))


# 3. Original feature distributions
def plot_original_distributions(train):

    fig, axes = plt.subplots(
        nrows=5,
        ncols=2,
        figsize=(15, 20)
    )

    axes = axes.flatten()

    for ax, feature in zip(axes, FEATURES):

        values = train[feature]

        ax.hist(
            values,
            bins=40,
            color="#0D9488",
            edgecolor="white",
            alpha=0.85
        )

        # Mean reference line
        ax.axvline(
            values.mean(),
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean: {values.mean():.2f}"
        )

        # Median reference line
        ax.axvline(
            values.median(),
            color="orange",
            linestyle="-",
            linewidth=1.5,
            label=f"Median: {values.median():.2f}"
        )

        ax.set_title(
            f"{feature}\n"
            f"Skewness: {values.skew():.2f}"
        )

        ax.set_xlabel("Feature value")
        ax.set_ylabel("Frequency")

        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "RetailFlow - Original Feature Distributions",
        fontsize=20,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = PLOT_DIR / "original_distributions.png"

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


# 4. Transformed feature distributions
def plot_transformed_distributions(train):

    fig, axes = plt.subplots(
        nrows=5,
        ncols=2,
        figsize=(15, 20)
    )

    axes = axes.flatten()

    results = []

    for ax, feature in zip(axes, FEATURES):

        original = train[feature]

        # Recency is already approximately symmetric
        if feature == "recency_days":

            transformed = original.copy()
            method = "No transformation"

        # Features containing negative values
        elif (original < 0).any():

            transformed = signed_log_transform(original)
            method = "Signed log1p"

        # Nonnegative features
        else:

            transformed = np.log1p(original)
            method = "Log1p"

        # Store skewness comparison
        results.append({
            "feature": feature,
            "transformation": method,
            "original_skewness": original.skew(),
            "transformed_skewness": transformed.skew()
        })

        ax.hist(
            transformed,
            bins=40,
            color="#2563EB",
            edgecolor="white",
            alpha=0.85
        )

        ax.set_title(
            f"{feature}\n"
            f"{method} | Skewness: "
            f"{transformed.skew():.2f}"
        )

        ax.set_xlabel("Transformed feature value")
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "RetailFlow - Experimental Feature Transformations",
        fontsize=20,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = (
        PLOT_DIR / "transformed_distributions.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)

    return pd.DataFrame(results)


# 5. Main execution
def main():

    df = pd.read_parquet(DATA_PATH)

    # Use only training data for EDA
    train = df.loc[
        df["dataset_split"] == "train"
    ].copy()

    train[FEATURES] = (
        train[FEATURES]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    if not np.isfinite(train[FEATURES].to_numpy()).all():
        raise ValueError("Invalid numeric feature values")

    print("\n===== UNIVARIATE ANALYSIS =====")
    print("Training samples:", len(train))
    print("Features:", len(FEATURES))

    # Create original histograms
    plot_original_distributions(train)

    # Create experimental transformed histograms
    comparison = plot_transformed_distributions(train)

    print("\n===== SKEWNESS COMPARISON =====")

    print(
        comparison.round(3).to_string(index=False)
    )

    # Save skewness comparison
    output_path = (
        PLOT_DIR.parent / "skewness_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False
    )

    print("\nSaved:", output_path)

    print("\nUNIVARIATE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
