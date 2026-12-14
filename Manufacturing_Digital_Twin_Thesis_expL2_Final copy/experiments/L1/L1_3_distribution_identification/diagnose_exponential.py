import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats




PROJECT_ROOT = Path(__file__).resolve().parent


CSV_PATH = PROJECT_ROOT / "results" / "raw" / "L1_3_replication_results.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "plots" / "exponential_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZES = [20, 100, 200]

CANDIDATES = [
    "normal",
    "lognormal",
    "gamma",
    "weibull",
    "exponential",
]




def load_results():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Could not find raw results CSV:\n{CSV_PATH}\n"
            "Update CSV_PATH at the top of this script."
        )

    df = pd.read_csv(CSV_PATH)

    required_columns = [
        "true_distribution",
        "selected_distribution",
        "sample_size",
        "selected_parameters",
        "true_family_estimated_parameters",
        "ks_normal",
        "ks_lognormal",
        "ks_gamma",
        "ks_weibull",
        "ks_exponential",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    df = df[
        df["true_distribution"].str.lower() == "exponential"
    ].copy()

    if df.empty:
        raise ValueError("No Exponential-generated observations found.")

    return df




def parse_parameters(value):
    if isinstance(value, dict):
        return value

    return json.loads(value)


def get_distribution(name, parameters):

    if name == "exponential":
        return stats.expon(
            loc=parameters.get("loc", 0.0),
            scale=parameters["scale"],
        )

    if name == "weibull":
        return stats.weibull_min(
            c=parameters["shape"],
            loc=parameters.get("loc", 0.0),
            scale=parameters["scale"],
        )

    if name == "gamma":
        return stats.gamma(
            a=parameters["shape"],
            loc=parameters.get("loc", 0.0),
            scale=parameters["scale"],
        )

    raise ValueError(f"Unsupported diagnostic distribution: {name}")


def calculate_ks_margin(row):

    values = [
        row[f"ks_{name}"]
        for name in CANDIDATES
    ]

    ordered = sorted(values)

    
    return ordered[1] - ordered[0]




def select_representative_replications(df):

    selected_rows = []

    for sample_size in SAMPLE_SIZES:

        for selected_family in [
            "exponential",
            "weibull",
            "gamma",
        ]:

            subset = df[
                (df["sample_size"] == sample_size)
                & (
                    df["selected_distribution"].str.lower()
                    == selected_family
                )
            ].copy()

            if subset.empty:
                print(
                    f"WARNING: No {selected_family} selection "
                    f"for sample size {sample_size}."
                )
                continue

            subset["ks_margin"] = subset.apply(
                calculate_ks_margin,
                axis=1,
            )

          
            subset = subset.sort_values("ks_margin")

            representative = subset.iloc[len(subset) // 2]

            selected_rows.append(representative)

    if not selected_rows:
        raise ValueError("No representative replications could be selected.")

    return pd.DataFrame(selected_rows)




def plot_representative_cdfs(representatives):

    fig, axes = plt.subplots(
        len(SAMPLE_SIZES),
        3,
        figsize=(17, 13),
        sharex=False,
        sharey=False,
    )

    families = [
        "exponential",
        "weibull",
        "gamma",
    ]

    for row_index, sample_size in enumerate(SAMPLE_SIZES):

        for col_index, selected_family in enumerate(families):

            ax = axes[row_index, col_index]

            subset = representatives[
                (representatives["sample_size"] == sample_size)
                & (
                    representatives["selected_distribution"].str.lower()
                    == selected_family
                )
            ]

            if subset.empty:
                ax.set_visible(False)
                continue

            record = subset.iloc[0]

            true_parameters = {
                "loc": 0.0,
                "scale": 10.0,
            }

            exponential_parameters = parse_parameters(
                record["true_family_estimated_parameters"]
            )

            selected_parameters = parse_parameters(
                record["selected_parameters"]
            )

            true_distribution = get_distribution(
                "exponential",
                true_parameters,
            )

            fitted_exponential = get_distribution(
                "exponential",
                exponential_parameters,
            )

            fitted_selected = get_distribution(
                selected_family,
                selected_parameters,
            )

            upper_x = max(
                true_distribution.ppf(0.999),
                fitted_exponential.ppf(0.999),
                fitted_selected.ppf(0.999),
            )

            x = np.linspace(0, upper_x, 1500)

            ax.plot(
                x,
                true_distribution.cdf(x),
                label="True Exponential",
                linewidth=2.5,
            )

            ax.plot(
                x,
                fitted_exponential.cdf(x),
                label="Fitted Exponential",
                linestyle="--",
                linewidth=2,
            )

            ax.plot(
                x,
                fitted_selected.cdf(x),
                label=f"Selected {selected_family.title()}",
                linestyle="-.",
                linewidth=2,
            )

            ax.set_title(
                f"n={sample_size} | Selected: "
                f"{selected_family.title()}\n"
                f"Replication {int(record['replication'])}"
            )

            ax.set_xlabel("Processing time")
            ax.set_ylabel("Cumulative probability")
            ax.set_ylim(0, 1.02)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

    fig.suptitle(
        "Exponential-Generated Data: Representative Fitted CDFs",
        fontsize=16,
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "exponential_representative_cdfs.png"

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")




def plot_theoretical_equivalence():

    x = np.linspace(0, 60, 1500)

    exponential = stats.expon(
        loc=0,
        scale=10,
    )

    weibull_equivalent = stats.weibull_min(
        c=1,
        loc=0,
        scale=10,
    )

    gamma_equivalent = stats.gamma(
        a=1,
        loc=0,
        scale=10,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x,
        exponential.cdf(x),
        label="Exponential (scale=10)",
        linewidth=3,
    )

    ax.plot(
        x,
        weibull_equivalent.cdf(x),
        label="Weibull (shape=1, scale=10)",
        linestyle="--",
        linewidth=2,
    )

    ax.plot(
        x,
        gamma_equivalent.cdf(x),
        label="Gamma (shape=1, scale=10)",
        linestyle=":",
        linewidth=2,
    )

    ax.set_title(
        "Theoretical CDF Equivalence: Exponential, Weibull and Gamma"
    )

    ax.set_xlabel("Processing time")
    ax.set_ylabel("Cumulative probability")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output_path = OUTPUT_DIR / "theoretical_distribution_equivalence.png"

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")




def plot_selected_shape_parameters(df):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    for ax, family in zip(axes, ["weibull", "gamma"]):

        data_by_sample_size = []

        for sample_size in SAMPLE_SIZES:

            subset = df[
                (df["sample_size"] == sample_size)
                & (
                    df["selected_distribution"].str.lower()
                    == family
                )
            ]

            shapes = []

            for _, record in subset.iterrows():

                parameters = parse_parameters(
                    record["selected_parameters"]
                )

                shapes.append(parameters["shape"])

            data_by_sample_size.append(shapes)

        positions = np.arange(len(SAMPLE_SIZES))

        ax.boxplot(
            data_by_sample_size,
            positions=positions,
            showmeans=True,
        )

        ax.axhline(
            y=1.0,
            linestyle="--",
            linewidth=2,
            label="Shape = 1",
        )

        ax.set_xticks(positions)
        ax.set_xticklabels(SAMPLE_SIZES)

        ax.set_xlabel("Number of observations")
        ax.set_ylabel("Fitted shape parameter")

        ax.set_title(
            f"Selected {family.title()} Shape Parameters"
        )

        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        "Fitted Shape Parameters for Exponential-Generated Data",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "exponential_selected_shape_parameters.png"

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")




def plot_candidate_ks_statistics(df):

    summary = (
        df.groupby("sample_size")[
            [f"ks_{name}" for name in CANDIDATES]
        ]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for family in CANDIDATES:

        ax.plot(
            summary["sample_size"],
            summary[f"ks_{family}"],
            marker="o",
            linewidth=2,
            label=family.title(),
        )

    ax.set_title(
        "Candidate KS Statistics for Exponential-Generated Data"
    )

    ax.set_xlabel("Number of observations")
    ax.set_ylabel("Mean KS statistic")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output_path = OUTPUT_DIR / "exponential_candidate_ks_comparison.png"

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary.to_csv(
        OUTPUT_DIR / "exponential_candidate_ks_summary.csv",
        index=False,
    )

    print(f"Saved: {output_path}")




def save_representative_table(representatives):

    columns = [
        "replication",
        "seed",
        "sample_size",
        "selected_distribution",
        "ks_normal",
        "ks_lognormal",
        "ks_gamma",
        "ks_weibull",
        "ks_exponential",
        "selected_parameters",
        "true_family_estimated_parameters",
        "sample_mean",
        "sample_std",
    ]

    available_columns = [
        column for column in columns
        if column in representatives.columns
    ]

    output_path = OUTPUT_DIR / "representative_replications.csv"

    representatives[available_columns].to_csv(
        output_path,
        index=False,
    )

    print(f"Saved: {output_path}")




def main():

    print("\nLoading Exponential replication results...")

    df = load_results()

    print(f"Loaded {len(df)} Exponential-generated replications.")

    print("\nSelecting representative replications...")

    representatives = select_representative_replications(df)

    print("\nGenerating diagnostics...")

    plot_representative_cdfs(representatives)

    plot_theoretical_equivalence()

    plot_selected_shape_parameters(df)

    plot_candidate_ks_statistics(df)

    save_representative_table(representatives)

    print("\nAll Exponential diagnostics completed.")
    print(f"Output directory:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()