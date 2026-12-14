


import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.L1.L1_2_parameter_estimation.config import (
    DISTRIBUTION_CONFIGS,
    SAMPLE_SIZES,
    NUM_REPLICATIONS,
)

from experiments.L1.L1_2_parameter_estimation.experiment_runner import (
    ExperimentRunner,
)

from experiments.L1.L1_2_parameter_estimation.results_processor import (
    ResultsProcessor,
)




EXPERIMENT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
AGGREGATED_DIR = RESULTS_DIR / "aggregated"
PLOTS_DIR = RESULTS_DIR / "plots"

RAW_CSV_PATH = RAW_DIR / "parameter_estimation_raw.csv"

AGGREGATED_CSV_PATH = (
    AGGREGATED_DIR / "parameter_estimation_aggregated.csv"
)


# -----------------------------------------------------
# CSV saving and loading
# -----------------------------------------------------

def save_csv(records: list, output_path: Path):


    if not records:
        raise ValueError(
            f"No records available to save: {output_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(
        dict.fromkeys(
            key
            for record in records
            for key in record.keys()
        )
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"Saved: {output_path}")


def load_csv(output_path: Path) -> list:
  

    if not output_path.exists():
        raise FileNotFoundError(
            f"Required CSV file was not found: {output_path}"
        )

    with output_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)
        records = list(reader)

    if not records:
        raise ValueError(
            f"The CSV file contains no records: {output_path}"
        )

    converted_records = []

    for record in records:

        converted_record = {}

        for key, value in record.items():

            if value is None or value.strip() == "":
                converted_record[key] = np.nan
                continue

            if key in (
                "distribution",
                "parameter",
            ):
                converted_record[key] = value
                continue

            if key in (
                "sample_count",
                "sample_size",
                "num_replications",
            ):
                converted_record[key] = int(float(value))
                continue

            try:
                converted_record[key] = float(value)

            except (TypeError, ValueError):
                converted_record[key] = value

        converted_records.append(converted_record)

    return converted_records




def generate_plots(
    raw_results: list,
    aggregated_results: list,
):
   

    if not raw_results or not aggregated_results:
        raise ValueError(
            "Cannot generate plots because results are empty."
        )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    distributions = list(DISTRIBUTION_CONFIGS.keys())

    for distribution in distributions:

        distribution_aggregated = [
            record
            for record in aggregated_results
            if record["distribution"] == distribution
        ]

        distribution_raw = [
            record
            for record in raw_results
            if record["distribution"] == distribution
        ]

        if not distribution_aggregated or not distribution_raw:

            print(
                f"Warning: Missing results for {distribution}. "
                "Skipping its plots."
            )

            continue

       

        parameters = list(
            dict.fromkeys(
                record["parameter"]
                for record in distribution_aggregated
            )
        )

      

        fig, axes = plt.subplots(
            len(parameters),
            1,
            figsize=(8, 4 * len(parameters)),
            squeeze=False,
        )

        for index, parameter in enumerate(parameters):

            ax = axes[index][0]

            parameter_results = [
                record
                for record in distribution_aggregated
                if record["parameter"] == parameter
            ]

            parameter_results.sort(
                key=lambda record: record["sample_size"]
            )

            sample_sizes = [
                record["sample_size"]
                for record in parameter_results
            ]

            rmse_values = [
                record["rmse"]
                for record in parameter_results
            ]

            ax.plot(
                sample_sizes,
                rmse_values,
                marker="o",
                linewidth=2,
            )

            ax.set_title(
                f"{distribution.capitalize()} - {parameter}"
            )

            ax.set_xlabel("Sample Size")
            ax.set_ylabel("RMSE")
            ax.set_xticks(sample_sizes)
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"Parameter Estimation RMSE - {distribution.capitalize()}",
            fontsize=14,
        )

        fig.tight_layout()

        output_path = (
            PLOTS_DIR / f"{distribution}_rmse.png"
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved: {output_path}")

     

        fig, axes = plt.subplots(
            len(parameters),
            1,
            figsize=(8, 4 * len(parameters)),
            squeeze=False,
        )

        for index, parameter in enumerate(parameters):

            ax = axes[index][0]

            parameter_results = [
                record
                for record in distribution_aggregated
                if record["parameter"] == parameter
            ]

            parameter_results.sort(
                key=lambda record: record["sample_size"]
            )

            sample_sizes = [
                record["sample_size"]
                for record in parameter_results
            ]

            bias_values = [
                record["bias"]
                for record in parameter_results
            ]

            ax.plot(
                sample_sizes,
                bias_values,
                marker="o",
                linewidth=2,
            )

            # Zero-bias reference line

            ax.axhline(
                y=0,
                linestyle="--",
                linewidth=1,
            )

            ax.set_title(
                f"{distribution.capitalize()} - {parameter}"
            )

            ax.set_xlabel("Sample Size")
            ax.set_ylabel("Bias")
            ax.set_xticks(sample_sizes)
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"Parameter Estimation Bias - {distribution.capitalize()}",
            fontsize=14,
        )

        fig.tight_layout()

        output_path = (
            PLOTS_DIR / f"{distribution}_bias.png"
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved: {output_path}")

     

        fig, axes = plt.subplots(
            len(parameters),
            1,
            figsize=(9, 5 * len(parameters)),
            squeeze=False,
        )

        for index, parameter in enumerate(parameters):

            ax = axes[index][0]

            boxplot_data = []
            labels = []

            true_parameter = None

            for sample_size in SAMPLE_SIZES:

                estimates = [
                    record[f"estimated_{parameter}"]
                    for record in distribution_raw
                    if (
                        record["sample_count"] == sample_size
                        and f"estimated_{parameter}" in record
                        and np.isfinite(
                            record[f"estimated_{parameter}"]
                        )
                    )
                ]

                if estimates:
                    boxplot_data.append(estimates)
                    labels.append(str(sample_size))

                matching_aggregated = [
                    record
                    for record in distribution_aggregated
                    if (
                        record["parameter"] == parameter
                        and record["sample_size"] == sample_size
                    )
                ]

                if matching_aggregated:
                    true_parameter = matching_aggregated[0][
                        "true_value"
                    ]

            if not boxplot_data:

                ax.set_title(
                    f"{distribution.capitalize()} - {parameter}: "
                    "No valid estimates"
                )

                continue

            ax.boxplot(
                boxplot_data,
                tick_labels=labels,
            )

            if true_parameter is not None:

                ax.axhline(
                    y=true_parameter,
                    linestyle="--",
                    linewidth=1.5,
                    label=f"True value = {true_parameter:.4f}",
                )

                ax.legend()

            ax.set_title(
                f"{distribution.capitalize()} - {parameter}"
            )

            ax.set_xlabel("Sample Size")
            ax.set_ylabel("Estimated Parameter Value")
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"Parameter Estimate Distributions - "
            f"{distribution.capitalize()}",
            fontsize=14,
        )

        fig.tight_layout()

        output_path = (
            PLOTS_DIR / f"{distribution}_boxplots.png"
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved: {output_path}")




def print_summary(
    raw_results: list,
    aggregated_results: list,
):


    print("\n" + "=" * 70)
    print("L1.2 EXECUTION SUMMARY")
    print("=" * 70)

    expected_replications = (
        len(DISTRIBUTION_CONFIGS)
        * len(SAMPLE_SIZES)
        * NUM_REPLICATIONS
    )

    print(f"Distributions: {len(DISTRIBUTION_CONFIGS)}")
    print(f"Sample sizes: {list(SAMPLE_SIZES)}")
    print(
        f"Replications per configuration: {NUM_REPLICATIONS}"
    )

    print(
        f"\nExpected replications: {expected_replications}"
    )

    print(f"Raw replication records: {len(raw_results)}")
    print(f"Aggregated records: {len(aggregated_results)}")

    if len(raw_results) == expected_replications:
        print("Replication count: Complete")

    else:
        print(
            "WARNING: Actual replication count differs from expected."
        )

    print("\nAGGREGATED PARAMETER RESULTS")
    print("-" * 70)

    for record in aggregated_results:

        print(
            f"\nDistribution: "
            f"{record['distribution'].capitalize()}"
            f"\nParameter: {record['parameter']}"
            f"\nSample size: {record['sample_size']}"
            f"\nValid replications: {record['num_replications']}"
            f"\nTrue value: {record['true_value']:.5f}"
            f"\nMean estimate: {record['mean_estimate']:.5f}"
            f"\nBias: {record['bias']:.5f}"
            f"\nRMSE: {record['rmse']:.5f}"
            f"\nStandard deviation: {record['estimate_std']:.5f}"
            f"\nMean absolute error: "
            f"{record['mean_absolute_error']:.5f}"
        )

    print("\n" + "=" * 70)




def run_full_experiment():
   

    print("=" * 70)
    print("L1.2 - PARAMETER ESTIMATION ACCURACY")
    print("=" * 70)

  

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)



    print("\nSTEP 1: Running simulation experiments")

    runner = ExperimentRunner()

    raw_results = runner.run()

    if not raw_results:
        raise RuntimeError(
            "ExperimentRunner returned no results."
        )

    save_csv(
        raw_results,
        RAW_CSV_PATH,
    )

  

    print("\nSTEP 2: Processing experimental results")

    processor = ResultsProcessor()

    aggregated_results = processor.process(
        raw_results
    )

    if not aggregated_results:
        raise RuntimeError(
            "ResultsProcessor returned no aggregated results."
        )

    save_csv(
        aggregated_results,
        AGGREGATED_CSV_PATH,
    )


    print("\nSTEP 3: Generating plots")

    generate_plots(
        raw_results,
        aggregated_results,
    )

  

    print_summary(
        raw_results,
        aggregated_results,
    )

  

    print("\nOUTPUT FILE LOCATIONS")
    print("-" * 70)

    print(f"Raw results:       {RAW_CSV_PATH}")
    print(f"Aggregated results: {AGGREGATED_CSV_PATH}")
    print(f"Plots directory:    {PLOTS_DIR}")

    print("\nL1.2 experiment execution completed.")




def run_plots_only():
   

    print("=" * 70)
    print("L1.2 - PLOT-ONLY MODE")
    print("=" * 70)

    print("\nLoading previously saved experimental results...")

    raw_results = load_csv(RAW_CSV_PATH)

    aggregated_results = load_csv(
        AGGREGATED_CSV_PATH
    )

    print(
        f"Loaded raw records: {len(raw_results)}"
    )

    print(
        f"Loaded aggregated records: {len(aggregated_results)}"
    )

    print("\nGenerating plots from existing results...")

    generate_plots(
        raw_results,
        aggregated_results,
    )

    print_summary(
        raw_results,
        aggregated_results,
    )

    print("\nOUTPUT FILE LOCATIONS")
    print("-" * 70)

    print(f"Raw results:       {RAW_CSV_PATH}")
    print(f"Aggregated results: {AGGREGATED_CSV_PATH}")
    print(f"Plots directory:    {PLOTS_DIR}")

    print("\nL1.2 plot regeneration completed.")
    print("No simulation replications were executed.")




def main():

    parser = argparse.ArgumentParser(
        description="L1.2 Parameter Estimation Accuracy Experiment"
    )

    parser.add_argument(
        "--plots-only",
        action="store_true",
        help=(
            "Regenerate plots and summary from existing CSV files "
            "without rerunning simulations."
        ),
    )

    args = parser.parse_args()

    if args.plots_only:
        run_plots_only()

    else:
        run_full_experiment()


if __name__ == "__main__":
    main()
