


import csv
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

from experiments.L1.L1_2_parameter_estimation.config import (
    DISTRIBUTION_CONFIGS,
    SAMPLE_SIZES,
    NUM_REPLICATIONS,
)

from experiments.L1.L1_2_parameter_estimation.experiment_runner import (
    ExperimentRunner,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "baseline_comparison"
)

RAW_DIR = OUTPUT_DIR / "raw"
AGGREGATED_DIR = OUTPUT_DIR / "aggregated"
PLOTS_DIR = OUTPUT_DIR / "plots"


def save_csv(records, path):

    if not records:
        raise ValueError(f"No records to save: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(dict.fromkeys(
        key for record in records for key in record
    ))

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Saved: {path}")


def confidence_interval(values, confidence=0.95):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    mean = np.mean(values)
    sem = stats.sem(values)

    critical = stats.t.ppf(
        (1 + confidence) / 2,
        df=len(values) - 1,
    )

    margin = critical * sem

    return float(mean - margin), float(mean + margin)


def paired_bootstrap_rmse_difference(
    mle_errors,
    mom_errors,
    seed=20261126,
    bootstrap_samples=10000,
):
   

    mle_errors = np.asarray(mle_errors, dtype=float)
    mom_errors = np.asarray(mom_errors, dtype=float)

    if len(mle_errors) != len(mom_errors):
        raise ValueError("Paired error arrays have different lengths.")

    n = len(mle_errors)

    if n < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        n,
        size=(bootstrap_samples, n),
    )

    mle_rmse = np.sqrt(
        np.mean(mle_errors[indices] ** 2, axis=1)
    )

    mom_rmse = np.sqrt(
        np.mean(mom_errors[indices] ** 2, axis=1)
    )

    differences = mle_rmse - mom_rmse

    lower, upper = np.quantile(
        differences,
        [0.025, 0.975],
    )

    return float(lower), float(upper)


def aggregate_results(raw_results):

    groups = {}

    for record in raw_results:

        key = (
            record["distribution"],
            record["sample_size"],
        )

        groups.setdefault(key, []).append(record)

    aggregated = []

    for (distribution, sample_size), records in groups.items():

        parameter_names = DISTRIBUTION_CONFIGS[
            distribution
        ]["estimated_parameters"]

        for parameter in parameter_names:

            true_value = float(
                records[0][f"true_{parameter}"]
            )

            method_data = {}

            for method in ("mle", "mom"):

                estimates = np.asarray([
                    r[f"{method}_estimated_{parameter}"]
                    for r in records
                ], dtype=float)

                errors = np.asarray([
                    r[f"{method}_error_{parameter}"]
                    for r in records
                ], dtype=float)

                if not np.all(np.isfinite(estimates)):
                    raise ValueError(
                        f"Non-finite {method} estimates: "
                        f"{distribution}, {parameter}, n={sample_size}"
                    )

                bias = float(np.mean(errors))
                rmse = float(np.sqrt(np.mean(errors ** 2)))
                mae = float(np.mean(np.abs(errors)))
                estimate_std = float(np.std(estimates, ddof=1))

                estimate_ci = confidence_interval(estimates)
                bias_ci = confidence_interval(errors)

                method_data[method] = {
                    "estimates": estimates,
                    "errors": errors,
                    "bias": bias,
                    "rmse": rmse,
                    "mae": mae,
                    "estimate_std": estimate_std,
                    "estimate_ci": estimate_ci,
                    "bias_ci": bias_ci,
                }

                aggregated.append({
                    "distribution": distribution,
                    "sample_size": sample_size,
                    "parameter": parameter,
                    "method": method,
                    "true_value": true_value,
                    "num_replications": len(records),
                    "mean_estimate": float(np.mean(estimates)),
                    "estimate_std": estimate_std,
                    "estimate_ci_lower": estimate_ci[0],
                    "estimate_ci_upper": estimate_ci[1],
                    "bias": bias,
                    "bias_ci_lower": bias_ci[0],
                    "bias_ci_upper": bias_ci[1],
                    "rmse": rmse,
                    "mae": mae,
                })

          

            mle = method_data["mle"]
            mom = method_data["mom"]

            rmse_difference = mle["rmse"] - mom["rmse"]

            bootstrap_seed = (
                20261126
                + list(DISTRIBUTION_CONFIGS).index(distribution) * 10000
                + sample_size
                + sum(ord(c) for c in parameter)
            )

            difference_ci = paired_bootstrap_rmse_difference(
                mle["errors"],
                mom["errors"],
                seed=bootstrap_seed,
            )

            aggregated.append({
                "distribution": distribution,
                "sample_size": sample_size,
                "parameter": parameter,
                "method": "paired_comparison",
                "true_value": true_value,
                "num_replications": len(records),
                "rmse_mle_minus_mom": rmse_difference,
                "rmse_difference_ci_lower": difference_ci[0],
                "rmse_difference_ci_upper": difference_ci[1],
                "bias_mle_minus_mom": (
                    mle["bias"] - mom["bias"]
                ),
                "mae_mle_minus_mom": (
                    mle["mae"] - mom["mae"]
                ),
            })

    return aggregated


def generate_comparison_plots(aggregated):

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for distribution in DISTRIBUTION_CONFIGS:

        distribution_records = [
            r for r in aggregated
            if r["distribution"] == distribution
        ]

        parameters = DISTRIBUTION_CONFIGS[
            distribution
        ]["estimated_parameters"]

        # RMSE comparison
        for parameter in parameters:

            records = [
                r for r in distribution_records
                if r["parameter"] == parameter
                and r["method"] in ("mle", "mom")
            ]

            fig, ax = plt.subplots(figsize=(8, 5))

            for method in ("mle", "mom"):

                method_records = sorted(
                    [
                        r for r in records
                        if r["method"] == method
                    ],
                    key=lambda r: r["sample_size"],
                )

                x = [r["sample_size"] for r in method_records]
                y = [r["rmse"] for r in method_records]

                ax.plot(
                    x,
                    y,
                    marker="o",
                    label=method.upper(),
                )

            ax.set_title(
                f"{distribution.capitalize()} - "
                f"{parameter}: RMSE comparison"
            )
            ax.set_xlabel("Number of observations")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.grid(True, alpha=0.3)

            fig.tight_layout()

            fig.savefig(
                PLOTS_DIR
                / f"{distribution}_{parameter}_rmse_comparison.png",
                dpi=300,
            )

            plt.close(fig)

            # Bias comparison
            fig, ax = plt.subplots(figsize=(8, 5))

            for method in ("mle", "mom"):

                method_records = sorted(
                    [
                        r for r in records
                        if r["method"] == method
                    ],
                    key=lambda r: r["sample_size"],
                )

                x = [r["sample_size"] for r in method_records]
                y = [r["bias"] for r in method_records]

                ax.plot(
                    x,
                    y,
                    marker="o",
                    label=method.upper(),
                )

            ax.axhline(0, linestyle="--", linewidth=1)

            ax.set_title(
                f"{distribution.capitalize()} - "
                f"{parameter}: Bias comparison"
            )
            ax.set_xlabel("Number of observations")
            ax.set_ylabel("Bias")
            ax.legend()
            ax.grid(True, alpha=0.3)

            fig.tight_layout()

            fig.savefig(
                PLOTS_DIR
                / f"{distribution}_{parameter}_bias_comparison.png",
                dpi=300,
            )

            plt.close(fig)


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("L1.2 - MLE vs MoM BASELINE COMPARISON")
    print("=" * 70)

    runner = ExperimentRunner()

    raw_results = runner.run()

    expected_runs = (
        len(DISTRIBUTION_CONFIGS)
        * len(SAMPLE_SIZES)
        * NUM_REPLICATIONS
    )

    if len(raw_results) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} records; "
            f"received {len(raw_results)}."
        )

    raw_path = RAW_DIR / "mle_mom_raw.csv"

    save_csv(raw_results, raw_path)

    aggregated = aggregate_results(raw_results)

    aggregated_path = (
        AGGREGATED_DIR / "mle_mom_aggregated.csv"
    )

    save_csv(aggregated, aggregated_path)

    generate_comparison_plots(aggregated)

    print("\n" + "=" * 70)
    print("BASELINE COMPARISON COMPLETED")
    print("=" * 70)

    print(f"Simulation replications: {len(raw_results)}")
    print(f"Expected replications: {expected_runs}")
    print(f"Raw results: {raw_path}")
    print(f"Aggregated results: {aggregated_path}")
    print(f"Plots: {PLOTS_DIR}")

    print("\nPaired RMSE comparison:")

    for record in aggregated:

        if record["method"] != "paired_comparison":
            continue

        print(
            f"{record['distribution']:12s} "
            f"{record['parameter']:8s} "
            f"n={record['sample_size']:3d} | "
            f"RMSE(MLE)-RMSE(MoM)="
            f"{record['rmse_mle_minus_mom']:.6f} | "
            f"95% bootstrap CI="
            f"[{record['rmse_difference_ci_lower']:.6f}, "
            f"{record['rmse_difference_ci_upper']:.6f}]"
        )


if __name__ == "__main__":
    main()
