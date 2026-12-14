


import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from experiments.L1.L1_3_distribution_identification.config import (
    BASE_RANDOM_SEED,
    CANDIDATE_DISTRIBUTIONS,
    RESULTS_DIR,
)


class ResultsAnalyzer:

    def __init__(self):

        self.project_directory = Path(__file__).resolve().parent
        self.results_directory = self.project_directory / RESULTS_DIR

        self.aggregated_directory = self.results_directory / "aggregated"
        self.plots_directory = self.results_directory / "plots"

        self.aggregated_directory.mkdir(parents=True, exist_ok=True)
        self.plots_directory.mkdir(parents=True, exist_ok=True)



    @staticmethod
    def _wilson_interval(successes, total, z=1.96):

        if total == 0:
            return None, None

        p = successes / total
        denominator = 1 + (z ** 2 / total)

        centre = (
            p + z ** 2 / (2 * total)
        ) / denominator

        margin = (
            z
            * math.sqrt(
                p * (1 - p) / total
                + z ** 2 / (4 * total ** 2)
            )
            / denominator
        )

        return (
            max(0.0, centre - margin),
            min(1.0, centre + margin),
        )

    @staticmethod
    def _paired_t_interval(values, confidence=0.95):

        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        n = len(values)

        if n == 0:
            return np.nan, np.nan, np.nan, np.nan

        mean_value = float(np.mean(values))

        if n == 1:
            return mean_value, np.nan, np.nan, np.nan

        standard_deviation = float(np.std(values, ddof=1))
        standard_error = standard_deviation / math.sqrt(n)

        critical_value = stats.t.ppf(
            (1 + confidence) / 2,
            df=n - 1,
        )

        margin = critical_value * standard_error

        return (
            mean_value,
            standard_deviation,
            mean_value - margin,
            mean_value + margin,
        )

    @staticmethod
    def _save_csv(path, rows):

        if not rows:
            return

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(rows)

    def _validate_results(self, results):

        if not results:
            raise ValueError("No experiment results were supplied.")

        required_fields = {
            "true_distribution",
            "selected_distribution",
            "sample_size",
            "correct_identification",
            "selected_ks_statistic",
            "fixed_normal_true_cdf_distance",
            "selected_candidate_true_cdf_distance",
            "representation_improvement",
        }

        for index, result in enumerate(results):

            missing = required_fields - set(result.keys())

            if missing:
                raise ValueError(
                    f"Result {index + 1} is missing fields: "
                    f"{sorted(missing)}"
                )

  

    def _calculate_accuracy(self, results):

        grouped = {}

        for result in results:

            key = (
                result["true_distribution"],
                int(result["sample_size"]),
            )

            grouped.setdefault(key, []).append(result)

        summary = []

        for (distribution, sample_size), records in sorted(grouped.items()):

            total = len(records)

            correct = sum(
                int(record["correct_identification"])
                for record in records
            )

            accuracy = correct / total

            lower, upper = self._wilson_interval(correct, total)

            summary.append({
                "true_distribution": distribution,
                "sample_size": sample_size,
                "total_replications": total,
                "correct_identifications": correct,
                "incorrect_identifications": total - correct,
                "accuracy": accuracy,
                "accuracy_percent": accuracy * 100,
                "wilson_95_lower": lower,
                "wilson_95_upper": upper,
                "wilson_95_lower_percent": lower * 100,
                "wilson_95_upper_percent": upper * 100,
            })

        return summary

    def _calculate_confusion_matrix(self, results):

        matrix = np.zeros(
            (
                len(CANDIDATE_DISTRIBUTIONS),
                len(CANDIDATE_DISTRIBUTIONS),
            ),
            dtype=int,
        )

        indices = {
            name: index
            for index, name in enumerate(CANDIDATE_DISTRIBUTIONS)
        }

        for result in results:

            true_index = indices[result["true_distribution"]]
            selected_index = indices[result["selected_distribution"]]

            matrix[true_index, selected_index] += 1

        return matrix

    def _save_confusion_matrix_csv(self, matrix):

        path = self.aggregated_directory / "confusion_matrix.csv"

        with open(path, "w", newline="", encoding="utf-8") as file:

            writer = csv.writer(file)

            writer.writerow(
                ["True / Selected"] + list(CANDIDATE_DISTRIBUTIONS)
            )

            for distribution, row in zip(CANDIDATE_DISTRIBUTIONS, matrix):
                writer.writerow([distribution] + list(row))

    def _plot_accuracy(self, summary):

        fig, ax = plt.subplots(figsize=(9, 6))

        for distribution in CANDIDATE_DISTRIBUTIONS:

            records = sorted(
                [
                    item for item in summary
                    if item["true_distribution"] == distribution
                ],
                key=lambda item: item["sample_size"],
            )

            if not records:
                continue

            x = [item["sample_size"] for item in records]
            y = [item["accuracy_percent"] for item in records]

            lower = [
                item["accuracy_percent"] - item["wilson_95_lower_percent"]
                for item in records
            ]

            upper = [
                item["wilson_95_upper_percent"] - item["accuracy_percent"]
                for item in records
            ]

            ax.errorbar(
                x,
                y,
                yerr=[lower, upper],
                marker="o",
                capsize=4,
                label=distribution.capitalize(),
            )

        ax.set_title("Distribution Identification Accuracy vs Sample Size")
        ax.set_xlabel("Number of Processing-Time Observations")
        ax.set_ylabel("Correct Identification Rate (%)")
        ax.set_ylim(0, 105)
        ax.set_xticks(sorted({item["sample_size"] for item in summary}))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            self.plots_directory / "identification_accuracy_vs_sample_size.png",
            dpi=300,
        )

        plt.close(fig)

    def _plot_confusion_matrix(self, matrix):

        fig, ax = plt.subplots(figsize=(8, 7))

        image = ax.imshow(matrix)

        labels = [
            name.capitalize()
            for name in CANDIDATE_DISTRIBUTIONS
        ]

        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels)

        ax.set_xlabel("Selected Distribution")
        ax.set_ylabel("True Generating Distribution")
        ax.set_title("Distribution Identification Confusion Matrix")

        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ax.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()

        fig.savefig(
            self.plots_directory / "confusion_matrix.png",
            dpi=300,
        )

        plt.close(fig)

    def _save_selection_frequency(self, results):

        counts = Counter(
            result["selected_distribution"]
            for result in results
        )

        rows = []

        total = len(results)

        for distribution in CANDIDATE_DISTRIBUTIONS:

            count = counts.get(distribution, 0)

            rows.append({
                "selected_distribution": distribution,
                "selection_count": count,
                "selection_percentage": count / total * 100,
            })

        self._save_csv(
            self.aggregated_directory / "candidate_selection_frequency.csv",
            rows,
        )

 

    def _generate_baseline_results(self, results):

    

        rng = np.random.default_rng(BASE_RANDOM_SEED + 987654)

        baseline_results = []

        for record in results:

            true_distribution = record["true_distribution"]
            sample_size = int(record["sample_size"])

            predictions = {
                "KS": record["selected_distribution"],
                "Fixed_Normal": "normal",
                "Random": CANDIDATE_DISTRIBUTIONS[
                    int(rng.integers(len(CANDIDATE_DISTRIBUTIONS)))
                ],
            }

            for method, prediction in predictions.items():

                baseline_results.append({
                    "method": method,
                    "true_distribution": true_distribution,
                    "selected_distribution": prediction,
                    "sample_size": sample_size,
                    "replication": record["replication"],
                    "correct_identification": int(
                        prediction == true_distribution
                    ),
                })

        return baseline_results

    def _calculate_method_accuracy(self, baseline_results):

        grouped = {}

        for record in baseline_results:

            key = (
                record["method"],
                record["true_distribution"],
                record["sample_size"],
            )

            grouped.setdefault(key, []).append(record)

        summary = []

        for (method, distribution, sample_size), records in sorted(grouped.items()):

            total = len(records)

            correct = sum(
                record["correct_identification"]
                for record in records
            )

            lower, upper = self._wilson_interval(correct, total)

            summary.append({
                "method": method,
                "true_distribution": distribution,
                "sample_size": sample_size,
                "total_replications": total,
                "correct_identifications": correct,
                "accuracy_percent": correct / total * 100,
                "wilson_95_lower_percent": lower * 100,
                "wilson_95_upper_percent": upper * 100,
            })

        return summary

    def _calculate_overall_method_accuracy(self, baseline_results):

        grouped = {}

        for record in baseline_results:

            key = (
                record["method"],
                record["sample_size"],
            )

            grouped.setdefault(key, []).append(record)

        summary = []

        for (method, sample_size), records in sorted(grouped.items()):

            total = len(records)

            correct = sum(
                record["correct_identification"]
                for record in records
            )

            lower, upper = self._wilson_interval(correct, total)

            summary.append({
                "method": method,
                "sample_size": sample_size,
                "total_replications": total,
                "correct_identifications": correct,
                "accuracy_percent": correct / total * 100,
                "wilson_95_lower_percent": lower * 100,
                "wilson_95_upper_percent": upper * 100,
            })

        return summary

    def _plot_method_comparison(self, summary):

        fig, ax = plt.subplots(figsize=(10, 7))

        labels = {
            "KS": "KS-based identification",
            "Fixed_Normal": "Fixed Normal classification",
            "Random": "Random selection",
        }

        for method in ("KS", "Fixed_Normal", "Random"):

            records = sorted(
                [
                    item for item in summary
                    if item["method"] == method
                ],
                key=lambda item: item["sample_size"],
            )

            if not records:
                continue

            x = [item["sample_size"] for item in records]
            y = [item["accuracy_percent"] for item in records]

            lower = [
                item["accuracy_percent"] - item["wilson_95_lower_percent"]
                for item in records
            ]

            upper = [
                item["wilson_95_upper_percent"] - item["accuracy_percent"]
                for item in records
            ]

            ax.errorbar(
                x,
                y,
                yerr=[lower, upper],
                marker="o",
                capsize=4,
                label=labels[method],
            )

        ax.set_title("Distribution Identification: Method Comparison")
        ax.set_xlabel("Number of Processing-Time Observations")
        ax.set_ylabel("Correct Identification Rate (%)")
        ax.set_ylim(0, 105)
        ax.set_xticks(sorted({item["sample_size"] for item in summary}))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            self.plots_directory / "method_comparison_accuracy.png",
            dpi=300,
        )

        plt.close(fig)

    def _save_method_confusion_matrices(self, baseline_results):

        path = (
            self.aggregated_directory
            / "method_comparison_confusion_matrices.csv"
        )

        methods = ("KS", "Fixed_Normal", "Random")

        with open(path, "w", newline="", encoding="utf-8") as file:

            writer = csv.writer(file)

            writer.writerow(
                ["method", "true_distribution"]
                + list(CANDIDATE_DISTRIBUTIONS)
            )

            for method in methods:

                records = [
                    record for record in baseline_results
                    if record["method"] == method
                ]

                matrix = self._calculate_confusion_matrix(records)

                for distribution, row in zip(
                    CANDIDATE_DISTRIBUTIONS,
                    matrix,
                ):
                    writer.writerow(
                        [method, distribution] + list(row)
                    )

  

    def _calculate_cdf_comparison(self, results):

      

        grouped = {}

        for record in results:

            key = (
                record["true_distribution"],
                int(record["sample_size"]),
            )

            grouped.setdefault(key, []).append(record)

        summary = []

        for (distribution, sample_size), records in sorted(grouped.items()):

            fixed = np.asarray([
                float(record["fixed_normal_true_cdf_distance"])
                for record in records
            ])

            selected = np.asarray([
                float(record["selected_candidate_true_cdf_distance"])
                for record in records
            ])

            improvements = np.asarray([
                float(record["representation_improvement"])
                for record in records
            ])

            mean_fixed, sd_fixed, _, _ = self._paired_t_interval(fixed)
            mean_selected, sd_selected, _, _ = self._paired_t_interval(selected)

            (
                mean_improvement,
                sd_improvement,
                ci_lower,
                ci_upper,
            ) = self._paired_t_interval(improvements)

            summary.append({
                "true_distribution": distribution,
                "sample_size": sample_size,
                "replications": len(records),
                "mean_fixed_normal_cdf_distance": mean_fixed,
                "sd_fixed_normal_cdf_distance": sd_fixed,
                "mean_selected_candidate_cdf_distance": mean_selected,
                "sd_selected_candidate_cdf_distance": sd_selected,
                "mean_paired_improvement": mean_improvement,
                "sd_paired_improvement": sd_improvement,
                "paired_improvement_95_ci_lower": ci_lower,
                "paired_improvement_95_ci_upper": ci_upper,
                "interpretation": (
                    "Selected candidate closer"
                    if mean_improvement > 0
                    else "Fixed Normal closer"
                    if mean_improvement < 0
                    else "Equal mean distance"
                ),
            })

        return summary

    def _calculate_overall_cdf_comparison(self, results):

        grouped = {}

        for record in results:
            grouped.setdefault(int(record["sample_size"]), []).append(record)

        summary = []

        for sample_size, records in sorted(grouped.items()):

            fixed = np.asarray([
                float(record["fixed_normal_true_cdf_distance"])
                for record in records
            ])

            selected = np.asarray([
                float(record["selected_candidate_true_cdf_distance"])
                for record in records
            ])

            improvements = np.asarray([
                float(record["representation_improvement"])
                for record in records
            ])

            mean_fixed, sd_fixed, _, _ = self._paired_t_interval(fixed)
            mean_selected, sd_selected, _, _ = self._paired_t_interval(selected)

            (
                mean_improvement,
                sd_improvement,
                ci_lower,
                ci_upper,
            ) = self._paired_t_interval(improvements)

            summary.append({
                "sample_size": sample_size,
                "replications": len(records),
                "mean_fixed_normal_cdf_distance": mean_fixed,
                "sd_fixed_normal_cdf_distance": sd_fixed,
                "mean_selected_candidate_cdf_distance": mean_selected,
                "sd_selected_candidate_cdf_distance": sd_selected,
                "mean_paired_improvement": mean_improvement,
                "sd_paired_improvement": sd_improvement,
                "paired_improvement_95_ci_lower": ci_lower,
                "paired_improvement_95_ci_upper": ci_upper,
            })

        return summary

    def _plot_cdf_distances(self, summary):

        fig, ax = plt.subplots(figsize=(10, 7))

        for distribution in CANDIDATE_DISTRIBUTIONS:

            records = sorted(
                [
                    item for item in summary
                    if item["true_distribution"] == distribution
                ],
                key=lambda item: item["sample_size"],
            )

            if not records:
                continue

            x = [item["sample_size"] for item in records]

            fixed = [
                item["mean_fixed_normal_cdf_distance"]
                for item in records
            ]

            selected = [
                item["mean_selected_candidate_cdf_distance"]
                for item in records
            ]

            ax.plot(
                x,
                selected,
                marker="o",
                label=f"{distribution.capitalize()} - KS selected",
            )

        ax.set_title("Selected Candidate CDF Distance from True Distribution")
        ax.set_xlabel("Number of Processing-Time Observations")
        ax.set_ylabel("Mean Theoretical CDF Distance")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            self.plots_directory / "selected_candidate_cdf_distance.png",
            dpi=300,
        )

        plt.close(fig)

  
        fig, ax = plt.subplots(figsize=(9, 6))

        grouped = {}

        for item in summary:
            grouped.setdefault(item["sample_size"], []).append(item)

        sample_sizes = sorted(grouped)

        fixed_means = []
        selected_means = []

        for sample_size in sample_sizes:

            records = grouped[sample_size]

            fixed_means.append(
                float(np.mean([
                    item["mean_fixed_normal_cdf_distance"]
                    for item in records
                ]))
            )

            selected_means.append(
                float(np.mean([
                    item["mean_selected_candidate_cdf_distance"]
                    for item in records
                ]))
            )

        ax.plot(
            sample_sizes,
            fixed_means,
            marker="o",
            label="Fitted Normal baseline",
        )

        ax.plot(
            sample_sizes,
            selected_means,
            marker="o",
            label="KS-selected candidate",
        )

        ax.set_title("Overall CDF Representation Comparison")
        ax.set_xlabel("Number of Processing-Time Observations")
        ax.set_ylabel("Mean Theoretical CDF Distance")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            self.plots_directory / "overall_cdf_representation_comparison.png",
            dpi=300,
        )

        plt.close(fig)

    def _plot_cdf_improvement(self, summary):

        fig, ax = plt.subplots(figsize=(10, 7))

        for distribution in CANDIDATE_DISTRIBUTIONS:

            records = sorted(
                [
                    item for item in summary
                    if item["true_distribution"] == distribution
                ],
                key=lambda item: item["sample_size"],
            )

            if not records:
                continue

            x = [item["sample_size"] for item in records]
            y = [item["mean_paired_improvement"] for item in records]

            lower = [
                item["mean_paired_improvement"]
                - item["paired_improvement_95_ci_lower"]
                for item in records
            ]

            upper = [
                item["paired_improvement_95_ci_upper"]
                - item["mean_paired_improvement"]
                for item in records
            ]

            ax.errorbar(
                x,
                y,
                yerr=[lower, upper],
                marker="o",
                capsize=4,
                label=distribution.capitalize(),
            )

        ax.axhline(0.0, linestyle="--")
        ax.set_title("Paired CDF Representation Improvement")
        ax.set_xlabel("Number of Processing-Time Observations")
        ax.set_ylabel(
            "Fixed Normal Distance - KS-Selected Distance"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            self.plots_directory / "paired_cdf_representation_improvement.png",
            dpi=300,
        )

        plt.close(fig)



    def _save_cdf_report(self, summary, overall_summary):

        path = (
            self.aggregated_directory
            / "cdf_representation_analysis_output.txt"
        )

        lines = [
            "L1.3 - THEORETICAL CDF REPRESENTATION COMPARISON",
            "=" * 72,
            "",
            "Fixed-family baseline: Normal distribution fitted by MLE",
            "to the same observations used by the proposed method.",
            "",
            "Proposed method: candidate distribution selected by the",
            "lowest KS statistic after fitting all candidate families.",
            "",
            "CDF distance:",
            "D = sup_x |F_true(x) - F_fitted(x)|",
            "",
            "Paired improvement:",
            "Delta D = D_fixed_Normal - D_KS_selected",
            "",
            "Positive Delta D means the KS-selected candidate is closer",
            "to the true theoretical CDF.",
            "",
            "The 95% intervals below are paired t-confidence intervals",
            "across replications. They are not Wilson intervals.",
            "",
            "OVERALL RESULTS BY SAMPLE SIZE",
            "-" * 72,
        ]

        for item in overall_summary:

            lines.append(
                f"n={item['sample_size']:>3} | "
                f"Fixed Normal D={item['mean_fixed_normal_cdf_distance']:.6f} | "
                f"Selected D={item['mean_selected_candidate_cdf_distance']:.6f} | "
                f"Mean improvement={item['mean_paired_improvement']:.6f} | "
                f"95% CI=[{item['paired_improvement_95_ci_lower']:.6f}, "
                f"{item['paired_improvement_95_ci_upper']:.6f}]"
            )

        lines.extend([
            "",
            "",
            "RESULTS BY TRUE GENERATING DISTRIBUTION",
            "-" * 72,
        ])

        for item in summary:

            lines.append(
                f"{item['true_distribution']} | "
                f"n={item['sample_size']:>3} | "
                f"Fixed Normal D={item['mean_fixed_normal_cdf_distance']:.6f} | "
                f"Selected D={item['mean_selected_candidate_cdf_distance']:.6f} | "
                f"Mean improvement={item['mean_paired_improvement']:.6f} | "
                f"95% CI=[{item['paired_improvement_95_ci_lower']:.6f}, "
                f"{item['paired_improvement_95_ci_upper']:.6f}]"
            )

        lines.extend([
            "",
            "Interpretation:",
            "- Positive improvement favours the KS-selected candidate.",
            "- Negative improvement favours the fitted Normal baseline.",
            "- An interval containing zero does not establish a clear",
            "  difference at the 5% two-sided level using this interval.",
            "",
            "The true theoretical distribution is used only by the",
            "evaluator for offline evaluation, never by System B.",
        ])

        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")



    def analyze(self, results):

        self._validate_results(results)

        print("\nStarting L1.3 results analysis...")

        # Identification results
        accuracy_summary = self._calculate_accuracy(results)
        confusion_matrix = self._calculate_confusion_matrix(results)

        self._save_csv(
            self.aggregated_directory / "identification_accuracy.csv",
            accuracy_summary,
        )

        self._save_confusion_matrix_csv(confusion_matrix)
        self._save_selection_frequency(results)

        self._plot_accuracy(accuracy_summary)
        self._plot_confusion_matrix(confusion_matrix)

        # Classification baselines
        baseline_results = self._generate_baseline_results(results)

        method_summary = self._calculate_method_accuracy(
            baseline_results
        )

        overall_method_summary = (
            self._calculate_overall_method_accuracy(
                baseline_results
            )
        )

        self._save_csv(
            self.aggregated_directory / "method_comparison_accuracy.csv",
            method_summary,
        )

        self._save_csv(
            self.aggregated_directory / "method_comparison_overall.csv",
            overall_method_summary,
        )

        self._save_method_confusion_matrices(baseline_results)
        self._plot_method_comparison(overall_method_summary)

        # Theoretical CDF representation comparison
        cdf_summary = self._calculate_cdf_comparison(results)

        overall_cdf_summary = (
            self._calculate_overall_cdf_comparison(results)
        )

        self._save_csv(
            self.aggregated_directory / "cdf_representation_comparison.csv",
            cdf_summary,
        )

        self._save_csv(
            self.aggregated_directory / "cdf_representation_overall.csv",
            overall_cdf_summary,
        )

        self._plot_cdf_distances(cdf_summary)
        self._plot_cdf_improvement(cdf_summary)

        self._save_cdf_report(
            cdf_summary,
            overall_cdf_summary,
        )

        # Console summary
        print("\nOVERALL IDENTIFICATION ACCURACY")

        for item in overall_method_summary:

            print(
                f"{item['method']:15s} | "
                f"n={item['sample_size']:3d} | "
                f"Accuracy={item['accuracy_percent']:.2f}% | "
                f"95% Wilson CI="
                f"[{item['wilson_95_lower_percent']:.2f}%, "
                f"{item['wilson_95_upper_percent']:.2f}%]"
            )

        print("\nOVERALL CDF REPRESENTATION COMPARISON")

        for item in overall_cdf_summary:

            print(
                f"n={item['sample_size']:3d} | "
                f"Fixed Normal D={item['mean_fixed_normal_cdf_distance']:.6f} | "
                f"Selected D={item['mean_selected_candidate_cdf_distance']:.6f} | "
                f"Improvement={item['mean_paired_improvement']:.6f} | "
                f"95% paired CI="
                f"[{item['paired_improvement_95_ci_lower']:.6f}, "
                f"{item['paired_improvement_95_ci_upper']:.6f}]"
            )

        print("\nL1.3 analysis completed.")
        print(f"Aggregated results: {self.aggregated_directory}")
        print(f"Plots: {self.plots_directory}")

        return accuracy_summary
