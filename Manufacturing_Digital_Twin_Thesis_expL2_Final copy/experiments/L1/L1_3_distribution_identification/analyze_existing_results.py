
import csv
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

from experiments.L1.L1_3_distribution_identification.config import (
    RESULTS_DIR,
)

from experiments.L1.L1_3_distribution_identification.results_analyzer import (
    ResultsAnalyzer,
)


def main():

    project_directory = Path(__file__).resolve().parent

    results_directory = project_directory / RESULTS_DIR

    raw_file = (
        results_directory
        / "raw"
        / "L1_3_replication_results.csv"
    )

    output_file = (
        results_directory
        / "baseline_analysis_output.txt"
    )

    if not raw_file.exists():
        raise FileNotFoundError(
            f"Raw results file not found: {raw_file}"
        )

    try:

        with open(
            output_file,
            "w",
            encoding="utf-8",
        ) as log_file:

            with redirect_stdout(log_file), redirect_stderr(log_file):

                print("=" * 70)
                print("L1.3 — BASELINE COMPARISON ANALYSIS")
                print("=" * 70)

                print(f"\nLoading existing results: {raw_file}")

                with open(
                    raw_file,
                    "r",
                    newline="",
                    encoding="utf-8",
                ) as file:

                    reader = csv.DictReader(file)
                    results = list(reader)

                print(
                    f"\nLoaded replication records: {len(results)}"
                )

                if len(results) != 600:
                    raise ValueError(
                        f"Expected 600 replication records, "
                        f"but found {len(results)}."
                    )

                analyzer = ResultsAnalyzer()

                analyzer.analyze(results)

                print("\nBaseline comparison completed successfully.")

    except Exception:

        with open(
            output_file,
            "a",
            encoding="utf-8",
        ) as log_file:

            traceback.print_exc(file=log_file)

        print(
            f"Analysis failed. Check the log: {output_file}"
        )

        raise

    print("\nAnalysis completed.")
    print(f"Output log: {output_file}")


if __name__ == "__main__":
    main()
