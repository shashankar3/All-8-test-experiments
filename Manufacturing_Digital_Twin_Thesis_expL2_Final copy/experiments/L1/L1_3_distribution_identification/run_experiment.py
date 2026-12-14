


import sys
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

from experiments.L1.L1_3_distribution_identification.config import (
    RESULTS_DIR,
    validate_configuration,
)

from experiments.L1.L1_3_distribution_identification.experiment_runner import (
    ExperimentRunner,
)

from experiments.L1.L1_3_distribution_identification.results_analyzer import (
    ResultsAnalyzer,
)


def main():

    project_directory = Path(__file__).resolve().parent

    results_directory = (
        project_directory / RESULTS_DIR
    )

    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        results_directory / "output.txt"
    )

    try:

        with open(
            output_file,
            "w",
            encoding="utf-8",
        ) as log_file:

            with redirect_stdout(log_file), redirect_stderr(log_file):

                print("=" * 70)
                print("L1.3 — DISTRIBUTION IDENTIFICATION EXPERIMENT")
                print("=" * 70)

                validate_configuration()

                print("\nConfiguration validated successfully.")

                runner = ExperimentRunner()

                experiment_results = runner.run()

                print(
                    f"\nTotal replication records: "
                    f"{len(experiment_results)}"
                )

                analyzer = ResultsAnalyzer()

                analyzer.analyze(experiment_results)

                print("\nL1.3 execution completed successfully.")

    except Exception:

        with open(
            output_file,
            "a",
            encoding="utf-8",
        ) as log_file:

            traceback.print_exc(file=log_file)

        print(
            "\nL1.3 execution failed. "
            f"Check the error details in:\n{output_file}"
        )

        raise

    print("\nL1.3 execution completed.")

    print(f"Full execution log: {output_file}")


if __name__ == "__main__":

    main()
