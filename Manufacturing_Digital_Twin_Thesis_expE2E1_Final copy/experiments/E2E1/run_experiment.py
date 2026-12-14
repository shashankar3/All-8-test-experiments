

from __future__ import annotations

import argparse
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from experiments.E2E1 import config
from experiments.E2E1.test_fidelity_integration import (
    run_fidelity_integration_test,
)
from experiments.E2E1.common.metrics import build_replication_tables
from experiments.E2E1.common.reporting import write_reporting_outputs


DETAIL_TABLES = (
    "state_mismatch_time_series",
    "per_state_mismatch",
    "transition_timing_errors",
    "duration_errors",
    "drift_detection_results",
    "parameter_estimation",
)


def run_experiment(
    scenario_ids: list[str] | None = None,
    replications: int | None = None,
    start_replication: int = 0,
) -> dict[str, str]:
    """Run selected scenarios and replications, then export all results."""
    selected_scenarios = list(scenario_ids or config.SCENARIOS.keys())
    replication_count = (
        config.NUM_REPLICATIONS if replications is None else int(replications)
    )

    if not selected_scenarios:
        raise ValueError("At least one scenario must be selected.")
    unknown = set(selected_scenarios).difference(config.SCENARIOS)
    if unknown:
        raise ValueError(f"Unknown scenario(s): {sorted(unknown)}")
    if replication_count < 1:
        raise ValueError("replications must be at least one.")
    if start_replication < 0:
        raise ValueError("start_replication cannot be negative.")
    if start_replication + replication_count > config.NUM_REPLICATIONS:
        raise ValueError(
            "Requested replication range exceeds config.NUM_REPLICATIONS="
            f"{config.NUM_REPLICATIONS}."
        )

    raw_rows: list[dict] = []
    detail_tables = {name: [] for name in DETAIL_TABLES}
    total = len(selected_scenarios) * replication_count
    completed = 0

    print("=" * 78)
    print("E2E1 FULL ADAPTIVE DIGITAL TWIN VS STATIC DIGITAL TWIN")
    print("=" * 78)
    print(f"Scenarios: {selected_scenarios}")
    print(
        f"Replication indices: {start_replication} to "
        f"{start_replication + replication_count - 1}"
    )
    print(f"Total independent System A trajectories: {total}")
    print(f"Training interval: [0, {config.TRAINING_TIME})")
    print(
        f"Evaluation interval: [{config.EVALUATION_START_TIME}, "
        f"{config.SIMULATION_END_TIME})"
    )

    for scenario_id in selected_scenarios:
        for replication_index in range(
            start_replication,
            start_replication + replication_count,
        ):
            completed += 1
            print("\n" + "#" * 78)
            print(
                f"REPLICATION {completed}/{total} | "
                f"{scenario_id} | replication_index={replication_index}"
            )
            print("#" * 78)

            result = run_fidelity_integration_test(
                scenario_id=scenario_id,
                replication_index=replication_index,
            )
            replication_tables = build_replication_tables(result)

            raw_rows.extend(replication_tables["raw_results"])
            for name in DETAIL_TABLES:
                detail_tables[name].extend(replication_tables[name])

            print(
                f"Completed {completed}/{total}; "
                f"architecture rows collected: {len(raw_rows)}"
            )

    output_paths = write_reporting_outputs(
        raw_rows=raw_rows,
        detail_tables=detail_tables,
        output_root=config.RESULTS_DIR,
        confidence_level=config.CONFIDENCE_LEVEL,
    )

    print("\n" + "=" * 78)
    print("E2E1 REPORTING COMPLETED")
    print("=" * 78)
    for name, path in output_paths.items():
        print(f"{name}: {path}")
    return output_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the E2E1 experiment.")
    parser.add_argument(
        "--scenario",
        action="append",
        choices=sorted(config.SCENARIOS),
        help="Scenario to run. Repeat this option to select multiple scenarios. Default: all.",
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=config.NUM_REPLICATIONS,
        help=f"Number of replications per selected scenario (default: {config.NUM_REPLICATIONS}).",
    )
    parser.add_argument(
        "--start-replication",
        type=int,
        default=0,
        help="Zero-based first replication index (default: 0).",
    )
    args = parser.parse_args()

    output_path = config.EXPERIMENT_ROOT / "output.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            print("E2E1 EXPERIMENT EXECUTION")
            print(f"Execution log: {output_path}")
            try:
                run_experiment(
                    scenario_ids=args.scenario,
                    replications=args.replications,
                    start_replication=args.start_replication,
                )
            except Exception:
                print("\nE2E1 EXPERIMENT FAILED")
                traceback.print_exc()
                print(f"\nExit code: 1")
                return 1
            print("\nE2E1 EXPERIMENT FINISHED SUCCESSFULLY")
            print("Exit code: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
