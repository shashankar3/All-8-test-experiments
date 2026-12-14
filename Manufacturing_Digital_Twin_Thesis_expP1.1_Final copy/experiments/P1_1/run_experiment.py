


from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import argparse
import csv
import json
import math
import random
import traceback


from experiments.P1_1 import config




def _load_runtime_dependencies():
   

    global simpy
    global PredictionRunner
    global create_scenario
    global Workstation
    global BehaviourEngine
    global JobGenerator
    global WorkerGenerator
    global DigitalTwin

    import simpy

    from experiments.P1_1.common.prediction_runner import (
        PredictionRunner,
    )

    from experiments.P1_1.common.scenario_generator import (
        create_scenario,
    )

    from system_a.models.workstation import Workstation

    from system_a.simulation.behaviour_engine import (
        BehaviourEngine,
    )

    from system_a.simulation.job_generator import (
        JobGenerator,
    )

    from system_a.simulation.worker_generator import (
        WorkerGenerator,
    )

    from system_b.digital_twin import DigitalTwin




TRANSITION_EVENT_NAMES = {
    "JOB_START",
    "SETUP_STARTED",
    "JOB_COMPLETED",
    "FAILURE_DETECTED",
    "REPAIR_STARTED",
    "REPAIR_COMPLETED",
}


def _event_name(event: Any) -> str:
    event_type = getattr(event, "event_type", None)

    return getattr(
        event_type,
        "name",
        str(event_type),
    )


def _is_transition(event: Any) -> bool:
    return _event_name(event) in TRANSITION_EVENT_NAMES



def _json_safe(value: Any) -> Any:
  

    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, str):
        return value

    if hasattr(value, "item"):

        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass

    if hasattr(value, "name"):
        return value.name

    if is_dataclass(value):
        return _json_safe(asdict(value))

    if isinstance(value, dict):

        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):

        return [
            _json_safe(item)
            for item in value
        ]

    return str(value)


def _json_cell(value: Any) -> Any:
    value = _json_safe(value)

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
        )

    return value


def _to_float(value: Any) -> float | None:

    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result



def _read_csv(path: Path) -> list[dict[str, Any]]:

    if not path.exists() or path.stat().st_size == 0:
        return []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:

        return list(csv.DictReader(handle))


def _append_rows(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
  

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_fields = []

    for row in rows:

        for key in row:

            if key not in new_fields:
                new_fields.append(key)

    exists = (
        path.exists()
        and path.stat().st_size > 0
    )

    if exists:

        with path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as handle:

            old_fields = next(
                csv.reader(handle),
                [],
            )

        missing_fields = [
            field
            for field in new_fields
            if field not in old_fields
        ]

        if missing_fields:

            old_rows = _read_csv(path)

            fields = old_fields + missing_fields

            with path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as handle:

                writer = csv.DictWriter(
                    handle,
                    fieldnames=fields,
                )

                writer.writeheader()
                writer.writerows(old_rows)

        else:
            fields = old_fields

    else:
        fields = new_fields

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )

        if not exists:
            writer.writeheader()

        for row in rows:

            writer.writerow({
                key: _json_cell(value)
                for key, value in row.items()
            })


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:

        path.write_text(
            "",
            encoding="utf-8",
        )

        return

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: _json_cell(value)
                for key, value in row.items()
            })




def _run_key(
    row: dict[str, Any],
) -> tuple[str, ...]:
 

    fields = (
        "experiment_id",
        "run_mode",
        "scenario",
        "replication_index",
        "training_observations",
        "approach",
        "state_prediction_strategy",
        "duration_prediction_strategy",
        "behaviour_strategy",
        "evaluation_transitions",
        "system_a_seed",
        "markov_prediction_seed",
        "duration_prediction_seed",
        "failure_probability",
        "processing_drift_per_job",
    )

    return tuple(
        str(row.get(field, ""))
        for field in fields
    )




def _build_scenario(
    scenario_name: str,
):

    values = config.SCENARIO_CONFIGURATIONS[
        scenario_name
    ]

    return create_scenario(
        scenario_name=scenario_name,
        failure_probability=values["failure_probability"],
        processing_drift_per_job=values[
            "processing_drift_per_job"
        ],
    )




def generate_system_a_event_stream(
    scenario_configuration,
    replication_index: int,
    required_transition_count: int,
) -> list[Any]:
  

    env = simpy.Environment()

 

    worker_generator = WorkerGenerator(
        parameters=scenario_configuration.worker_parameters,
        seed=config.get_replication_seed(
            replication_index,
            "worker_generation",
        ),
    )

    workers = worker_generator.get_workers()

    hidden_worker_profiles = (
        worker_generator.get_worker_profiles()
    )

  

    behaviour_engine = BehaviourEngine(
        **scenario_configuration.behaviour_parameters,
        worker_profiles=hidden_worker_profiles,
        rng=random.Random(
            config.get_replication_seed(
                replication_index,
                "machine_behaviour",
            )
        ),
    )

  

    workstation = Workstation(
        env=env,

        workstation_id=config.SYSTEM_A_BASELINE[
            "workstation_id"
        ],

        behaviour_engine=behaviour_engine,

        workers=workers,

        worker_job_limit_sampler=(
            worker_generator.sample_worker_job_limit
        ),

        event_receiver=None,

        rng=random.Random(
            config.get_replication_seed(
                replication_index,
                "workstation",
            )
        ),
    )



    job_generator = JobGenerator(
        env=env,

        workstation=workstation,

        min_interarrival_time=config.SYSTEM_A_BASELINE[
            "min_interarrival_time"
        ],

        max_interarrival_time=config.SYSTEM_A_BASELINE[
            "max_interarrival_time"
        ],

        rng=random.Random(
            config.get_replication_seed(
                replication_index,
                "job_arrivals",
            )
        ),
    )

    env.process(
        job_generator.generate_jobs()
    )

 

    transition_count = 0
    previous_event_count = 0
    steps = 0

    while transition_count < required_transition_count:

        if env.peek() == float("inf"):
            break

        env.step()

        steps += 1

        if steps > config.MAX_SIMPY_STEPS:

            raise RuntimeError(
                "System A exceeded MAX_SIMPY_STEPS before producing "
                f"{required_transition_count} transitions."
            )

        new_events = workstation.event_log[
            previous_event_count:
        ]

        transition_count += sum(
            1
            for event in new_events
            if _is_transition(event)
        )

        previous_event_count = len(
            workstation.event_log
        )

    if transition_count < required_transition_count:

        raise RuntimeError(
            f"System A generated only {transition_count} transitions; "
            f"{required_transition_count} were required."
        )

    return list(workstation.event_log)




def _limit_event_stream(
    events: list[Any],
    training_observations: int,
    evaluation_transitions: int,
) -> list[Any]:
    

    transition_positions = [
        index
        for index, event in enumerate(events)
        if _is_transition(event)
    ]

    required_count = (
        training_observations
        + evaluation_transitions
    )

    if len(transition_positions) < required_count:

        raise RuntimeError(
            "Insufficient transitions in the System A event stream. "
            f"Required {required_count}; "
            f"found {len(transition_positions)}."
        )

    end_position = (
        transition_positions[required_count - 1] + 1
    )

    limited_events = events[:end_position]

    actual_count = sum(
        1
        for event in limited_events
        if _is_transition(event)
    )

    if actual_count != required_count:

        raise RuntimeError(
            "Event-stream truncation produced an unexpected "
            f"transition count: expected {required_count}, "
            f"got {actual_count}."
        )

    return limited_events




def _make_twin_and_runner(
    metadata: dict[str, Any],
    replication_index: int,
):
   

    training_level = int(
        metadata["training_observations"]
    )

    markov_seed = config.get_replication_seed(
        replication_index,
        "markov_prediction",
    ) + training_level

    duration_seed = config.get_replication_seed(
        replication_index,
        "duration_prediction",
    ) + training_level

    markov_rng = random.Random(markov_seed)

    duration_rng = random.Random(duration_seed)

    twin = DigitalTwin(
        markov_rng=markov_rng,
        prediction_rng=duration_rng,
    )

    runner = PredictionRunner(
        twin,

        markov_strategy=config.STATE_PREDICTION_STRATEGY,

        duration_strategy=config.DURATION_PREDICTION_STRATEGY,

        behaviour_strategy=config.BEHAVIOUR_STRATEGY,

        metadata=metadata,
    )

    return runner




def _flatten_result(
    result,
    metadata: dict[str, Any],
) -> dict[str, Any]:

    row = dict(metadata)

    row.update({
        "training_event_count": getattr(
            result,
            "training_event_count",
            None,
        ),

        "training_transition_count": getattr(
            result,
            "training_transition_count",
            None,
        ),

        "evaluation_event_count": getattr(
            result,
            "evaluation_event_count",
            None,
        ),

        "evaluation_transition_count": getattr(
            result,
            "evaluation_transition_count",
            None,
        ),
    })

    row.update(
        getattr(result, "summary", {}) or {}
    )

    return {
        key: _json_safe(value)
        for key, value in row.items()
    }


# =========================================================
# CONFIDENCE INTERVALS
# =========================================================

def _confidence_interval(
    values: list[float],
    confidence_level: float,
) -> tuple[float | None, float | None, float | None]:
   

    if not values:
        return None, None, None

    average = mean(values)

    if len(values) < 2:
        return average, None, None

    standard_deviation = stdev(values)

    standard_error = (
        standard_deviation / math.sqrt(len(values))
    )

    try:
        from scipy.stats import t

        critical_value = float(
            t.ppf(
                (1.0 + confidence_level) / 2.0,
                df=len(values) - 1,
            )
        )

    except ImportError as exc:

        raise RuntimeError(
            "SciPy is required to calculate Student-t confidence "
            "intervals. Install it with: pip install scipy"
        ) from exc

    margin = critical_value * standard_error

    return (
        average,
        average - margin,
        average + margin,
    )



AGGREGATION_METRICS = (
    "state_accuracy",
    "prediction_coverage",
    "state_accuracy_with_missing_as_incorrect",
    "n_evaluation_transitions_requested",
    "n_predictions_generated",
    "n_predictions_missing",
    "timing_mae",
    "timing_rmse",
    "timing_mean_signed_error",
    "timing_median_absolute_error",
    "timing_accuracy_1s",
    "timing_accuracy_2s",
    "timing_accuracy_5s",
    "timing_eligible_count",
    "n_predictions_registered",
    "n_predictions_completed",
    "n_predictions_pending",
    "n_state_evaluated",
    "prediction_generation_failures",
    "pending_predictions_at_end",
)


def _aggregate(
    replication_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
   

    group_fields = (
        "scenario",
        "training_observations",
        "approach",
        "state_prediction_strategy",
        "duration_prediction_strategy",
        "behaviour_strategy",
    )

    grouped: dict[
        tuple,
        list[dict[str, Any]]
    ] = {}

    for row in replication_rows:

        key = tuple(
            row.get(field, "")
            for field in group_fields
        )

        grouped.setdefault(
            key,
            [],
        ).append(row)

    output = []

    for key, rows in sorted(
        grouped.items(),
        key=lambda item: tuple(
            map(str, item[0])
        ),
    ):

        combined = dict(
            zip(group_fields, key)
        )

        combined["completed_replications"] = len(rows)

        combined["expected_replications"] = (
            config.NUM_REPLICATIONS
        )

        combined["replication_completion"] = (
            len(rows) / config.NUM_REPLICATIONS
            if config.NUM_REPLICATIONS
            else None
        )

        for metric in AGGREGATION_METRICS:

            values = []

            for row in rows:

                value = _to_float(
                    row.get(metric)
                )

                if value is not None:
                    values.append(value)

            combined[f"{metric}_n"] = len(values)

            if not values:

                combined[f"{metric}_mean"] = None
                combined[f"{metric}_std"] = None
                combined[f"{metric}_ci_lower"] = None
                combined[f"{metric}_ci_upper"] = None

                continue

            average, lower, upper = _confidence_interval(
                values,
                config.CONFIDENCE_LEVEL,
            )

            bounded_fraction_metrics = {
                "state_accuracy",
                "prediction_coverage",
                "state_accuracy_with_missing_as_incorrect",
                "timing_accuracy_1s",
                "timing_accuracy_2s",
                "timing_accuracy_5s",
            }
            nonnegative_metrics = {
                "n_evaluation_transitions_requested",
                "n_predictions_generated",
                "n_predictions_missing",
                "timing_mae",
                "timing_rmse",
                "timing_median_absolute_error",
                "timing_eligible_count",
                "n_predictions_registered",
                "n_predictions_completed",
                "n_predictions_pending",
                "n_state_evaluated",
                "prediction_generation_failures",
                "pending_predictions_at_end",
            }

            if lower is not None and upper is not None:
                if metric in bounded_fraction_metrics:
                    lower = max(0.0, lower)
                    upper = min(1.0, upper)
                elif metric in nonnegative_metrics:
                    lower = max(0.0, lower)

            combined[f"{metric}_mean"] = average

            combined[f"{metric}_std"] = (
                stdev(values)
                if len(values) >= 2
                else None
            )

            combined[f"{metric}_ci_lower"] = lower
            combined[f"{metric}_ci_upper"] = upper

        # Convenient percentage representation for state accuracy.
        accuracy_mean = combined.get(
            "state_accuracy_mean"
        )

        combined["state_accuracy_mean_pct"] = (
            accuracy_mean * 100.0
            if accuracy_mean is not None
            else None
        )

        accuracy_lower = combined.get(
            "state_accuracy_ci_lower"
        )

        combined["state_accuracy_ci_lower_pct"] = (
            accuracy_lower * 100.0
            if accuracy_lower is not None
            else None
        )

        accuracy_upper = combined.get(
            "state_accuracy_ci_upper"
        )

        combined["state_accuracy_ci_upper_pct"] = (
            accuracy_upper * 100.0
            if accuracy_upper is not None
            else None
        )

        output.append(combined)

    return output


# =========================================================
# PAIRED COMPARISONS
# =========================================================

def _build_paired_comparisons(
    replication_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
  

    metrics = (
        "state_accuracy",
        "prediction_coverage",
        "state_accuracy_with_missing_as_incorrect",
        "timing_mae",
        "timing_rmse",
        "timing_mean_signed_error",
        "timing_median_absolute_error",
        "timing_accuracy_1s",
        "timing_accuracy_2s",
        "timing_accuracy_5s",
    )

    grouped: dict[
        tuple,
        dict[str, dict[str, dict[str, Any]]]
    ] = {}

    for row in replication_rows:

        scenario = str(row.get("scenario", ""))

        training_level = str(
            row.get("training_observations", "")
        )

        replication = str(
            row.get("replication_index", "")
        )

        approach = str(
            row.get("approach", "")
        )

        if approach not in (
            "rolling",
            "open_loop",
        ):
            continue

        key = (
            scenario,
            training_level,
        )

        grouped.setdefault(
            key,
            {},
        )

        grouped[key].setdefault(
            replication,
            {},
        )

        grouped[key][replication][approach] = row

    output = []

    for (scenario, training_level), replications in sorted(
        grouped.items()
    ):

        for metric in metrics:

            differences = []

            for replication, approaches in replications.items():

                rolling = approaches.get("rolling")
                open_loop = approaches.get("open_loop")

                if rolling is None or open_loop is None:
                    continue

                rolling_value = _to_float(
                    rolling.get(metric)
                )

                open_loop_value = _to_float(
                    open_loop.get(metric)
                )

                if (
                    rolling_value is None
                    or open_loop_value is None
                ):
                    continue

                differences.append(
                    rolling_value - open_loop_value
                )

            average, lower, upper = _confidence_interval(
                differences,
                config.CONFIDENCE_LEVEL,
            )

      
            bounded_difference_metrics = {
                "state_accuracy",
                "prediction_coverage",
                "state_accuracy_with_missing_as_incorrect",
                "timing_accuracy_1s",
                "timing_accuracy_2s",
                "timing_accuracy_5s",
            }
            if (
                metric in bounded_difference_metrics
                and lower is not None
                and upper is not None
            ):
                lower = max(-1.0, lower)
                upper = min(1.0, upper)

            output.append({
                "scenario": scenario,
                "training_observations": training_level,
                "metric": metric,
                "paired_replication_count": len(differences),
                "rolling_minus_open_loop_mean": average,
                "difference_std": (
                    stdev(differences)
                    if len(differences) >= 2
                    else None
                ),
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence_level": config.CONFIDENCE_LEVEL,
            })

    return output




def _write_p1_plots(
    raw_path: Path,
    audit_path: Path,
    replication_path: Path,
    paired_path: Path,
) -> None:
    

    try:
        from experiments.P1_1.common.plotting import generate_p1_plots

    except ImportError as exc:
        print(
            "P1.1 plotting module could not be imported. "
            "Check that experiments/P1_1/plotting.py is present."
        )
        print(f"Plotting import error: {exc}")
        return

    generate_p1_plots(
        raw_prediction_csv=raw_path,
        scored_evaluation_csv=audit_path,
        replication_csv=replication_path,
        output_dir=config.PLOTS_DIR,

        paired_csv=None,
    )


def _write_confusion_matrix_csv(
    audit_path: Path,
    output_path: Path,
) -> None:
   

    states = (
        "IDLE",
        "SETUP",
        "PROCESSING",
        "FAULTED",
        "REPAIR",
    )

    audit_rows = _read_csv(audit_path)
    counts = {}

    for row in audit_rows:
        actual = row.get("actual_next_state")
        predicted = row.get("predicted_next_state")

        if not actual or not predicted:
            continue

        actual = str(actual).strip().upper()
        predicted = str(predicted).strip().upper()

        if actual not in states or predicted not in states:
            continue

        scenario = (
            row.get("scenario")
            or row.get("scenario_name")
            or ""
        )
        observations = row.get("training_observations", "")
        approach = (
            row.get("approach")
            or row.get("prediction_approach")
            or ""
        )

        key = (
            str(scenario),
            str(observations),
            str(approach),
            actual,
            predicted,
        )

        counts[key] = counts.get(key, 0) + 1

    output_rows = []

    for scenario in sorted({
        key[0] for key in counts
    }):
        for observations in sorted(
            {key[1] for key in counts if key[0] == scenario},
            key=lambda value: int(value) if value.isdigit() else value,
        ):
            for approach in sorted({
                key[2]
                for key in counts
                if key[0] == scenario and key[1] == observations
            }):
                for actual in states:
                    for predicted in states:
                        output_rows.append({
                            "scenario": scenario,
                            "training_observations": observations,
                            "approach": approach,
                            "actual_state": actual,
                            "predicted_state": predicted,
                            "count": counts.get(
                                (
                                    scenario,
                                    observations,
                                    approach,
                                    actual,
                                    predicted,
                                ),
                                0,
                            ),
                        })

    _write_csv(output_path, output_rows)

    print(
        f"Five-state confusion counts: {output_path} "
        f"({len(output_rows)} rows)"
    )



def _parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Run P1.1 rolling versus open-loop prediction experiment."
        )
    )

    parser.add_argument(
        "--start-replication",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--end-replication",
        type=int,
        default=config.NUM_REPLICATIONS,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.start_replication < 1:

        parser.error(
            "--start-replication must be >= 1"
        )

    if args.end_replication < args.start_replication:

        parser.error(
            "--end-replication must be >= --start-replication"
        )

    if args.end_replication > config.NUM_REPLICATIONS:

        parser.error(
            f"--end-replication cannot exceed "
            f"{config.NUM_REPLICATIONS}"
        )

    return args




def run_experiment():

    config.validate_config()

    config.ensure_output_directories()

    args = _parse_args()

    raw_path = (
        config.RAW_DIR
        / config.RAW_RESULTS_FILENAME
    )

    replication_path = (
        config.RESULTS_DIR
        / config.REPLICATION_RESULTS_FILENAME
    )

    audit_path = (
        config.RAW_DIR
        / config.PREDICTION_AUDIT_FILENAME
    )

    aggregate_path = (
        config.AGGREGATED_DIR
        / config.AGGREGATED_RESULTS_FILENAME
    )

    paired_path = (
        config.AGGREGATED_DIR
        / getattr(
            config,
            "PAIRED_COMPARISONS_FILENAME",
            "p1_1_paired_comparisons.csv",
        )
    )

    confusion_path = (
        config.AGGREGATED_DIR
        / "p1_1_confusion_matrix_counts.csv"
    )

    

    if args.start_replication == 1 and not args.resume:

        for path in (
            raw_path,
            replication_path,
            audit_path,
            aggregate_path,
            paired_path,
            confusion_path,
        ):

            if path.exists():
                path.unlink()

        if config.PLOTS_DIR.exists():
            for plot_file in config.PLOTS_DIR.glob("*.png"):
                plot_file.unlink()

    existing_replications = _read_csv(
        replication_path
    )

    completed = {
        _run_key(row)
        for row in existing_replications
    }

    # -----------------------------------------------------
    # Required System A stream length
    # -----------------------------------------------------

    required_transitions = (
        max(config.TRAINING_OBSERVATION_LEVELS)
        + config.MIN_EVALUATION_TRANSITIONS
    )

    batch_replication_count = (
        args.end_replication
        - args.start_replication
        + 1
    )

    total_runs = (
        len(config.SCENARIOS)
        * batch_replication_count
        * len(config.TRAINING_OBSERVATION_LEVELS)
        * len(config.PREDICTION_APPROACHES)
    )

    # -----------------------------------------------------
    # Experiment information
    # -----------------------------------------------------

    print("=" * 72)
    print(config.EXPERIMENT_NAME)
    print("=" * 72)

    print(
        f"Run mode: {config.RUN_MODE}"
    )

    print(
        f"Configured replications: {config.NUM_REPLICATIONS}"
    )

    print(
        f"Replications in this invocation: "
        f"{args.start_replication}–{args.end_replication}"
    )

    print(
        f"Scenarios: {len(config.SCENARIOS)}"
    )

    print(
        f"Training levels: {config.TRAINING_OBSERVATION_LEVELS}"
    )

    print(
        "Evaluation transitions per configuration: "
        f"{config.MIN_EVALUATION_TRANSITIONS}"
    )

    print(
        f"Approaches: {config.PREDICTION_APPROACHES}"
    )

    print(
        f"Maximum configurations in this invocation: {total_runs}"
    )

    print(
        "System A streams are paired across approaches "
        "and training levels."
    )

    print(
        "System A and Digital Twin prediction RNG streams "
        "are independent."
    )

    print(
        "Drift detection and adaptation remain disabled."
    )

    print()

    attempted = 0

    # -----------------------------------------------------
    # Scenario loop
    # -----------------------------------------------------

    for scenario_name in config.SCENARIOS:

        scenario = _build_scenario(
            scenario_name
        )

        print()
        print("=" * 72)
        print(f"SCENARIO: {scenario_name}")
        print("=" * 72)

        print(
            scenario.description
        )

        # -------------------------------------------------
        # Replication loop
        # -------------------------------------------------

        for replication_number in range(
            args.start_replication,
            args.end_replication + 1,
        ):

            replication_index = (
                replication_number - 1
            )

            pending = []

            # ---------------------------------------------
            # Identify configurations still to run
            # ---------------------------------------------

            for training_level in (
                config.TRAINING_OBSERVATION_LEVELS
            ):

                for approach in (
                    config.PREDICTION_APPROACHES
                ):

                    markov_seed = (
                        config.get_replication_seed(
                            replication_index,
                            "markov_prediction",
                        )
                        + training_level
                    )

                    duration_seed = (
                        config.get_replication_seed(
                            replication_index,
                            "duration_prediction",
                        )
                        + training_level
                    )

                    metadata = {

                        "experiment_id": (
                            config.EXPERIMENT_ID
                        ),

                        "experiment_name": (
                            config.EXPERIMENT_NAME
                        ),

                        "run_mode": (
                            config.RUN_MODE
                        ),

                        "scenario": scenario_name,

                        "replication": (
                            replication_number
                        ),

                        "replication_index": (
                            replication_index
                        ),

                        "training_observations": (
                            training_level
                        ),

                        "approach": approach,

                        "state_prediction_strategy": (
                            config.STATE_PREDICTION_STRATEGY
                        ),

                        "duration_prediction_strategy": (
                            config.DURATION_PREDICTION_STRATEGY
                        ),

                        "behaviour_strategy": (
                            config.BEHAVIOUR_STRATEGY
                        ),

                        "evaluation_transitions": (
                            config.MIN_EVALUATION_TRANSITIONS
                        ),

                        "failure_probability": (
                            config.SCENARIO_CONFIGURATIONS[
                                scenario_name
                            ]["failure_probability"]
                        ),

                        "processing_drift_per_job": (
                            config.SCENARIO_CONFIGURATIONS[
                                scenario_name
                            ]["processing_drift_per_job"]
                        ),

                        "system_a_seed": (
                            config.get_replication_seed(
                                replication_index,
                                "machine_behaviour",
                            )
                        ),

                        "markov_prediction_seed": (
                            markov_seed
                        ),

                        "duration_prediction_seed": (
                            duration_seed
                        ),
                    }

                    key = _run_key(
                        metadata
                    )

                    if key not in completed:

                        pending.append(
                            (metadata, key)
                        )

            if not pending:

                print(
                    f"Replication {replication_number}: "
                    "already complete; skipping."
                )

                continue

            # ---------------------------------------------
            # Generate one System A event stream
            # ---------------------------------------------

            print()

            print(
                f"Replication {replication_number}/"
                f"{config.NUM_REPLICATIONS}: "
                "generating System A stream"
            )

            events = generate_system_a_event_stream(
                scenario,
                replication_index,
                required_transitions,
            )

            total_stream_transitions = sum(
                1
                for event in events
                if _is_transition(event)
            )

            print(
                f"Generated {len(events)} events and "
                f"{total_stream_transitions} transition events."
            )


            for metadata, key in pending:

                attempted += 1

                training_level = int(
                    metadata["training_observations"]
                )

                approach = metadata["approach"]

                print(
                    f"  [{attempted}/{total_runs}] "
                    f"train={training_level}, "
                    f"approach={approach}"
                )

                # -----------------------------------------
                # Create the fixed evaluation window
                # -----------------------------------------

                run_events = _limit_event_stream(
                    events,

                    training_observations=(
                        training_level
                    ),

                    evaluation_transitions=(
                        config.MIN_EVALUATION_TRANSITIONS
                    ),
                )

                # -----------------------------------------
                # Create fresh Digital Twin and runner
                # -----------------------------------------

                runner = _make_twin_and_runner(
                    metadata,
                    replication_index,
                )

                # -----------------------------------------
                # Execute prediction experiment
                # -----------------------------------------

                result = runner.run(
                    deepcopy(run_events),

                    training_observations=(
                        training_level
                    ),

                    approach=approach,
                )

                # -----------------------------------------
                # Replication summary
                # -----------------------------------------

                summary_row = _flatten_result(
                    result,
                    metadata,
                )

                # -----------------------------------------
                # Prediction-level records
                # -----------------------------------------

                prediction_rows = []

                for record in getattr(
                    result,
                    "prediction_records",
                    [],
                ):

                    prediction_rows.append({
                        **metadata,

                        **{
                            field: _json_safe(value)
                            for field, value in record.items()
                        },
                    })

                # -----------------------------------------
                # Evaluation audit records
                # -----------------------------------------

                audit_rows = []

                for record in getattr(
                    result,
                    "evaluation_records",
                    [],
                ):

                    audit_rows.append({
                        **metadata,

                        **{
                            field: _json_safe(value)
                            for field, value in record.items()
                        },
                    })

                # -----------------------------------------
                # Prediction generation failures
                # -----------------------------------------

                for failure in getattr(
                    result,
                    "prediction_failures",
                    [],
                ):

                    audit_rows.append({
                        **metadata,

                        "record_type": (
                            "prediction_generation_failure"
                        ),

                        "failure_details": (
                            _json_safe(failure)
                        ),
                    })

                # -----------------------------------------
                # Write immediately after each configuration
                # -----------------------------------------

                _append_rows(
                    replication_path,
                    [summary_row],
                )

                _append_rows(
                    raw_path,
                    prediction_rows,
                )

                _append_rows(
                    audit_path,
                    audit_rows,
                )

                existing_replications.append(
                    summary_row
                )

                completed.add(key)

                print(
                    "    Completed: "
                    f"{getattr(result, 'evaluation_transition_count', 0)} "
                    "evaluation transitions."
                )

                print(
                    "    State accuracy: "
                    f"{summary_row.get('state_accuracy')}"
                )

                print(
                    "    Timing MAE: "
                    f"{summary_row.get('timing_mae')}"
                )

                print(
                    "    Prediction failures: "
                    f"{summary_row.get('prediction_generation_failures')}"
                )

    # =====================================================
    # AGGREGATION
    # =====================================================

    print()
    print("Aggregating replication-level results...")

    
    all_replication_rows = _read_csv(
        replication_path
    )

    aggregated = _aggregate(
        all_replication_rows
    )

    _write_csv(
        aggregate_path,
        aggregated,
    )

    # -----------------------------------------------------
    # Paired rolling/open-loop comparisons
    # -----------------------------------------------------

    paired_results = _build_paired_comparisons(
        all_replication_rows
    )

    _write_csv(
        paired_path,
        paired_results,
    )

    # =====================================================
    # PLOTS
    # =====================================================

    print(
        "Exporting five-state confusion matrix counts..."
    )

    _write_confusion_matrix_csv(
        audit_path,
        confusion_path,
    )

    print(
        "Generating P1.1 plots..."
    )

    _write_p1_plots(
        raw_path=raw_path,
        audit_path=audit_path,
        replication_path=replication_path,
        paired_path=paired_path,
    )

    # =====================================================
    # COMPLETION SUMMARY
    # =====================================================

    print()
    print("=" * 72)
    print("P1.1 BATCH FINISHED")
    print("=" * 72)

    print(
        f"Configurations completed in this invocation: {attempted}"
    )

    print(
        f"Replication results: {replication_path}"
    )

    print(
        f"Raw predictions: {raw_path}"
    )

    print(
        f"Prediction audit: {audit_path}"
    )

    print(
        f"Aggregated results: {aggregate_path}"
    )

    print(
        f"Paired comparisons: {paired_path}"
    )

    print(
        f"Confusion matrix counts: {confusion_path}"
    )

    print(
        f"Plots: {config.PLOTS_DIR}"
    )


# =========================================================
# LOGGING ENTRY POINT
# =========================================================

def main():

    config.ensure_output_directories()

    output_file = config.OUTPUT_FILE

    with output_file.open(
        "w",
        encoding="utf-8",
        buffering=1,
    ) as log:

        with redirect_stdout(log), redirect_stderr(log):

            try:

                print("=" * 72)

                print(
                    "P1.1 — ROLLING VS OPEN-LOOP PREDICTION"
                )

                print("=" * 72)

                print(
                    f"Started logging to: {output_file}"
                )

                print()

                print(
                    "Loading experiment dependencies..."
                )

                _load_runtime_dependencies()

                print(
                    "Dependencies loaded successfully."
                )

                print()

                run_experiment()

                print()

                print("=" * 72)

                print(
                    "P1.1 EXECUTION COMPLETED SUCCESSFULLY"
                )

                print("=" * 72)

            except KeyboardInterrupt:

                print()

                print("=" * 72)

                print(
                    "P1.1 EXECUTION INTERRUPTED"
                )

                print("=" * 72)

                print(
                    "The experiment was interrupted. "
                    "Previously written partial results have been retained."
                )

            except BaseException:

                print()

                print("=" * 72)

                print(
                    "P1.1 EXECUTION FAILED"
                )

                print("=" * 72)

                traceback.print_exc()

                raise


if __name__ == "__main__":

    try:
        main()

    except BaseException:

        # The complete traceback is already in output.txt.
        raise SystemExit(1)
