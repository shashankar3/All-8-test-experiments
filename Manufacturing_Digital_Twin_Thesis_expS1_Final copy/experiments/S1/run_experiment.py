

from __future__ import annotations

import csv
import json
import math
import traceback

import matplotlib.pyplot as plt
import numpy as np

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

from experiments.S1 import config

from experiments.S1.scenarios.scenario_runner import (
    run_scenario_replication,
)

from experiments.S1.common.synchronisation_evaluator import (
    evaluate_replication,
)

from experiments.S1.common.statistical_analysis import (
    aggregate_replication_results,
)




def json_default(value):
 

    if is_dataclass(value):
        return asdict(value)

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, Path):
        return str(value)

    if hasattr(value, "__dict__"):
        return value.__dict__

    return str(value)




def flatten_numeric_metrics(data, prefix=""):
   

    flattened = {}

    if isinstance(data, dict):

        for key, value in data.items():

            path = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            flattened.update(
                flatten_numeric_metrics(
                    value,
                    path,
                )
            )

    elif (
        isinstance(data, (int, float))
        and not isinstance(data, bool)
        and math.isfinite(float(data))
    ):

        flattened[prefix] = float(data)

    return flattened


def create_replication_metric_row(result):
   

    metrics = flatten_numeric_metrics(
        result["evaluation"]
    )

    row = {
        "scenario": result["scenario"],
        "replication": result["replication"],
        "seed": result["seed"],
        "event_count_target": result.get("event_count_target"),
        "actual_event_count": result.get("actual_event_count"),
        "failure_state": result.get("failure_state"),
        "failure_cycles": result.get("failure_cycles", 0),
    }

    row.update(metrics)

    return row




def get_scenarios():

    if not hasattr(config, "build_scenario_matrix"):
        raise RuntimeError("Full S1 configuration is missing build_scenario_matrix().")
    scenarios = config.build_scenario_matrix()
    if len(scenarios) != config.EXPECTED_CONFIGURATION_COUNT:
        raise RuntimeError(
            f"Expected {config.EXPECTED_CONFIGURATION_COUNT} configurations; got {len(scenarios)}."
        )
    return scenarios





def _state_name(value):
    
    if value is None:
        return None
    if hasattr(value, "name"):
        value = value.name
    value = str(value).strip()
    if "." in value:
        value = value.split(".")[-1]
    return value.upper()


def _latest_by_event(snapshots):
    latest = {}
    for snapshot in snapshots or []:
        event_id = snapshot.get("event_id")
        if event_id is None:
            continue
        latest[int(event_id)] = snapshot
    return latest


def _mean_ci95(values):
    
    clean = [float(v) for v in values
             if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    average = float(np.mean(clean))
    if len(clean) < 2:
        return average, 0.0
    standard_error = float(np.std(clean, ddof=1) / math.sqrt(len(clean)))
    try:
        from scipy.stats import t
        critical = float(t.ppf(0.975, len(clean) - 1))
    except ImportError:
        
        critical = 1.959963984540054
    return average, critical * standard_error


def _state_plot_metrics(ground_truth_snapshots, twin_snapshots):
   
    gt = _latest_by_event(ground_truth_snapshots)
    twin = _latest_by_event(twin_snapshots)
    common_ids = sorted(set(gt) & set(twin))
    states = list(config.STATE_VALUES)

    counts = {state: {"n": 0, "correct": 0} for state in states}
    confusion = {actual: {predicted: 0 for predicted in states}
                 for actual in states}

    for event_id in common_ids:
        actual = _state_name(
            gt[event_id].get("machine_state", gt[event_id].get("ground_truth_state"))
        )
        predicted = _state_name(
            twin[event_id].get("machine_state", twin[event_id].get("ground_truth_state"))
        )
        if actual not in counts or predicted not in counts:
            continue
        counts[actual]["n"] += 1
        counts[actual]["correct"] += int(actual == predicted)
        confusion[actual][predicted] += 1

    by_state = {
        state: (
            counts[state]["correct"] / counts[state]["n"]
            if counts[state]["n"] else None
        )
        for state in states
    }
    return by_state, confusion


def _timeline_payload(ground_truth_snapshots, twin_snapshots, baseline_snapshots):
   
    streams = {
        "System A ground truth": _latest_by_event(ground_truth_snapshots),
        "System B Digital Twin": _latest_by_event(twin_snapshots),
        "Simplified baseline": _latest_by_event(baseline_snapshots),
    }
    event_ids = sorted(set().union(*(set(stream) for stream in streams.values())))
    payload = []
    for event_id in event_ids:
        row = {"event_id": event_id}
        for label, stream in streams.items():
            snapshot = stream.get(event_id)
            row[label] = (
                _state_name(snapshot.get("machine_state",
                                         snapshot.get("ground_truth_state")))
                if snapshot else None
            )
            if snapshot:
                row["timestamp"] = snapshot.get("timestamp")
                row["event_type"] = snapshot.get("event_type")
        payload.append(row)
    return payload




def create_s1_plots(raw_results):

    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    config.AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    valid = [row for row in raw_results if row.get("valid")]

    
    fig, ax = plt.subplots(figsize=(9, 5.5))
    series = [
        ("Normal operation", lambda r: r.get("failure_state") is None),
        ("Failure during IDLE", lambda r: r.get("failure_state") == "IDLE"),
        ("Failure during SETUP", lambda r: r.get("failure_state") == "SETUP"),
        ("Failure during PROCESSING", lambda r: r.get("failure_state") == "PROCESSING"),
    ]
    for label, predicate in series:
        xs, means, errors = [], [], []
        for target in config.EVENT_COUNT_LEVELS:
            vals = [
                r.get("evaluation", {}).get("twin", {}).get("state_accuracy")
                for r in valid
                if r.get("event_count_target") == target and predicate(r)
            ]
            vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            if vals:
                xs.append(target)
                mean_value, ci_half_width = _mean_ci95(vals)
                means.append(mean_value)
                errors.append(ci_half_width)
        if xs:
            ax.errorbar(xs, means, yerr=errors, marker="o", capsize=4, label=label)
    ax.set(title="S1: State reconstruction accuracy vs. generated event count",
           xlabel="Target generated event count", ylabel="Mean state accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "01_state_accuracy_vs_event_count.png", dpi=180)
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(9, 5.5))
    states = list(config.STATE_VALUES)
    for label, key in (("System B", "twin"), ("Simplified baseline", "baseline")):
        values_by_state = {state: [] for state in states}
        for row in valid:
            per_state = row.get("plot_state_accuracy_by_state", {})
     
            per_state = row.get("plot_state_accuracy_by_state", {}).get(key, {})
            for state in states:
                value = per_state.get(state)
                if value is not None:
                    values_by_state[state].append(float(value))
        means, errors = [], []
        for state in states:
            mean_value, ci_half_width = _mean_ci95(values_by_state[state])
            means.append(np.nan if mean_value is None else mean_value)
            errors.append(0.0 if ci_half_width is None else ci_half_width)
        ax.errorbar(states, means, yerr=errors, marker="o", capsize=3, label=label)
    ax.set(title="S1: State reconstruction accuracy by machine state",
           xlabel="System A ground-truth state", ylabel="Mean state accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "02_state_accuracy_by_machine_state.png", dpi=180)
    plt.close(fig)

   
    fig, ax = plt.subplots(figsize=(8, 5.5))
    failure_states = list(config.FAILURE_STATE_LEVELS)
    if any(row.get("failure_state") == "MIXED" for row in valid):
        failure_states.append("MIXED")

    for label, metric_key in (
        ("System B", "restoration"),
        ("Simplified baseline", "baseline_restoration"),
    ):
        means = []
        errors = []
        for state in failure_states:
            vals = [
                row.get("evaluation", {}).get(metric_key, {}).get(
                    "restoration_accuracy_on_matched_snapshots"
                )
                for row in valid if row.get("failure_state") == state
            ]
            vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            mean_value, ci_half_width = _mean_ci95(vals)
            means.append(np.nan if mean_value is None else mean_value)
            errors.append(0.0 if ci_half_width is None else ci_half_width)
        positions = np.arange(len(failure_states))
        offset = -0.18 if label == "System B" else 0.18
        ax.bar(positions + offset, means, width=0.34, yerr=errors,
               capsize=3, label=label)
    ax.set_xticks(np.arange(len(failure_states)), failure_states)
    ax.set(title="S1: Restoration accuracy by interrupted state",
           xlabel="State immediately before failure", ylabel="Restoration accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "03_restoration_accuracy_by_interrupted_state.png", dpi=180)
    plt.close(fig)

  
    representative = {}
    for row in raw_results:
        if row.get("timeline_payload"):
            state = row.get("failure_state") or "NORMAL"
            if state not in representative and row.get("replication") == 1:
                representative[state] = row["timeline_payload"]

    preferred = ["NORMAL", "IDLE", "SETUP", "PROCESSING", "MIXED"]
    selected = [(state, representative[state]) for state in preferred if state in representative]
    if selected:
        fig, axes = plt.subplots(len(selected), 1, figsize=(12, 3.2 * len(selected)), sharex=False)
        if len(selected) == 1:
            axes = [axes]
        state_y = {state: index for index, state in enumerate(config.STATE_VALUES)}
        for ax, (scenario_state, payload) in zip(axes, selected):
            for label, style in (
                ("System A ground truth", "-"),
                ("System B Digital Twin", "--"),
                ("Simplified baseline", ":"),
            ):
                xs, ys = [], []
                for item in payload:
                    state = item.get(label)
                    if state in state_y:
                        xs.append(item["event_id"])
                        ys.append(state_y[state])
                if xs:
                    ax.step(xs, ys, where="post", linestyle=style, label=label)
            ax.set_yticks(range(len(config.STATE_VALUES)), config.STATE_VALUES)
            ax.set_ylabel("Machine state")
            ax.set_title(f"Representative event-state timeline: {scenario_state}")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best")
        axes[-1].set_xlabel("Event ID")
        fig.tight_layout()
        fig.savefig(config.PLOTS_DIR / "04_system_a_vs_twin_state_timeline.png", dpi=180)
        plt.close(fig)


    states = list(config.STATE_VALUES)
    matrix = np.zeros((len(states), len(states)), dtype=int)
    for row in valid:
        local = row.get("plot_confusion_matrix", {})
        for i, actual in enumerate(states):
            for j, predicted in enumerate(states):
                matrix[i, j] += int(local.get(actual, {}).get(predicted, 0))
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_xticks(range(len(states)), states, rotation=35, ha="right")
    ax.set_yticks(range(len(states)), states)
    ax.set_xlabel("System B reconstructed state")
    ax.set_ylabel("System A ground-truth state")
    ax.set_title("S1: State confusion matrix (System B)")
    for i in range(len(states)):
        for j in range(len(states)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Event count")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "05_state_confusion_matrix.png", dpi=180)
    plt.close(fig)

  
    context_rows = []
    for row in raw_results:
        if not row.get("valid"):
            continue
        twin = row.get("evaluation", {}).get("twin", {})
        base = row.get("evaluation", {}).get("baseline", {})
        context_rows.append({
            "scenario": row.get("scenario"),
            "event_count_target": row.get("event_count_target"),
            "failure_state": row.get("failure_state"),
            "failure_cycles": row.get("failure_cycles"),
            "replication": row.get("replication"),
            "twin_job_context_accuracy": twin.get("job_context_accuracy"),
            "twin_worker_context_accuracy": twin.get("worker_context_accuracy"),
            "twin_queue_mae": twin.get("queue_mae"),
            "twin_failure_status_accuracy": twin.get("failure_status_accuracy"),
            "baseline_job_context_accuracy": base.get("job_context_accuracy"),
            "baseline_worker_context_accuracy": base.get("worker_context_accuracy"),
            "baseline_queue_mae": base.get("queue_mae"),
            "baseline_failure_status_accuracy": base.get("failure_status_accuracy"),
        })
    if context_rows:
        path = config.AGGREGATED_DIR / "s1_context_metrics_by_replication.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(context_rows[0].keys()))
            writer.writeheader()
            writer.writerows(context_rows)

    return sorted(config.PLOTS_DIR.glob("*.png"))




def execute_replication(
    scenario_name,
    scenario_config,
    scenario_index,
    replication_index,
):
  

    seed = config.get_replication_seed(
        scenario_index,
        replication_index,
    )
    replication_number = replication_index + 1
    target_event_count = int(scenario_config["target_event_count"])
    simulation_horizon = config.get_simulation_horizon(target_event_count)

    print(
        f"Running {scenario_name} | "
        f"Replication {replication_number}/{config.NUM_REPLICATIONS} | "
        f"Seed {seed} | Target events {target_event_count} | "
        f"Horizon {simulation_horizon}"
    )

    result = run_scenario_replication(
        scenario_name=scenario_name,
        scenario_config=scenario_config,
        replication=replication_number,
        seed=seed,
        simulation_horizon=simulation_horizon,
        min_interarrival_time=config.MIN_INTERARRIVAL_TIME,
        max_interarrival_time=config.MAX_INTERARRIVAL_TIME,
        target_event_count=target_event_count,
    )

    evaluation = evaluate_replication(
        ground_truth_snapshots=result["ground_truth_snapshots"],
        twin_snapshots=result["twin_snapshots"],
        baseline_snapshots=result["baseline_snapshots"],
        restoration_records=result["restoration_records"],
        replication=replication_number,
        scenario=scenario_name,
        transition_validation_records=result.get(
            "transition_validation_records", []
        ),
    )

    twin_state_accuracy, twin_confusion = _state_plot_metrics(
        result["ground_truth_snapshots"],
        result["twin_snapshots"],
    )
    baseline_state_accuracy, _ = _state_plot_metrics(
        result["ground_truth_snapshots"],
        result["baseline_snapshots"],
    )

    diagnostics = result.get("diagnostics", {})
    expected_failures = int(diagnostics.get("expected_failures", 0))
    actual_failures = int(diagnostics.get("actual_failure_count", 0))
    completed_restorations = int(
        diagnostics.get("completed_restoration_count", 0)
    )
    remaining_failure_plan = diagnostics.get("remaining_failure_plan", [])

    failure_plan_complete = (
        actual_failures == expected_failures
        and len(remaining_failure_plan) == 0
    )
    restoration_plan_complete = (
        completed_restorations == expected_failures
    )
    actual_event_count = diagnostics.get("event_count")
    event_target_reached = bool(
        diagnostics.get("target_event_count_reached", False)
    )
    if actual_event_count is not None:
        try:
            event_target_reached = (
                event_target_reached
                or int(actual_event_count) >= target_event_count
            )
        except (TypeError, ValueError):
            event_target_reached = False


    valid = (
        event_target_reached
        and failure_plan_complete
        and restoration_plan_complete
    )

    return {
        "scenario": scenario_name,
        "replication": replication_number,
        "seed": seed,
        "event_count_target": target_event_count,
        "actual_event_count": diagnostics.get("event_count"),
        "failure_state": scenario_config.get("failure_state"),
        "failure_cycles": scenario_config.get("failure_cycles", 0),
        "valid": valid,
        "event_target_reached": event_target_reached,
        "failure_plan_complete": failure_plan_complete,
        "restoration_plan_complete": restoration_plan_complete,
        "diagnostics": diagnostics,
        "transition_validation_records": result.get(
            "transition_validation_records", []
        ),
        "evaluation": evaluation,
        "plot_state_accuracy_by_state": {
            "twin": twin_state_accuracy,
            "baseline": baseline_state_accuracy,
        },
        "plot_confusion_matrix": twin_confusion,
        "timeline_payload": (
            _timeline_payload(
                result["ground_truth_snapshots"],
                result["twin_snapshots"],
                result["baseline_snapshots"],
            )
            if replication_number == 1 else None
        ),
    }




def aggregate_results(raw_results):
   

    replication_rows = []

    for result in raw_results:

        if not result.get("valid", False):
            continue

        replication_rows.append(
            create_replication_metric_row(result)
        )

    if not replication_rows:
        print(
            "WARNING: No valid replications available "
            "for statistical aggregation."
        )

        return []

    # Identify all metric columns.
    excluded_fields = {
        "scenario",
        "replication",
        "seed",
        "event_count_target",
        "actual_event_count",
        "failure_state",
        "failure_cycles",
    }

    metric_fields = sorted({
        key
        for row in replication_rows
        for key in row.keys()
        if key not in excluded_fields
    })

    aggregated = aggregate_replication_results(
        replication_rows=replication_rows,
        group_fields=(
            "scenario",
            "event_count_target",
            "failure_state",
            "failure_cycles",
        ),
        metric_fields=metric_fields,
        confidence_level=config.CONFIDENCE_LEVEL,
    )

    return aggregated




def export_results(
    raw_results,
    aggregated_results,
):
    

    config.create_output_directories()

  

    raw_json = (
        config.RAW_DIR
        / "s1_raw_results.json"
    )

    with raw_json.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            raw_results,
            file,
            indent=4,
            default=json_default,
        )

    # --------------------------------------------------
    # Raw CSV
    # --------------------------------------------------

    raw_csv = (
        config.RAW_DIR
        / "s1_raw_results.csv"
    )

    raw_fieldnames = [
        "scenario",
        "replication",
        "seed",
        "event_count_target",
        "actual_event_count",
        "failure_state",
        "failure_cycles",
        "valid",
        "event_target_reached",
        "failure_plan_complete",
        "restoration_plan_complete",
        "diagnostics",
        "transition_validation_records",
        "evaluation",
        "plot_state_accuracy_by_state",
        "plot_confusion_matrix",
        "timeline_payload",
    ]

    with raw_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=raw_fieldnames,
        )

        writer.writeheader()

        for result in raw_results:

            row = result.copy()

            row["diagnostics"] = json.dumps(
                row.get("diagnostics", {}),
                default=json_default,
            )

            row["transition_validation_records"] = json.dumps(
                row.get("transition_validation_records", []),
                default=json_default,
            )

            row["evaluation"] = json.dumps(
                row.get("evaluation", {}),
                default=json_default,
            )
            row["plot_state_accuracy_by_state"] = json.dumps(
                row.get("plot_state_accuracy_by_state", {}),
                default=json_default,
            )
            row["plot_confusion_matrix"] = json.dumps(
                row.get("plot_confusion_matrix", {}),
                default=json_default,
            )
            row["timeline_payload"] = json.dumps(
                row.get("timeline_payload", []),
                default=json_default,
            )

            writer.writerow(row)



    aggregated_csv = (
        config.AGGREGATED_DIR
        / "s1_aggregated_results.csv"
    )


    aggregated_fieldnames = []

    for row in aggregated_results:

        for key in row.keys():

            if key not in aggregated_fieldnames:
                aggregated_fieldnames.append(key)

    with aggregated_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        if aggregated_fieldnames:

            writer = csv.DictWriter(
                file,
                fieldnames=aggregated_fieldnames,
            )

            writer.writeheader()
            writer.writerows(aggregated_results)

        else:
            file.write("")

    return (
        raw_json,
        raw_csv,
        aggregated_csv,
    )




def main():
   
    required = (
        "NUM_REPLICATIONS", "RAW_DIR", "AGGREGATED_DIR", "PLOTS_DIR",
        "REPORTS_DIR", "create_output_directories", "get_replication_seed",
        "get_simulation_horizon", "build_scenario_matrix",
    )
    missing = [name for name in required if not hasattr(config, name)]
    if missing:
        raise RuntimeError("Full S1 configuration is incomplete: " + ", ".join(missing))

    config.create_output_directories()
    scenarios = get_scenarios()
    total_runs = len(scenarios) * config.NUM_REPLICATIONS
    expected_runs = config.EXPECTED_CONFIGURATION_COUNT * config.NUM_REPLICATIONS
    if total_runs != expected_runs or expected_runs != 990:
        raise RuntimeError(
            f"Full S1 design guard failed: expected 990 runs, planned {total_runs}."
        )

    raw_results = []
    completed_runs = 0
    print("=" * 76)
    print(config.EXPERIMENT_NAME + " — FULL EXPERIMENT")
    print("=" * 76)
    print(f"Configurations: {len(scenarios)}")
    print(f"Independent replications per configuration: {config.NUM_REPLICATIONS}")
    print(f"Total planned independent runs: {total_runs}")
    print(f"Event-count targets: {config.EVENT_COUNT_LEVELS}")
    print(f"Failure states: {config.FAILURE_STATE_LEVELS}")
    print(f"Failure/repair cycle levels: {config.FAILURE_CYCLE_LEVELS}")
    print(f"Random seed base: {config.BASE_RANDOM_SEED}")
    print("=" * 76)

    for scenario_index, (scenario_name, scenario_config) in enumerate(scenarios.items()):
        print("\n" + "-" * 76)
        print(scenario_name)
        print(scenario_config["description"])
        print("-" * 76)
        for replication_index in range(config.NUM_REPLICATIONS):
            completed_runs += 1
            seed = config.get_replication_seed(scenario_index, replication_index)
            try:
                result = execute_replication(
                    scenario_name=scenario_name,
                    scenario_config=scenario_config,
                    scenario_index=scenario_index,
                    replication_index=replication_index,
                )
                raw_results.append(result)
                status = "VALID" if result["valid"] else "INVALID/CENSORED"
                print(
                    f"  {status} | events={result.get('actual_event_count')} "
                    f"| target={result.get('event_count_target')} "
                    f"| failures={result['diagnostics'].get('actual_failure_count')} "
                    f"| restorations={result['diagnostics'].get('completed_restoration_count')}"
                )
            except Exception:
                error_traceback = traceback.format_exc()
                print(f"ERROR in {scenario_name}, replication {replication_index + 1}")
                print(error_traceback)
                raw_results.append({
                    "scenario": scenario_name,
                    "replication": replication_index + 1,
                    "seed": seed,
                    "event_count_target": scenario_config.get("target_event_count"),
                    "actual_event_count": None,
                    "failure_state": scenario_config.get("failure_state"),
                    "failure_cycles": scenario_config.get("failure_cycles", 0),
                    "valid": False,
                    "event_target_reached": False,
                    "failure_plan_complete": False,
                    "restoration_plan_complete": False,
                    "diagnostics": {"error": error_traceback},
                    "transition_validation_records": [],
                    "evaluation": {},
                })
            print(f"Progress: {completed_runs}/{total_runs}")

    print("\nAggregating valid independent replications...")
    aggregated_results = aggregate_results(raw_results)
    audit_path = config.AGGREGATED_DIR / "s1_full_run_audit.csv"
    audit_fields = [
        "scenario", "replication", "seed", "event_count_target",
        "actual_event_count", "event_target_reached", "expected_failures",
        "actual_failure_count", "completed_restoration_count",
        "failure_plan_complete", "restoration_plan_complete", "valid", "reason",
    ]
    with audit_path.open("w", newline="", encoding="utf-8") as audit_file:
        writer = csv.DictWriter(audit_file, fieldnames=audit_fields)
        writer.writeheader()
        for row in raw_results:
            diagnostics = row.get("diagnostics", {})
            reasons = []
            if not row.get("event_target_reached", False): reasons.append("event_target_not_reached")
            if not row.get("failure_plan_complete", False): reasons.append("failure_plan_incomplete")
            if not row.get("restoration_plan_complete", False): reasons.append("restoration_incomplete")
            if diagnostics.get("error"): reasons.append("execution_error")
            writer.writerow({
                "scenario": row.get("scenario"), "replication": row.get("replication"),
                "seed": row.get("seed"), "event_count_target": row.get("event_count_target"),
                "actual_event_count": row.get("actual_event_count"),
                "event_target_reached": row.get("event_target_reached"),
                "expected_failures": diagnostics.get("expected_failures"),
                "actual_failure_count": diagnostics.get("actual_failure_count"),
                "completed_restoration_count": diagnostics.get("completed_restoration_count"),
                "failure_plan_complete": row.get("failure_plan_complete"),
                "restoration_plan_complete": row.get("restoration_plan_complete"),
                "valid": row.get("valid"), "reason": ";".join(reasons) if reasons else "complete",
            })

    paths = list(export_results(raw_results, aggregated_results))
    paths.append(audit_path)
    paths.extend(create_s1_plots(raw_results))
    if len(raw_results) != 990:
        raise RuntimeError(f"Full S1 ledger incomplete: expected 990 rows, got {len(raw_results)}.")
    valid_runs = sum(bool(row.get("valid", False)) for row in raw_results)
    print("\n" + "=" * 76)
    print("S1 FULL EXPERIMENT EXECUTION FINISHED")
    print("=" * 76)
    print(f"Planned independent runs: {total_runs}")
    print(f"Executed independent runs: {len(raw_results)}")
    print(f"Valid complete runs: {valid_runs}")
    print(f"Invalid, failed, or censored runs: {len(raw_results) - valid_runs}")
    print("Output files:")
    for path in paths: print(path)
    print(f"Results directory: {config.RESULTS_DIR}")



if __name__ == "__main__":

    output_file = config.OUTPUT_FILE

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as log_file:

            with redirect_stdout(log_file), redirect_stderr(log_file):
                main()

        print(
            "S1 execution finished. "
            f"Full output: {output_file}"
        )

    except Exception:

        print(
            "S1 execution failed. "
            f"Check the traceback in: {output_file}"
        )

        raise
