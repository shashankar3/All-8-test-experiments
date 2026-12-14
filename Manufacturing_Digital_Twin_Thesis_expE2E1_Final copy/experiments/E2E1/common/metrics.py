

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional
import math


METRIC_COLUMNS = [
    "state_mismatch_percent",
    "transition_sequence_accuracy_percent",
    "transition_mae",
    "transition_rmse",
    "transition_mean_signed_error",
    "transition_median_absolute_error",
    "transition_p90_absolute_error",
    "transition_p95_absolute_error",
    "duration_mae",
    "duration_rmse",
    "duration_median_absolute_error",
    "duration_p90_absolute_error",
    "duration_p95_absolute_error",
    "parameter_abs_error_initial",
    "parameter_abs_error_final",
    "parameter_relative_error_initial_percent",
    "parameter_relative_error_final_percent",
    "parameter_std_abs_error_final",
    "evaluated_predictions",
    "unmatched_predictions",
    "unmatched_actual_transitions",
    "pending_predictions",
    "drift_alarms",
    "adaptation_triggered",
    "adaptation_successful",
]

PAIRED_METRICS = [
    "state_mismatch_percent",
    "transition_mae",
    "transition_rmse",
    "parameter_abs_error_final",
]

IMPROVEMENT_METRICS = [
    "state_mismatch_percent",
    "transition_mae",
    "parameter_abs_error_final",
]


def _number(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _nested(mapping: Dict[str, Any], *keys: str, default=None):
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _error_summary(errors: Iterable[float]) -> Dict[str, Any]:
    values = sorted(abs(float(value)) for value in errors if _number(value) is not None)
    signed_values = [float(value) for value in errors if _number(value) is not None]
    if not values:
        return {
            "count": 0, "mae": None, "rmse": None,
            "mean_signed_error": None, "median_absolute_error": None,
            "p90_absolute_error": None, "p95_absolute_error": None,
        }

    def quantile(sorted_values: List[float], q: float) -> float:
        if len(sorted_values) == 1:
            return sorted_values[0]
        position = (len(sorted_values) - 1) * q
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return sorted_values[lower]
        weight = position - lower
        return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight

    return {
        "count": len(values),
        "mae": sum(values) / len(values),
        "rmse": math.sqrt(sum(value * value for value in signed_values) / len(signed_values)),
        "mean_signed_error": sum(signed_values) / len(signed_values),
        "median_absolute_error": quantile(values, 0.50),
        "p90_absolute_error": quantile(values, 0.90),
        "p95_absolute_error": quantile(values, 0.95),
    }


def _append_state_tables(
    scenario_id: str,
    replication_index: int,
    architecture: str,
    state_result: Dict[str, Any],
    state_rows: List[Dict[str, Any]],
    per_state_rows: List[Dict[str, Any]],
) -> Optional[float]:
    if not state_result or not state_result.get("available", False):
        return None

    overall = state_result.get("overall", {})
    mismatch = _number(overall.get("mismatch_percent"))

    for item in state_result.get("state_mismatch_time_series", []):
        state_rows.append({
            "scenario_id": scenario_id,
            "replication_index": replication_index,
            "architecture": architecture,
            "start_time": item.get("start_time"),
            "end_time": item.get("end_time"),
            "duration": item.get("duration"),
            "actual_state": item.get("actual_state"),
            "predicted_state": item.get("predicted_state"),
            "mismatch": bool(item.get("mismatch")),
        })

    for state, values in state_result.get("per_state_mismatch", {}).items():
        per_state_rows.append({
            "scenario_id": scenario_id,
            "replication_index": replication_index,
            "architecture": architecture,
            "state": state,
            "actual_time": values.get("actual_time"),
            "mismatch_time": values.get("mismatch_time"),
            "mismatch_percent": values.get("mismatch_percent"),
        })
    return mismatch


def build_replication_tables(result: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
   
    required = {
        "scenario_id", "replication_index", "static_result",
        "adaptive_raw_results", "adaptive_state_result",
        "parameter_estimates", "true_parameters",
    }
    missing = required.difference(result)
    if missing:
        raise KeyError(f"Replication result missing required keys: {sorted(missing)}")

    scenario_id = str(result["scenario_id"])
    replication_index = int(result["replication_index"])
    static_result = result["static_result"]
    adaptive_raw = list(result.get("adaptive_raw_results", []))
    adaptive_state_result = result.get("adaptive_state_result", {})
    static_state_result = static_result.get("time_weighted_state_metrics", {})

    tables: Dict[str, List[Dict[str, Any]]] = {
        "raw_results": [],
        "state_mismatch_time_series": [],
        "per_state_mismatch": [],
        "transition_timing_errors": [],
        "duration_errors": [],
        "drift_detection_results": [],
        "parameter_estimation": [],
    }

    static_state_mismatch = _append_state_tables(
        scenario_id, replication_index, "static", static_state_result,
        tables["state_mismatch_time_series"], tables["per_state_mismatch"],
    )
    adaptive_state_mismatch = _append_state_tables(
        scenario_id, replication_index, "adaptive", adaptive_state_result,
        tables["state_mismatch_time_series"], tables["per_state_mismatch"],
    )

   
    static_comparisons = list(static_result.get("comparisons", []))
    static_timing_errors = []
    static_duration_errors = []
    for item in static_comparisons:
        timing_error = _number(item.get("transition_time_error"))
        duration_error = _number(item.get("duration_error"))
        if timing_error is not None:
            static_timing_errors.append(timing_error)
            tables["transition_timing_errors"].append({
                "scenario_id": scenario_id, "replication_index": replication_index,
                "architecture": "static", "sequence_index": item.get("sequence_index"),
                "prediction_number": item.get("sequence_index"),
                "predicted_time": item.get("predicted_transition_time"),
                "actual_time": item.get("actual_transition_time"),
                "timing_error": timing_error,
                "absolute_timing_error": abs(timing_error),
                "predicted_state": item.get("predicted_next_state"),
                "actual_state": item.get("actual_state"),
                "state_correct": item.get("state_correct"),
                "drift_eligible": item.get("state_correct"),
            })
        if duration_error is not None:
            static_duration_errors.append(duration_error)
            tables["duration_errors"].append({
                "scenario_id": scenario_id, "replication_index": replication_index,
                "architecture": "static", "sequence_index": item.get("sequence_index"),
                "predicted_duration": item.get("predicted_holding_time"),
                "actual_duration": item.get("actual_holding_time"),
                "duration_origin": (
                    "evaluation_boundary_residual_for_first_forecast"
                    if int(item.get("sequence_index", 0) or 0) == 1
                    else "between_consecutive_actual_transitions"
                ),
                "duration_error": duration_error,
                "absolute_duration_error": abs(duration_error),
            })


    adaptive_timing_errors = []
    for index, item in enumerate(adaptive_raw, start=1):
        predicted_time = _number(item.get("predicted_time"))
        actual_time = _number(item.get("actual_time"))
        timing_error = _number(item.get("timing_error"))
        if timing_error is None and predicted_time is not None and actual_time is not None:
            timing_error = actual_time - predicted_time
        if timing_error is not None:
            adaptive_timing_errors.append(timing_error)
            tables["transition_timing_errors"].append({
                "scenario_id": scenario_id, "replication_index": replication_index,
                "architecture": "adaptive", "sequence_index": index,
                "prediction_number": item.get("prediction_number", index),
                "predicted_time": predicted_time, "actual_time": actual_time,
                "timing_error": timing_error,
                "absolute_timing_error": abs(timing_error),
                "predicted_state": item.get("predicted_state"),
                "actual_state": item.get("actual_state"),
                "state_correct": item.get("state_correct"),
                "drift_eligible": item.get("drift_eligible"),
            })
 


    static_timing = _error_summary(static_timing_errors)
    adaptive_timing = _error_summary(adaptive_timing_errors)
    static_duration = _error_summary(static_duration_errors)
    adaptive_duration = _error_summary([])

    parameter_estimates = result["parameter_estimates"]
    true_parameters = result["true_parameters"]
    true_mean = _number(true_parameters.get("processing_mean"))
    true_std = _number(true_parameters.get("processing_std"))

    parameter_rows = []
    parameter_summary = {}
    for architecture in ("adaptive", "static"):
        estimates = parameter_estimates.get(architecture, {})
        initial_mean = _number(estimates.get("initial_processing_mean"))
        final_mean = _number(estimates.get("final_processing_mean"))
        final_std = _number(estimates.get("final_processing_std"))
        true_std_error = abs(final_std - true_std) if final_std is not None and true_std is not None else None
        initial_abs = abs(initial_mean - true_mean) if initial_mean is not None and true_mean is not None else None
        final_abs = abs(final_mean - true_mean) if final_mean is not None and true_mean is not None else None
        initial_rel = initial_abs / abs(true_mean) * 100.0 if initial_abs is not None and true_mean not in (None, 0.0) else None
        final_rel = final_abs / abs(true_mean) * 100.0 if final_abs is not None and true_mean not in (None, 0.0) else None
        row = {
            "scenario_id": scenario_id, "replication_index": replication_index,
            "architecture": architecture, "true_processing_mean": true_mean,
            "true_processing_std": true_std,
            "initial_estimated_processing_mean": initial_mean,
            "final_estimated_processing_mean": final_mean,
            "final_estimated_processing_std": final_std,
            "initial_abs_error": initial_abs, "final_abs_error": final_abs,
            "final_std_abs_error": true_std_error,
            "initial_relative_error_percent": initial_rel,
            "final_relative_error_percent": final_rel,
            "initial_observations": estimates.get("initial_processing_observations"),
            "final_observations": estimates.get("final_processing_observations"),
        }
        parameter_rows.append(row)
        parameter_summary[architecture] = row
        tables["parameter_estimation"].append(row)

    diagnostics = list(result.get("adaptive_diagnostics_history", []))
    for index, record in enumerate(diagnostics, start=1):
        validation = record.get("validation_result") or {}
        behaviour_adaptation = record.get("adaptation_result") or {}
        transition_adaptation = record.get("transition_adaptation_result") or {}
        tables["drift_detection_results"].append({
            "scenario_id": scenario_id,
            "replication_index": replication_index,
            "event_index": index,
            "timestamp": record.get("timestamp"),
            "event_type": record.get("event_type"),
            "job_id": record.get("job_id"),
            "validation_prediction_number": validation.get("prediction_number"),
            "timing_error": validation.get("timing_error"),
            "drift_eligible": validation.get("drift_eligible"),
            "behaviour_drift_detected": behaviour_adaptation.get("drift_detected", False),
            "behaviour_drift_direction": behaviour_adaptation.get("drift_direction"),
            "behaviour_adaptation_triggered": behaviour_adaptation.get("adaptation_triggered", False),
            "behaviour_adaptation_successful": behaviour_adaptation.get("adaptation_successful", False),
            "transition_drift_detected": transition_adaptation.get("drift_detected", False),
            "transition_adaptation_triggered": transition_adaptation.get("adaptation_triggered", False),
        })

    adaptation_summary = result.get("adaptation_summary", {})
    transition_drift_summary = result.get("transition_drift", {})
    transition_adaptation_summary = result.get("transition_adaptation", {})

    behaviour_alarm_count = sum(
        1 for row in tables["drift_detection_results"]
        if row["behaviour_drift_detected"]
    )
    transition_alarm_count = sum(
        1 for row in tables["drift_detection_results"]
        if row["transition_drift_detected"]
    )
    behaviour_trigger_count = sum(
        1 for row in tables["drift_detection_results"]
        if row["behaviour_adaptation_triggered"]
    )
    behaviour_success_count = sum(
        1 for row in tables["drift_detection_results"]
        if row["behaviour_adaptation_successful"]
    )

    pending_prediction = result.get("adaptive_pending_prediction")
    actual_transition_count = int(_nested(static_result, "counts", "actual_evaluation_transitions", default=0) or 0)

    architecture_rows = [
        {
            "scenario_id": scenario_id, "replication_index": replication_index,
            "architecture": "static",
            "state_mismatch_percent": static_state_mismatch,
            "transition_mae": static_timing["mae"], "transition_rmse": static_timing["rmse"],
            "transition_mean_signed_error": static_timing["mean_signed_error"],
            "transition_median_absolute_error": static_timing["median_absolute_error"],
            "transition_p90_absolute_error": static_timing["p90_absolute_error"],
            "transition_p95_absolute_error": static_timing["p95_absolute_error"],
            "duration_mae": static_duration["mae"], "duration_rmse": static_duration["rmse"],
            "duration_median_absolute_error": static_duration["median_absolute_error"],
            "duration_p90_absolute_error": static_duration["p90_absolute_error"],
            "duration_p95_absolute_error": static_duration["p95_absolute_error"],
            "transition_sequence_accuracy_percent": _nested(static_result, "state_metrics", "accuracy_percent"),
            "evaluated_predictions": static_timing["count"],
            "unmatched_predictions": _nested(static_result, "counts", "unmatched_predictions_at_sequence_tail", default=0),
            "unmatched_actual_transitions": _nested(static_result, "counts", "unmatched_actual_transitions_at_sequence_tail", default=0),
            "pending_predictions": 0,
            "parameter_abs_error_initial": parameter_summary["static"]["initial_abs_error"],
            "parameter_abs_error_final": parameter_summary["static"]["final_abs_error"],
            "parameter_std_abs_error_final": parameter_summary["static"]["final_std_abs_error"],
            "parameter_relative_error_initial_percent": parameter_summary["static"]["initial_relative_error_percent"],
            "parameter_relative_error_final_percent": parameter_summary["static"]["final_relative_error_percent"],
            "drift_alarms": 0, "adaptation_triggered": 0, "adaptation_successful": 0,
        },
        {
            "scenario_id": scenario_id, "replication_index": replication_index,
            "architecture": "adaptive",
            "state_mismatch_percent": adaptive_state_mismatch,
            "transition_mae": adaptive_timing["mae"], "transition_rmse": adaptive_timing["rmse"],
            "transition_mean_signed_error": adaptive_timing["mean_signed_error"],
            "transition_median_absolute_error": adaptive_timing["median_absolute_error"],
            "transition_p90_absolute_error": adaptive_timing["p90_absolute_error"],
            "transition_p95_absolute_error": adaptive_timing["p95_absolute_error"],
            "duration_mae": adaptive_duration["mae"], "duration_rmse": adaptive_duration["rmse"],
            "duration_median_absolute_error": adaptive_duration["median_absolute_error"],
            "duration_p90_absolute_error": adaptive_duration["p90_absolute_error"],
            "duration_p95_absolute_error": adaptive_duration["p95_absolute_error"],
            "transition_sequence_accuracy_percent": _number(result.get("adaptive_metrics", {}).get("state_accuracy")) * 100.0 if _number(result.get("adaptive_metrics", {}).get("state_accuracy")) is not None else None,
            "evaluated_predictions": adaptive_timing["count"],
            "unmatched_predictions": 0,
            "unmatched_actual_transitions": max(actual_transition_count - len(adaptive_raw), 0),
            "pending_predictions": int(bool(pending_prediction)),
            "parameter_abs_error_initial": parameter_summary["adaptive"]["initial_abs_error"],
            "parameter_abs_error_final": parameter_summary["adaptive"]["final_abs_error"],
            "parameter_std_abs_error_final": parameter_summary["adaptive"]["final_std_abs_error"],
            "parameter_relative_error_initial_percent": parameter_summary["adaptive"]["initial_relative_error_percent"],
            "parameter_relative_error_final_percent": parameter_summary["adaptive"]["final_relative_error_percent"],
            "drift_alarms": behaviour_alarm_count + transition_alarm_count,
            "adaptation_triggered": behaviour_trigger_count + sum(1 for row in tables["drift_detection_results"] if row["transition_adaptation_triggered"]),
            "adaptation_successful": behaviour_success_count,
        },
    ]
    tables["raw_results"].extend(architecture_rows)

  
    for row in tables["raw_results"]:
        row["seed_values"] = str(result.get("seed_values", {}))
        row["processing_duration_scale"] = result.get("processing_duration_scale")
        row["drift_fraction"] = result.get("drift_fraction")
        row["ground_truth_event_count"] = result.get("ground_truth_event_count")
        row["training_events"] = _nested(result, "routing_summary", "training_events")
        row["evaluation_events"] = _nested(result, "routing_summary", "evaluation_events")

    return tables
