

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple
import math


CONTEXT_FIELDS = (
    "current_job_id",
    "current_worker_id",
    "queue_length",
    "machine_failed",
)

ALLOWED_TRANSITIONS = {
    "IDLE": {"SETUP", "FAULTED"},
    "SETUP": {"PROCESSING", "FAULTED"},
    "PROCESSING": {"IDLE", "SETUP", "FAULTED"},
    "FAULTED": {"REPAIR"},
    "REPAIR": {"IDLE", "SETUP", "PROCESSING"},
}

PHASE_EVENT_TYPES = {
    "normal_operation": {
        "JOB_ARRIVAL", "SETUP_STARTED", "SETUP_COMPLETED",
        "JOB_START", "MACHINE_CYCLE_STARTED", "MACHINE_CYCLE_COMPLETED",
        "JOB_COMPLETED", "WORKER_CHANGED",
    },
    "failure": {"FAILURE_DETECTED"},
    "repair": {"REPAIR_STARTED"},
    "post_repair": {"REPAIR_COMPLETED"},
}


def _normalise_state(value: Any) -> Optional[str]:
    if value is None:
        return None
    if hasattr(value, "name"):
        value = value.name
    state = str(value).strip()
    if "." in state:
        state = state.split(".")[-1]
    return state.upper()


def _normalise_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    state = snapshot.get("machine_state", snapshot.get("ground_truth_state"))
    worker = snapshot.get("current_worker_id")
    return {
        "event_id": snapshot.get("event_id"),
        "timestamp": snapshot.get("timestamp"),
        "event_type": str(snapshot.get("event_type") or "").upper(),
        "machine_state": _normalise_state(state),
        "current_job_id": snapshot.get("current_job_id"),
        "current_worker_id": None if worker is None else str(worker),
        "queue_length": snapshot.get("queue_length"),
        "machine_failed": snapshot.get("machine_failed"),
    }


def _latest_snapshot_per_event(
    snapshots: Iterable[Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
   
    latest: Dict[int, Dict[str, Any]] = {}
    for raw in snapshots or []:
        snapshot = _normalise_snapshot(raw)
        event_id = snapshot["event_id"]
        if event_id is not None:
            latest[int(event_id)] = snapshot
    return latest


def _safe_ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _transition_map(
    stream: Dict[int, Dict[str, Any]],
) -> Dict[int, Tuple[str, str]]:
   
    result: Dict[int, Tuple[str, str]] = {}
    previous_state: Optional[str] = None
    for event_id in sorted(stream):
        current_state = stream[event_id].get("machine_state")
        if current_state is None:
            continue
        if previous_state is not None and current_state != previous_state:
            result[event_id] = (previous_state, current_state)
        previous_state = current_state
    return result


def _transition_metrics(
    ground_truth: Dict[int, Dict[str, Any]],
    estimated: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
  
    actual = _transition_map(ground_truth)
    predicted = _transition_map(estimated)
    actual_ids, predicted_ids = set(actual), set(predicted)

    detected_tp = len(actual_ids & predicted_ids)
    detected_fp = len(predicted_ids - actual_ids)
    detected_fn = len(actual_ids - predicted_ids)
    precision = _safe_ratio(detected_tp, detected_tp + detected_fp)
    recall = _safe_ratio(detected_tp, detected_tp + detected_fn)
    f1 = (
        None if precision is None or recall is None
        else (0.0 if precision + recall == 0
              else 2 * precision * recall / (precision + recall))
    )

    exact_pairs = sum(1 for event_id in actual_ids & predicted_ids
                      if actual[event_id] == predicted[event_id])
    pair_accuracy = _safe_ratio(exact_pairs, len(actual))
    pair_mismatches = detected_tp - exact_pairs

    structurally_valid = sum(
        1 for previous, following in predicted.values()
        if following in ALLOWED_TRANSITIONS.get(previous, set())
    )
    structural_invalid = len(predicted) - structurally_valid

    return {
        "actual_state_transitions": len(actual),
        "estimated_state_transitions": len(predicted),
        "transition_tp": detected_tp,
        "transition_fp": detected_fp,
        "transition_fn": detected_fn,
        "transition_precision": precision,
        "transition_recall": recall,
        "transition_f1": f1,
        "exact_transition_matches": exact_pairs,
        "transition_pair_mismatches": pair_mismatches,
        "exact_transition_accuracy": pair_accuracy,
        "structurally_valid_observed_transitions": structurally_valid,
        "structurally_invalid_observed_transitions": structural_invalid,
        "observed_transition_structural_validity": _safe_ratio(
            structurally_valid, len(predicted)
        ),
        "transition_validation_source": "snapshot_inference_not_synchronizer_decisions",
    }


def _transition_validation_decision_metrics(
    validation_records: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
 
    records = list(validation_records or [])
    attempted = [r for r in records if r.get("validation_required", True)]
    no_ops = [r for r in records if not r.get("validation_required", True)]

    def is_structurally_valid(record: Dict[str, Any]) -> Optional[bool]:
        source = _normalise_state(record.get("from_state"))
        target = _normalise_state(record.get("to_state"))
        if source is None or target is None:
            return None
        return target in ALLOWED_TRANSITIONS.get(source, set())

    valid_attempts = [r for r in attempted if is_structurally_valid(r) is True]
    invalid_attempts = [r for r in attempted if is_structurally_valid(r) is False]
    unclassified = len(attempted) - len(valid_attempts) - len(invalid_attempts)

    accepted = [r for r in attempted if bool(r.get("accepted"))]
    rejected = [r for r in attempted if not bool(r.get("accepted"))]
    invalid_accepted = [r for r in accepted if is_structurally_valid(r) is False]
    valid_rejected = [r for r in rejected if is_structurally_valid(r) is True]

    return {
        "validation_decision_source": "StateSynchronizer.transition_validation_records",
        "transition_validation_decisions": len(records),
        "validation_attempts": len(attempted),
        "same_state_no_op_requests": len(no_ops),
        "valid_transition_attempts": len(valid_attempts),
        "invalid_transition_attempts": len(invalid_attempts),
        "unclassified_transition_attempts": unclassified,
        "accepted_transition_attempts": len(accepted),
        "rejected_transition_attempts": len(rejected),
        "invalid_transitions_incorrectly_accepted": len(invalid_accepted),
        "valid_transitions_incorrectly_rejected": len(valid_rejected),
        "valid_transition_acceptance_rate": _safe_ratio(
            len(valid_attempts) - len(valid_rejected), len(valid_attempts)
        ),
        "invalid_transition_rejection_rate": _safe_ratio(
            len(invalid_attempts) - len(invalid_accepted), len(invalid_attempts)
        ),
        "validation_decision_details": records,
    }


def _timestamp_metrics(
    ground_truth: Dict[int, Dict[str, Any]],
    estimated: Dict[int, Dict[str, Any]],
    common_event_ids: List[int],
) -> Dict[str, Any]:
    differences = []
    for event_id in common_event_ids:
        actual = ground_truth[event_id].get("timestamp")
        predicted = estimated[event_id].get("timestamp")
        if actual is not None and predicted is not None:
            differences.append(float(predicted) - float(actual))
    if not differences:
        return {
            "timestamp_comparisons": 0,
            "timestamp_mean_offset": None,
            "timestamp_mae": None,
            "timestamp_rmse": None,
            "timestamp_max_abs_error": None,
        }
    absolute = [abs(value) for value in differences]
    return {
        "timestamp_comparisons": len(differences),
        "timestamp_mean_offset": _mean(differences),
        "timestamp_mae": _mean(absolute),
        "timestamp_rmse": math.sqrt(_mean([v * v for v in differences])),
        "timestamp_max_abs_error": max(absolute),
    }


def _component_accuracy(
    ground_truth: Dict[int, Dict[str, Any]],
    estimated: Dict[int, Dict[str, Any]],
    common_ids: List[int],
    field: str,
    *,
    normalise_string: bool = False,
) -> Tuple[Optional[float], int, int]:
    compared = matches = 0
    for event_id in common_ids:
        actual = ground_truth[event_id].get(field)
        predicted = estimated[event_id].get(field)
       
        if actual is None or predicted is None:
            continue
        if normalise_string:
            actual, predicted = str(actual), str(predicted)
        compared += 1
        matches += int(actual == predicted)
    return _safe_ratio(matches, compared), matches, compared


def _phase_state_metrics(
    ground_truth: Dict[int, Dict[str, Any]],
    estimated: Dict[int, Dict[str, Any]],
    common_ids: List[int],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for phase, event_types in PHASE_EVENT_TYPES.items():
        ids = [event_id for event_id in common_ids
               if ground_truth[event_id].get("event_type") in event_types]
        comparisons = [event_id for event_id in ids
                       if ground_truth[event_id].get("machine_state") is not None
                       and estimated[event_id].get("machine_state") is not None]
        matches = sum(
            ground_truth[event_id]["machine_state"]
            == estimated[event_id]["machine_state"]
            for event_id in comparisons
        )
        result[phase] = {
            "events": len(ids),
            "state_comparisons": len(comparisons),
            "state_matches": matches,
            "state_accuracy": _safe_ratio(matches, len(comparisons)),
        }
    return result


def _compare_streams(
    ground_truth_snapshots: List[Dict[str, Any]],
    estimated_snapshots: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ground_truth = _latest_snapshot_per_event(ground_truth_snapshots)
    estimated = _latest_snapshot_per_event(estimated_snapshots)
    gt_ids, est_ids = set(ground_truth), set(estimated)
    common_ids = sorted(gt_ids & est_ids)
    missing_ids, extra_ids = gt_ids - est_ids, est_ids - gt_ids

    event_metrics = {
        "ground_truth_events": len(gt_ids),
        "estimated_events": len(est_ids),
        "matched_events": len(common_ids),
        "missing_events": len(missing_ids),
        "extra_events": len(extra_ids),
        "event_coverage": _safe_ratio(len(common_ids), len(gt_ids)),
        "event_sequence_complete": not missing_ids and not extra_ids,
    }

    state_acc, state_matches, state_n = _component_accuracy(
        ground_truth, estimated, common_ids, "machine_state"
    )
    job_acc, job_matches, job_n = _component_accuracy(
        ground_truth, estimated, common_ids, "current_job_id"
    )
    worker_acc, worker_matches, worker_n = _component_accuracy(
        ground_truth, estimated, common_ids, "current_worker_id",
        normalise_string=True,
    )
    queue_acc, queue_matches, queue_n = _component_accuracy(
        ground_truth, estimated, common_ids, "queue_length"
    )
    failure_acc, failure_matches, failure_n = _component_accuracy(
        ground_truth, estimated, common_ids, "machine_failed"
    )

    queue_errors = []
    full_context_matches = full_context_n = 0
    for event_id in common_ids:
        actual, predicted = ground_truth[event_id], estimated[event_id]
        aq, pq = actual.get("queue_length"), predicted.get("queue_length")
        if aq is not None and pq is not None:
            queue_errors.append(abs(float(aq) - float(pq)))

    
        fields = ("machine_state", "current_job_id", "current_worker_id",
                  "queue_length", "machine_failed")
        if all(actual.get(field) is not None and predicted.get(field) is not None
               for field in fields):
            full_context_n += 1
            full_context_matches += int(all(
                (str(actual[field]) == str(predicted[field])
                 if field == "current_worker_id"
                 else actual[field] == predicted[field])
                for field in fields
            ))

    state_mismatch = None if state_acc is None else 1.0 - state_acc
    return {
        **event_metrics,
        "state_accuracy": state_acc,
        "state_state_comparisons": state_n,
        "state_state_matches": state_matches,
        "state_mismatch_rate": state_mismatch,
        "job_context_accuracy": job_acc,
        "job_context_comparisons": job_n,
        "job_context_matches": job_matches,
        "worker_context_accuracy": worker_acc,
        "worker_context_comparisons": worker_n,
        "worker_context_matches": worker_matches,
        "queue_exact_accuracy": queue_acc,
        "queue_comparisons": queue_n,
        "queue_exact_matches": queue_matches,
        "queue_mae": _mean(queue_errors),
        "queue_mae_comparisons": len(queue_errors),
        "failure_status_accuracy": failure_acc,
        "failure_status_comparisons": failure_n,
        "failure_status_matches": failure_matches,
        "full_context_accuracy": _safe_ratio(full_context_matches, full_context_n),
        "full_context_comparisons": full_context_n,
        "full_context_matches": full_context_matches,
        "state_accuracy_by_phase": _phase_state_metrics(
            ground_truth, estimated, common_ids
        ),
        **_transition_metrics(ground_truth, estimated),
        **_timestamp_metrics(ground_truth, estimated, common_ids),
    }


def _match_restoration_events(
    ground_truth: Dict[int, Dict[str, Any]],
    restoration_records: List[Dict[str, Any]],
) -> Tuple[List[Tuple[Dict[str, Any], Optional[int], str]], List[str]]:
 
    repair_events = [
        (event_id, snapshot)
        for event_id, snapshot in sorted(ground_truth.items())
        if snapshot.get("event_type") == "REPAIR_COMPLETED"
    ]
    unused = {event_id for event_id, _ in repair_events}
    repair_by_id = {event_id: snapshot for event_id, snapshot in repair_events}
    matches: List[Tuple[Dict[str, Any], Optional[int], str]] = []
    warnings: List[str] = []

    ordered_records = sorted(
        restoration_records or [],
        key=lambda r: (
            int(r.get("failure_cycle") or 0),
            float(r.get("timestamp") or 0.0),
        ),
    )

    for record in ordered_records:
        explicit_id = record.get(
            "repair_event_id",
            record.get("repair_completed_event_id", record.get("event_id")),
        )
        matched_id: Optional[int] = None
        method = "unmatched"

        if explicit_id is not None:
            try:
                candidate_id = int(explicit_id)
            except (TypeError, ValueError):
                candidate_id = None
            if candidate_id in unused:
                matched_id, method = candidate_id, "explicit_event_id"

   
        if matched_id is None and record.get("timestamp") is not None:
            try:
                record_time = float(record["timestamp"])
                candidates = [
                    event_id for event_id in unused
                    if repair_by_id[event_id].get("timestamp") is not None
                    and abs(
                        float(repair_by_id[event_id]["timestamp"]) - record_time
                    ) <= 1e-9
                ]
            except (TypeError, ValueError):
                candidates = []
            if len(candidates) == 1:
                matched_id, method = candidates[0], "exact_timestamp"
            elif len(candidates) > 1:
                warnings.append(
                    f"Ambiguous repair timestamp for failure cycle "
                    f"{record.get('failure_cycle')}."
                )


        if matched_id is None and unused:
            matched_id = min(unused)
            method = "chronological_fallback"

        if matched_id is not None:
            unused.remove(matched_id)
        else:
            warnings.append(
                f"No REPAIR_COMPLETED event matched failure cycle "
                f"{record.get('failure_cycle')}."
            )
        matches.append((record, matched_id, method))

    if unused:
        warnings.append(
            f"{len(unused)} REPAIR_COMPLETED event(s) had no restoration record."
        )

    return matches, warnings


def _restoration_metrics_for_stream(
    ground_truth: Dict[int, Dict[str, Any]],
    estimated: Dict[int, Dict[str, Any]],
    restoration_matches: List[Tuple[Dict[str, Any], Optional[int], str]],
) -> Dict[str, Any]:
  
    available = incorrect = state_correct = 0
    context_correct = context_comparisons = 0
    missing_snapshots = missing_event_matches = 0
    by_state: Dict[str, Dict[str, int]] = {}
    cycle_rows = []

    for record, repair_event_id, match_method in restoration_matches:
        expected = _normalise_state(record.get("pre_failure_state"))
        system_a_restored = _normalise_state(record.get("restored_state"))
        estimated_snapshot = (
            estimated.get(repair_event_id)
            if repair_event_id is not None else None
        )
        actual_snapshot = (
            ground_truth.get(repair_event_id)
            if repair_event_id is not None else None
        )

        if repair_event_id is None:
            missing_event_matches += 1
        if estimated_snapshot is None:
            missing_snapshots += 1
            restored = None
            is_correct: Optional[bool] = None
        else:
            available += 1
            restored = estimated_snapshot.get("machine_state")
            is_correct = expected is not None and restored == expected
            state_correct += int(is_correct)
            incorrect += int(not is_correct)

        state_key = expected or "UNKNOWN"
        bucket = by_state.setdefault(
            state_key, {"cycles": 0, "available": 0, "correct": 0, "incorrect": 0}
        )
        bucket["cycles"] += 1
        if is_correct is not None:
            bucket["available"] += 1
            bucket["correct"] += int(is_correct)
            bucket["incorrect"] += int(not is_correct)

   
        if estimated_snapshot is not None:
            for record_field, twin_field in (
                ("job_id", "current_job_id"),
                ("worker_id", "current_worker_id"),
            ):
                expected_value = record.get(record_field)
                predicted_value = estimated_snapshot.get(twin_field)
                if expected_value is not None and predicted_value is not None:
                    context_comparisons += 1
                    context_correct += int(str(predicted_value) == str(expected_value))

        cycle_rows.append({
            "failure_cycle": record.get("failure_cycle"),
            "failure_event_id": record.get("failure_event_id"),
            "repair_event_id": repair_event_id,
            "match_method": match_method,
            "expected_pre_failure_state": expected,
            "system_a_restored_state": system_a_restored,
            "system_a_restoration_consistent": (
                None if expected is None or system_a_restored is None
                else system_a_restored == expected
            ),
            "estimated_restored_state": restored,
            "restoration_correct": is_correct,
            "snapshot_available": estimated_snapshot is not None,
            "ground_truth_post_repair_state": (
                actual_snapshot.get("machine_state") if actual_snapshot else None
            ),
        })

    by_state_accuracy = {
        state: {
            "cycles": values["cycles"],
            "available": values["available"],
            "correct": values["correct"],
            "incorrect": values["incorrect"],
            "accuracy": _safe_ratio(values["correct"], values["available"]),
        }
        for state, values in by_state.items()
    }
    total = len(restoration_matches)
    return {
        "restoration_cycles": total,
        "restoration_cycles_matched": total - missing_event_matches,
        "restoration_cycles_missing_event_match": missing_event_matches,
        "restoration_cycles_missing_estimated_snapshot": missing_snapshots,
        "restoration_snapshot_coverage": _safe_ratio(available, total),
        "restoration_accuracy": _safe_ratio(state_correct, available),
        "restoration_accuracy_on_matched_snapshots": _safe_ratio(
            state_correct, available
        ),
        "restoration_available_comparisons": available,
        "restoration_correct_count": state_correct,
        "restoration_incorrect_count": incorrect,
        "restoration_context_accuracy": _safe_ratio(
            context_correct, context_comparisons
        ),
        "restoration_context_comparisons": context_comparisons,
        "restoration_accuracy_by_state": by_state_accuracy,
        "incorrect_restorations": incorrect,
        "restoration_cycle_details": cycle_rows,
    }


def _calculate_restoration_metrics(
    ground_truth_snapshots: List[Dict[str, Any]],
    estimated_snapshots: List[Dict[str, Any]],
    restoration_records: List[Dict[str, Any]],
) -> Dict[str, Any]:

    ground_truth = _latest_snapshot_per_event(ground_truth_snapshots)
    estimated = _latest_snapshot_per_event(estimated_snapshots)
    matches, warnings = _match_restoration_events(ground_truth, restoration_records)
    result = _restoration_metrics_for_stream(ground_truth, estimated, matches)
    result["restoration_matching_warnings"] = warnings
    result["restoration_matching_methods"] = {
        method: sum(1 for _, _, used in matches if used == method)
        for method in ("explicit_event_id", "exact_timestamp", "chronological_fallback", "unmatched")
    }
    return result


def evaluate_replication(
    ground_truth_snapshots: List[Dict[str, Any]],
    twin_snapshots: List[Dict[str, Any]],
    baseline_snapshots: List[Dict[str, Any]],
    restoration_records: List[Dict[str, Any]],
    replication: Optional[int] = None,
    scenario: Optional[str] = None,
    transition_validation_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:

    twin_metrics = _compare_streams(ground_truth_snapshots, twin_snapshots)
    baseline_metrics = _compare_streams(ground_truth_snapshots, baseline_snapshots)
    twin_metrics["transition_validation_decisions"] = (
        _transition_validation_decision_metrics(transition_validation_records)
    )

    ground_truth = _latest_snapshot_per_event(ground_truth_snapshots)
    restoration_matches, matching_warnings = _match_restoration_events(
        ground_truth, restoration_records
    )
    twin_restoration = _restoration_metrics_for_stream(
        ground_truth, _latest_snapshot_per_event(twin_snapshots), restoration_matches
    )
    baseline_restoration = _restoration_metrics_for_stream(
        ground_truth, _latest_snapshot_per_event(baseline_snapshots), restoration_matches
    )
    matching_methods = {
        method: sum(1 for _, _, used in restoration_matches if used == method)
        for method in ("explicit_event_id", "exact_timestamp", "chronological_fallback", "unmatched")
    }
    twin_restoration["restoration_matching_warnings"] = matching_warnings
    twin_restoration["restoration_matching_methods"] = matching_methods
    baseline_restoration["restoration_matching_warnings"] = matching_warnings
    baseline_restoration["restoration_matching_methods"] = matching_methods

    return {
        "replication": replication,
        "scenario": scenario,
        "twin": twin_metrics,
        "baseline": baseline_metrics,
        "restoration": twin_restoration,
        "baseline_restoration": baseline_restoration,
    }
