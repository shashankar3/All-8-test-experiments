

from collections import defaultdict


def _last_snapshot_per_event(snapshots):

    result = {}

    for snapshot in snapshots:
        event_id = snapshot.get("event_id")
        if event_id is not None:
            result[event_id] = snapshot

    return result


def _mean_absolute_error(values):
    if not values:
        return None
    return sum(abs(value) for value in values) / len(values)


def compare_snapshot_streams(ground_truth, estimated):
   
    gt_by_event = _last_snapshot_per_event(ground_truth)
    est_by_event = _last_snapshot_per_event(estimated)

    common_ids = sorted(set(gt_by_event) & set(est_by_event))

    if not common_ids:
        return {
            "matched_events": 0,
            "state_accuracy": None,
            "job_context_accuracy": None,
            "worker_context_accuracy": None,
            "queue_length_accuracy": None,
            "queue_length_mae": None,
            "failure_status_accuracy": None,
            "full_context_accuracy": None,
        }

    state_matches = 0
    job_matches = 0
    worker_matches = 0
    queue_matches = 0
    failure_matches = 0
    full_context_matches = 0
    queue_errors = []

    for event_id in common_ids:
        actual = gt_by_event[event_id]
        predicted = est_by_event[event_id]

        state_ok = (
            actual["machine_state"] == predicted["machine_state"]
        )
        job_ok = (
            actual["current_job_id"] == predicted["current_job_id"]
        )
        worker_ok = (
            actual["current_worker_id"] == predicted["current_worker_id"]
        )
        queue_ok = (
            actual["queue_length"] == predicted["queue_length"]
        )
        failure_ok = (
            actual["machine_failed"] == predicted["machine_failed"]
        )

        state_matches += int(state_ok)
        job_matches += int(job_ok)
        worker_matches += int(worker_ok)
        queue_matches += int(queue_ok)
        failure_matches += int(failure_ok)

        full_context_matches += int(
            state_ok and job_ok and worker_ok and queue_ok and failure_ok
        )

        queue_errors.append(
            predicted["queue_length"] - actual["queue_length"]
        )

    n = len(common_ids)

    return {
        "matched_events": n,
        "state_accuracy": state_matches / n,
        "job_context_accuracy": job_matches / n,
        "worker_context_accuracy": worker_matches / n,
        "queue_length_accuracy": queue_matches / n,
        "queue_length_mae": _mean_absolute_error(queue_errors),
        "failure_status_accuracy": failure_matches / n,
        "full_context_accuracy": full_context_matches / n,
    }


def calculate_restoration_metrics(restoration_records):
  
    total = len(restoration_records)

    if total == 0:
        return {
            "restoration_cycles": 0,
            "restoration_accuracy": None,
            "restoration_accuracy_by_state": {},
        }

    correct = sum(
        bool(record["restoration_correct"])
        for record in restoration_records
    )

    grouped = defaultdict(list)

    for record in restoration_records:
        state = record.get("pre_failure_state")
        if state is not None:
            grouped[state].append(
                bool(record["restoration_correct"])
            )

    by_state = {
        state: sum(values) / len(values)
        for state, values in grouped.items()
        if values
    }

    return {
        "restoration_cycles": total,
        "restoration_accuracy": correct / total,
        "restoration_accuracy_by_state": by_state,
    }


def evaluate_replication(
    ground_truth_snapshots,
    twin_snapshots,
    baseline_snapshots,
    restoration_records,
):
  
    twin_metrics = compare_snapshot_streams(
        ground_truth_snapshots,
        twin_snapshots,
    )

    baseline_metrics = compare_snapshot_streams(
        ground_truth_snapshots,
        baseline_snapshots,
    )

    restoration_metrics = calculate_restoration_metrics(
        restoration_records
    )

    return {
        "twin": twin_metrics,
        "baseline": baseline_metrics,
        "restoration": restoration_metrics,
    }