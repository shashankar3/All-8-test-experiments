

from __future__ import annotations

import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "output.txt"


def _make_event(
    timestamp: float,
    event_id: int,
    event_type,
    job_id=None,
):
    from common_model.models.event import Event

    return Event(
        timestamp=float(timestamp),
        event_id=event_id,
        event_type=event_type,
        workstation_id="WS_01",
        job_id=job_id,
        metadata={},
        simulation_id="E2E1_FIDELITY_TEST",
    )


def run_tests() -> None:
    from common_model.models.event_type import EventType
    from experiments.E2E1.common.ground_truth_recorder import (
        GroundTruthRecorder,
    )
    from experiments.E2E1.common.fidelity_evaluator import (
        FidelityEvaluator,
    )

    print("=" * 72)
    print("E2E1 FIDELITY EVALUATOR TEST")
    print("=" * 72)

    recorder = GroundTruthRecorder()

    events = [
        _make_event(990.0, 1, EventType.SETUP_STARTED, 1),
        _make_event(995.0, 2, EventType.JOB_START, 1),

        _make_event(1010.0, 3, EventType.JOB_COMPLETED, 1),
        _make_event(1020.0, 4, EventType.SETUP_STARTED, 2),
        _make_event(1030.0, 5, EventType.FAILURE_DETECTED, None),
        _make_event(1032.0, 6, EventType.REPAIR_STARTED, None),
        _make_event(1037.0, 7, EventType.REPAIR_COMPLETED, None),
        _make_event(1040.0, 8, EventType.JOB_START, 2),
        _make_event(1060.0, 9, EventType.JOB_COMPLETED, 2),

        _make_event(1200.0, 10, EventType.SETUP_STARTED, 3),
    ]

    for event in events:
        recorder.record_event(event)

    predictions = [
        {
            "current_state": "PROCESSING",
            "holding_time": 8.0,
            "next_state": "IDLE",
            "transition_time": 1008.0,
            "worker_id": "W1",
        },
        {
            "current_state": "IDLE",
            "holding_time": 10.0,
            "next_state": "SETUP",
            "transition_time": 1018.0,
            "worker_id": "W1",
        },
        {
            "current_state": "SETUP",
            "holding_time": 10.0,
            "next_state": "PROCESSING",
            "transition_time": 1028.0,
            "worker_id": "W1",
        },
        {
            "current_state": "PROCESSING",
            "holding_time": 10.0,
            "next_state": "IDLE",
            "transition_time": 1038.0,
            "worker_id": "W1",
        },
        {
            "current_state": "IDLE",
            "holding_time": 10.0,
            "next_state": "SETUP",
            "transition_time": 1048.0,
            "worker_id": "W1",
        },
        {
            "current_state": "SETUP",
            "holding_time": 10.0,
            "next_state": "PROCESSING",
            "transition_time": 1058.0,
            "worker_id": "W1",
        },
        {
            "current_state": "PROCESSING",
            "holding_time": 150.0,
            "next_state": "IDLE",
            "transition_time": 1208.0,
            "worker_id": "W1",
        },
    ]

    evaluator = FidelityEvaluator(
        evaluation_start=1000.0,
        evaluation_end=1200.0,
        initial_state="IDLE",
    )

    records = recorder.get_records()

    result = evaluator.evaluate_static_predictions(
        predictions=predictions,
        ground_truth_records=records,
    )

    actual = result["actual_evaluation_trajectory"]
    predicted = result["predicted_evaluation_trajectory"]
    comparisons = result["comparisons"]
    counts = result["counts"]

   

    expected_actual_states = [
        "IDLE",
        "SETUP",
        "FAULTED",
        "REPAIR",
        "SETUP",
        "PROCESSING",
        "IDLE",
    ]

    assert [item["state"] for item in actual] == expected_actual_states

    expected_actual_durations = [
        10.0, 10.0, 10.0, 2.0, 5.0, 3.0, 20.0
    ]

    expected_full_actual_durations = [
        15.0, 10.0, 10.0, 2.0, 5.0, 3.0, 20.0
    ]

    assert [
        item["actual_holding_time"] for item in actual
    ] == expected_actual_durations

    assert [
        item["actual_full_state_duration"] for item in actual
    ] == expected_full_actual_durations

    assert (
        actual[0]["actual_residual_time_from_evaluation_start"]
        == 10.0
    )

    assert len(predicted) == 6

    assert len(comparisons) == 6

    assert [item["state_correct"] for item in comparisons] == [
        True, True, False, False, True, True
    ]

    assert [
        item["transition_time_error"] for item in comparisons
    ] == [
        2.0, 2.0, 2.0, -6.0, -11.0, -18.0
    ]

    assert [
        item["duration_error"] for item in comparisons
    ] == [
        2.0, 0.0, 0.0, -8.0, -5.0, -7.0
    ]

    assert comparisons[0]["actual_full_state_duration"] == 15.0
    assert comparisons[0]["actual_holding_time"] == 10.0

    assert counts["actual_evaluation_transitions"] == 7
    assert counts["predicted_evaluation_transitions"] == 6
    assert counts["compared_sequence_positions"] == 6
    assert counts["unmatched_predictions_at_sequence_tail"] == 0
    assert counts["unmatched_actual_transitions_at_sequence_tail"] == 1

    assert result["evaluation"]["realignment_performed"] is False
    assert result["evaluation"]["unexpected_transitions_skipped"] is False

  
    exact_snapshots = [
        {"timestamp": 1000.0, "machine_state": "PROCESSING"},
        {"timestamp": 1010.0, "machine_state": "IDLE"},
        {"timestamp": 1020.0, "machine_state": "SETUP"},
        {"timestamp": 1030.0, "machine_state": "FAULTED"},
        {"timestamp": 1032.0, "machine_state": "REPAIR"},
        {"timestamp": 1037.0, "machine_state": "SETUP"},
        {"timestamp": 1040.0, "machine_state": "PROCESSING"},
        {"timestamp": 1060.0, "machine_state": "IDLE"},
    ]

    exact_result = evaluator.evaluate_state_timeline(
        state_snapshots=exact_snapshots,
        ground_truth_records=records,
    )

    assert exact_result["available"] is True
    assert exact_result["overall"]["mismatch_time"] == 0.0
    assert exact_result["overall"]["mismatch_percent"] == 0.0
    assert exact_result["overall"]["matched_time"] == 200.0

    for state in evaluator.OPERATIONAL_STATES:
        assert (
            exact_result["per_state_mismatch"][state]["mismatch_time"]
            == 0.0
        )

   
    imperfect_snapshots = [
        {"timestamp": 1000.0, "machine_state": "PROCESSING"},
        {"timestamp": 1010.0, "machine_state": "IDLE"},
        {"timestamp": 1020.0, "machine_state": "PROCESSING"},
        {"timestamp": 1030.0, "machine_state": "FAULTED"},
        {"timestamp": 1032.0, "machine_state": "REPAIR"},
        {"timestamp": 1037.0, "machine_state": "SETUP"},
        {"timestamp": 1040.0, "machine_state": "PROCESSING"},
        {"timestamp": 1060.0, "machine_state": "IDLE"},
    ]

    imperfect_result = evaluator.evaluate_state_timeline(
        state_snapshots=imperfect_snapshots,
        ground_truth_records=records,
    )

    assert imperfect_result["available"] is True
    assert imperfect_result["overall"]["mismatch_time"] == 10.0
    assert imperfect_result["overall"]["mismatch_percent"] == 5.0
    assert imperfect_result["overall"]["matched_time"] == 190.0

    setup_metrics = imperfect_result["per_state_mismatch"]["SETUP"]

    assert setup_metrics["actual_time"] == 13.0
    assert setup_metrics["mismatch_time"] == 10.0
    assert abs(setup_metrics["mismatch_percent"] - (10.0 / 13.0 * 100.0)) < 1e-9


    assert set(evaluator.OPERATIONAL_STATES).issubset(
        imperfect_result["per_state_mismatch"].keys()
    )

  
    series = imperfect_result["state_mismatch_time_series"]

    assert series[0]["start_time"] == 1000.0
    assert series[-1]["end_time"] == 1200.0

    assert abs(
        sum(item["duration"] for item in series) - 200.0
    ) < 1e-9

    assert sum(
        item["duration"] for item in series if item["mismatch"]
    ) == 10.0



    timing_metrics = result["transition_timing_metrics"]
    duration_metrics = result["duration_metrics"]

    assert timing_metrics["count"] == 6
    assert timing_metrics["mae"] is not None
    assert timing_metrics["rmse"] is not None
    assert timing_metrics["median_absolute_error"] is not None
    assert timing_metrics["p90_absolute_error"] is not None
    assert timing_metrics["p95_absolute_error"] is not None

    assert duration_metrics["count"] == 6
    assert duration_metrics["median_absolute_error"] is not None

   

    assert len(recorder.get_events_without_job_id()) == 3

    print("[PASS] Actual Event and EventType classes used")
    print("[PASS] GroundTruthRecorder records preserved")
    print("[PASS] Pre-evaluation history retained for repair reconstruction")
    print("[PASS] REPAIR_COMPLETED restores the pre-failure state")
    print("[PASS] First forecast duration uses residual time from t=1000")
    print("[PASS] Full first actual state duration retained")
    print("[PASS] Horizon end t=1200 is exclusive")
    print("[PASS] Strict ordinal comparison preserved")
    print("[PASS] No sequence realignment or transition skipping")
    print("[PASS] Timing and duration errors calculated")
    print("[PASS] Unmatched actual transition tail reported")
    print("[PASS] Exact state timeline produces zero mismatch")
    print("[PASS] Known 10-second mismatch produces 5% overall mismatch")
    print("[PASS] Per-state mismatch denominator uses actual state time")
    print("[PASS] State mismatch time series covers the full horizon")
    print("[PASS] Median, P90 and P95 absolute errors calculated")
    print("[PASS] job_id=None events preserved")

    print("\nSUMMARY")
    print(f"Actual evaluation transitions : {counts['actual_evaluation_transitions']}")
    print(f"Predicted evaluation transitions: {counts['predicted_evaluation_transitions']}")
    print(f"Compared sequence positions  : {counts['compared_sequence_positions']}")
    print(f"State accuracy               : {result['state_metrics']['accuracy_percent']:.2f}%")
    print(f"Transition timing MAE        : {timing_metrics['mae']:.3f}")
    print(f"Transition timing RMSE       : {timing_metrics['rmse']:.3f}")
    print(f"Transition timing median AE  : {timing_metrics['median_absolute_error']:.3f}")
    print(f"Duration MAE                 : {duration_metrics['mae']:.3f}")
    print(f"Duration RMSE                : {duration_metrics['rmse']:.3f}")
    print(
        "Exact timeline mismatch     : "
        f"{exact_result['overall']['mismatch_percent']:.2f}%"
    )
    print(
        "Known mismatch test         : "
        f"{imperfect_result['overall']['mismatch_percent']:.2f}%"
    )

    print("\nALL FIDELITY EVALUATOR TESTS PASSED")


def main() -> int:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        with redirect_stdout(output_file), redirect_stderr(output_file):
            try:
                print("E2E1 FIDELITY EVALUATOR TEST RUN")
                print(f"Project root: {PROJECT_ROOT}")
                run_tests()

            except Exception:
                print("\nFIDELITY EVALUATOR TEST FAILED")
                traceback.print_exc()
                return_code = 1

            else:
                return_code = 0

            print(f"\nExit code: {return_code}")

    return return_code


if __name__ == "__main__":
    sys.exit(main())
