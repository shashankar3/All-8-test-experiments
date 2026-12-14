


from __future__ import annotations

from copy import deepcopy
from math import sqrt
from statistics import mean, median
from typing import Any, Dict, List, Optional, Sequence


class FidelityEvaluator:
   

    STATE_EVENT_MAP = {
        "SETUP_STARTED": "SETUP",
        "JOB_START": "PROCESSING",
        "JOB_COMPLETED": "IDLE",
        "FAILURE_DETECTED": "FAULTED",
        "REPAIR_STARTED": "REPAIR",
    }

    OPERATIONAL_STATES = (
        "IDLE",
        "SETUP",
        "PROCESSING",
        "FAULTED",
        "REPAIR",
    )

    def __init__(
        self,
        evaluation_start: float = 1000.0,
        evaluation_end: float = 1200.0,
        initial_state: str = "IDLE",
    ) -> None:
        if evaluation_start < 0:
            raise ValueError("evaluation_start cannot be negative.")

        if evaluation_end <= evaluation_start:
            raise ValueError(
                "evaluation_end must be greater than evaluation_start."
            )

        if not initial_state:
            raise ValueError(
                "initial_state must be a non-empty state name."
            )

        self.evaluation_start = float(evaluation_start)
        self.evaluation_end = float(evaluation_end)
        self.initial_state = str(initial_state).upper()



    @staticmethod
    def _event_type_name(value: Any) -> str:
        if hasattr(value, "name"):
            return str(value.name).upper()

        if hasattr(value, "value"):
            value = value.value

        return str(value).upper()

    @staticmethod
    def _state_name(value: Any) -> Optional[str]:
        if value is None:
            return None

        if hasattr(value, "name"):
            return str(value.name).upper()

        if hasattr(value, "value"):
            value = value.value

        return str(value).upper()

    @staticmethod
    def _as_float(value: Any, field_name: str) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Prediction field '{field_name}' must be numeric; "
                f"received {value!r}."
            ) from exc

        return result

    @staticmethod
    def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
   
        if not values:
            return None

        ordered = sorted(float(value) for value in values)

        if len(ordered) == 1:
            return ordered[0]

        position = (len(ordered) - 1) * probability
        lower_index = int(position)
        upper_index = min(lower_index + 1, len(ordered) - 1)
        fraction = position - lower_index

        return (
            ordered[lower_index] * (1.0 - fraction)
            + ordered[upper_index] * fraction
        )



    def extract_actual_trajectory(
        self,
        ground_truth_records: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
      

        if ground_truth_records is None:
            raise ValueError("ground_truth_records cannot be None.")

        current_state = self.initial_state
        pre_failure_state: Optional[str] = None

        trajectory: List[Dict[str, Any]] = []
        previous_timestamp: Optional[float] = None

        for record_index, record in enumerate(ground_truth_records):
            if not isinstance(record, dict):
                raise TypeError(
                    "Each ground-truth record must be a dictionary; "
                    f"record {record_index} has type "
                    f"{type(record).__name__}."
                )

            if "timestamp" not in record or "event_type" not in record:
                raise ValueError(
                    f"Ground-truth record {record_index} must contain "
                    "'timestamp' and 'event_type'."
                )

            timestamp = self._as_float(
                record["timestamp"],
                "timestamp",
            )

            if (
                previous_timestamp is not None
                and timestamp < previous_timestamp
            ):
                raise ValueError(
                    "Ground-truth records are not in chronological order. "
                    "Preserve recorder order."
                )

            previous_timestamp = timestamp

            event_name = self._event_type_name(record["event_type"])
            next_state = self.STATE_EVENT_MAP.get(event_name)

            if event_name == "FAILURE_DETECTED":
                pre_failure_state = current_state

            elif event_name == "REPAIR_COMPLETED":
                if pre_failure_state is None:
                    continue

                next_state = pre_failure_state
                pre_failure_state = None

            if next_state is None:
                continue

            previous_state = current_state
            current_state = next_state

            trajectory.append(
                {
                    "sequence_index": len(trajectory) + 1,
                    "previous_state": previous_state,
                    "state": current_state,
                    "transition_time": timestamp,
                    "event_type": event_name,
                    "job_id": deepcopy(record.get("job_id")),
                    "event_id": deepcopy(record.get("event_id")),
                }
            )

        return trajectory

    def _actual_evaluation_transitions(
        self,
        full_actual_trajectory: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
      

        selected = [
            deepcopy(item)
            for item in full_actual_trajectory
            if self.evaluation_start
            <= float(item["transition_time"])
            < self.evaluation_end
        ]

        prior_transitions = [
            item
            for item in full_actual_trajectory
            if float(item["transition_time"]) < self.evaluation_start
        ]

        previous_transition_time = (
            float(prior_transitions[-1]["transition_time"])
            if prior_transitions
            else 0.0
        )

        for index, item in enumerate(selected):
            transition_time = float(item["transition_time"])

            full_duration = transition_time - previous_transition_time

            residual_duration = (
                transition_time - self.evaluation_start
                if index == 0
                else None
            )

            item["actual_full_state_duration"] = full_duration

            item["actual_holding_time"] = (
                residual_duration
                if index == 0
                else full_duration
            )

            item["duration_start_time"] = (
                self.evaluation_start
                if index == 0
                else previous_transition_time
            )

            item["actual_residual_time_from_evaluation_start"] = (
                residual_duration
            )

            item["evaluation_sequence_index"] = index + 1

            previous_transition_time = transition_time

        return selected

   

    def build_actual_state_intervals(
        self,
        full_actual_trajectory: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
  

        cursor = self.evaluation_start
        current_state = self.initial_state

        intervals: List[Dict[str, Any]] = []

        for transition in full_actual_trajectory:
            timestamp = float(transition["transition_time"])
            next_state = self._state_name(transition["state"])

            if timestamp <= self.evaluation_start:
                current_state = next_state
                continue

            if timestamp >= self.evaluation_end:
                break

            if timestamp > cursor:
                intervals.append(
                    {
                        "start_time": cursor,
                        "end_time": timestamp,
                        "state": current_state,
                    }
                )

            current_state = next_state
            cursor = timestamp

        if cursor < self.evaluation_end:
            intervals.append(
                {
                    "start_time": cursor,
                    "end_time": self.evaluation_end,
                    "state": current_state,
                }
            )

        return intervals



    def build_state_intervals_from_snapshots(
        self,
        state_snapshots: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        

        if state_snapshots is None:
            raise ValueError("state_snapshots cannot be None.")

        normalised = []

        previous_timestamp: Optional[float] = None

        for index, snapshot in enumerate(state_snapshots):
            if not isinstance(snapshot, dict):
                raise TypeError(
                    f"State snapshot {index} must be a dictionary."
                )

            if "timestamp" not in snapshot:
                raise ValueError(
                    f"State snapshot {index} is missing timestamp."
                )

            state_value = snapshot.get(
                "machine_state",
                snapshot.get("state"),
            )

            state = self._state_name(state_value)

            if state is None:
                raise ValueError(
                    f"State snapshot {index} has no valid state."
                )

            timestamp = self._as_float(
                snapshot["timestamp"],
                "snapshot timestamp",
            )

            if (
                previous_timestamp is not None
                and timestamp < previous_timestamp
            ):
                raise ValueError(
                    "State snapshots are not in chronological order."
                )

            previous_timestamp = timestamp

            if normalised and timestamp == normalised[-1]["timestamp"]:
                normalised[-1] = {
                    "timestamp": timestamp,
                    "state": state,
                }
            else:
                normalised.append(
                    {
                        "timestamp": timestamp,
                        "state": state,
                    }
                )

        if not normalised:
            return []


        current_state = None

        for snapshot in normalised:
            if snapshot["timestamp"] <= self.evaluation_start:
                current_state = snapshot["state"]
            else:
                break

        if current_state is None:
            return []

        cursor = self.evaluation_start
        intervals: List[Dict[str, Any]] = []

        for snapshot in normalised:
            timestamp = snapshot["timestamp"]

            if timestamp <= self.evaluation_start:
                continue

            if timestamp >= self.evaluation_end:
                break

            if timestamp > cursor:
                intervals.append(
                    {
                        "start_time": cursor,
                        "end_time": timestamp,
                        "state": current_state,
                    }
                )

            current_state = snapshot["state"]
            cursor = timestamp

        if cursor < self.evaluation_end:
            intervals.append(
                {
                    "start_time": cursor,
                    "end_time": self.evaluation_end,
                    "state": current_state,
                }
            )

        return intervals

    def build_static_state_snapshots(
        self,
        predictions: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
   

        if predictions is None:
            raise ValueError("predictions cannot be None.")

        if not predictions:
            return []

        first_prediction = predictions[0]

        if "current_state" not in first_prediction:
            raise ValueError(
                "The first static prediction must contain current_state."
            )

        snapshots = [
            {
                "timestamp": self.evaluation_start,
                "machine_state": first_prediction["current_state"],
                "source": "STATIC_FORECAST_ORIGIN",
            }
        ]

        predicted_transitions = self._predicted_evaluation_transitions(
            predictions
        )

        for item in predicted_transitions:
            snapshots.append(
                {
                    "timestamp": item["predicted_transition_time"],
                    "machine_state": item["next_state"],
                    "source": "STATIC_PREDICTED_TRANSITION",
                }
            )

        return snapshots


    def evaluate_state_timeline(
        self,
        state_snapshots: Sequence[Dict[str, Any]],
        ground_truth_records: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
       

        full_actual = self.extract_actual_trajectory(
            ground_truth_records
        )

        actual_intervals = self.build_actual_state_intervals(
            full_actual
        )

        predicted_intervals = self.build_state_intervals_from_snapshots(
            state_snapshots
        )

        if not predicted_intervals:
            return {
                "available": False,
                "reason": (
                    "No valid Digital Twin state snapshot exists at or "
                    "before the evaluation boundary."
                ),
                "evaluation_start": self.evaluation_start,
                "evaluation_end": self.evaluation_end,
                "total_evaluation_time": (
                    self.evaluation_end - self.evaluation_start
                ),
                "actual_state_intervals": actual_intervals,
                "predicted_state_intervals": [],
                "state_mismatch_time_series": [],
                "per_state_mismatch": {},
                "overall": {
                    "mismatch_time": None,
                    "mismatch_percent": None,
                    "matched_time": None,
                    "matched_percent": None,
                },
            }

      
        boundaries = {self.evaluation_start, self.evaluation_end}

        for interval in actual_intervals + predicted_intervals:
            boundaries.add(float(interval["start_time"]))
            boundaries.add(float(interval["end_time"]))

        ordered_boundaries = sorted(boundaries)

        mismatch_series: List[Dict[str, Any]] = []

        actual_time_by_state = {
            state: 0.0 for state in self.OPERATIONAL_STATES
        }

        mismatch_time_by_state = {
            state: 0.0 for state in self.OPERATIONAL_STATES
        }

        total_mismatch_time = 0.0
        total_matched_time = 0.0

        actual_index = 0
        predicted_index = 0

        for index in range(len(ordered_boundaries) - 1):
            start = ordered_boundaries[index]
            end = ordered_boundaries[index + 1]

            duration = end - start

            if duration <= 0:
                continue

            while (
                actual_index < len(actual_intervals)
                and actual_intervals[actual_index]["end_time"] <= start
            ):
                actual_index += 1

            while (
                predicted_index < len(predicted_intervals)
                and predicted_intervals[predicted_index]["end_time"] <= start
            ):
                predicted_index += 1

            if (
                actual_index >= len(actual_intervals)
                or predicted_index >= len(predicted_intervals)
            ):
                break

            actual_interval = actual_intervals[actual_index]
            predicted_interval = predicted_intervals[predicted_index]

            actual_state = actual_interval["state"]
            predicted_state = predicted_interval["state"]

            mismatch = actual_state != predicted_state

            if actual_state not in actual_time_by_state:
                actual_time_by_state[actual_state] = 0.0
                mismatch_time_by_state[actual_state] = 0.0

            actual_time_by_state[actual_state] += duration

            if mismatch:
                total_mismatch_time += duration
                mismatch_time_by_state[actual_state] += duration
            else:
                total_matched_time += duration

            mismatch_series.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "duration": duration,
                    "actual_state": actual_state,
                    "predicted_state": predicted_state,
                    "mismatch": mismatch,
                }
            )

        evaluation_duration = (
            self.evaluation_end - self.evaluation_start
        )

        per_state = {}

        for state in self.OPERATIONAL_STATES:
            actual_time = actual_time_by_state.get(state, 0.0)
            mismatch_time = mismatch_time_by_state.get(state, 0.0)

            per_state[state] = {
                "actual_time": actual_time,
                "mismatch_time": mismatch_time,
                "mismatch_percent": (
                    mismatch_time / actual_time * 100.0
                    if actual_time > 0
                    else None
                ),
            }

        for state, actual_time in actual_time_by_state.items():
            if state in per_state:
                continue

            mismatch_time = mismatch_time_by_state.get(state, 0.0)

            per_state[state] = {
                "actual_time": actual_time,
                "mismatch_time": mismatch_time,
                "mismatch_percent": (
                    mismatch_time / actual_time * 100.0
                    if actual_time > 0
                    else None
                ),
            }

        return {
            "available": True,
            "evaluation_start": self.evaluation_start,
            "evaluation_end": self.evaluation_end,
            "total_evaluation_time": evaluation_duration,
            "overall": {
                "mismatch_time": total_mismatch_time,
                "mismatch_percent": (
                    total_mismatch_time / evaluation_duration * 100.0
                ),
                "matched_time": total_matched_time,
                "matched_percent": (
                    total_matched_time / evaluation_duration * 100.0
                ),
            },
            "per_state_mismatch": per_state,
            "state_mismatch_time_series": mismatch_series,
            "actual_state_intervals": actual_intervals,
            "predicted_state_intervals": predicted_intervals,
        }

  

    def _predicted_evaluation_transitions(
        self,
        predictions: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
     

        if predictions is None:
            raise ValueError("predictions cannot be None.")

        selected = []
        previous_prediction_time: Optional[float] = None

        for prediction_index, prediction in enumerate(predictions):
            if not isinstance(prediction, dict):
                raise TypeError(
                    f"Prediction {prediction_index} must be a dictionary."
                )

            required = (
                "current_state",
                "next_state",
                "holding_time",
                "transition_time",
            )

            missing = [
                key for key in required if key not in prediction
            ]

            if missing:
                raise ValueError(
                    f"Prediction {prediction_index} is missing: "
                    f"{', '.join(missing)}."
                )

            current_state = self._state_name(
                prediction["current_state"]
            )

            next_state = self._state_name(
                prediction["next_state"]
            )

            holding_time = self._as_float(
                prediction["holding_time"],
                "holding_time",
            )

            transition_time = self._as_float(
                prediction["transition_time"],
                "transition_time",
            )

            if holding_time < 0:
                raise ValueError(
                    f"Prediction {prediction_index} has negative holding_time."
                )

            if (
                previous_prediction_time is not None
                and transition_time < previous_prediction_time
            ):
                raise ValueError(
                    "Static predictions are not in chronological order. "
                    "The evaluator will not reorder the trajectory."
                )

            previous_prediction_time = transition_time

            if (
                self.evaluation_start
                <= transition_time
                < self.evaluation_end
            ):
                selected.append(
                    {
                        "prediction_sequence_index": len(selected) + 1,
                        "source_prediction_index": prediction_index,
                        "current_state": current_state,
                        "next_state": next_state,
                        "predicted_holding_time": holding_time,
                        "predicted_transition_time": transition_time,
                        "worker_id": deepcopy(
                            prediction.get("worker_id")
                        ),
                    }
                )

        return selected



    @staticmethod
    def _error_metrics(
        errors: Sequence[float],
    ) -> Dict[str, Optional[float]]:
        if not errors:
            return {
                "count": 0,
                "mae": None,
                "rmse": None,
                "mean_error": None,
                "mean_signed_error": None,
                "median_absolute_error": None,
                "p90_absolute_error": None,
                "p95_absolute_error": None,
            }

        absolute_errors = [abs(value) for value in errors]

        return {
            "count": len(errors),
            "mae": mean(absolute_errors),
            "rmse": sqrt(
                mean(value * value for value in errors)
            ),
            "mean_error": mean(errors),
            "mean_signed_error": mean(errors),
            "median_absolute_error": median(absolute_errors),
            "p90_absolute_error": FidelityEvaluator._quantile(
                absolute_errors,
                0.90,
            ),
            "p95_absolute_error": FidelityEvaluator._quantile(
                absolute_errors,
                0.95,
            ),
        }


    def evaluate_static_predictions(
        self,
        predictions: Sequence[Dict[str, Any]],
        ground_truth_records: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
     

        full_actual = self.extract_actual_trajectory(
            ground_truth_records
        )

        actual = self._actual_evaluation_transitions(full_actual)

        predicted = self._predicted_evaluation_transitions(
            predictions
        )

        compared_count = min(len(predicted), len(actual))

        comparisons = []

        state_correct_count = 0
        timing_errors = []
        duration_errors = []

        for index in range(compared_count):
            predicted_item = predicted[index]
            actual_item = actual[index]

            state_correct = (
                predicted_item["next_state"] == actual_item["state"]
            )

            if state_correct:
                state_correct_count += 1

            timing_error = (
                actual_item["transition_time"]
                - predicted_item["predicted_transition_time"]
            )

            duration_error = (
                actual_item["actual_holding_time"]
                - predicted_item["predicted_holding_time"]
            )

            timing_errors.append(timing_error)
            duration_errors.append(duration_error)

            comparisons.append(
                {
                    "sequence_index": index + 1,
                    "predicted_current_state": (
                        predicted_item["current_state"]
                    ),
                    "predicted_next_state": (
                        predicted_item["next_state"]
                    ),
                    "actual_previous_state": (
                        actual_item["previous_state"]
                    ),
                    "actual_state": actual_item["state"],
                    "state_correct": state_correct,
                    "predicted_transition_time": (
                        predicted_item["predicted_transition_time"]
                    ),
                    "actual_transition_time": (
                        actual_item["transition_time"]
                    ),
                    "transition_time_error": timing_error,
                    "absolute_transition_time_error": abs(timing_error),
                    "predicted_holding_time": (
                        predicted_item["predicted_holding_time"]
                    ),
                    "actual_holding_time": (
                        actual_item["actual_holding_time"]
                    ),
                    "actual_full_state_duration": (
                        actual_item["actual_full_state_duration"]
                    ),
                    "actual_residual_time_from_evaluation_start": (
                        actual_item[
                            "actual_residual_time_from_evaluation_start"
                        ]
                    ),
                    "duration_error": duration_error,
                    "absolute_duration_error": abs(duration_error),
                    "predicted_worker_id": predicted_item["worker_id"],
                    "actual_event_type": actual_item["event_type"],
                    "actual_job_id": deepcopy(actual_item["job_id"]),
                    "actual_event_id": deepcopy(actual_item["event_id"]),
                }
            )

        unmatched_predictions = [
            deepcopy(item)
            for item in predicted[compared_count:]
        ]

        unmatched_actual = [
            deepcopy(item)
            for item in actual[compared_count:]
        ]

        state_accuracy = (
            state_correct_count / compared_count
            if compared_count
            else None
        )

        prediction_count = len(predicted)
        actual_count = len(actual)

        prediction_coverage = (
            compared_count / prediction_count
            if prediction_count
            else None
        )

        actual_coverage = (
            compared_count / actual_count
            if actual_count
            else None
        )

       
        static_snapshots = self.build_static_state_snapshots(
            predictions
        )

        time_weighted_state = self.evaluate_state_timeline(
            state_snapshots=static_snapshots,
            ground_truth_records=ground_truth_records,
        )

        return {
            "evaluation": {
                "method": "strict_chronological_ordinal_comparison",
                "evaluation_start": self.evaluation_start,
                "evaluation_end": self.evaluation_end,
                "interval_convention": "start <= time < end",
                "initial_state_assumption": self.initial_state,
                "realignment_performed": False,
                "unexpected_transitions_skipped": False,
            },
            "counts": {
                "full_actual_state_transitions": len(full_actual),
                "actual_evaluation_transitions": actual_count,
                "predicted_evaluation_transitions": prediction_count,
                "compared_sequence_positions": compared_count,
                "correct_state_predictions": state_correct_count,
                "incorrect_state_predictions": (
                    compared_count - state_correct_count
                ),
                "unmatched_predictions_at_sequence_tail": len(
                    unmatched_predictions
                ),
                "unmatched_actual_transitions_at_sequence_tail": len(
                    unmatched_actual
                ),
            },
            "state_metrics": {
                "accuracy": state_accuracy,
                "accuracy_percent": (
                    state_accuracy * 100.0
                    if state_accuracy is not None
                    else None
                ),
            },
            "time_weighted_state_metrics": time_weighted_state,
            "transition_timing_metrics": self._error_metrics(
                timing_errors
            ),
            "duration_metrics": self._error_metrics(
                duration_errors
            ),
            "coverage": {
                "prediction_sequence_coverage": prediction_coverage,
                "actual_transition_sequence_coverage": actual_coverage,
                "note": (
                    "Coverage describes how many ordinal positions could "
                    "be compared. It does not imply semantic state alignment."
                ),
            },
            "comparisons": comparisons,
            "unmatched_predictions": unmatched_predictions,
            "unmatched_actual_transitions": unmatched_actual,
            "actual_evaluation_trajectory": actual,
            "predicted_evaluation_trajectory": predicted,
        }


def evaluate_static_predictions(
    predictions: Sequence[Dict[str, Any]],
    ground_truth_records: Sequence[Dict[str, Any]],
    evaluation_start: float = 1000.0,
    evaluation_end: float = 1200.0,
    initial_state: str = "IDLE",
) -> Dict[str, Any]:
  

    evaluator = FidelityEvaluator(
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        initial_state=initial_state,
    )

    return evaluator.evaluate_static_predictions(
        predictions=predictions,
        ground_truth_records=ground_truth_records,
    )
