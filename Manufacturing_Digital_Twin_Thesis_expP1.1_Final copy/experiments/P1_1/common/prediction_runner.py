


from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Optional

from experiments.P1_1.common.prediction_evaluator import (
    P1PredictionEvaluator,
)




@dataclass
class PredictionRunResult:

    metadata: dict[str, Any] = field(default_factory=dict)

    training_event_count: int = 0
    training_transition_count: int = 0

    evaluation_event_count: int = 0
    evaluation_transition_count: int = 0

    prediction_records: list[dict[str, Any]] = field(
        default_factory=list
    )

    prediction_failures: list[dict[str, Any]] = field(
        default_factory=list
    )

    evaluation_records: list[dict[str, Any]] = field(
        default_factory=list
    )

    summary: dict[str, Any] = field(default_factory=dict)




class PredictionRunner:

    VALID_APPROACHES = {
        "rolling",
        "open_loop",
    }

    VALID_MARKOV_STRATEGIES = {
        "most_probable_state",
        "probabilistic_sampling",
    }

    VALID_DURATION_STRATEGIES = {
        "sampling",
        "survival_hazard",
    }

    VALID_BEHAVIOUR_STRATEGIES = {
        "global",
        "worker_conditioned",
    }

    TRANSITION_EVENT_NAMES = {
        "JOB_START",
        "SETUP_STARTED",
        "JOB_COMPLETED",
        "FAILURE_DETECTED",
        "REPAIR_STARTED",
        "REPAIR_COMPLETED",
    }

    def __init__(
        self,
        digital_twin,
        *,
        prediction_approach: str = "rolling",
        evaluation_transitions: int = 100,
        markov_strategy: str = "most_probable_state",
        duration_strategy: str = "sampling",
        behaviour_strategy: str = "global",
        horizons=(2.0, 5.0, 10.0),
        interval_coverage: float = 0.90,
        metadata: Optional[dict] = None,
    ):

        self.digital_twin = digital_twin

        self.prediction_approach = prediction_approach
        self.evaluation_transitions = int(
            evaluation_transitions
        )

        self.strategy = {
            "markov_strategy": markov_strategy,
            "duration_strategy": duration_strategy,
            "behaviour_strategy": behaviour_strategy,
            "horizons": tuple(
                float(value) for value in horizons
            ),
            "interval_coverage": float(interval_coverage),
        }

        self.metadata = dict(metadata or {})

        self.evaluator = P1PredictionEvaluator()

        self.prediction_records = []
        self.prediction_failures = []

        self.prediction_number = 0

        self._validate_configuration()



    def _validate_configuration(self):

        if self.prediction_approach not in self.VALID_APPROACHES:
            raise ValueError(
                f"Invalid prediction approach: "
                f"{self.prediction_approach}"
            )

        if self.evaluation_transitions < 1:
            raise ValueError(
                "evaluation_transitions must be at least 1."
            )

        if (
            self.strategy["markov_strategy"]
            not in self.VALID_MARKOV_STRATEGIES
        ):
            raise ValueError("Invalid Markov strategy.")

        if (
            self.strategy["duration_strategy"]
            not in self.VALID_DURATION_STRATEGIES
        ):
            raise ValueError("Invalid duration strategy.")

        if (
            self.strategy["behaviour_strategy"]
            not in self.VALID_BEHAVIOUR_STRATEGIES
        ):
            raise ValueError("Invalid behaviour strategy.")

        if not (
            0.0 < self.strategy["interval_coverage"] < 1.0
        ):
            raise ValueError(
                "interval_coverage must be between 0 and 1."
            )

        horizons = self.strategy["horizons"]

        if (
            not horizons
            or any(
                not math.isfinite(value) or value <= 0
                for value in horizons
            )
        ):
            raise ValueError(
                "All forecast horizons must be finite and positive."
            )

    

    @staticmethod
    def _event_name(event) -> str:

        event_type = getattr(
            event,
            "event_type",
            None,
        )

        return getattr(
            event_type,
            "name",
            str(event_type),
        )

    @classmethod
    def _is_transition_event(cls, event) -> bool:

        return (
            cls._event_name(event)
            in cls.TRANSITION_EVENT_NAMES
        )

    @staticmethod
    def _event_timestamp(event) -> float:

        timestamp = float(event.timestamp)

        if not math.isfinite(timestamp):
            raise ValueError(
                "System A event contains a non-finite timestamp."
            )

        return timestamp

    @staticmethod
    def _state_name(value):

        if value is None:
            return None

        return getattr(
            value,
            "name",
            str(value),
        )

    @staticmethod
    def _event_worker_id(event):

        worker_id = getattr(
            event,
            "worker_id",
            None,
        )

        if worker_id is None:

            metadata = (
                getattr(event, "metadata", None)
                or {}
            )

            worker_id = metadata.get("worker_id")

        return (
            None
            if worker_id is None
            else str(worker_id)
        )

    @classmethod
    def _sort_events(cls, events):



        return sorted(
            list(events),
            key=cls._event_timestamp,
        )



    def _new_prediction_id(self):

        self.prediction_number += 1

        replication = self.metadata.get(
            "replication",
            0,
        )

        training = self.metadata.get(
            "training_observations",
            0,
        )

        return (
            f"rep_{replication}"
            f"_train_{training}"
            f"_{self.prediction_approach}"
            f"_pred_{self.prediction_number:04d}"
        )

  

    def _get_prediction_diagnostics(self):
     
        engine = getattr(self.digital_twin, "prediction_engine", None)
        if engine is None:
            return {}
        getter = getattr(engine, "get_last_prediction_diagnostics", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                pass
        value = getattr(engine, "last_prediction_diagnostics", {})
        return dict(value) if isinstance(value, dict) else {}

    def _register_prediction(
        self,
        prediction: Optional[dict],
        *,
        prediction_origin_time: float,
    ) -> Optional[str]:

        if not prediction:

            self.prediction_failures.append({
                **self.metadata,
                "prediction_approach": (
                    self.prediction_approach
                ),
                "failure_number": (
                    len(self.prediction_failures) + 1
                ),
                "reason": (
                    self._get_prediction_diagnostics().get(
                        "stop_reason",
                        "prediction_engine_returned_no_prediction",
                    )
                ),
                "current_state": self._state_name(
                    getattr(
                        self.digital_twin.operational_state,
                        "machine_state",
                        None,
                    )
                ),
                "diagnostic_stop_state": self._get_prediction_diagnostics().get(
                    "stop_state"
                ),
                "diagnostic_details": self._get_prediction_diagnostics().get(
                    "details"
                ),
                "attempted_steps": self._get_prediction_diagnostics().get(
                    "attempted_steps"
                ),
                "generated_steps": self._get_prediction_diagnostics().get(
                    "generated_steps"
                ),
            })

            return None

        prediction_id = self._new_prediction_id()

        origin_time = float(
            prediction_origin_time
        )

        if not math.isfinite(origin_time):
            raise ValueError(
                "Prediction origin time is not finite."
            )

        predicted_transition_time = prediction.get(
            "transition_time"
        )

        predicted_holding_time = prediction.get(
            "holding_time"
        )

        if predicted_transition_time is not None:

            predicted_transition_time = float(
                predicted_transition_time
            )

            if not math.isfinite(predicted_transition_time):
                raise ValueError(
                    "Predicted transition time is not finite."
                )

        if predicted_holding_time is not None:

            predicted_holding_time = float(
                predicted_holding_time
            )

            if (
                not math.isfinite(predicted_holding_time)
                or predicted_holding_time < 0
            ):
                raise ValueError(
                    "Predicted holding time must be finite "
                    "and non-negative."
                )

        if (
            predicted_transition_time is not None
            and predicted_transition_time < origin_time - 1e-9
        ):
            raise ValueError(
                "Predicted transition time precedes its "
                "prediction origin."
            )

        operational_state = (
            self.digital_twin.operational_state
        )

        current_state = self._state_name(
            prediction.get(
                "current_state",
                operational_state.machine_state,
            )
        )

        next_state = self._state_name(
            prediction.get("next_state")
        )

        forecast = prediction.get(
            "duration_forecast"
        )

        forecast = (
            dict(forecast)
            if isinstance(forecast, dict)
            else {}
        )

        worker_id = prediction.get(
            "worker_id",
            operational_state.current_worker_id,
        )

        worker_conditioned = bool(
            forecast.get(
                "worker_conditioned",
                False,
            )
        )

        record = {
            **self.metadata,
            **self.strategy,

            "prediction_id": prediction_id,

            "prediction_approach": (
                self.prediction_approach
            ),

            "prediction_index": (
                self.prediction_number
            ),

            "prediction_time": origin_time,

            "current_state": current_state,

            "predicted_state": next_state,

            "predicted_holding_time": (
                predicted_holding_time
            ),

            "predicted_transition_time": (
                predicted_transition_time
            ),

            "worker_id": (
                None
                if worker_id is None
                else str(worker_id)
            ),

            "duration_forecast": forecast,

            "prediction": dict(prediction),

            "actual_next_state": None,

            "actual_transition_time": None,

            "actual_holding_time": None,

            "state_correct": None,

            "timing_error": None,

            "timing_eligible": False,

            "evaluation_completed": False,
        }

        self.prediction_records.append(record)

   

        self.evaluator.register_prediction(
            prediction_id=prediction_id,

            replication_id=int(
                self.metadata.get("replication", 0)
            ),

            random_seed=int(
                self.metadata.get("system_a_seed", 0)
            ),

            scenario_name=str(
                self.metadata.get("scenario", "")
            ),

            prediction_index=self.prediction_number,

            current_state=current_state,

            predicted_next_state=next_state,

            predicted_transition_time=(
                predicted_transition_time
            ),

            predicted_holding_time=(
                predicted_holding_time
            ),

            markov_strategy=(
                self.strategy["markov_strategy"]
            ),

            duration_strategy=(
                self.strategy["duration_strategy"]
            ),

            behavioural_model=forecast.get(
                "behaviour_model_source"
            ),

            training_observations=int(
                self.metadata.get(
                    "training_observations",
                    0,
                )
            ),

            worker_id=record["worker_id"],

            worker_conditioned=worker_conditioned,

            global_fallback_used=(
                forecast.get("behaviour_model_source")
                == "global_fallback"
            ),

            distribution_name=forecast.get(
                "distribution_name"
            ),

            distribution_parameters=forecast.get(
                "distribution_parameters"
            ),

            elapsed_time=prediction.get(
                "elapsed_time"
            ),

            extra_metadata={
                "scenario_level": (
                    self.metadata.get("scenario_level")
                ),

                "prediction_time": origin_time,

                "prediction_approach": (
                    self.prediction_approach
                ),

                "evaluation_horizon": (
                    self.evaluation_transitions
                ),
            },
        )

        return prediction_id

 

    def _generate_rolling_prediction(self):

        prediction = (
            self.digital_twin.predict_next_transition()
        )

        origin_time = float(
            self.digital_twin.operational_state.simulation_time
        )

        return self._register_prediction(
            prediction,
            prediction_origin_time=origin_time,
        )



    def _generate_open_loop_forecast(self):

        engine = (
            self.digital_twin.prediction_engine
        )

        operational_state = (
            self.digital_twin.operational_state
        )

        behaviour_model = (
            self.digital_twin.get_behaviour_model()
        )

        initial_origin = float(
            operational_state.simulation_time
        )

        trajectory = engine.predict(
            operational_state=operational_state,
            behaviour_model=behaviour_model,
            prediction_steps=self.evaluation_transitions,
            **self.strategy,
        )

        if not trajectory:

            diagnostics = engine.get_last_prediction_diagnostics()
            self.prediction_failures.append({
                **self.metadata,
                "prediction_approach": "open_loop",
                "reason": diagnostics.get(
                    "stop_reason", "open_loop_forecast_empty"
                ),
                "current_state": self._state_name(
                    operational_state.machine_state
                ),
                "diagnostic_stop_state": diagnostics.get("stop_state"),
                "diagnostic_details": diagnostics.get("details"),
                "attempted_steps": diagnostics.get("attempted_steps"),
                "generated_steps": diagnostics.get("generated_steps"),
                "diagnostics": diagnostics,
            })

            return [
                None
                for _ in range(self.evaluation_transitions)
            ]



        prediction_slots = []

        previous_predicted_time = initial_origin

        for step_index in range(
            self.evaluation_transitions
        ):

            if step_index >= len(trajectory):

                self.prediction_failures.append({
                    **self.metadata,
                    "prediction_approach": "open_loop",
                    "reason": engine.get_last_prediction_diagnostics().get(
                        "stop_reason",
                        "open_loop_forecast_shorter_than_requested",
                    ),
                    "diagnostic_stop_state": engine.get_last_prediction_diagnostics().get(
                        "stop_state"
                    ),
                    "diagnostic_details": engine.get_last_prediction_diagnostics().get(
                        "details"
                    ),
                    "forecast_step": step_index + 1,
                    "requested_steps": (
                        self.evaluation_transitions
                    ),
                    "generated_steps": len(trajectory),
                })

                prediction_slots.append(None)
                continue

            prediction = trajectory[step_index]

            prediction_id = self._register_prediction(
                prediction,
                prediction_origin_time=previous_predicted_time,
            )

            prediction_slots.append(prediction_id)

            if prediction_id is None:
          
                continue

            next_predicted_time = prediction.get(
                "transition_time"
            )

            if next_predicted_time is None:

                self.prediction_failures.append({
                    **self.metadata,
                    "prediction_approach": "open_loop",
                    "reason": (
                        "forecast_step_missing_transition_time"
                    ),
                    "forecast_step": step_index + 1,
                })

                previous_predicted_time = (
                    previous_predicted_time
                )

            else:

                next_predicted_time = float(
                    next_predicted_time
                )

                if (
                    not math.isfinite(next_predicted_time)
                    or next_predicted_time
                    < previous_predicted_time - 1e-9
                ):
                    raise ValueError(
                        "Open-loop forecast contains an "
                        "invalid transition-time sequence."
                    )

                previous_predicted_time = (
                    next_predicted_time
                )

        return prediction_slots

  

    def _complete_prediction(
        self,
        prediction_id: str,
        event,
        actual_next_state: Optional[str],
        actual_state_entry_time: float,
    ):

        record = next(
            (
                item
                for item in self.prediction_records
                if item["prediction_id"] == prediction_id
            ),
            None,
        )

        if record is None:
            raise KeyError(
                f"Prediction record not found: {prediction_id}"
            )

        actual_time = self._event_timestamp(event)

 

        actual_holding_time = (
            actual_time - float(actual_state_entry_time)
        )

        if not math.isfinite(actual_holding_time):
            raise ValueError(
                "Actual holding time is not finite."
            )

        if actual_holding_time < -1e-9:
            raise ValueError(
                "Actual event timestamp precedes the current "
                "state-entry time. "
                f"Event time={actual_time}; "
                f"state-entry time={actual_state_entry_time}."
            )

   
        actual_holding_time = max(
            0.0,
            actual_holding_time,
        )

        forecast = (
            record.get("duration_forecast")
            or {}
        )

        completed = self.evaluator.complete_prediction(
            prediction_id=prediction_id,

            actual_next_state=actual_next_state,

            actual_transition_time=actual_time,

            actual_holding_time=actual_holding_time,

            survival_forecast=forecast or None,

            actual_worker_id=self._event_worker_id(event),
        )

        record["actual_next_state"] = actual_next_state

        record["actual_transition_time"] = actual_time

        record["actual_holding_time"] = (
            actual_holding_time
        )

        record["state_correct"] = completed.get(
            "state_correct"
        )

        record["timing_error"] = completed.get(
            "timing_error"
        )

        record["timing_eligible"] = completed.get(
            "timing_eligible"
        )

        record["unconditional_timing_error"] = completed.get(
            "unconditional_timing_error"
        )
        record["unconditional_absolute_timing_error"] = completed.get(
            "unconditional_absolute_timing_error"
        )
        record["unconditional_squared_timing_error"] = completed.get(
            "unconditional_squared_timing_error"
        )
        record["unconditional_timing_eligible"] = completed.get(
            "unconditional_timing_eligible"
        )

        record["evaluation_completed"] = True

        return completed

    # =====================================================
    # TRAINING
    # =====================================================

    def _train(self, training_events: list):

        self.digital_twin.start_training()

        for event in training_events:
            self.digital_twin.receive(event)

        # Freeze the learned behavioural and transition models.
        self.digital_twin.start_frozen_validation()


        self.digital_twin.configure_p1_prediction(
            markov_strategy=(
                self.strategy["markov_strategy"]
            ),

            duration_strategy=(
                self.strategy["duration_strategy"]
            ),

            behaviour_strategy=(
                self.strategy["behaviour_strategy"]
            ),

            horizons=self.strategy["horizons"],

            interval_coverage=(
                self.strategy["interval_coverage"]
            ),
        )

   

        receiver = self.digital_twin.event_receiver

        receiver.disable_rolling_prediction()

        receiver.set_prediction_callback(None)

    # =====================================================
    # ROLLING EVALUATION
    # =====================================================

    def _run_rolling(self, evaluation_events: list):

        pending_prediction_id = (
            self._generate_rolling_prediction()
        )

        actual_state_entry_time = float(
            self.digital_twin.operational_state.state_entry_time
        )

        unmatched_transitions = 0

        for event in evaluation_events:

            result = self.digital_twin.receive(event)

            if not (
                isinstance(result, dict)
                and result.get("actual_state_transition")
            ):
                continue

            actual_state = result.get("new_state")

            if pending_prediction_id is not None:

                self._complete_prediction(
                    prediction_id=pending_prediction_id,
                    event=event,
                    actual_next_state=actual_state,
                    actual_state_entry_time=(
                        actual_state_entry_time
                    ),
                )

            else:

                unmatched_transitions += 1

                self.prediction_failures.append({
                    **self.metadata,
                    "prediction_approach": "rolling",
                    "reason": (
                        "actual_transition_without_prediction"
                    ),
                    "actual_transition_number": (
                        unmatched_transitions
                    ),
                    "actual_transition_time": (
                        self._event_timestamp(event)
                    ),
                })

      

            actual_state_entry_time = (
                self._event_timestamp(event)
            )

            pending_prediction_id = (
                self._generate_rolling_prediction()
            )

    # =====================================================
    # OPEN-LOOP EVALUATION
    # =====================================================

    def _run_open_loop(self, evaluation_events: list):




        prediction_slots = (
            self._generate_open_loop_forecast()
        )

        prediction_index = 0

        actual_state_entry_time = float(
            self.digital_twin.operational_state.state_entry_time
        )

        unmatched_transitions = 0

        for event in evaluation_events:

            result = self.digital_twin.receive(event)

            if not (
                isinstance(result, dict)
                and result.get("actual_state_transition")
            ):
                continue

            actual_state = result.get("new_state")

            if prediction_index >= len(prediction_slots):

                unmatched_transitions += 1

                self.prediction_failures.append({
                    **self.metadata,
                    "prediction_approach": "open_loop",
                    "reason": (
                        "actual_transition_without_prediction_slot"
                    ),
                    "actual_transition_number": (
                        prediction_index + 1
                    ),
                })

            else:

                prediction_id = prediction_slots[
                    prediction_index
                ]

                if prediction_id is None:

                    unmatched_transitions += 1

                    self.prediction_failures.append({
                        **self.metadata,
                        "prediction_approach": "open_loop",
                        "reason": (
                            "actual_transition_corresponds_to_"
                            "failed_prediction"
                        ),
                        "actual_transition_number": (
                            prediction_index + 1
                        ),
                    })

                else:

                    self._complete_prediction(
                        prediction_id=prediction_id,
                        event=event,
                        actual_next_state=actual_state,
                        actual_state_entry_time=(
                            actual_state_entry_time
                        ),
                    )

            actual_state_entry_time = (
                self._event_timestamp(event)
            )

            prediction_index += 1

        if prediction_index < len(prediction_slots):

            self.prediction_failures.append({
                **self.metadata,
                "prediction_approach": "open_loop",
                "reason": (
                    "unused_open_loop_prediction_slots"
                ),
                "unused_prediction_count": (
                    len(prediction_slots) - prediction_index
                ),
            })

    # =====================================================
    # SUMMARY METRICS
    # =====================================================

    @staticmethod
    def _mean(values):

        return (
            sum(values) / len(values)
            if values
            else None
        )

    @classmethod
    def _summarise(
        cls,
        records,
        pending_count=0,
        expected_transitions=None,
        terminal_pending_count=0,
    ):
      
        completed_count = len(records)
        pending_count = int(pending_count)
        terminal_pending_count = min(
            pending_count,
            max(0, int(terminal_pending_count)),
        )
        expected_transitions = (
            int(expected_transitions)
            if expected_transitions is not None
            else completed_count
        )

        state_results = [
            float(row["state_correct"])
            for row in records
            if row.get("state_correct") is not None
        ]

        conditional_timing_errors = [
            float(row["timing_error"])
            for row in records
            if (
                row.get("timing_eligible") is True
                and row.get("timing_error") is not None
                and math.isfinite(float(row["timing_error"]))
            )
        ]

    
        unconditional_timing_errors = [
            float(row["unconditional_timing_error"])
            for row in records
            if (
                row.get("unconditional_timing_eligible") is True
                and row.get("unconditional_timing_error") is not None
                and math.isfinite(
                    float(row["unconditional_timing_error"])
                )
            )
        ]

        def timing_summary(errors):
            absolute_errors = [abs(value) for value in errors]
            if absolute_errors:
                sorted_absolute = sorted(absolute_errors)
                middle = len(sorted_absolute) // 2
                if len(sorted_absolute) % 2:
                    median_absolute = sorted_absolute[middle]
                else:
                    median_absolute = (
                        sorted_absolute[middle - 1]
                        + sorted_absolute[middle]
                    ) / 2.0
                mae = sum(absolute_errors) / len(absolute_errors)
                rmse = math.sqrt(
                    sum(value ** 2 for value in errors) / len(errors)
                )
                signed_mean = sum(errors) / len(errors)
                tolerance_1s = sum(
                    value <= 1.0 for value in absolute_errors
                ) / len(absolute_errors)
                tolerance_2s = sum(
                    value <= 2.0 for value in absolute_errors
                ) / len(absolute_errors)
                tolerance_5s = sum(
                    value <= 5.0 for value in absolute_errors
                ) / len(absolute_errors)
            else:
                median_absolute = mae = rmse = signed_mean = None
                tolerance_1s = tolerance_2s = tolerance_5s = None

            return {
                "count": len(errors),
                "mae": mae,
                "rmse": rmse,
                "mean_signed_error": signed_mean,
                "median_absolute_error": median_absolute,
                "accuracy_1s": tolerance_1s,
                "accuracy_2s": tolerance_2s,
                "accuracy_5s": tolerance_5s,
            }

        conditional = timing_summary(conditional_timing_errors)
        unconditional = timing_summary(unconditional_timing_errors)

        correct_state_count = sum(
            1
            for row in records
            if row.get("state_correct") is not None
            and bool(row.get("state_correct"))
        )

      
        registered_total = completed_count + pending_count
        generated_within_horizon = max(
            0, registered_total - terminal_pending_count
        )
        missing_slots = max(0, expected_transitions - completed_count)

        return {
            "n_evaluation_transitions_requested": expected_transitions,

    
            "n_predictions_generated": generated_within_horizon,
            "n_predictions_registered_total": registered_total,
            "n_terminal_pending_predictions_excluded": (
                terminal_pending_count
            ),


            "n_predictions_missing": missing_slots,
            "n_missing_prediction_slots": missing_slots,
            "prediction_coverage": (
                completed_count / expected_transitions
                if expected_transitions > 0 else None
            ),
            "state_accuracy_with_missing_as_incorrect": (
                correct_state_count / expected_transitions
                if expected_transitions > 0 else None
            ),

            "n_predictions_registered": registered_total,
            "n_predictions_completed": completed_count,
            "n_predictions_pending": pending_count,
            "n_state_evaluated": len(state_results),
            "state_accuracy": cls._mean(state_results),

            # Conditional timing metrics (state-correct predictions).
            "timing_eligible_count": conditional["count"],
            "timing_mae": conditional["mae"],
            "timing_rmse": conditional["rmse"],
            "timing_mean_signed_error": (
                conditional["mean_signed_error"]
            ),
            "timing_median_absolute_error": (
                conditional["median_absolute_error"]
            ),
            "timing_accuracy_1s": conditional["accuracy_1s"],
            "timing_accuracy_2s": conditional["accuracy_2s"],
            "timing_accuracy_5s": conditional["accuracy_5s"],

        
            "unconditional_timing_eligible_count": (
                unconditional["count"]
            ),
            "unconditional_timing_mae": unconditional["mae"],
            "unconditional_timing_rmse": unconditional["rmse"],
            "unconditional_timing_mean_signed_error": (
                unconditional["mean_signed_error"]
            ),
            "unconditional_timing_median_absolute_error": (
                unconditional["median_absolute_error"]
            ),
            "unconditional_timing_accuracy_1s": (
                unconditional["accuracy_1s"]
            ),
            "unconditional_timing_accuracy_2s": (
                unconditional["accuracy_2s"]
            ),
            "unconditional_timing_accuracy_5s": (
                unconditional["accuracy_5s"]
            ),
        }



    def run(
        self,
        events: Iterable[Any],
        *,
        training_observations: int,
        approach: Optional[str] = None,
    ) -> PredictionRunResult:

        if approach is not None:

            if approach not in self.VALID_APPROACHES:
                raise ValueError(
                    f"Invalid prediction approach: {approach}"
                )

            self.prediction_approach = approach

        training_observations = int(
            training_observations
        )

        if training_observations < 1:
            raise ValueError(
                "training_observations must be at least 1."
            )

        self.metadata["training_observations"] = (
            training_observations
        )

        ordered_events = self._sort_events(
            events
        )

        if not ordered_events:
            raise ValueError(
                "The System A event stream is empty."
            )

        transition_positions = [
            index
            for index, event in enumerate(ordered_events)
            if self._is_transition_event(event)
        ]

        required_transitions = (
            training_observations
            + self.evaluation_transitions
        )

        if len(transition_positions) < required_transitions:

            raise ValueError(
                "Insufficient System A transitions. "
                f"Required {required_transitions}; "
                f"received {len(transition_positions)}."
            )

        training_end_position = transition_positions[
            training_observations - 1
        ]

        evaluation_end_position = transition_positions[
            required_transitions - 1
        ]

        training_events = ordered_events[
            :training_end_position + 1
        ]

        evaluation_events = ordered_events[
            training_end_position + 1:evaluation_end_position + 1
        ]

        actual_evaluation_transitions = sum(
            self._is_transition_event(event)
            for event in evaluation_events
        )

        if (
            actual_evaluation_transitions
            != self.evaluation_transitions
        ):

            raise RuntimeError(
                "Evaluation window does not contain the "
                "configured number of transition events."
            )

   

        self.evaluator = P1PredictionEvaluator()

        self.prediction_records = []

        self.prediction_failures = []

        self.prediction_number = 0

      

        self._train(training_events)

   

        if self.prediction_approach == "rolling":

            self._run_rolling(
                evaluation_events
            )

        else:

            self._run_open_loop(
                evaluation_events
            )

        evaluation_records = (
            self.evaluator.get_raw_records()
        )

        pending_count = (
            self.evaluator.get_pending_prediction_count()
        )

        terminal_pending_count = (
            pending_count
            if self.prediction_approach == "rolling"
            else 0
        )

        summary = self._summarise(
            evaluation_records,
            pending_count=pending_count,
            expected_transitions=self.evaluation_transitions,
            terminal_pending_count=terminal_pending_count,
        )

        summary["prediction_approach"] = (
            self.prediction_approach
        )

     
        diagnostic_count = len(self.prediction_failures)

        summary["prediction_failure_diagnostic_records"] = (
            diagnostic_count
        )
 
        summary["prediction_generation_failures"] = diagnostic_count

        summary["pending_predictions_at_end"] = pending_count
        summary["terminal_pending_predictions"] = terminal_pending_count

        unique_missing_slots = max(
            0,
            self.evaluation_transitions - len(evaluation_records),
        )
        summary["n_missing_prediction_slots"] = unique_missing_slots
        summary["unmatched_actual_transitions"] = unique_missing_slots

        return PredictionRunResult(

            metadata={
                **self.metadata,
                **self.strategy,

                "prediction_approach": (
                    self.prediction_approach
                ),

                "training_observations": (
                    training_observations
                ),

                "evaluation_horizon": (
                    self.evaluation_transitions
                ),
            },

            training_event_count=len(
                training_events
            ),

            training_transition_count=(
                training_observations
            ),

            evaluation_event_count=len(
                evaluation_events
            ),

            evaluation_transition_count=(
                actual_evaluation_transitions
            ),

            prediction_records=list(
                self.prediction_records
            ),

            prediction_failures=list(
                self.prediction_failures
            ),

            evaluation_records=evaluation_records,

            summary=summary,
        )
