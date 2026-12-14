
from copy import deepcopy
from math import isfinite
from typing import Any, Optional


class P1PredictionEvaluator:
   

    def __init__(self):
        self.pending_predictions = {}
        self.records = []

        self.state_records = []
        self.duration_records = []
        self.worker_records = []
        self.probabilistic_records = []

        self.completed_prediction_ids = set()

   

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        if value is None:
            return None

        try:
            result = float(value)
        except (TypeError, ValueError):
            return None

        if not isfinite(result):
            return None

        return result

    @staticmethod
    def _safe_copy(value: Any) -> Any:
        return deepcopy(value)

    @staticmethod
    def _calculate_timing_errors(
        predicted_time: Optional[float],
        actual_time: Optional[float],
    ) -> dict:

        if predicted_time is None or actual_time is None:
            return {
                "timing_error": None,
                "absolute_timing_error": None,
                "squared_timing_error": None,
            }

        error = actual_time - predicted_time

        return {
            "timing_error": error,
            "absolute_timing_error": abs(error),
            "squared_timing_error": error ** 2,
        }



    def register_prediction(
        self,
        prediction_id: str,
        replication_id: int,
        random_seed: int,
        scenario_name: str,
        prediction_index: int,
        current_state: str,
        predicted_next_state: Optional[str] = None,
        predicted_transition_time: Optional[float] = None,
        predicted_holding_time: Optional[float] = None,
        markov_strategy: Optional[str] = None,
        duration_strategy: Optional[str] = None,
        behavioural_model: Optional[str] = None,
        training_observations: Optional[int] = None,
        worker_id: Optional[str] = None,
        worker_conditioned: bool = False,
        global_fallback_used: bool = False,
        distribution_name: Optional[str] = None,
        distribution_parameters: Optional[dict] = None,
        elapsed_time: Optional[float] = None,
        extra_metadata: Optional[dict] = None,
        prediction_approach: Optional[str] = None,
        evaluation_horizon: Optional[int] = None,
    ) -> dict:

        if prediction_id is None:
            raise ValueError("prediction_id cannot be None.")

        prediction_id = str(prediction_id)

        if (
            prediction_id in self.pending_predictions
            or prediction_id in self.completed_prediction_ids
        ):
            raise ValueError(
                f"Prediction ID already exists: {prediction_id}"
            )

        if prediction_index < 1:
            raise ValueError(
                "prediction_index must be greater than zero."
            )

        metadata = self._safe_copy(extra_metadata or {})

       
        if prediction_approach is None:
            prediction_approach = metadata.get(
                "prediction_approach"
            )

        if evaluation_horizon is None:
            evaluation_horizon = metadata.get(
                "evaluation_horizon"
            )

        predicted_transition_time = self._to_float(
            predicted_transition_time
        )
        predicted_holding_time = self._to_float(
            predicted_holding_time
        )
        elapsed_time = self._to_float(elapsed_time)

        record = {
            "prediction_id": prediction_id,
            "replication_id": replication_id,
            "random_seed": random_seed,
            "scenario_name": scenario_name,
            "prediction_index": prediction_index,

            "prediction_approach": prediction_approach,
            "evaluation_horizon": evaluation_horizon,

            "current_state": current_state,
            "elapsed_time": elapsed_time,

            "predicted_next_state": predicted_next_state,
            "markov_strategy": markov_strategy,

            "predicted_transition_time": predicted_transition_time,
            "predicted_holding_time": predicted_holding_time,
            "duration_strategy": duration_strategy,

            "training_observations": training_observations,

            "behavioural_model": behavioural_model,
            "worker_id": worker_id,
            "worker_conditioned": bool(worker_conditioned),
            "global_fallback_used": bool(global_fallback_used),

            "distribution_name": distribution_name,
            "distribution_parameters": self._safe_copy(
                distribution_parameters
            ),

            "actual_next_state": None,
            "actual_transition_time": None,
            "actual_holding_time": None,

            "state_correct": None,
            # Conditional timing metrics: only state-correct predictions.
            "timing_error": None,
            "absolute_timing_error": None,
            "squared_timing_error": None,
            "timing_eligible": False,

      
            "unconditional_timing_error": None,
            "unconditional_absolute_timing_error": None,
            "unconditional_squared_timing_error": None,
            "unconditional_timing_eligible": False,

            "survival_forecast": None,
            "negative_log_likelihood": None,
            "nll": None,
            "crps": None,
            "interval_covered": None,
            "interval_width": None,

            "extra_metadata": metadata,
        }

        self.pending_predictions[prediction_id] = record

        return self._safe_copy(record)

 

    def complete_prediction(
        self,
        prediction_id: str,
        actual_next_state: Optional[str],
        actual_transition_time: float,
        actual_holding_time: Optional[float] = None,
        validation_result: Optional[dict] = None,
        survival_forecast: Optional[dict] = None,
        actual_worker_id: Optional[str] = None,
        probabilistic_scores: Optional[dict] = None,
    ) -> dict:

        prediction_id = str(prediction_id)

        if prediction_id not in self.pending_predictions:
            raise KeyError(
                f"No pending prediction found for {prediction_id}."
            )

        actual_transition_time = self._to_float(
            actual_transition_time
        )

        if actual_transition_time is None:
            raise ValueError(
                "actual_transition_time must be finite."
            )

        if actual_holding_time is not None:
            actual_holding_time = self._to_float(
                actual_holding_time
            )

            if (
                actual_holding_time is None
                or actual_holding_time < 0.0
            ):
                raise ValueError(
                    "actual_holding_time must be finite "
                    "and non-negative."
                )

        record = self.pending_predictions.pop(prediction_id)

        record["actual_next_state"] = actual_next_state
        record["actual_transition_time"] = actual_transition_time
        record["actual_holding_time"] = actual_holding_time

        # -------------------------------------------------
        # State prediction evaluation
        # -------------------------------------------------

        if (
            record["predicted_next_state"] is not None
            and actual_next_state is not None
        ):
            record["state_correct"] = (
                record["predicted_next_state"] == actual_next_state
            )

        # -------------------------------------------------
        # Online validation information
        # -------------------------------------------------

        if validation_result is not None:
            record["online_validation_result"] = (
                self._safe_copy(validation_result)
            )

       

        # -------------------------------------------------
        # Timing evaluation
        # -------------------------------------------------

        
        unconditional_timing_eligible = (
            record["duration_strategy"] == "sampling"
            and record["predicted_transition_time"] is not None
        )
        record["unconditional_timing_eligible"] = (
            unconditional_timing_eligible
        )

        if unconditional_timing_eligible:
            unconditional_errors = self._calculate_timing_errors(
                record["predicted_transition_time"],
                actual_transition_time,
            )
            record["unconditional_timing_error"] = (
                unconditional_errors["timing_error"]
            )
            record["unconditional_absolute_timing_error"] = (
                unconditional_errors["absolute_timing_error"]
            )
            record["unconditional_squared_timing_error"] = (
                unconditional_errors["squared_timing_error"]
            )

       
        timing_eligible = (
            unconditional_timing_eligible
            and record["state_correct"] is True
        )
        record["timing_eligible"] = timing_eligible

        if timing_eligible:
            record.update(
                self._calculate_timing_errors(
                    record["predicted_transition_time"],
                    actual_transition_time,
                )
            )
        else:
            record["timing_error"] = None
            record["absolute_timing_error"] = None
            record["squared_timing_error"] = None

        # -------------------------------------------------
        # Survival / hazard forecast
        # -------------------------------------------------

        if survival_forecast is not None:
            record["survival_forecast"] = self._safe_copy(
                survival_forecast
            )

        # -------------------------------------------------
        # Probabilistic scores
        # -------------------------------------------------

        if probabilistic_scores is not None:
            scores = self._safe_copy(probabilistic_scores)

            record["negative_log_likelihood"] = self._to_float(
                scores.get("negative_log_likelihood")
            )

            record["nll"] = self._to_float(
                scores.get(
                    "nll",
                    scores.get("negative_log_likelihood")
                )
            )

            record["crps"] = self._to_float(
                scores.get("crps")
            )

            record["interval_covered"] = scores.get(
                "interval_covered"
            )

            record["interval_width"] = self._to_float(
                scores.get("interval_width")
            )

            record["horizon_brier_scores"] = self._safe_copy(
                scores.get("horizon_brier_scores", {})
            )

            record["horizon_actual_indicators"] = self._safe_copy(
                scores.get("horizon_actual_indicators", {})
            )

            record["horizon_probabilities"] = self._safe_copy(
                scores.get("horizon_probabilities", {})
            )

        # -------------------------------------------------
        # Worker information
        # -------------------------------------------------

        record["actual_worker_id"] = (
            actual_worker_id
            if actual_worker_id is not None
            else record["worker_id"]
        )

        # -------------------------------------------------
        # Store completed record
        # -------------------------------------------------

        self.records.append(self._safe_copy(record))
        self.completed_prediction_ids.add(prediction_id)

        self._store_state_record(record)
        self._store_duration_record(record)
        self._store_probabilistic_record(record)
        self._store_worker_record(record)

        return self._safe_copy(record)

    # =====================================================
    # State Records
    # =====================================================

    def _store_state_record(self, record: dict) -> None:

        if record["state_correct"] is None:
            return

        self.state_records.append({
            "prediction_id": record["prediction_id"],
            "replication_id": record["replication_id"],
            "random_seed": record["random_seed"],
            "scenario_name": record["scenario_name"],
            "prediction_approach": record["prediction_approach"],
            "evaluation_horizon": record["evaluation_horizon"],
            "training_observations": record["training_observations"],
            "prediction_index": record["prediction_index"],
            "current_state": record["current_state"],
            "predicted_next_state": record["predicted_next_state"],
            "actual_next_state": record["actual_next_state"],
            "markov_strategy": record["markov_strategy"],
            "state_correct": record["state_correct"],
        })

    # =====================================================
    # Duration Records
    # =====================================================

    def _store_duration_record(self, record: dict) -> None:

        if (
            record["predicted_transition_time"] is None
            or record["actual_transition_time"] is None
        ):
            return

        self.duration_records.append({
            "prediction_id": record["prediction_id"],
            "replication_id": record["replication_id"],
            "random_seed": record["random_seed"],
            "scenario_name": record["scenario_name"],
            "prediction_approach": record["prediction_approach"],
            "evaluation_horizon": record["evaluation_horizon"],
            "training_observations": record["training_observations"],
            "prediction_index": record["prediction_index"],
            "current_state": record["current_state"],
            "predicted_transition_time": record["predicted_transition_time"],
            "actual_transition_time": record["actual_transition_time"],
            "predicted_holding_time": record["predicted_holding_time"],
            "actual_holding_time": record["actual_holding_time"],
            "timing_error": record["timing_error"],
            "absolute_timing_error": record["absolute_timing_error"],
            "squared_timing_error": record["squared_timing_error"],
            "timing_eligible": record["timing_eligible"],

            "unconditional_timing_error": (
                record["unconditional_timing_error"]
            ),
            "unconditional_absolute_timing_error": (
                record["unconditional_absolute_timing_error"]
            ),
            "unconditional_squared_timing_error": (
                record["unconditional_squared_timing_error"]
            ),
            "unconditional_timing_eligible": (
                record["unconditional_timing_eligible"]
            ),

            "duration_strategy": record["duration_strategy"],
            "survival_forecast": self._safe_copy(
                record["survival_forecast"]
            ),
        })

    # =====================================================
    # Probabilistic Records
    # =====================================================

    def _store_probabilistic_record(self, record: dict) -> None:

        if record["survival_forecast"] is None:
            return

        forecast = record["survival_forecast"]

        self.probabilistic_records.append({
            "prediction_id": record["prediction_id"],
            "replication_id": record["replication_id"],
            "random_seed": record["random_seed"],
            "scenario_name": record["scenario_name"],
            "prediction_approach": record["prediction_approach"],
            "evaluation_horizon": record["evaluation_horizon"],
            "training_observations": record["training_observations"],
            "prediction_index": record["prediction_index"],
            "current_state": record["current_state"],
            "elapsed_time": record["elapsed_time"],
            "actual_holding_time": record["actual_holding_time"],
            "survival_forecast": self._safe_copy(forecast),
            "negative_log_likelihood": record["negative_log_likelihood"],
            "nll": record["nll"],
            "crps": record["crps"],
            "interval_covered": record["interval_covered"],
            "interval_width": record["interval_width"],
            "horizon_brier_scores": self._safe_copy(
                record.get("horizon_brier_scores", {})
            ),
            "horizon_actual_indicators": self._safe_copy(
                record.get("horizon_actual_indicators", {})
            ),
            "horizon_probabilities": self._safe_copy(
                forecast.get("horizon_probabilities", {})
            ),
            "interval_lower": forecast.get("interval_lower"),
            "interval_upper": forecast.get("interval_upper"),
            "interval_coverage_target": forecast.get(
                "interval_coverage"
            ),
        })

    # =====================================================
    # Worker Records
    # =====================================================

    def _store_worker_record(self, record: dict) -> None:

        if (
            record["worker_id"] is None
            and record.get("actual_worker_id") is None
        ):
            return

        self.worker_records.append({
            "prediction_id": record["prediction_id"],
            "replication_id": record["replication_id"],
            "random_seed": record["random_seed"],
            "scenario_name": record["scenario_name"],
            "prediction_approach": record["prediction_approach"],
            "evaluation_horizon": record["evaluation_horizon"],
            "training_observations": record["training_observations"],
            "prediction_index": record["prediction_index"],
            "current_state": record["current_state"],
            "worker_id": record.get("actual_worker_id"),
            "predicted_transition_time": record["predicted_transition_time"],
            "actual_transition_time": record["actual_transition_time"],
            "timing_error": record["timing_error"],
            "absolute_timing_error": record["absolute_timing_error"],
            "squared_timing_error": record["squared_timing_error"],
            "behavioural_model": record["behavioural_model"],
            "worker_conditioned": record["worker_conditioned"],
            "global_fallback_used": record["global_fallback_used"],
        })

    # =====================================================
    # Record Retrieval
    # =====================================================

    def get_raw_records(self) -> list:
        return self._safe_copy(self.records)

    def get_state_records(self) -> list:
        return self._safe_copy(self.state_records)

    def get_duration_records(self) -> list:
        return self._safe_copy(self.duration_records)

    def get_probabilistic_records(self) -> list:
        return self._safe_copy(self.probabilistic_records)

    def get_worker_records(self) -> list:
        return self._safe_copy(self.worker_records)

    # =====================================================
    # Pending Predictions
    # =====================================================

    def get_pending_prediction_count(self) -> int:
        return len(self.pending_predictions)

    def get_uncompleted_prediction_ids(self) -> list:
        return list(self.pending_predictions.keys())

    # =====================================================
    # Counts
    # =====================================================

    def get_record_counts(self) -> dict:
        return {
            "completed_predictions": len(self.records),
            "pending_predictions": len(self.pending_predictions),
            "state_records": len(self.state_records),
            "duration_records": len(self.duration_records),
            "probabilistic_records": len(self.probabilistic_records),
            "worker_records": len(self.worker_records),
        }

    # =====================================================
    # Reset
    # =====================================================

    def reset(self) -> None:
        self.pending_predictions.clear()
        self.records.clear()
        self.state_records.clear()
        self.duration_records.clear()
        self.worker_records.clear()
        self.probabilistic_records.clear()
        self.completed_prediction_ids.clear()
