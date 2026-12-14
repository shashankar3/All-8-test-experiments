
from copy import deepcopy

from system_b.prediction.semi_markov import SemiMarkov


class PredictionEngine:
   

    def __init__(
        self,
        markov_chain,
        rng=None,
    ):

        self.markov_chain = markov_chain

        # The supplied RNG controls Semi-Markov duration
        # sampling independently of System A.
        #
        # When omitted, existing behaviour is preserved.
        self.semi_markov = SemiMarkov(
            rng=rng
        )

        # Diagnostics for the most recent predict() call.
        # These do not alter prediction behaviour.
        self.last_prediction_diagnostics = {
            "attempted_steps": 0,
            "generated_steps": 0,
            "stop_reason": "not_run",
            "stop_state": None,
            "details": None,
        }

    # =====================================================
    # Behaviour Model Selection
    # =====================================================

    def _get_behaviour_model(
        self,
        behaviour_model,
        worker_id=None,
        machine_state=None,
    ):
        

        worker_dependent_states = {
            "SETUP",
            "PROCESSING",
            "REPAIR",
        }

        if machine_state is None:
            return behaviour_model

        # Convert enum states to their names where necessary.
        state_name = getattr(
            machine_state,
            "name",
            str(machine_state),
        )

        # IDLE and FAULTED are not worker-dependent.
        if state_name not in worker_dependent_states:
            return behaviour_model

        if (
            worker_id is not None
            and hasattr(
                behaviour_model,
                "worker_behaviours",
            )
        ):
            worker_behaviours = (
                behaviour_model.worker_behaviours
            )

            if worker_id in worker_behaviours:
                worker_model = worker_behaviours[worker_id]

                
                distribution, _ = self._get_state_distribution(
                    machine_state,
                    worker_model,
                )

                if distribution is not None:
                    return worker_model

        return behaviour_model

    # =====================================================
    # Resolve State Duration Distribution
    # =====================================================

    @staticmethod
    def _normalise_distribution(distribution):
  
        if distribution is None:
            return None
        if isinstance(distribution, dict):
            return distribution
        if all(hasattr(distribution, attr) for attr in ("rvs", "sf", "isf")):
            return {
                "distribution": "legacy_frozen_distribution",
                "distribution_object": distribution,
            }
        return None

    @staticmethod
    def _get_state_distribution(
        machine_state,
        behaviour_model,
    ):
       

        state_name = getattr(
            machine_state,
            "name",
            str(machine_state),
        )

        if state_name == "IDLE":

            return (
                PredictionEngine._normalise_distribution(behaviour_model.idle_distribution),
                behaviour_model.mean_idle_time,
            )

        elif state_name == "SETUP":

            return (
                PredictionEngine._normalise_distribution(behaviour_model.setup_distribution),
                behaviour_model.mean_setup_time,
            )

        elif state_name == "PROCESSING":

            return (
                PredictionEngine._normalise_distribution(behaviour_model.processing_distribution),
                behaviour_model.processing_mean,
            )

        elif state_name == "FAULTED":

            return (
                PredictionEngine._normalise_distribution(behaviour_model.fault_response_distribution),
                behaviour_model.mean_fault_response_time,
            )

        elif state_name == "REPAIR":

            return (
                PredictionEngine._normalise_distribution(behaviour_model.repair_distribution),
                behaviour_model.mean_repair_time,
            )

        return None, None


    def predict(
        self,
        operational_state,
        behaviour_model,
        prediction_steps=10,
        markov_strategy="most_probable_state",
        duration_strategy="sampling",
        behaviour_strategy="worker_conditioned",
        horizons=(2.0, 5.0, 10.0),
        interval_coverage=0.90,
    ):
        

        valid_markov = {
            "probabilistic_sampling",
            "most_probable_state",
        }
        valid_duration = {"sampling", "survival_hazard"}
        valid_behaviour = {"worker_conditioned", "global"}

        if markov_strategy not in valid_markov:
            raise ValueError(f"Invalid Markov strategy: {markov_strategy}")
        if duration_strategy not in valid_duration:
            raise ValueError(f"Invalid duration strategy: {duration_strategy}")
        if behaviour_strategy not in valid_behaviour:
            raise ValueError(f"Invalid behaviour strategy: {behaviour_strategy}")

        state = deepcopy(operational_state)
        trajectory = []
        diagnostics = {
            "attempted_steps": 0,
            "generated_steps": 0,
            "stop_reason": "prediction_steps_completed",
            "stop_state": None,
            "details": None,
        }

        for _ in range(prediction_steps):
            diagnostics["attempted_steps"] += 1
            current_state = state.machine_state
            if current_state is None:
                diagnostics.update(
                    stop_reason="missing_current_state",
                    stop_state=None,
                )
                break

            current_worker_id = getattr(
                state, "current_worker_id", None
            )
            current_time = float(
                getattr(state, "simulation_time", 0.0)
            )

            # Elapsed time in the current operational state.
            state_entry_time = float(
                getattr(state, "state_entry_time", current_time)
            )
            elapsed_time = max(0.0, current_time - state_entry_time)

            # Markov state prediction.
            sample_markov = (
                markov_strategy == "probabilistic_sampling"
            )
            next_state = self.markov_chain.predict_next_state(
                current_state,
                sample=sample_markov,
            )
            if next_state is None:
                diagnostics.update(
                    stop_reason="no_learned_markov_transition",
                    stop_state=getattr(current_state, "name", str(current_state)),
                    details={
                        "markov_strategy": markov_strategy,
                        "worker_id": current_worker_id,
                    },
                )
                break

            # Select global or worker-conditioned behaviour.
            if behaviour_strategy == "worker_conditioned":
                prediction_behaviour = self._get_behaviour_model(
                    behaviour_model,
                    current_worker_id,
                    current_state,
                )
                if prediction_behaviour is behaviour_model:
                    current_state_name = getattr(
                        current_state,
                        "name",
                        str(current_state),
                    )

                    worker_model = getattr(
                        behaviour_model,
                        "worker_behaviours",
                        {},
                    ).get(current_worker_id)

                    # A global model is a fallback only for states
                    # that are actually worker-conditioned.
                    # IDLE and FAULTED always use the global model.
                    if (
                        current_state_name
                        in {"SETUP", "PROCESSING", "REPAIR"}
                        and worker_model is not None
                    ):
                        behaviour_model_source = "global_fallback"
                    else:
                        behaviour_model_source = "global"
                else:
                    behaviour_model_source = "worker_specific"
            else:
                prediction_behaviour = behaviour_model
                behaviour_model_source = "global"

            distribution, mean_time = self._get_state_distribution(
                current_state,
                prediction_behaviour,
            )
            if distribution is None:
                diagnostics.update(
                    stop_reason="missing_duration_distribution",
                    stop_state=getattr(current_state, "name", str(current_state)),
                    details={
                        "behaviour_strategy": behaviour_strategy,
                        "behaviour_model_source": behaviour_model_source,
                        "worker_id": current_worker_id,
                        "mean_duration": mean_time,
                    },
                )
                break

            # Predict remaining duration conditional on elapsed time.
            duration_forecast = None

            if duration_strategy == "sampling":
                if not hasattr(self.semi_markov, "sample_remaining_time"):
                    raise NotImplementedError(
                        "SemiMarkov.sample_remaining_time() is required "
                        "for P1 conditional duration sampling."
                    )

                remaining_time = self.semi_markov.sample_remaining_time(
                    distribution=distribution,
                    elapsed_time=elapsed_time,
                )
            else:
                duration_forecast = self.predict_remaining_time(
                    operational_state=state,
                    behaviour_model=behaviour_model,
                    elapsed_time=elapsed_time,
                    horizons=horizons,
                    interval_coverage=interval_coverage,
                    worker_id=current_worker_id,
                    use_worker_conditioning=(
                        behaviour_strategy == "worker_conditioned"
                    ),
                )
                if duration_forecast is None:
                    diagnostics.update(
                        stop_reason="survival_hazard_forecast_unavailable",
                        stop_state=getattr(current_state, "name", str(current_state)),
                        details={
                            "worker_id": current_worker_id,
                            "elapsed_time": elapsed_time,
                            "behaviour_model_source": behaviour_model_source,
                        },
                    )
                    break

                remaining_time = duration_forecast.get(
                    "median_remaining_time"
                )

            if remaining_time is None:
                diagnostics.update(
                    stop_reason="conditional_remaining_time_unavailable",
                    stop_state=getattr(current_state, "name", str(current_state)),
                    details={
                        "duration_strategy": duration_strategy,
                        "worker_id": current_worker_id,
                        "elapsed_time": elapsed_time,
                        "behaviour_model_source": behaviour_model_source,
                    },
                )
                break

            remaining_time = max(0.0, float(remaining_time))
            transition_time = current_time + remaining_time

            prediction = {
                "current_state": current_state.name,
                "holding_time": round(remaining_time, 4),
                "next_state": next_state.name,
                "transition_time": round(float(transition_time), 4),
                "worker_id": current_worker_id,
                "markov_strategy": markov_strategy,
                "duration_strategy": duration_strategy,
                "behaviour_strategy": behaviour_strategy,
                "behaviour_model_source": behaviour_model_source,
                "elapsed_time": round(elapsed_time, 4),
                "conditional_remaining_time": True,
                "learned_mean_duration": mean_time,
            }

            if duration_forecast is not None:
                prediction["duration_forecast"] = duration_forecast

            trajectory.append(prediction)
            diagnostics["generated_steps"] += 1

            # Advance the copied state for multi-step predictions.
            state.simulation_time = transition_time
            state.machine_state = next_state
            if hasattr(state, "state_entry_time"):
                state.state_entry_time = transition_time

        if diagnostics["generated_steps"] == 0 and diagnostics["stop_reason"] == "prediction_steps_completed":
            diagnostics["stop_reason"] = "no_prediction_generated"

        self.last_prediction_diagnostics = diagnostics
        return trajectory

    def get_last_prediction_diagnostics(self):
        """Return diagnostics for the most recent predict() call."""
        return dict(self.last_prediction_diagnostics)

    # =====================================================
    # P1: Predict Remaining Time in Current State
    # =====================================================

    def predict_remaining_time(
        self,
        operational_state,
        behaviour_model,
        elapsed_time,
        horizons=(2.0, 5.0, 10.0),
        interval_coverage=0.90,
        worker_id=None,
        use_worker_conditioning=True,
    ):
        

        if operational_state is None:
            return None

        current_state = getattr(
            operational_state,
            "machine_state",
            None,
        )

        if current_state is None:
            return None

        # -------------------------------------------------
        # Resolve worker
        # -------------------------------------------------

        if worker_id is None:

            worker_id = getattr(
                operational_state,
                "current_worker_id",
                None,
            )

        # -------------------------------------------------
        # Select global or worker-conditioned model
        # -------------------------------------------------

        if use_worker_conditioning:

            selected_behaviour = (
                self._get_behaviour_model(
                    behaviour_model,
                    worker_id,
                    current_state,
                )
            )

        else:

            selected_behaviour = (
                behaviour_model
            )

        # -------------------------------------------------
        # Resolve state duration distribution
        # -------------------------------------------------

        distribution, mean_time = (
            self._get_state_distribution(
                current_state,
                selected_behaviour,
            )
        )

        if distribution is None:
            return None

        # -------------------------------------------------
        # Generate conditional survival forecast
        # -------------------------------------------------

        forecast = (
            self.semi_markov.predict_remaining_time(
                distribution=distribution,
                elapsed_time=elapsed_time,
                horizons=horizons,
                interval_coverage=interval_coverage,
            )
        )

        if forecast is None:
            return None

        # -------------------------------------------------
        # Add prediction context
        # -------------------------------------------------

        forecast["current_state"] = getattr(
            current_state,
            "name",
            str(current_state),
        )

        forecast["worker_id"] = worker_id

        forecast["worker_conditioned"] = bool(
            use_worker_conditioning
            and selected_behaviour is not behaviour_model
        )

        if use_worker_conditioning:
            forecast["behaviour_model_source"] = (
                "worker_specific"
                if selected_behaviour is not behaviour_model
                else "global_fallback"
            )
        else:
            forecast["behaviour_model_source"] = "global"

        forecast["distribution_available"] = (
            distribution is not None
        )

        forecast["learned_mean_duration"] = mean_time

       
        curve_end = max(
            [float(forecast.get("interval_upper", 0.0) or 0.0)]
            + [float(h) for h in horizons if float(h) >= 0.0]
        )
        if curve_end > 0.0:
            curve_points = []
            for point_index in range(31):
                remaining_time = curve_end * point_index / 30.0
                survival_probability = (
                    self.semi_markov.get_conditional_survival_probability(
                        distribution=distribution,
                        elapsed_time=elapsed_time,
                        additional_time=remaining_time,
                    )
                )
                if survival_probability is not None:
                    curve_points.append({
                        "remaining_time": remaining_time,
                        "survival_probability": survival_probability,
                    })
            forecast["survival_curve"] = curve_points

        if isinstance(distribution, dict):
            scoring_distribution = distribution.get(
                "distribution_object"
            )
        else:
            scoring_distribution = distribution

        if scoring_distribution is not None:
            forecast["_scoring_distribution"] = scoring_distribution

            frozen_distribution = getattr(
                scoring_distribution,
                "dist",
                None,
            )
            distribution_name = getattr(
                frozen_distribution,
                "name",
                None,
            )
            if distribution_name is not None:
                forecast["distribution_name"] = str(
                    distribution_name
                )

            distribution_args = getattr(
                scoring_distribution,
                "args",
                (),
            )
            distribution_kwds = getattr(
                scoring_distribution,
                "kwds",
                {},
            )
            forecast["distribution_parameters"] = {
                "args": list(distribution_args or ()),
                "kwds": dict(distribution_kwds or {}),
            }

        return forecast

    # =====================================================
    # Predict Incoming Job Arrivals
    # =====================================================

    def predict_job_arrivals(
        self,
        behaviour_model,
        start_time=0.0,
        prediction_count=10,
    ):
       

        current_time = float(
            start_time
        )

        arrivals = []

        for job_index in range(
            1,
            prediction_count + 1,
        ):

            interarrival_time = (
                self.semi_markov.sample_interarrival_time(
                    behaviour_model
                )
            )

            if interarrival_time is None:
                break

            interarrival_time = max(
                0.0,
                float(interarrival_time),
            )

            current_time += (
                interarrival_time
            )

            arrivals.append(
                {
                    "job_index":
                        job_index,

                    "interarrival_time":
                        round(
                            interarrival_time,
                            2,
                        ),

                    "arrival_time":
                        round(
                            current_time,
                            2,
                        ),
                }
            )

        return arrivals

    # =====================================================
    # Predict Next Job Arrival
    # =====================================================

    def predict_next_job_arrival(
        self,
        behaviour_model,
        current_time=0.0,
    ):
        

        interarrival_time = (
            self.semi_markov.sample_interarrival_time(
                behaviour_model
            )
        )

        if interarrival_time is None:
            return None

        interarrival_time = max(
            0.0,
            float(interarrival_time),
        )

        arrival_time = (
            float(current_time)
            + interarrival_time
        )

        return {
            "interarrival_time":
                round(
                    interarrival_time,
                    2,
                ),

            "arrival_time":
                round(
                    arrival_time,
                    2,
                ),
        }

    # =====================================================
    # Predict Next Setup
    # =====================================================

    def predict_next_setup(
        self,
        behaviour_model,
        worker_id=None,
    ):
       

        prediction_behaviour = (
            self._get_behaviour_model(
                behaviour_model,
                worker_id,
                "SETUP",
            )
        )

        setup_time = (
            self.semi_markov.sample_setup_time(
                prediction_behaviour
            )
        )

        if setup_time is None:
            return None

        return {
            "setup_time":
                round(
                    max(
                        0.0,
                        float(setup_time),
                    ),
                    2,
                ),

            "worker_id":
                worker_id,
        }
