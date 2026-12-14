
from common_model.models.machine_state import MachineState

from system_b.models.operational_state import OperationalState

from system_b.synchronizer.state_synchronizer import (
    StateSynchronizer,
)

from system_b.estimation.behaviour_estimator import (
    BehaviourEstimator,
)

from system_b.receiver.event_receiver import (
    EventReceiver,
)

from system_b.prediction.prediction_engine import (
    PredictionEngine,
)

from system_b.evaluation.prediction_validator import (
    PredictionValidator,
)

from system_b.evaluation.online_prediction_evaluator import (
    OnlinePredictionEvaluator,
)

from system_b.adaptation.drift_detector import (
    DriftDetector,
)

from system_b.adaptation.transition_drift_detector import (
    TransitionDriftDetector,
)

from system_b.adaptation.transition_adaptation import (
    TransitionAdaptation,
)

from system_b.adaptation.adaptation_manager import (
    AdaptationManager,
)


class DigitalTwin:

    def __init__(
        self,
        markov_rng=None,
        prediction_rng=None,
    ):

        # Operational State

        self.operational_state = OperationalState()

        # Synchronization

        self.state_synchronizer = StateSynchronizer(
            self.operational_state
        )

        # Behaviour Learning

        self.behaviour_estimator = BehaviourEstimator(
            markov_rng=markov_rng
        )

        # Open-Loop Prediction Validation

        self.prediction_validator = PredictionValidator()

        # Rolling One-Step Prediction Validation

        self.online_prediction_evaluator = (
            OnlinePredictionEvaluator()
        )

        # Drift Detection

        self.drift_detector = DriftDetector()

        # Categorical Transition Drift Detection

        self.transition_drift_detector = (
            TransitionDriftDetector()
        )

        # Parallel Transition Adaptation

        self.transition_adaptation = TransitionAdaptation(
            states=list(MachineState)
        )

        # Adaptation Manager

        self.adaptation_manager = AdaptationManager(
            drift_detector=self.drift_detector,
            adaptation_callback=self._adapt_behaviour_model,
            transition_drift_detector=(
                self.transition_drift_detector
            ),
            transition_adaptation=self.transition_adaptation,
        )

        # Event Receiver

        self.event_receiver = EventReceiver(
            self.state_synchronizer,
            self.behaviour_estimator,
            self.prediction_validator,
            self.online_prediction_evaluator,
            self.adaptation_manager,
            self.behaviour_estimator.get_markov_chain(),
        )

        # Prediction Engine

        self.prediction_engine = PredictionEngine(
            self.behaviour_estimator.get_markov_chain(),
            rng=prediction_rng,
        )

        # P1 prediction strategy configuration.
        #
        # Both open-loop and rolling predictions use this
        # exact same configuration.
        #
        # P1.1 will explicitly configure:
        #   Markov: most_probable_state
        #   Duration: sampling
        #   Behaviour: global

        self.p1_prediction_strategies = {
            "markov_strategy": "most_probable_state",
            "duration_strategy": "sampling",
            "behaviour_strategy": "worker_conditioned",
            "horizons": (2.0, 5.0, 10.0),
            "interval_coverage": 0.90,
        }

        # Rolling Prediction Callback

        self.event_receiver.set_prediction_callback(
            self.predict_next_transition
        )

        # Current Operating Mode

        self.mode = "TRAINING"

        # Adaptation Initially Disabled

        self.event_receiver.disable_adaptation()

    # =====================================================
    # Behavioural Adaptation Callback
    # =====================================================

    def _adapt_behaviour_model(
        self,
        transition,
        evidence,
    ):

        if (
            transition is None
            or len(transition) != 2
        ):
            return False

        current_state = transition[0]
        next_state = transition[1]

        return self.behaviour_estimator.adapt_to_drift(
            current_state=current_state,
            next_state=next_state,
            evidence=evidence,
        )

    # =====================================================
    # Event Interface
    # =====================================================

    def receive(
        self,
        event,
    ):

        return self.event_receiver.receive(event)

    # =====================================================
    # General / Open-Loop Prediction
    # =====================================================

    def predict(
        self,
        prediction_steps=10,
        store_predictions=True,
    ):
       

        trajectory = self.prediction_engine.predict(
            operational_state=self.operational_state,
            behaviour_model=(
                self.behaviour_estimator.get_behaviour_model()
            ),
            prediction_steps=prediction_steps,
            **self.p1_prediction_strategies,
        )

        if store_predictions:
            self.prediction_validator.store_predictions(
                trajectory
            )

        return trajectory

    # =====================================================
    # Rolling One-Step Prediction
    # =====================================================

    def predict_next_transition(self):
       

        trajectory = self.prediction_engine.predict(
            operational_state=self.operational_state,
            behaviour_model=(
                self.behaviour_estimator.get_behaviour_model()
            ),
            prediction_steps=1,
            **self.p1_prediction_strategies,
        )

        if len(trajectory) == 0:

            self.online_prediction_evaluator.set_prediction(
                None
            )

            return None

        prediction = trajectory[0]

        self.online_prediction_evaluator.set_prediction(
            prediction
        )

        return prediction

    # =====================================================
    # P1: Configure Prediction Strategies
    # =====================================================

    def configure_p1_prediction(
        self,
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

        valid_duration = {
            "sampling",
            "survival_hazard",
        }

        valid_behaviour = {
            "worker_conditioned",
            "global",
        }

        if markov_strategy not in valid_markov:
            raise ValueError(
                f"Invalid Markov strategy: {markov_strategy}"
            )

        if duration_strategy not in valid_duration:
            raise ValueError(
                f"Invalid duration strategy: {duration_strategy}"
            )

        if behaviour_strategy not in valid_behaviour:
            raise ValueError(
                f"Invalid behaviour strategy: {behaviour_strategy}"
            )

        interval_coverage = float(interval_coverage)

        if not 0.0 < interval_coverage < 1.0:
            raise ValueError(
                "interval_coverage must be between 0 and 1."
            )

        horizons = tuple(float(h) for h in horizons)

        if any(
            h < 0.0 for h in horizons
        ):
            raise ValueError(
                "Prediction horizons cannot be negative."
            )

        self.p1_prediction_strategies = {
            "markov_strategy": markov_strategy,
            "duration_strategy": duration_strategy,
            "behaviour_strategy": behaviour_strategy,
            "horizons": horizons,
            "interval_coverage": interval_coverage,
        }

    # =====================================================
    # Rolling Prediction Control
    # =====================================================

    def start_rolling_prediction(self):

        self.event_receiver.enable_rolling_prediction()

        return self.predict_next_transition()

    def stop_rolling_prediction(self):

        self.event_receiver.disable_rolling_prediction()

    # =====================================================
    # P1: Rolling Online Learning and Prediction
    # =====================================================

    def start_rolling_online_learning(self):
        

        self.stop_rolling_prediction()

        # Use cumulative observations.

        self.behaviour_estimator.disable_sliding_window()

        # Enable learning.

        self.event_receiver.enable_learning()

        # Enable validation.

        self.event_receiver.enable_validation()

        # Disable adaptation.

        self.event_receiver.disable_adaptation()

        # Reset online evaluation statistics.

        self.online_prediction_evaluator.reset()

        # Enable rolling predictions.

        self.event_receiver.enable_rolling_prediction()

        self.mode = "ROLLING_ONLINE_LEARNING"

        return self.predict_next_transition()

    # =====================================================
    # P1.1: Rolling Prediction with Frozen Behaviour Model
    # =====================================================

    def start_rolling_frozen_validation(self):
        

        # Stop any previously active rolling process.

        self.stop_rolling_prediction()

        # Keep cumulative behavioural model configuration.

        self.behaviour_estimator.disable_sliding_window()

        # Freeze the trained behavioural model.

        self.event_receiver.disable_learning()

        # Validate each rolling prediction against the next
        # actual observed transition.

        self.event_receiver.enable_validation()

        # P1.1 excludes drift-triggered adaptation.

        self.event_receiver.disable_adaptation()

        # Start with clean evaluation statistics.

        self.online_prediction_evaluator.reset()

        # Enable rolling prediction.

        self.event_receiver.enable_rolling_prediction()

        self.mode = "ROLLING_FROZEN_VALIDATION"

        # Generate the initial prediction from the trained model.

        return self.predict_next_transition()

    # =====================================================
    # Training Mode
    # =====================================================

    def start_training(self):

        self.stop_rolling_prediction()

        # Cumulative behavioural learning.

        self.behaviour_estimator.disable_sliding_window()

        # Enable learning.

        self.event_receiver.enable_learning()

        # Disable validation.

        self.event_receiver.disable_validation()

        # Disable adaptation.

        self.event_receiver.disable_adaptation()

        self.mode = "TRAINING"

    # =====================================================
    # Frozen Validation
    # =====================================================

    def start_frozen_validation(self):

        self.stop_rolling_prediction()

        # No sliding-window learning.

        self.behaviour_estimator.disable_sliding_window()

        # Freeze learning.

        self.event_receiver.disable_learning()

        # Enable validation.

        self.event_receiver.enable_validation()

        # Disable adaptation.

        self.event_receiver.disable_adaptation()

        # Reset evaluation state.

        self.online_prediction_evaluator.reset()

        self.mode = "FROZEN_VALIDATION"

    # =====================================================
    # Adaptive Validation
    # =====================================================

    def start_adaptive_validation(self):

        self.stop_rolling_prediction()

        # Cumulative behavioural learning.

        self.behaviour_estimator.disable_sliding_window()

        # Enable learning.

        self.event_receiver.enable_learning()

        # Enable validation.

        self.event_receiver.enable_validation()

        # Enable adaptation.

        self.event_receiver.enable_adaptation()

        # Reset evaluation state.

        self.online_prediction_evaluator.reset()

        # Reset CUSUM / adaptation statistics.

        self.adaptation_manager.reset()

        self.mode = "ADAPTIVE_VALIDATION"

    # =====================================================
    # Sliding-Window Adaptive Validation
    # =====================================================

    def start_sliding_window_adaptive_validation(
        self,
        window_size=20,
    ):

        self.stop_rolling_prediction()

        # Enable sliding window.

        self.behaviour_estimator.enable_sliding_window(
            window_size=window_size
        )

        # Enable learning.

        self.event_receiver.enable_learning()

        # Enable validation.

        self.event_receiver.enable_validation()

        # Enable adaptation.

        self.event_receiver.enable_adaptation()

        # Reset evaluation state.

        self.online_prediction_evaluator.reset()

        # Reset adaptation state.

        self.adaptation_manager.reset()

        self.mode = "SLIDING_WINDOW_ADAPTIVE_VALIDATION"

    # =====================================================
    # Learning Control
    # =====================================================

    def freeze_learning(self):

        self.event_receiver.disable_learning()

    def resume_learning(self):

        self.event_receiver.enable_learning()

    # =====================================================
    # Accessors
    # =====================================================

    def get_operational_state(self):

        return self.operational_state

    def get_behaviour_model(self):

        return self.behaviour_estimator.get_behaviour_model()

    def get_prediction_validator(self):

        return self.prediction_validator

    def get_online_prediction_evaluator(self):

        return self.online_prediction_evaluator

    def get_adaptation_manager(self):

        return self.adaptation_manager

    def get_drift_detector(self):

        return self.drift_detector

    # =====================================================
    # Adaptation Diagnostics
    # =====================================================

    def get_adaptation_summary(self):

        return (
            self.adaptation_manager
            .get_transition_summary()
        )

    def get_transition_drift_summary(self):

        return (
            self.adaptation_manager
            .get_transition_drift_summary()
        )

    def get_transition_adaptation_summary(self):

        return (
            self.adaptation_manager
            .get_transition_adaptation_summary()
        )

    def get_prediction_results(self):

        return self.online_prediction_evaluator.get_metrics()

    def get_validation_results(self):

        return self.prediction_validator.evaluate()

    def get_transition_monitoring_history(self):

        return (
            self.adaptation_manager
            .get_transition_monitoring_history()
        )

    def get_transition_adaptation_history(self):

        return (
            self.adaptation_manager
            .get_transition_adaptation_history()
        )

    def get_mode(self):

        return self.mode

    def get_sliding_window_size(self):

        return self.behaviour_estimator.get_window_size()

    def is_sliding_window_enabled(self):

        return self.behaviour_estimator.is_sliding_window_enabled()

    def is_adaptation_enabled(self):

        return self.adaptation_manager.is_enabled()
