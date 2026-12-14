

import sys
import traceback

from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy

from experiments.E2E1 import config

from experiments.E2E1.common.replication_context import (
    ReplicationContext,
)

from experiments.E2E1.common.system_a_factory import (
    SystemAFactory,
)




PROCESSING_TIME_SCALE = 1.20

MAX_PREDICTION_STEPS = 1000




def run_prediction_integration_test():

    print("=" * 70)
    print("E2E1 STATIC PREDICTION INTEGRATION TEST")
    print("=" * 70)

    training_end = float(config.TRAINING_TIME)
    evaluation_end = float(config.SIMULATION_END_TIME)

    evaluation_duration = (
        evaluation_end - training_end
    )

 

    print("\n[1] Creating replication context")

    context = ReplicationContext.create(
        replication_index=0
    )

 

    print("[2] Constructing System A")

    system_a = SystemAFactory.create(
        seed_manager=context.seed_manager,
        event_receiver=context.event_router,
    )

    behaviour_engine = system_a.behaviour_engine

  

    print(
        f"[3] Running training period: "
        f"0 - {training_end:.2f}"
    )

    system_a.env.run(
        until=training_end
    )

    if system_a.env.now != training_end:
        raise AssertionError(
            "System A did not reach the training boundary."
        )

    if context.event_router.training_events == 0:
        raise AssertionError(
            "No training events were generated."
        )

   

    print("[4] Checking learned training models")

    adaptive_markov = (
        context.adaptive_twin
        .behaviour_estimator
        .get_markov_chain()
    )

    static_markov = (
        context.static_twin
        .behaviour_estimator
        .get_markov_chain()
    )

    if (
        adaptive_markov.transition_counts
        != static_markov.transition_counts
    ):
        raise AssertionError(
            "The twins have different Markov transition "
            "counts after receiving identical training events."
        )

    print(
        "    Training Markov transition counts: identical"
    )

  

    print("[5] Setting static forecast origin")

    static_twin = context.static_twin

    adaptive_twin = context.adaptive_twin

    static_twin.operational_state.simulation_time = (
        training_end
    )

    adaptive_twin.operational_state.simulation_time = (
        training_end
    )

    static_initial_state = (
        static_twin.operational_state.machine_state
    )

    static_initial_worker = (
        static_twin.operational_state.current_worker_id
    )

    print(
        f"    Forecast origin: {training_end:.2f}"
    )

    print(
        f"    Initial machine state: "
        f"{static_initial_state.name}"
    )

    print(
        f"    Initial worker: "
        f"{static_initial_worker}"
    )

  

    print("[6] Generating static open-loop prediction")

    with context.seed_manager.isolated_random_stream(
        "static_twin"
    ):

        complete_trajectory = static_twin.predict(
            prediction_steps=MAX_PREDICTION_STEPS,
            store_predictions=False,
        )

    if not complete_trajectory:
        raise AssertionError(
            "The prediction engine returned an empty trajectory."
        )



    print("[7] Validating predicted trajectory")

    previous_time = training_end

    for index, prediction in enumerate(
        complete_trajectory
    ):

        required_fields = {
            "current_state",
            "next_state",
            "holding_time",
            "transition_time",
            "worker_id",
        }

        missing_fields = (
            required_fields - prediction.keys()
        )

        if missing_fields:
            raise AssertionError(
                f"Prediction {index + 1} is missing "
                f"fields: {missing_fields}"
            )

        transition_time = float(
            prediction["transition_time"]
        )

        if transition_time < previous_time:
            raise AssertionError(
                "Predicted transition timestamps are "
                "not monotonically increasing."
            )

        previous_time = transition_time

 

    horizon_predictions = [
        prediction
        for prediction in complete_trajectory
        if (
            training_end
            <= float(prediction["transition_time"])
            <= evaluation_end
        )
    ]

    last_generated_time = float(
        complete_trajectory[-1]["transition_time"]
    )

    if last_generated_time < evaluation_end:
        raise AssertionError(
            "The generated trajectory does not cover the "
            "complete evaluation horizon. "
            f"Last predicted transition: {last_generated_time:.2f}; "
            f"required endpoint: {evaluation_end:.2f}."
        )

    if not horizon_predictions:
        raise AssertionError(
            "No predicted transitions fall within the "
            "evaluation horizon."
        )

    
    static_twin.get_prediction_validator().store_predictions(
        horizon_predictions
    )

    stored_predictions = (
        static_twin
        .get_prediction_validator()
        .predictions
    )

    if len(stored_predictions) != len(horizon_predictions):
        raise AssertionError(
            "Stored prediction count does not match "
            "the evaluation-horizon prediction count."
        )

  

    static_predictions_snapshot = deepcopy(
        stored_predictions
    )

    static_transition_counts_snapshot = deepcopy(
        static_markov.transition_counts
    )

    static_operational_state_snapshot = deepcopy(
        static_twin.operational_state
    )

   

    print("[8] Applying controlled +20% drift")

    if behaviour_engine.drift_per_job != 0.0:
        raise AssertionError(
            "Gradual drift per job must remain disabled."
        )

    behaviour_engine.set_processing_time_scale(
        PROCESSING_TIME_SCALE
    )

    context.begin_evaluation()



    print(
        f"[9] Running evaluation period: "
        f"{training_end:.2f} - {evaluation_end:.2f}"
    )

    system_a.env.run(
        until=evaluation_end
    )

    if system_a.env.now != evaluation_end:
        raise AssertionError(
            "System A did not reach the evaluation endpoint."
        )

   

    print("[10] Checking static Digital Twin isolation")

    if (
        static_twin.operational_state.machine_state
        != static_operational_state_snapshot.machine_state
    ):
        raise AssertionError(
            "Static Digital Twin machine state changed "
            "during evaluation."
        )

    if (
        static_twin.operational_state.simulation_time
        != static_operational_state_snapshot.simulation_time
    ):
        raise AssertionError(
            "Static Digital Twin simulation time changed "
            "during evaluation."
        )

    if (
        static_markov.transition_counts
        != static_transition_counts_snapshot
    ):
        raise AssertionError(
            "Static Markov model changed during evaluation."
        )

    if (
        static_twin
        .get_prediction_validator()
        .predictions
        != static_predictions_snapshot
    ):
        raise AssertionError(
            "Static open-loop predictions changed during evaluation."
        )

   

    if (
        context.event_router.static_events_received
        != context.event_router.training_events
    ):
        raise AssertionError(
            "Static DT received unexpected evaluation events."
        )

    if (
        context.event_router.evaluation_events == 0
    ):
        raise AssertionError(
            "No evaluation events were generated."
        )

    if (
        context.event_router.adaptive_events_received
        != (
            context.event_router.training_events
            + context.event_router.evaluation_events
        )
    ):
        raise AssertionError(
            "Adaptive DT did not receive all evaluation events."
        )

   

    print()
    print("=" * 70)
    print("STATIC PREDICTION INTEGRATION RESULTS")
    print("=" * 70)

    print(
        f"Training endpoint                 : "
        f"{training_end:.2f}"
    )

    print(
        f"Evaluation endpoint               : "
        f"{evaluation_end:.2f}"
    )

    print(
        f"Evaluation duration               : "
        f"{evaluation_duration:.2f}"
    )

    print(
        f"Maximum prediction steps          : "
        f"{MAX_PREDICTION_STEPS}"
    )

    print(
        f"Generated prediction steps        : "
        f"{len(complete_trajectory)}"
    )

    print(
        f"Predictions within horizon        : "
        f"{len(horizon_predictions)}"
    )

    print(
        f"Last generated transition time    : "
        f"{last_generated_time:.2f}"
    )

    print(
        f"First in-horizon transition       : "
        f"{horizon_predictions[0]['transition_time']:.2f}"
    )

    print(
        f"Last in-horizon transition        : "
        f"{horizon_predictions[-1]['transition_time']:.2f}"
    )

    print(
        f"Static prediction origin          : "
        f"{static_operational_state_snapshot.simulation_time:.2f}"
    )

    print(
        f"Static machine state              : "
        f"{static_twin.operational_state.machine_state.name}"
    )

    print(
        f"Static model unchanged            : "
        f"YES"
    )

    print(
        f"Static prediction unchanged       : "
        f"YES"
    )

    print(
        f"Static evaluation events received : "
        f"0"
    )

    print(
        f"Adaptive evaluation events        : "
        f"{context.event_router.evaluation_events}"
    )

    print(
        f"Gradual drift per job             : "
        f"{behaviour_engine.drift_per_job}"
    )

    print(
        f"Controlled processing scale       : "
        f"{behaviour_engine.get_processing_time_scale():.2f}"
    )

    print()
    print("CHECKS")
    print("-" * 70)

    checks = [
        "Identical Markov learning during training",
        "Static prediction generated at training boundary",
        "Prediction trajectory has valid fields",
        "Prediction timestamps are chronological",
        "Trajectory covers the complete evaluation horizon",
        "Only horizon-relevant predictions stored",
        "Static model remains unchanged",
        "Static operational state remains unchanged",
        "Static prediction remains unchanged",
        "Static DT receives no evaluation events",
        "Adaptive DT receives evaluation events",
        "Gradual drift remains disabled",
        "Controlled +20% drift applied",
    ]

    for check in checks:
        print(f"[PASS] {check}")

    print()
    print("=" * 70)
    print("STATIC PREDICTION INTEGRATION TEST PASSED")
    print("=" * 70)

    return {
        "generated_prediction_steps": len(
            complete_trajectory
        ),
        "horizon_prediction_steps": len(
            horizon_predictions
        ),
        "last_generated_time": last_generated_time,
        "evaluation_duration": evaluation_duration,
    }



def main():

    output_path = (
        Path(__file__).resolve().parent
        / "output.txt"
    )

    test_failed = False

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        with redirect_stdout(output_file), redirect_stderr(
            output_file
        ):

            print("=" * 70)
            print("E2E1 PREDICTION TEST EXECUTION")
            print("=" * 70)

            print(
                f"Output file: {output_path}"
            )

            print()

            try:
                run_prediction_integration_test()

            except Exception:

                test_failed = True

                print()
                print("=" * 70)
                print("PREDICTION INTEGRATION TEST FAILED")
                print("=" * 70)

                traceback.print_exc()

            else:

                print()
                print(
                    "Prediction integration test completed successfully."
                )

    if test_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
