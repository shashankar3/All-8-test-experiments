import sys
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr


import io
from contextlib import redirect_stdout

from experiments.E2E1 import config

from experiments.E2E1.common.replication_context import (
    ReplicationContext,
)

from experiments.E2E1.common.system_a_factory import (
    SystemAFactory,
)


def attach_event_capture(twin, captured_events):


    original_receive = twin.receive

    def captured_receive(event):
        captured_events.append(
            (
                event.event_id,
                float(event.timestamp),
            )
        )

        return original_receive(event)

    twin.receive = captured_receive


def run_integration_test():
 

    print("=" * 70)
    print("E2E1 SYSTEM A INTEGRATION TEST")
    print("=" * 70)

    training_end = float(config.TRAINING_TIME)
    evaluation_end = float(config.SIMULATION_END_TIME)



    context = ReplicationContext.create(
        replication_index=0
    )

    assert context.adaptive_twin is not context.static_twin

    assert (
        context.adaptive_twin.operational_state
        is not context.static_twin.operational_state
    )

 

    adaptive_received = []
    static_received = []

    attach_event_capture(
        context.adaptive_twin,
        adaptive_received,
    )

    attach_event_capture(
        context.static_twin,
        static_received,
    )

  

    with redirect_stdout(io.StringIO()):

        system_a = SystemAFactory.create(
            seed_manager=context.seed_manager,
            event_receiver=context.event_router,
        )

        behaviour_engine = (
            system_a.behaviour_engine
        )

     

        assert behaviour_engine.drift_per_job == 0.0

        assert (
            behaviour_engine.get_processing_time_scale()
            == 1.0
        )

        initial_hidden_mean = (
            behaviour_engine.get_hidden_state()[
                "current_mean_processing_time"
            ]
        )

      

        system_a.env.run(
            until=training_end
        )

        assert system_a.env.now == training_end

        training_event_count = (
            context.event_router.training_events
        )

        assert training_event_count > 0, (
            "No training events were generated."
        )

    
        assert adaptive_received == static_received, (
            "Adaptive and static twins did not receive "
            "identical training events."
        )

        assert all(
            timestamp < training_end
            for _, timestamp in static_received
        ), (
            "Static DT received an event outside training."
        )

       
        assert behaviour_engine.drift_per_job == 0.0

        assert (
            behaviour_engine.get_hidden_state()[
                "current_mean_processing_time"
            ]
            == initial_hidden_mean
        ), (
            "Machine mean changed despite gradual drift "
            "being disabled."
        )

      

        behaviour_engine.set_processing_time_scale(
            1.20
        )

        assert (
            behaviour_engine.get_processing_time_scale()
            == 1.20
        )

       
        context.begin_evaluation()

        assert (
            context.adaptive_twin.get_mode()
            == "SLIDING_WINDOW_ADAPTIVE_VALIDATION"
        )

      

        system_a.env.run(
            until=evaluation_end
        )

        assert system_a.env.now == evaluation_end

   

    recorder_events = (
        context.ground_truth_recorder.get_records()
    )

    system_a_events = (
        system_a.workstation.event_log
    )

    assert len(recorder_events) == len(system_a_events), (
        "Ground-truth recorder and System A event log "
        "contain different numbers of events."
    )

    assert (
        context.event_router.total_events
        == len(system_a_events)
    )

   
    assert (
        len(static_received)
        == context.event_router.training_events
    )

    
    assert (
        len(adaptive_received)
        == (
            context.event_router.training_events
            + context.event_router.evaluation_events
        )
    )

   
    assert all(
        timestamp < training_end
        for _, timestamp in static_received
    )

   
    expected_adaptive_events = [
        (
            event.event_id,
            float(event.timestamp),
        )
        for event in system_a_events
        if float(event.timestamp) < evaluation_end
    ]

    assert adaptive_received == expected_adaptive_events, (
        "Adaptive DT did not receive the complete "
        "training and evaluation event stream."
    )

   

    assert behaviour_engine.drift_per_job == 0.0

    assert (
        behaviour_engine.get_processing_time_scale()
        == 1.20
    )

   

    assert system_a.env.now == evaluation_end

   

    routing = context.event_router.summary()

    print()
    print("INTEGRATION TEST RESULTS")
    print("-" * 70)

    print(
        f"Replication index             : "
        f"{context.replication_index}"
    )

    print(
        f"Simulation endpoint           : "
        f"{system_a.env.now:.2f}"
    )

    print(
        f"Training events                : "
        f"{routing['training_events']}"
    )

    print(
        f"Evaluation events              : "
        f"{routing['evaluation_events']}"
    )

    print(
        f"Total System A events          : "
        f"{routing['total_events']}"
    )

    print(
        f"Ground-truth recorded events   : "
        f"{context.ground_truth_recorder.event_count}"
    )

    print(
        f"Adaptive DT received           : "
        f"{len(adaptive_received)}"
    )

    print(
        f"Static DT received             : "
        f"{len(static_received)}"
    )

    print(
        f"Gradual drift per job          : "
        f"{behaviour_engine.drift_per_job}"
    )

    print(
        f"Final processing-time scale    : "
        f"{behaviour_engine.get_processing_time_scale():.2f}"
    )

    print(
        f"Adaptive DT mode                : "
        f"{context.adaptive_twin.get_mode()}"
    )

    print(
        f"Static DT mode                  : "
        f"{context.static_twin.get_mode()}"
    )

    print()
    print("CHECKS")
    print("-" * 70)

    checks = [
        "Independent Digital Twin instances",
        "Identical training event delivery",
        "Static DT isolated during evaluation",
        "Adaptive DT receives evaluation events",
        "Ground-truth recorder captures all events",
        "Gradual drift per job disabled",
        "Controlled +20% drift applied",
        "Simulation reaches evaluation endpoint",
    ]

    for check in checks:
        print(f"[PASS] {check}")

    print()
    print("=" * 70)
    print("INTEGRATION TEST PASSED")
    print("=" * 70)

    return {
        "replication_index": context.replication_index,
        "routing": routing,
        "adaptive_received": len(adaptive_received),
        "static_received": len(static_received),
        "gradual_drift_per_job": (
            behaviour_engine.drift_per_job
        ),
        "processing_time_scale": (
            behaviour_engine.get_processing_time_scale()
        ),
    }



def main():
   

    output_path = (
        Path(__file__).resolve().parent / "output.txt"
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
            print("E2E1 INTEGRATION TEST EXECUTION")
            print("=" * 70)
            print(f"Output file: {output_path}")
            print()

            try:
                run_integration_test()

            except Exception:
                test_failed = True

                print()
                print("=" * 70)
                print("INTEGRATION TEST FAILED")
                print("=" * 70)

                traceback.print_exc()

            else:
                print()
                print("Integration test completed successfully.")

    if test_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

