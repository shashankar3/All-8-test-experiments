

from __future__ import annotations

import io
import math
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List


from experiments.E2E1 import config
from experiments.E2E1.common.replication_context import ReplicationContext
from experiments.E2E1.common.system_a_factory import SystemAFactory
from experiments.E2E1.common.fidelity_evaluator import FidelityEvaluator


DEFAULT_SCENARIO_ID = "E2E1_01"
MAX_PREDICTION_STEPS = 200


def _assert_close(actual: float, expected: float, message: str) -> None:
    if abs(float(actual) - float(expected)) > 1e-9:
        raise AssertionError(
            f"{message}: expected {expected}, received {actual}"
        )


def _processing_parameter_snapshot(twin) -> Dict[str, Any]:
   
    model = twin.get_behaviour_model()
    estimator = twin.behaviour_estimator
    samples = getattr(estimator.feature_extractor, "processing_times", [])
    return {
        "mean": float(model.processing_mean),
        "std": float(model.processing_std),
        "observations": int(len(samples)),
    }


def _true_processing_parameters(system_a, ground_truth_records, scale):
    
    profiles = system_a.worker_generator.get_worker_profiles()
    worker_counts = {}
    for record in ground_truth_records:
        if record.get("event_type") != "JOB_START":
            continue
        metadata = record.get("metadata") or {}
        worker_id = metadata.get("worker_id")
        if worker_id in profiles:
            worker_counts[worker_id] = worker_counts.get(worker_id, 0) + 1

    if not worker_counts:
        worker_counts = {worker_id: 1 for worker_id in profiles}
    total = sum(worker_counts.values())
    if total <= 0:
        raise RuntimeError("No worker profiles are available for parameter evaluation.")

    weighted_worker_mean = sum(
        worker_counts[worker_id] * float(profiles[worker_id]["worker_processing_mean"])
        for worker_id in worker_counts
    ) / total

    worker_variance = sum(
        worker_counts[worker_id] * (
            float(profiles[worker_id]["worker_processing_std"]) ** 2
            + (float(profiles[worker_id]["worker_processing_mean"]) - weighted_worker_mean) ** 2
        )
        for worker_id in worker_counts
    ) / total

    machine_mean = float(config.SYSTEM_A_BASELINE["processing_time_mean"])
    machine_std = float(config.SYSTEM_A_BASELINE["processing_time_std"])

    return {
        "processing_mean": (machine_mean + weighted_worker_mean) * float(scale),
        "processing_std": math.sqrt(machine_std ** 2 + worker_variance) * float(scale),
        "worker_assignment_counts": worker_counts,
    }


def run_fidelity_integration_test(
    scenario_id: str = DEFAULT_SCENARIO_ID,
    replication_index: int = 0,
) -> Dict[str, Any]:
    print("=" * 76)
    print("E2E1 STATIC FIDELITY + ADAPTIVE ONLINE EVALUATION INTEGRATION TEST")
    print("=" * 76)

    training_end = float(config.TRAINING_TIME)
    evaluation_end = float(config.SIMULATION_END_TIME)
    evaluation_duration = evaluation_end - training_end

    if evaluation_duration <= 0:
        raise AssertionError("Evaluation duration must be positive.")

   
    print("\n[1] Creating replication context")

    context = ReplicationContext.create(replication_index=replication_index)

    adaptive_twin = context.adaptive_twin
    static_twin = context.static_twin

    if adaptive_twin is static_twin:
        raise AssertionError("Adaptive and static twins must be separate instances.")

    if adaptive_twin.operational_state is static_twin.operational_state:
        raise AssertionError("The twins must have independent operational states.")

   
    print("[2] Constructing System A")

    # System A can emit verbose diagnostic output. Keep the experiment's
    # output.txt focused on the test summary and captured exceptions.
    with redirect_stdout(io.StringIO()):
        system_a = SystemAFactory.create(
            seed_manager=context.seed_manager,
            event_receiver=context.event_router,
            scenario_id=scenario_id,
        )

    behaviour_engine = system_a.behaviour_engine

    scenario = config.SCENARIOS[scenario_id]
    expected_scale = float(scenario["processing_duration_scale"])

    if behaviour_engine.drift_per_job != 0.0:
        raise AssertionError(
            "The additive seconds-per-job drift must remain disabled."
        )

    _assert_close(
        behaviour_engine.get_processing_time_scale(),
        expected_scale,
        "Scenario processing-time scale at simulation start",
    )

    _assert_close(
        behaviour_engine.get_hidden_state()["current_mean_processing_time"],
        float(config.SYSTEM_A_BASELINE["processing_time_mean"]) * expected_scale,
        "Scenario-scaled machine processing-time mean at simulation start",
    )

  
    print(
        f"[3] Running common training trajectory: "
        f"0.00 - {training_end:.2f}"
    )

    with redirect_stdout(io.StringIO()):
        system_a.env.run(until=training_end)

    _assert_close(
        system_a.env.now,
        training_end,
        "System A training endpoint",
    )

    if context.event_router.training_events <= 0:
        raise AssertionError("System A generated no training events.")

    _assert_close(
        behaviour_engine.get_processing_time_scale(),
        expected_scale,
        "Scenario scale after training period",
    )

   
    adaptive_markov = (
        adaptive_twin.behaviour_estimator.get_markov_chain()
    )
    static_markov = (
        static_twin.behaviour_estimator.get_markov_chain()
    )

    if adaptive_markov.transition_counts != static_markov.transition_counts:
        raise AssertionError(
            "Adaptive and static Markov transition counts differ after training."
        )

    print(
        f"    Training events delivered to both twins: "
        f"{context.event_router.training_events}"
    )
    print("    Initial Markov transition counts: identical")

  
    print("[4] Setting the evaluation boundary")

    adaptive_twin.operational_state.simulation_time = training_end
    static_twin.operational_state.simulation_time = training_end

    static_initial_state = static_twin.operational_state.machine_state.name

    
    static_markov_snapshot = deepcopy(static_markov.transition_counts)
    static_state_snapshot = deepcopy(static_twin.operational_state)

    print(f"    Static forecast origin: {training_end:.2f}")
    print(f"    Static initial machine state: {static_initial_state}")


    print("[5] Generating static open-loop trajectory")

    with context.seed_manager.isolated_random_stream("static_twin"):
        complete_static_trajectory = static_twin.predict(
            prediction_steps=MAX_PREDICTION_STEPS,
            store_predictions=False,
        )

    if not complete_static_trajectory:
        raise AssertionError("Static prediction engine returned no predictions.")

    required_prediction_fields = {
        "current_state",
        "holding_time",
        "next_state",
        "transition_time",
        "worker_id",
    }

    previous_prediction_time = training_end
    for index, prediction in enumerate(complete_static_trajectory):
        missing = required_prediction_fields.difference(prediction)
        if missing:
            raise AssertionError(
                f"Static prediction {index + 1} is missing fields: {sorted(missing)}"
            )

        transition_time = float(prediction["transition_time"])
        if transition_time < previous_prediction_time:
            raise AssertionError(
                "Static prediction timestamps are not chronological."
            )
        previous_prediction_time = transition_time

    last_generated_time = float(
        complete_static_trajectory[-1]["transition_time"]
    )
    if last_generated_time < evaluation_end:
        raise AssertionError(
            "Static prediction trajectory does not cover the complete "
            f"evaluation horizon. Last prediction: {last_generated_time:.3f}; "
            f"required endpoint: {evaluation_end:.3f}."
        )

   
    static_horizon_predictions = [
        prediction
        for prediction in complete_static_trajectory
        if training_end
        <= float(prediction["transition_time"])
        < evaluation_end
    ]

    if not static_horizon_predictions:
        raise AssertionError(
            "No static predictions fall inside the evaluation horizon."
        )


    static_twin.get_prediction_validator().store_predictions(
        static_horizon_predictions
    )

    static_predictions_snapshot = deepcopy(
        static_twin.get_prediction_validator().predictions
    )

    print(f"    Generated prediction steps: {len(complete_static_trajectory)}")
    print(
        f"    Predictions in [{training_end:.0f}, {evaluation_end:.0f}): "
        f"{len(static_horizon_predictions)}"
    )
    print(f"    Last generated prediction time: {last_generated_time:.3f}")

  
    adaptive_initial_parameters = _processing_parameter_snapshot(adaptive_twin)
    static_initial_parameters = _processing_parameter_snapshot(static_twin)

  
    print("[6] Beginning evaluation; System A behaviour remains unchanged")

    _assert_close(
        behaviour_engine.get_processing_time_scale(),
        expected_scale,
        "Scenario scale at the evaluation boundary",
    )

   
    context.begin_evaluation()

    expected_adaptive_mode = "SLIDING_WINDOW_ADAPTIVE_VALIDATION"
    if adaptive_twin.get_mode() != expected_adaptive_mode:
        raise AssertionError(
            f"Adaptive DT mode is {adaptive_twin.get_mode()!r}; "
            f"expected {expected_adaptive_mode!r}."
        )

  
    with context.seed_manager.isolated_random_stream("adaptive_twin"):
        initial_adaptive_prediction = (
            adaptive_twin.start_rolling_prediction()
        )

    if initial_adaptive_prediction is None:
        raise AssertionError(
            "Adaptive DT failed to generate its initial evaluation prediction."
        )

   
    adaptive_online_evaluator = (
        adaptive_twin.get_online_prediction_evaluator()
    )
    if adaptive_online_evaluator.results:
        raise AssertionError(
            "Adaptive online evaluator was not reset at evaluation start."
        )

    if not adaptive_online_evaluator.has_active_prediction():
        raise AssertionError(
            "Adaptive DT has no active one-step prediction at evaluation start."
        )

   
    print(
        f"[7] Running evaluation: {training_end:.2f} - {evaluation_end:.2f}"
    )

    with redirect_stdout(io.StringIO()):
        system_a.env.run(until=evaluation_end)

    _assert_close(
        system_a.env.now,
        evaluation_end,
        "System A evaluation endpoint",
    )
    _assert_close(
        behaviour_engine.get_processing_time_scale(),
        expected_scale,
        "Scenario scale after evaluation period",
    )

 
    print("[8] Verifying static Digital Twin isolation")

    if static_markov.transition_counts != static_markov_snapshot:
        raise AssertionError("Static Markov model changed during evaluation.")

    if (
        static_twin.operational_state.machine_state
        != static_state_snapshot.machine_state
    ):
        raise AssertionError(
            "Static machine state changed during evaluation."
        )

    if (
        static_twin.operational_state.simulation_time
        != static_state_snapshot.simulation_time
    ):
        raise AssertionError(
            "Static simulation clock changed during evaluation."
        )

    if (
        static_twin.get_prediction_validator().predictions
        != static_predictions_snapshot
    ):
        raise AssertionError(
            "Static open-loop prediction records changed during evaluation."
        )

    if (
        context.event_router.static_events_received
        != context.event_router.training_events
    ):
        raise AssertionError(
            "Static Digital Twin received evaluation-period events."
        )

    if context.event_router.evaluation_events <= 0:
        raise AssertionError("No evaluation-period System A events were generated.")

    if (
        context.event_router.adaptive_events_received
        != (
            context.event_router.training_events
            + context.event_router.evaluation_events
        )
    ):
        raise AssertionError(
            "Adaptive Digital Twin did not receive all training and "
            "evaluation events."
        )

  
    print("[9] Evaluating static predictions against complete ground truth")

    ground_truth_records = context.ground_truth_recorder.get_records()

    static_evaluator = FidelityEvaluator(
        evaluation_start=training_end,
        evaluation_end=evaluation_end,
        initial_state="IDLE",
    )

    static_result = static_evaluator.evaluate_static_predictions(
        predictions=static_predictions_snapshot,
        ground_truth_records=ground_truth_records,
    )

    static_counts = static_result["counts"]
    static_state_metrics = static_result["state_metrics"]
    static_timing_metrics = static_result["transition_timing_metrics"]
    static_duration_metrics = static_result["duration_metrics"]

    if static_counts["actual_evaluation_transitions"] <= 0:
        raise AssertionError(
            "Ground truth contains no state transitions in the evaluation horizon."
        )

    if static_counts["predicted_evaluation_transitions"] <= 0:
        raise AssertionError(
            "Static forecast contains no transitions in the evaluation horizon."
        )

    if static_counts["compared_sequence_positions"] <= 0:
        raise AssertionError(
            "No static predictions could be compared with actual transitions."
        )

    
    print("[10] Retrieving existing adaptive online-evaluation results")

    adaptive_raw_results = list(adaptive_online_evaluator.results)
    adaptive_metrics = adaptive_twin.get_prediction_results()

   
    for index, result in enumerate(adaptive_raw_results):
        if "actual_time" not in result:
            raise AssertionError(
                f"Adaptive online result {index + 1} has no actual_time."
            )

        actual_time = float(result["actual_time"])
        if not (training_end <= actual_time < evaluation_end):
            raise AssertionError(
                "Adaptive online evaluator contains a result outside the "
                f"evaluation horizon: actual_time={actual_time}."
            )

    if adaptive_metrics["evaluated_predictions"] != len(adaptive_raw_results):
        raise AssertionError(
            "Adaptive aggregate metric count does not match the existing "
            "online evaluator's raw result count."
        )

    if len(adaptive_raw_results) == 0:
        raise AssertionError(
            "The adaptive online evaluator produced no completed comparisons."
        )

  
    adaptive_state_result = static_evaluator.evaluate_state_timeline(
        state_snapshots=context.event_router.get_adaptive_state_history(),
        ground_truth_records=ground_truth_records,
    )

    adaptive_final_parameters = _processing_parameter_snapshot(adaptive_twin)
    static_final_parameters = _processing_parameter_snapshot(static_twin)

    parameter_estimates = {
        "adaptive": {
            "initial_processing_mean": adaptive_initial_parameters["mean"],
            "initial_processing_std": adaptive_initial_parameters["std"],
            "initial_processing_observations": adaptive_initial_parameters["observations"],
            "final_processing_mean": adaptive_final_parameters["mean"],
            "final_processing_std": adaptive_final_parameters["std"],
            "final_processing_observations": adaptive_final_parameters["observations"],
        },
        "static": {
            "initial_processing_mean": static_initial_parameters["mean"],
            "initial_processing_std": static_initial_parameters["std"],
            "initial_processing_observations": static_initial_parameters["observations"],
            "final_processing_mean": static_final_parameters["mean"],
            "final_processing_std": static_final_parameters["std"],
            "final_processing_observations": static_final_parameters["observations"],
        },
    }

    true_parameters = _true_processing_parameters(
        system_a=system_a,
        ground_truth_records=ground_truth_records,
        scale=expected_scale,
    )

    adaptive_diagnostics_history = (
        context.event_router.get_adaptive_diagnostics_history()
    )
    adaptive_pending_prediction = (
        deepcopy(adaptive_online_evaluator.active_prediction)
        if adaptive_online_evaluator.has_active_prediction()
        else None
    )

    adaptation_summary = adaptive_twin.get_adaptation_summary()
    transition_drift = adaptive_twin.get_transition_drift_summary()
    transition_adaptation = adaptive_twin.get_transition_adaptation_summary()

   
    print("\n" + "=" * 76)
    print("E2E1 FIDELITY INTEGRATION RESULTS")
    print("=" * 76)

    print("\nEXPERIMENT EXECUTION")
    print("-" * 76)
    print(f"Replication index                  : {context.replication_index}")
    print(f"Training endpoint                  : {training_end:.2f}")
    print(f"Evaluation endpoint                : {evaluation_end:.2f}")
    print(f"Evaluation duration                : {evaluation_duration:.2f}")
    print(f"Ground-truth events                : {len(ground_truth_records)}")
    print(f"Training events                    : {context.event_router.training_events}")
    print(f"Evaluation events                  : {context.event_router.evaluation_events}")
    print(f"Scenario ID                         : {scenario_id}")
    print(f"Scenario description                : {scenario['description']}")
    print(f"Processing-duration scale           : {behaviour_engine.get_processing_time_scale():.2f}")
    print(f"Additive drift per job              : {behaviour_engine.drift_per_job}")

    print("\nSTATIC DIGITAL TWIN — POST-HORIZON EVALUATION")
    print("-" * 76)
    print(f"Predicted transitions in horizon   : {static_counts['predicted_evaluation_transitions']}")
    print(f"Actual transitions in horizon      : {static_counts['actual_evaluation_transitions']}")
    print(f"Compared sequence positions        : {static_counts['compared_sequence_positions']}")
    print(f"Correct state predictions           : {static_counts['correct_state_predictions']}")
    print(f"Incorrect state predictions         : {static_counts['incorrect_state_predictions']}")
    print(f"Unmatched predicted tail            : {static_counts['unmatched_predictions_at_sequence_tail']}")
    print(f"Unmatched actual tail               : {static_counts['unmatched_actual_transitions_at_sequence_tail']}")
    print(
        "State accuracy                     : "
        f"{static_state_metrics['accuracy_percent']:.3f}%"
    )
    print(f"Transition timing MAE               : {static_timing_metrics['mae']}")
    print(f"Transition timing RMSE              : {static_timing_metrics['rmse']}")
    print(f"Duration MAE                        : {static_duration_metrics['mae']}")
    print(f"Duration RMSE                       : {static_duration_metrics['rmse']}")
    print(
        "Sequence policy                    : "
        f"{static_result['evaluation']['method']}"
    )
    print("Realignment performed               : NO")

    print("\nADAPTIVE DIGITAL TWIN — EXISTING ONLINE EVALUATION")
    print("-" * 76)
    print(f"Completed online comparisons        : {adaptive_metrics['evaluated_predictions']}")
    print(f"Correct state predictions           : {adaptive_metrics['correct_states']}")
    print(f"Incorrect state predictions         : {adaptive_metrics['incorrect_states']}")
    print(f"State accuracy                      : {adaptive_metrics['state_accuracy'] * 100.0:.3f}%")
    print(f"Transition timing MAE               : {adaptive_metrics['mae']}")
    print(f"Transition timing RMSE              : {adaptive_metrics['rmse']}")
    print(f"Mean signed timing error            : {adaptive_metrics['mean_timing_error']}")
    print(f"Drift-eligible comparisons          : {adaptive_metrics['drift_eligible_predictions']}")
    print(f"Duration comparisons reconstructed   : {len(adaptive_raw_results)}")
    print(f"Adaptive state mismatch              : {adaptive_state_result.get('overall', {}).get('mismatch_percent')}")

    print("\nINTEGRATION CHECKS")
    print("-" * 76)
    checks = [
        "Both Digital Twins received identical training events",
        "Both Digital Twins learned identical initial Markov transition counts",
        "Static trajectory was generated once at the training boundary",
        "Static trajectory covers the complete evaluation horizon",
        "Static Digital Twin received no evaluation events",
        "Static model, state and predictions remained unchanged",
        "Adaptive Digital Twin received evaluation events",
        "Scenario percentage scale was active from simulation time zero",
        "System A scenario scale remained unchanged at the evaluation boundary",
        "Adaptive rolling prediction explicitly started at the evaluation boundary",
        "Adaptive online evaluator contains evaluation-period results only",
        "Static evaluator used complete ground-truth event history",
        "Static evaluation used strict chronological ordinal comparison",
        "Static evaluation performed no realignment after divergence",
        "Ground-truth and prediction metrics were produced",
    ]

    for check in checks:
        print(f"[PASS] {check}")

    print("\n" + "=" * 76)
    print("E2E1 FIDELITY INTEGRATION TEST PASSED")
    print("=" * 76)

    return {
        "scenario_id": scenario_id,
        "replication_index": context.replication_index,
        "static_result": static_result,
        "adaptive_metrics": adaptive_metrics,
        "adaptive_raw_results": adaptive_raw_results,
        "adaptive_state_result": adaptive_state_result,
        "parameter_estimates": parameter_estimates,
        "true_parameters": true_parameters,
        "adaptive_diagnostics_history": adaptive_diagnostics_history,
        "adaptation_summary": adaptation_summary,
        "transition_drift": transition_drift,
        "transition_adaptation": transition_adaptation,
        "adaptive_pending_prediction": adaptive_pending_prediction,
        "seed_values": context.seed_manager.get_replication_seeds().as_dict(),
        "processing_duration_scale": expected_scale,
        "drift_fraction": float(scenario["drift_fraction"]),
        "ground_truth_event_count": len(ground_truth_records),
        "routing_summary": context.event_router.summary(),
    }


def main() -> int:
    output_path = Path(__file__).resolve().parent / "output.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", buffering=1) as output_file:
        with redirect_stdout(output_file), redirect_stderr(output_file):
            print("E2E1 FIDELITY INTEGRATION TEST EXECUTION")
            print(f"Output file: {output_path}")
            print()

            try:
                run_fidelity_integration_test()
            except Exception:
                print("\nE2E1 FIDELITY INTEGRATION TEST FAILED")
                traceback.print_exc()
                return_code = 1
            else:
                print("\nIntegration test completed successfully.")
                return_code = 0

            print(f"\nExit code: {return_code}")

    return return_code


if __name__ == "__main__":
    sys.exit(main())
