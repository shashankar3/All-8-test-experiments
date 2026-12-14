


import csv
import json
import logging
import math
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.L3.config.experiment_config import (
    EXPERIMENT_NAME,
    STATES,
    SAMPLE_SIZES,
    NUM_REPLICATIONS,
    BASE_RANDOM_SEED,
    INITIAL_STATE,
    HELD_OUT_TRANSITIONS,
    create_output_directories,
    validate_configuration,
)

from experiments.L3.config.transition_matrix import (
    get_ground_truth_matrix,
)

from common_model.models.machine_state import MachineState

from experiments.L3.system_a.transition_generator import (
    TransitionGenerator,
)

from experiments.L3.system_a.event_adapter import (
    EventAdapter,
)

from experiments.L3.system_b.learner_interface import (
    L3LearnerInterface,
)

from experiments.L3.evaluation.baseline import (
    get_uniform_structural_baseline,
)

from experiments.L3.evaluation.evaluator import (
    evaluate_transition_matrix,
    get_allowed_transitions,
)

from experiments.L3.evaluation.metrics import (
    mean_absolute_error_over_allowed_edges,
    maximum_transition_probability_error,
    held_out_frequency_error,
    held_out_log_loss,
    held_out_zero_probability_diagnostics,
)

from experiments.L3.evaluation.statistical_analysis import (
    calculate_statistics,
)




RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_FILE = RESULTS_DIR / "reports" / "output.txt"



def configure_logging():
  

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def run_with_output_capture():


    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    try:
        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8",
            buffering=1,
        ) as log_file:

            try:
                sys.stdout = log_file
                sys.stderr = log_file

                print("=" * 72)
                print(f"L3 experiment output: {EXPERIMENT_NAME}")
                print(f"Output file: {OUTPUT_FILE}")
                print("=" * 72)

                main()

            except KeyboardInterrupt:
                print("\nExperiment interrupted by user.")
                raise SystemExit(130)

            except Exception:
                print("\nEXPERIMENT FAILED — COMPLETE TRACEBACK")
                traceback.print_exc()
                raise SystemExit(1)

            finally:
                log_file.flush()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr




def state_name(state):
   

    if hasattr(state, "name"):
        return state.name

    return str(state).split(".")[-1]


def normalise_matrix(matrix):
    

    normalised = {}

    for state, row in matrix.items():
        source = state_name(state)
        normalised[source] = {}

        for next_state, probability in row.items():
            destination = state_name(next_state)
            normalised[source][destination] = float(probability)

    return normalised


def matrix_to_json(matrix):
   

    if not isinstance(matrix, Mapping):
        raise TypeError(
            "Expected a mapping when serialising a matrix."
        )

    result = {}

    for state, row in matrix.items():
        source = state_name(state)

        if not isinstance(row, Mapping):
            raise TypeError(
                f"Expected a nested mapping for state {source}; "
                f"received {type(row).__name__}."
            )

        result[source] = {}

        for next_state, value in row.items():
            destination = state_name(next_state)

            if isinstance(value, (np.integer, int)):
                result[source][destination] = int(value)
            else:
                result[source][destination] = float(value)

    return result




def save_json(data, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


def save_csv(rows, path):
  

    if not rows:
        logging.warning("No rows to save for %s", path)
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = []

    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


def get_transition_pairs(sequence):
  

    return [
        (
            state_name(transition.from_state),
            state_name(transition.to_state),
        )
        for transition in sequence.transitions
    ]


def mean_finite_value(values):
  

    valid_values = []

    for value in values.values():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue

        if math.isfinite(numeric_value):
            valid_values.append(numeric_value)

    if not valid_values:
        return float("nan")

    return float(np.mean(valid_values))


def finite_float(value):


    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")

    return result



def generate_sequences(seed):
   

    initial_state = MachineState[INITIAL_STATE]

    training_generator = TransitionGenerator(
        seed=seed,
        initial_state=initial_state,
    )

    held_out_generator = TransitionGenerator(
        seed=seed + 1_000_000,
        initial_state=initial_state,
    )

    training_sequence = training_generator.generate(
        max(SAMPLE_SIZES)
    )

    held_out_sequence = held_out_generator.generate(
        HELD_OUT_TRANSITIONS
    )

    return training_sequence, held_out_sequence




def run_system_b(training_sequence, sample_sizes):
   

    learner = L3LearnerInterface()
    learner.reset()

    adapter = EventAdapter()

    events = adapter.convert_sequence(training_sequence)

    if len(events) != len(training_sequence.transitions):
        raise RuntimeError(
            "Event count does not match generated transition count."
        )

    results = {}
    event_index = 0
    expected_states = training_sequence.state_sequence

    for sample_size in sorted(sample_sizes):

        if sample_size > len(events):
            raise RuntimeError(
                f"Requested sample size {sample_size}, "
                f"but only {len(events)} events are available."
            )

        for index in range(event_index, sample_size):

            event_result = learner.receive_event(events[index])

            if not isinstance(event_result, dict):
                raise RuntimeError(
                    "System B returned an unexpected result "
                    f"for event {index + 1}: {event_result!r}"
                )

            reconstructed_state = event_result.get("new_state")

            if reconstructed_state is None:
                raise RuntimeError(
                    f"System B returned no new state for "
                    f"event {index + 1}."
                )

            reconstructed_state = state_name(reconstructed_state)
            expected_state = state_name(expected_states[index + 1])

            if reconstructed_state != expected_state:
                raise RuntimeError(
                    "System B state reconstruction mismatch "
                    f"at transition {index + 1}: "
                    f"expected {expected_state}, "
                    f"received {reconstructed_state}."
                )

        event_index = sample_size

        learned_matrix = normalise_matrix(
            learner.get_transition_matrix()
        )

        observed_count = learner.get_total_transitions()

        if observed_count != sample_size:
            raise RuntimeError(
                f"Expected {sample_size} learned transitions, "
                f"but System B recorded {observed_count}."
            )

        results[sample_size] = {
            "matrix": learned_matrix,
            "observed_transitions": observed_count,
            "current_state": learner.get_current_state(),
        }

    return results




def validate_state_reconstruction(
    training_sequence,
    learner_results,
):
   

    expected_transitions = len(training_sequence.transitions)

    for sample_size, result in learner_results.items():
        if result["observed_transitions"] != sample_size:
            raise RuntimeError(
                f"Transition count mismatch at sample size {sample_size}."
            )

    if expected_transitions < max(learner_results):
        raise RuntimeError(
            "Generated sequence is shorter than the largest sample size."
        )




def evaluate_replication(
    replication,
    seed,
    training_sequence,
    held_out_sequence,
    learner_results,
    ground_truth,
    baseline_matrix,
    allowed_transitions,
):
   

    rows = []
    matrix_outputs = {}

    held_out_pairs = get_transition_pairs(held_out_sequence)
    training_pairs = get_transition_pairs(training_sequence)

    for sample_size in SAMPLE_SIZES:

        learned_matrix = normalise_matrix(
            learner_results[sample_size]["matrix"]
        )

        

        evaluation = evaluate_transition_matrix(
            estimated_matrix=learned_matrix,
            ground_truth_matrix=ground_truth,
            training_transitions=training_pairs[:sample_size],
            held_out_transitions=held_out_pairs,
        )

        learned_mae = finite_float(
            evaluation["primary_mae"]
        )

        learned_max_error = finite_float(
            evaluation["maximum_probability_error"]
        )

        learned_row_errors = evaluation["row_wise_mae"]

        learned_frequency_by_state = evaluation[
            "held_out_frequency_error"
        ]

        learned_frequency_error = mean_finite_value(
            learned_frequency_by_state
        )

        learned_log_loss = finite_float(
            evaluation["held_out_log_loss"]
        )

        # Diagnostics are calculated by the evaluator.
        learned_zero_diagnostics = evaluation[
            "held_out_zero_probability_diagnostics"
        ]

        # Held-out counts are generated by the evaluator.
        held_out_counts = evaluation[
            "held_out_transition_counts"
        ]

   

        baseline_mae = mean_absolute_error_over_allowed_edges(
            baseline_matrix,
            ground_truth,
            allowed_transitions,
        )

        baseline_max_error = maximum_transition_probability_error(
            baseline_matrix,
            ground_truth,
            allowed_transitions,
        )

      
        baseline_frequency_by_state = held_out_frequency_error(
            baseline_matrix,
            held_out_counts,
            allowed_transitions,
        )

        baseline_frequency_error = mean_finite_value(
            baseline_frequency_by_state
        )

        baseline_log_loss = held_out_log_loss(
            baseline_matrix,
            held_out_pairs,
        )

        baseline_zero_diagnostics = (
            held_out_zero_probability_diagnostics(
                baseline_matrix,
                held_out_pairs,
            )
        )

      

        row = {
            "replication": replication,
            "seed": seed,
            "sample_size": sample_size,

            "learned_mae": learned_mae,
            "learned_max_error": learned_max_error,
            "learned_held_out_frequency_error": (
                learned_frequency_error
            ),
            "learned_held_out_log_loss": learned_log_loss,

            "baseline_mae": finite_float(baseline_mae),
            "baseline_max_error": finite_float(baseline_max_error),
            "baseline_held_out_frequency_error": (
                finite_float(baseline_frequency_error)
            ),
            "baseline_held_out_log_loss": finite_float(
                baseline_log_loss
            ),

            # New diagnostics: learned matrix.
            "learned_zero_probability_count": int(
                learned_zero_diagnostics["zero_probability_count"]
            ),
            "learned_zero_probability_fraction": finite_float(
                learned_zero_diagnostics["zero_probability_fraction"]
            ),

            # New diagnostics: baseline matrix.
            "baseline_zero_probability_count": int(
                baseline_zero_diagnostics["zero_probability_count"]
            ),
            "baseline_zero_probability_fraction": finite_float(
                baseline_zero_diagnostics["zero_probability_fraction"]
            ),
        }

  

        dominant = evaluation["dominant_transition_agreement"]
        row["learned_dominant_agreement_all_states"] = finite_float(
            dominant["all_state_agreement"]
        )
        row["learned_dominant_agreement_non_forced_states"] = finite_float(
            dominant["non_forced_state_agreement"]
        )
        row["learned_dominant_tie_count"] = int(
            dominant["learned_tie_count"]
        )

        for state in STATES:
            row[f"ground_truth_dominant_next_{state}"] = (
                dominant["ground_truth_dominant"][state]
            )
            row[f"learned_dominant_next_{state}"] = (
                dominant["estimated_dominant"][state]
            )
            row[f"dominant_agreement_{state}"] = int(
                dominant["state_agreement"][state]
            )

        # Preserve state-specific learned MAE.
        for state, error in learned_row_errors.items():
            row[f"row_mae_{state}"] = finite_float(error)

        # Preserve state-specific learned frequency errors.
        for state, error in learned_frequency_by_state.items():
            row[f"learned_frequency_error_{state}"] = (
                finite_float(error)
            )

   
        for state, error in baseline_frequency_by_state.items():
            row[f"baseline_frequency_error_{state}"] = (
                finite_float(error)
            )

        rows.append(row)

    
        matrix_outputs[sample_size] = {
            "learned": learned_matrix,
            "ground_truth": ground_truth,
            "baseline": baseline_matrix,
            "training_transition_counts": evaluation[
                "training_transition_counts"
            ],
            "held_out_transition_counts": held_out_counts,
            "evaluation": evaluation,
        }

    return rows, matrix_outputs



def aggregate_results(raw_rows):
    

    metrics = [
        "learned_mae",
        "learned_max_error",
        "learned_held_out_frequency_error",
        "learned_held_out_log_loss",

        "baseline_mae",
        "baseline_max_error",
        "baseline_held_out_frequency_error",
        "baseline_held_out_log_loss",

        # New zero-probability diagnostics.
        "learned_zero_probability_count",
        "learned_zero_probability_fraction",
        "baseline_zero_probability_count",
        "baseline_zero_probability_fraction",

        # Dominant-transition agreement against System A ground truth.
        "learned_dominant_agreement_all_states",
        "learned_dominant_agreement_non_forced_states",
        "learned_dominant_tie_count",
    ] + [f"dominant_agreement_{state}" for state in STATES]

    aggregated = []

    for sample_size in SAMPLE_SIZES:

        sample_rows = [
            row
            for row in raw_rows
            if row["sample_size"] == sample_size
        ]

        summary = {
            "sample_size": sample_size,
            "replications": len(sample_rows),
        }

        for metric in metrics:

            values = [
                row[metric]
                for row in sample_rows
            ]

            finite_values = [
                value
                for value in values
                if math.isfinite(float(value))
            ]

            if not finite_values:
                summary[f"{metric}_mean"] = float("nan")
                summary[f"{metric}_std"] = float("nan")
                summary[f"{metric}_ci_lower"] = float("nan")
                summary[f"{metric}_ci_upper"] = float("nan")
                continue

            stats = calculate_statistics(finite_values)

            for key, value in stats.items():
                summary[f"{metric}_{key}"] = finite_float(value)

        aggregated.append(summary)

    return aggregated




def plot_metric(
    aggregated,
    metric,
    title,
    ylabel,
    filename,
):
   

    if not aggregated:
        logging.warning(
            "Skipping plot %s: no aggregated data.",
            filename,
        )
        return

    sample_sizes = [
        row["sample_size"]
        for row in aggregated
    ]

    learned_means = [
        row.get(f"{metric}_mean", float("nan"))
        for row in aggregated
    ]

    learned_lower = [
        row.get(f"{metric}_ci_lower", float("nan"))
        for row in aggregated
    ]

    learned_upper = [
        row.get(f"{metric}_ci_upper", float("nan"))
        for row in aggregated
    ]

    baseline_metric = (
        "baseline_" + metric.removeprefix("learned_")
    )

    baseline_means = [
        row.get(f"{baseline_metric}_mean", float("nan"))
        for row in aggregated
    ]

    plt.figure(figsize=(9, 6))

    plt.plot(
        sample_sizes,
        learned_means,
        marker="o",
        label="System B learned matrix",
    )

    plt.fill_between(
        sample_sizes,
        learned_lower,
        learned_upper,
        alpha=0.2,
    )

    finite_baseline = [
        value
        for value in baseline_means
        if math.isfinite(float(value))
    ]

    if finite_baseline:
        plt.axhline(
            y=finite_baseline[0],
            linestyle="--",
            label="Uniform structural baseline",
        )

    plt.xlabel("Observed training transitions")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(sample_sizes)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = RESULTS_DIR / "plots" / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_dominant_transition_agreement(aggregated):
    
    if not aggregated:
        return

    sample_sizes = [row["sample_size"] for row in aggregated]
    series = [
        ("learned_dominant_agreement_all_states", "All five states"),
        (
            "learned_dominant_agreement_non_forced_states",
            "Four non-forced states",
        ),
    ]

    plt.figure(figsize=(9, 6))
    for metric, label in series:
        means = [100.0 * row.get(f"{metric}_mean", float("nan")) for row in aggregated]
        lower = [100.0 * row.get(f"{metric}_ci_lower", float("nan")) for row in aggregated]
        upper = [100.0 * row.get(f"{metric}_ci_upper", float("nan")) for row in aggregated]
        plt.plot(sample_sizes, means, marker="o", label=label)
        plt.fill_between(sample_sizes, lower, upper, alpha=0.18)

    plt.xlabel("Observed training transitions")
    plt.ylabel("Dominant transition agreement (%)")
    plt.title("Dominant Transition Agreement: System B vs System A")
    plt.xticks(sample_sizes)
    plt.ylim(-2, 102)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = RESULTS_DIR / "plots" / "dominant_transition_agreement.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_transition_matrix(
    matrix,
    title,
    filename,
):


    matrix = normalise_matrix(matrix)

    values = np.array([
        [
            matrix.get(state, {}).get(next_state, 0.0)
            for next_state in STATES
        ]
        for state in STATES
    ])

    plt.figure(figsize=(8, 6))

    image = plt.imshow(
        values,
        cmap="viridis",
        vmin=0,
        vmax=1,
    )

    plt.colorbar(
        image,
        label="Transition probability",
    )

    plt.xticks(
        range(len(STATES)),
        STATES,
        rotation=35,
        ha="right",
    )

    plt.yticks(
        range(len(STATES)),
        STATES,
    )

    for i in range(len(STATES)):
        for j in range(len(STATES)):
            plt.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if values[i, j] < 0.5 else "black",
            )

    plt.xlabel("Next state")
    plt.ylabel("Current state")
    plt.title(title)
    plt.tight_layout()

    output_path = RESULTS_DIR / "plots" / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=300)
    plt.close()




def main():

    configure_logging()

    logging.info("=" * 65)
    logging.info("STARTING %s", EXPERIMENT_NAME)
    logging.info("=" * 65)

    create_output_directories()
    validate_configuration()

    # --------------------------------------------------------
    # Ground truth and baseline
    # --------------------------------------------------------

    ground_truth = normalise_matrix(
        get_ground_truth_matrix()
    )

    baseline_matrix = normalise_matrix(
        get_uniform_structural_baseline()
    )

    allowed_transitions = get_allowed_transitions()

    # --------------------------------------------------------
    # Save reference matrices
    # --------------------------------------------------------

    save_json(
        matrix_to_json(ground_truth),
        RESULTS_DIR / "matrices" / "ground_truth_matrix.json",
    )

    save_json(
        matrix_to_json(baseline_matrix),
        RESULTS_DIR / "matrices" / "uniform_structural_baseline.json",
    )

    # --------------------------------------------------------
    # Replications
    # --------------------------------------------------------

    raw_rows = []
    example_matrices = {}
    successful_replications = 0

    for replication in range(1, NUM_REPLICATIONS + 1):

        seed = BASE_RANDOM_SEED + replication

        logging.info(
            "Replication %d/%d | Seed: %d",
            replication,
            NUM_REPLICATIONS,
            seed,
        )

        training_sequence, held_out_sequence = generate_sequences(
            seed
        )

        learner_results = run_system_b(
            training_sequence,
            SAMPLE_SIZES,
        )

        validate_state_reconstruction(
            training_sequence,
            learner_results,
        )

        replication_rows, matrix_outputs = evaluate_replication(
            replication=replication,
            seed=seed,
            training_sequence=training_sequence,
            held_out_sequence=held_out_sequence,
            learner_results=learner_results,
            ground_truth=ground_truth,
            baseline_matrix=baseline_matrix,
            allowed_transitions=allowed_transitions,
        )

        raw_rows.extend(replication_rows)

        if replication == 1:
            example_matrices = matrix_outputs

        successful_replications += 1

        logging.info(
            "Replication %d completed successfully.",
            replication,
        )

    # --------------------------------------------------------
    # Save raw results
    # --------------------------------------------------------

    save_csv(
        raw_rows,
        RESULTS_DIR / "raw" / "l3_transition_learning_raw.csv",
    )

    # --------------------------------------------------------
    # Aggregate statistics
    # --------------------------------------------------------

    aggregated = aggregate_results(raw_rows)

    save_csv(
        aggregated,
        RESULTS_DIR / "aggregated" /
        "l3_transition_learning_aggregated.csv",
    )

    # --------------------------------------------------------
    # Save representative matrices
    # --------------------------------------------------------

    for sample_size, matrices in example_matrices.items():

        save_json(
            matrix_to_json(matrices["learned"]),
            RESULTS_DIR / "matrices" /
            f"learned_matrix_n{sample_size}.json",
        )

        save_json(
            matrix_to_json(matrices["training_transition_counts"]),
            RESULTS_DIR / "matrices" /
            f"training_transition_counts_n{sample_size}.json",
        )

        save_json(
            matrix_to_json(matrices["held_out_transition_counts"]),
            RESULTS_DIR / "matrices" /
            f"held_out_transition_counts_n{sample_size}.json",
        )

    # --------------------------------------------------------
    # Generate metric plots
    # --------------------------------------------------------

    plot_metric(
        aggregated,
        "learned_mae",
        "Transition Probability MAE vs Sample Size",
        "Mean Absolute Error",
        "learned_mae_vs_sample_size.png",
    )

    plot_metric(
        aggregated,
        "learned_max_error",
        "Maximum Transition Probability Error vs Sample Size",
        "Maximum Absolute Error",
        "maximum_error_vs_sample_size.png",
    )

    plot_metric(
        aggregated,
        "learned_held_out_frequency_error",
        "Held-out Transition Frequency Error",
        "Mean Absolute Frequency Error",
        "held_out_frequency_error.png",
    )

    plot_metric(
        aggregated,
        "learned_held_out_log_loss",
        "Held-out Log Loss vs Sample Size",
        "Negative Log-Likelihood",
        "held_out_log_loss.png",
    )

   

    plot_dominant_transition_agreement(aggregated)

    # --------------------------------------------------------
    # Generate representative matrix plots
    # --------------------------------------------------------

    for sample_size, matrices in example_matrices.items():

        plot_transition_matrix(
            matrices["learned"],
            f"Learned Transition Matrix (N={sample_size})",
            f"learned_matrix_n{sample_size}.png",
        )

    # --------------------------------------------------------
    # Completion report
    # --------------------------------------------------------

    logging.info("=" * 65)
    logging.info("L3 EXPERIMENT COMPLETED")
    logging.info(
        "Successful replications: %d",
        successful_replications,
    )
    logging.info("Sample sizes: %s", SAMPLE_SIZES)
    logging.info("Raw results: %s", RESULTS_DIR / "raw")
    logging.info("Aggregated results: %s", RESULTS_DIR / "aggregated")
    logging.info("Matrices: %s", RESULTS_DIR / "matrices")
    logging.info("Plots: %s", RESULTS_DIR / "plots")
    logging.info("Full output: %s", OUTPUT_FILE)
    logging.info("=" * 65)


if __name__ == "__main__":
    run_with_output_capture()

