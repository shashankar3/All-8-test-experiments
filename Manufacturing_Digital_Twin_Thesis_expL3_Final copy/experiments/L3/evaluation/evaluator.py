


from collections import defaultdict
from typing import Dict, Iterable, Mapping, Optional, Tuple

from experiments.L3.config.experiment_config import STATES
from common_model.models.machine_state import MachineState
from common_model.models.state_transitions import StateTransitions

from experiments.L3.evaluation.metrics import (
    mean_absolute_error_over_allowed_edges,
    maximum_transition_probability_error,
    row_wise_mae,
    held_out_frequency_error,
    held_out_log_loss,
    held_out_zero_probability_diagnostics,
    dominant_transition_agreement,
)


Matrix = Mapping[str, Mapping[str, float]]
Transition = Tuple[str, str]


def get_allowed_transitions() -> list[Transition]:


    allowed = []

    for current_name in STATES:
        current_state = MachineState[current_name]

        for next_state in StateTransitions.allowed_next_states(current_state):
            allowed.append((current_name, next_state.name))

    return allowed


def count_transitions(
    transitions: Iterable[Transition],
) -> Dict[str, Dict[str, int]]:
    """Count observed transitions, grouped by their starting state."""

    counts = {
        state: {destination: 0 for destination in STATES}
        for state in STATES
    }

    for current_state, next_state in transitions:
        if current_state not in STATES or next_state not in STATES:
            raise ValueError(
                f"Unknown state transition: {current_state} -> {next_state}"
            )

        if not StateTransitions.is_valid(
            MachineState[current_state],
            MachineState[next_state],
        ):
            raise ValueError(
                f"Structurally invalid transition: "
                f"{current_state} -> {next_state}"
            )

        counts[current_state][next_state] += 1

    return counts


def evaluate_transition_matrix(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
    training_transitions: Iterable[Transition],
    held_out_transitions: Optional[Iterable[Transition]] = None,
) -> Dict:
  

    training_transitions = list(training_transitions)
    allowed_transitions = get_allowed_transitions()

    if not training_transitions:
        raise ValueError("Training transition sequence is empty.")

    training_counts = count_transitions(training_transitions)

    result = {
        "number_of_training_transitions": len(training_transitions),

        "training_transition_counts": training_counts,

        "primary_mae": mean_absolute_error_over_allowed_edges(
            estimated_matrix,
            ground_truth_matrix,
            allowed_transitions,
        ),

        "maximum_probability_error": maximum_transition_probability_error(
            estimated_matrix,
            ground_truth_matrix,
            allowed_transitions,
        ),

        "row_wise_mae": row_wise_mae(
            estimated_matrix,
            ground_truth_matrix,
            allowed_transitions,
        ),

        "dominant_transition_agreement": dominant_transition_agreement(
            estimated_matrix,
            ground_truth_matrix,
            allowed_transitions,
        ),
    }

    if held_out_transitions is not None:
        held_out_transitions = list(held_out_transitions)

        if not held_out_transitions:
            raise ValueError("Held-out transition sequence is empty.")

        held_out_counts = count_transitions(held_out_transitions)

        result["number_of_held_out_transitions"] = len(
            held_out_transitions
        )

        result["held_out_transition_counts"] = held_out_counts

        result["held_out_frequency_error"] = held_out_frequency_error(
            estimated_matrix,
            held_out_counts,
            allowed_transitions,
        )

        result["held_out_log_loss"] = held_out_log_loss(
            estimated_matrix,
            held_out_transitions,
        )

        result["held_out_zero_probability_diagnostics"] = (
            held_out_zero_probability_diagnostics(
                estimated_matrix,
                held_out_transitions,
            )
        )
    return result
