


import math
from typing import Dict, Iterable, Mapping, Tuple

from experiments.L3.config.experiment_config import STATES


Matrix = Mapping[str, Mapping[str, float]]


def _validate_matrix(matrix: Matrix, name: str) -> None:
   

    for state in STATES:
        if state not in matrix:
            raise ValueError(f"{name} is missing row: {state}")

        for destination in STATES:
            if destination not in matrix[state]:
                raise ValueError(
                    f"{name} is missing entry: {state} -> {destination}"
                )

            probability = matrix[state][destination]

            if not isinstance(probability, (int, float)):
                raise TypeError(
                    f"{name}: probability for {state} -> {destination} "
                    "must be numeric."
                )

            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"{name}: invalid probability for {state} -> "
                    f"{destination}: {probability}"
                )


def mean_absolute_transition_error(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
) -> float:
   

    _validate_matrix(estimated_matrix, "Estimated matrix")
    _validate_matrix(ground_truth_matrix, "Ground-truth matrix")

    errors = []

    for current_state in STATES:
        for next_state in STATES:
            true_probability = ground_truth_matrix[current_state][next_state]

          
            if true_probability > 0.0:
                estimated_probability = estimated_matrix[current_state][next_state]
                errors.append(abs(estimated_probability - true_probability))

    if not errors:
        raise ValueError("No transitions found for MAE calculation.")

    return sum(errors) / len(errors)


def transition_probability_errors(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
    allowed_transitions: Iterable[Tuple[str, str]],
) -> Dict[str, float]:
   

    _validate_matrix(estimated_matrix, "Estimated matrix")
    _validate_matrix(ground_truth_matrix, "Ground-truth matrix")

    errors = {}

    for current_state, next_state in allowed_transitions:
        key = f"{current_state}->{next_state}"

        errors[key] = abs(
            estimated_matrix[current_state][next_state]
            - ground_truth_matrix[current_state][next_state]
        )

    if not errors:
        raise ValueError("No permitted transitions supplied.")

    return errors


def mean_absolute_error_over_allowed_edges(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
    allowed_transitions: Iterable[Tuple[str, str]],
) -> float:


    errors = transition_probability_errors(
        estimated_matrix,
        ground_truth_matrix,
        allowed_transitions,
    )

    return sum(errors.values()) / len(errors)


def maximum_transition_probability_error(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
    allowed_transitions: Iterable[Tuple[str, str]],
) -> float:
  

    errors = transition_probability_errors(
        estimated_matrix,
        ground_truth_matrix,
        allowed_transitions,
    )

    return max(errors.values())


def row_wise_mae(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
    allowed_transitions: Iterable[Tuple[str, str]],
) -> Dict[str, float]:
   

    allowed_transitions = list(allowed_transitions)

    _validate_matrix(estimated_matrix, "Estimated matrix")
    _validate_matrix(ground_truth_matrix, "Ground-truth matrix")

    result = {}

    for current_state in STATES:
        destinations = [
            next_state
            for source_state, next_state in allowed_transitions
            if source_state == current_state
        ]

        if not destinations:
            result[current_state] = float("nan")
            continue

        errors = [
            abs(
                estimated_matrix[current_state][next_state]
                - ground_truth_matrix[current_state][next_state]
            )
            for next_state in destinations
        ]

        result[current_state] = sum(errors) / len(errors)

    return result


def held_out_frequency_error(
    predicted_matrix: Matrix,
    held_out_transition_counts: Mapping[str, Mapping[str, int]],
    allowed_transitions: Iterable[Tuple[str, str]],
) -> Dict[str, float]:
  

    _validate_matrix(predicted_matrix, "Predicted matrix")

    allowed_transitions = list(allowed_transitions)

    result = {}

    for current_state in STATES:

        permitted_destinations = [
            next_state
            for source_state, next_state in allowed_transitions
            if source_state == current_state
        ]

        if not permitted_destinations:
            result[current_state] = float("nan")
            continue

        row_counts = held_out_transition_counts.get(
            current_state, {}
        )

        total = sum(
            row_counts.get(next_state, 0)
            for next_state in permitted_destinations
        )

        if total == 0:
            result[current_state] = float("nan")
            continue

        errors = []

        for next_state in permitted_destinations:

            observed_frequency = (
                row_counts.get(next_state, 0) / total
            )

            predicted_probability = (
                predicted_matrix[current_state][next_state]
            )

            errors.append(
                abs(predicted_probability - observed_frequency)
            )

        result[current_state] = sum(errors) / len(errors)

    return result


def held_out_log_loss(
    predicted_matrix: Matrix,
    held_out_transitions: Iterable[Tuple[str, str]],
    epsilon: float = 1e-12,
) -> float:
  

    _validate_matrix(predicted_matrix, "Predicted matrix")

    transitions = list(held_out_transitions)

    if not transitions:
        raise ValueError("Held-out transition sequence is empty.")

    total_loss = 0.0

    for current_state, next_state in transitions:
        probability = predicted_matrix[current_state][next_state]
        total_loss -= math.log(max(probability, epsilon))

    return total_loss / len(transitions)

    
def held_out_zero_probability_diagnostics(
    predicted_matrix: Matrix,
    held_out_transitions: Iterable[Tuple[str, str]],
) -> Dict[str, float]:
   

    _validate_matrix(predicted_matrix, "Predicted matrix")

    transitions = list(held_out_transitions)

    if not transitions:
        raise ValueError("Held-out transition sequence is empty.")

    zero_probability_count = sum(
        1
        for current_state, next_state in transitions
        if predicted_matrix[current_state][next_state] == 0.0
    )

    total_transitions = len(transitions)

    return {
        "zero_probability_count": zero_probability_count,
        "zero_probability_fraction": (
            zero_probability_count / total_transitions
        ),
    }

def dominant_transition_agreement(
    estimated_matrix: Matrix,
    ground_truth_matrix: Matrix,
    allowed_transitions: Iterable[Tuple[str, str]],
) -> Dict[str, object]:
  
    _validate_matrix(estimated_matrix, "Estimated matrix")
    _validate_matrix(ground_truth_matrix, "Ground-truth matrix")

    destinations_by_state = {state: [] for state in STATES}
    for current_state, next_state in allowed_transitions:
        if current_state not in destinations_by_state or next_state not in STATES:
            raise ValueError(
                f"Unknown permitted transition: {current_state} -> {next_state}"
            )
        destinations_by_state[current_state].append(next_state)

    state_agreement = {}
    ground_truth_dominant = {}
    estimated_dominant = {}
    learned_tie_count = 0

    for state in STATES:
        destinations = destinations_by_state[state]
        if not destinations:
            raise ValueError(f"No permitted outgoing transitions supplied for {state}.")

        true_values = {d: ground_truth_matrix[state][d] for d in destinations}
        true_max = max(true_values.values())
        true_winners = [
            d for d, value in true_values.items()
            if math.isclose(value, true_max, rel_tol=1e-12, abs_tol=1e-12)
        ]
        if len(true_winners) != 1:
            raise ValueError(
                f"Ground-truth dominant transition for {state} is tied: {true_winners}"
            )

        estimated_values = {d: estimated_matrix[state][d] for d in destinations}
        estimated_max = max(estimated_values.values())
        estimated_winners = [
            d for d, value in estimated_values.items()
            if math.isclose(value, estimated_max, rel_tol=1e-12, abs_tol=1e-12)
        ]

        ground_truth_dominant[state] = true_winners[0]
        if len(estimated_winners) != 1:
            learned_tie_count += 1
            estimated_dominant[state] = "TIE"
            state_agreement[state] = 0
        else:
            estimated_dominant[state] = estimated_winners[0]
            state_agreement[state] = int(estimated_winners[0] == true_winners[0])

    non_forced_states = [
        state for state in STATES if len(destinations_by_state[state]) > 1
    ]
    all_state_agreement = sum(state_agreement.values()) / len(STATES)
    non_forced_agreement = (
        sum(state_agreement[state] for state in non_forced_states)
        / len(non_forced_states)
        if non_forced_states else float("nan")
    )

    return {
        "state_agreement": state_agreement,
        "ground_truth_dominant": ground_truth_dominant,
        "estimated_dominant": estimated_dominant,
        "all_state_agreement": all_state_agreement,
        "non_forced_state_agreement": non_forced_agreement,
        "learned_tie_count": learned_tie_count,
        "non_forced_states": non_forced_states,
    }


