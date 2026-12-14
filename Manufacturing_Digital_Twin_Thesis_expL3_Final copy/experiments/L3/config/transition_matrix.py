


from copy import deepcopy
from math import isclose, isfinite
from typing import Dict

from common_model.models.machine_state import MachineState
from common_model.models.state_transitions import StateTransitions


TransitionMatrix = Dict[
    MachineState,
    Dict[MachineState, float]
]



GROUND_TRUTH_MATRIX: TransitionMatrix = {

    MachineState.IDLE: {
        MachineState.IDLE: 0.00,
        MachineState.SETUP: 0.80,
        MachineState.PROCESSING: 0.00,
        MachineState.FAULTED: 0.20,
        MachineState.REPAIR: 0.00,
    },

    MachineState.SETUP: {
        MachineState.IDLE: 0.00,
        MachineState.SETUP: 0.00,
        MachineState.PROCESSING: 0.85,
        MachineState.FAULTED: 0.15,
        MachineState.REPAIR: 0.00,
    },

    MachineState.PROCESSING: {
        MachineState.IDLE: 0.65,
        MachineState.SETUP: 0.15,
        MachineState.PROCESSING: 0.00,
        MachineState.FAULTED: 0.20,
        MachineState.REPAIR: 0.00,
    },

    MachineState.FAULTED: {
        MachineState.IDLE: 0.00,
        MachineState.SETUP: 0.00,
        MachineState.PROCESSING: 0.00,
        MachineState.FAULTED: 0.00,
        MachineState.REPAIR: 1.00,
    },

    MachineState.REPAIR: {
        MachineState.IDLE: 0.25,
        MachineState.SETUP: 0.40,
        MachineState.PROCESSING: 0.35,
        MachineState.FAULTED: 0.00,
        MachineState.REPAIR: 0.00,
    },
}



def validate_transition_matrix(
    matrix: TransitionMatrix,
    tolerance: float = 1e-9,
) -> None:
  

    expected_states = set(MachineState)

    if set(matrix.keys()) != expected_states:
        raise ValueError(
            "Transition matrix must contain exactly "
            "the five MachineState values."
        )

    for current_state in MachineState:

        row = matrix[current_state]

        if set(row.keys()) != expected_states:
            raise ValueError(
                f"Row {current_state.name} must contain "
                "all five possible next states."
            )

        row_sum = 0.0

        for next_state in MachineState:

            probability = row[next_state]

            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
            ):
                raise TypeError(
                    f"Invalid probability type for "
                    f"{current_state.name} -> "
                    f"{next_state.name}."
                )

            if not isfinite(probability):
                raise ValueError(
                    f"Non-finite probability for "
                    f"{current_state.name} -> "
                    f"{next_state.name}."
                )

            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"Probability outside [0, 1] for "
                    f"{current_state.name} -> "
                    f"{next_state.name}: {probability}"
                )

            is_allowed = StateTransitions.is_valid(
                current_state,
                next_state,
            )

            if not is_allowed and probability != 0.0:
                raise ValueError(
                    f"Structurally invalid transition has "
                    f"non-zero probability: "
                    f"{current_state.name} -> "
                    f"{next_state.name}"
                )

            if is_allowed and probability <= 0.0:
                raise ValueError(
                    f"Every allowed transition must have "
                    f"a positive probability in this "
                    f"experiment: "
                    f"{current_state.name} -> "
                    f"{next_state.name}"
                )

            row_sum += probability

        if not isclose(
            row_sum,
            1.0,
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            raise ValueError(
                f"Probabilities for {current_state.name} "
                f"sum to {row_sum}, not 1.0."
            )



def get_ground_truth_matrix() -> TransitionMatrix:
   

    matrix = deepcopy(GROUND_TRUTH_MATRIX)
    validate_transition_matrix(matrix)

    return matrix


def get_allowed_transition_matrix():
 

    return {
        current_state: {
            next_state: StateTransitions.is_valid(
                current_state,
                next_state,
            )
            for next_state in MachineState
        }
        for current_state in MachineState
    }



def get_uniform_structural_baseline() -> TransitionMatrix:
   

    baseline = {}

    for current_state in MachineState:

        allowed_states = StateTransitions.allowed_next_states(
            current_state
        )

        number_of_allowed_states = len(allowed_states)

        if number_of_allowed_states == 0:
            raise ValueError(
                f"{current_state.name} has no allowed "
                "outgoing transitions."
            )

        equal_probability = 1.0 / number_of_allowed_states

        baseline[current_state] = {
            next_state: (
                equal_probability
                if next_state in allowed_states
                else 0.0
            )
            for next_state in MachineState
        }

    validate_transition_matrix(baseline)

    return baseline



if __name__ == "__main__":

    validate_transition_matrix(GROUND_TRUTH_MATRIX)

    baseline = get_uniform_structural_baseline()

    print("\nL3 Ground-Truth Transition Matrix\n")

    for current_state in MachineState:

        print(f"\n{current_state.name}")

        for next_state in MachineState:

            probability = GROUND_TRUTH_MATRIX[
                current_state
            ][next_state]

            if probability > 0.0:
                print(
                    f"  -> {next_state.name:<12} "
                    f"{probability:.2f}"
                )

    print("\nUniform Structural Baseline\n")

    for current_state in MachineState:

        print(f"\n{current_state.name}")

        for next_state in MachineState:

            probability = baseline[current_state][next_state]

            if probability > 0.0:
                print(
                    f"  -> {next_state.name:<12} "
                    f"{probability:.2f}"
                )

    print("\nGround-truth matrix: VALID")
    print("Structural baseline: VALID")
