

from common_model.models.machine_state import MachineState
from common_model.models.state_transitions import StateTransitions


def get_uniform_structural_baseline():
   

    states = list(MachineState)

    baseline_matrix = {}

    for current_state in states:

        allowed_states = StateTransitions.allowed_next_states(
            current_state
        )

        number_of_allowed_transitions = len(allowed_states)

        if number_of_allowed_transitions == 0:
            raise ValueError(
                f"No allowed outgoing transitions for "
                f"{current_state.name}."
            )

        probability = 1.0 / number_of_allowed_transitions

        baseline_matrix[current_state.name] = {}

        for next_state in states:

            if next_state in allowed_states:
                baseline_matrix[current_state.name][next_state.name] = (
                    probability
                )
            else:
                baseline_matrix[current_state.name][next_state.name] = 0.0

    validate_baseline_matrix(baseline_matrix)

    return baseline_matrix


def validate_baseline_matrix(matrix):
   

    states = list(MachineState)

    expected_state_names = {
        state.name for state in states
    }

    if set(matrix.keys()) != expected_state_names:
        raise ValueError(
            "Baseline matrix does not contain exactly "
            "the five expected machine states."
        )

    for current_state in states:

        row = matrix[current_state.name]

        if set(row.keys()) != expected_state_names:
            raise ValueError(
                f"Invalid destination states in row "
                f"{current_state.name}."
            )

        row_total = sum(row.values())

        if abs(row_total - 1.0) > 1e-10:
            raise ValueError(
                f"Baseline row {current_state.name} "
                f"sums to {row_total}, not 1.0."
            )

        allowed_states = StateTransitions.allowed_next_states(
            current_state
        )

        for next_state in states:

            probability = row[next_state.name]

            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"Invalid probability: "
                    f"{current_state.name} -> {next_state.name}"
                )

            if next_state not in allowed_states and probability != 0.0:
                raise ValueError(
                    f"Structurally invalid transition in baseline: "
                    f"{current_state.name} -> {next_state.name}"
                )


if __name__ == "__main__":

    baseline = get_uniform_structural_baseline()

    print("\nL3 - Uniform Structural Baseline\n")

    header = ["CURRENT STATE"] + [
        state.name for state in MachineState
    ]

    print(" | ".join(header))
    print("-" * 85)

    for current_state, row in baseline.items():

        values = [
            f"{row[state.name]:.3f}"
            for state in MachineState
        ]

        print(" | ".join([current_state] + values))

    print("\nBaseline validation successful.")
