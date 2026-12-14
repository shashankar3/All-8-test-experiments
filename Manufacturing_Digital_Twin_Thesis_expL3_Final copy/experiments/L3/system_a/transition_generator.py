


import random

from dataclasses import dataclass
from typing import List, Tuple

from common_model.models.machine_state import MachineState

from experiments.L3.config.experiment_config import (
    INITIAL_STATE,
)

from experiments.L3.config.transition_matrix import (
    get_ground_truth_matrix,
    validate_transition_matrix,
)



@dataclass(frozen=True)
class GeneratedTransition:
  

    transition_index: int
    from_state: MachineState
    to_state: MachineState
    timestamp: float




@dataclass
class GeneratedSequence:
  

    seed: int
    initial_state: MachineState
    state_sequence: List[MachineState]
    transitions: List[GeneratedTransition]

    @property
    def number_of_transitions(self) -> int:
        return len(self.transitions)

    def get_state_sequence_names(self) -> List[str]:
        return [
            state.name
            for state in self.state_sequence
        ]

    def get_transition_pairs(self) -> List[Tuple[str, str]]:
        return [
            (
                transition.from_state.name,
                transition.to_state.name,
            )
            for transition in self.transitions
        ]




class TransitionGenerator:
   

    def __init__(
        self,
        seed: int,
        initial_state: MachineState = MachineState.IDLE,
    ):

        self.seed = seed
        self.random_generator = random.Random(seed)

        self.initial_state = initial_state

        # Ground truth is available only inside System A.
        self.transition_matrix = get_ground_truth_matrix()

        validate_transition_matrix(
            self.transition_matrix
        )

        if not isinstance(initial_state, MachineState):
            raise TypeError(
                "initial_state must be a MachineState value."
            )

    def sample_next_state(
        self,
        current_state: MachineState,
    ) -> MachineState:
        

        if current_state not in self.transition_matrix:
            raise ValueError(
                f"Unknown current state: {current_state}"
            )

        row = self.transition_matrix[current_state]

        possible_next_states = [
            state
            for state in MachineState
            if row[state] > 0.0
        ]

        probabilities = [
            row[state]
            for state in possible_next_states
        ]

        if not possible_next_states:
            raise ValueError(
                f"No possible next states from "
                f"{current_state.name}."
            )

        next_state = self.random_generator.choices(
            population=possible_next_states,
            weights=probabilities,
            k=1,
        )[0]

        return next_state

    def generate(
        self,
        number_of_transitions: int,
    ) -> GeneratedSequence:
        

        if (
            isinstance(number_of_transitions, bool)
            or not isinstance(number_of_transitions, int)
            or number_of_transitions <= 0
        ):
            raise ValueError(
                "number_of_transitions must be "
                "a positive integer."
            )

        current_state = self.initial_state

        state_sequence = [current_state]
        transitions = []

        for index in range(1, number_of_transitions + 1):

            next_state = self.sample_next_state(
                current_state
            )

          
            timestamp = float(index)

            transition = GeneratedTransition(
                transition_index=index,
                from_state=current_state,
                to_state=next_state,
                timestamp=timestamp,
            )

            transitions.append(transition)
            state_sequence.append(next_state)

            current_state = next_state

        result = GeneratedSequence(
            seed=self.seed,
            initial_state=self.initial_state,
            state_sequence=state_sequence,
            transitions=transitions,
        )

        # Internal consistency checks.
        assert len(result.transitions) == number_of_transitions
        assert len(result.state_sequence) == number_of_transitions + 1

        return result




def generate_transition_sequence(
    number_of_transitions: int,
    seed: int,
) -> GeneratedSequence:
    

    initial_state = MachineState[INITIAL_STATE]

    generator = TransitionGenerator(
        seed=seed,
        initial_state=initial_state,
    )

    return generator.generate(
        number_of_transitions=number_of_transitions
    )




if __name__ == "__main__":

    TEST_SEED = 20261130
    TEST_TRANSITIONS = 20

    sequence = generate_transition_sequence(
        number_of_transitions=TEST_TRANSITIONS,
        seed=TEST_SEED,
    )

    print("\nL3 System A Transition Generator Test")
    print("-------------------------------------")

    print(f"Seed: {sequence.seed}")
    print(f"Initial state: {sequence.initial_state.name}")

    print(
        f"Generated transitions: "
        f"{sequence.number_of_transitions}"
    )

    print("\nGenerated state sequence:\n")

    print(
        " -> ".join(
            sequence.get_state_sequence_names()
        )
    )

    print("\nIndividual transitions:\n")

    for transition in sequence.transitions:

        print(
            f"{transition.transition_index:03d} | "
            f"{transition.from_state.name:<12} -> "
            f"{transition.to_state.name:<12} | "
            f"t={transition.timestamp:.1f}"
        )

    print("\nValidation:")

    assert sequence.number_of_transitions == TEST_TRANSITIONS

    assert (
        len(sequence.state_sequence)
        == TEST_TRANSITIONS + 1
    )

    print("Transition count: VALID")
    print("Sequence length: VALID")
    print("Generator: SUCCESS")
