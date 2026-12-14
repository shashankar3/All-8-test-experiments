

from typing import List

from common_model.models.event import Event
from common_model.models.event_type import EventType
from common_model.models.machine_state import MachineState
from common_model.models.state_transitions import StateTransitions

from experiments.L3.system_a.transition_generator import (
    GeneratedSequence,
    GeneratedTransition,
)


class EventAdapter:
    

    def __init__(
        self,
        workstation_id: str = "L3_MACHINE",
        simulation_id: str = "L3",
        initial_event_id: int = 1,
        synthetic_job_id: int = 0,
    ):
        self.workstation_id = workstation_id
        self.simulation_id = simulation_id
        self.initial_event_id = initial_event_id
        self.synthetic_job_id = synthetic_job_id

        if not workstation_id:
            raise ValueError("workstation_id cannot be empty.")

        if not simulation_id:
            raise ValueError("simulation_id cannot be empty.")

 

    @staticmethod
    def transition_to_event_type(
        transition: GeneratedTransition,
    ) -> EventType:
     

        current = transition.from_state
        next_state = transition.to_state

   
        StateTransitions.validate(current, next_state)

       
        if (
            next_state == MachineState.SETUP
            and current in {
                MachineState.IDLE,
                MachineState.PROCESSING,
            }
        ):
            return EventType.SETUP_STARTED

        
        if (
            current == MachineState.SETUP
            and next_state == MachineState.PROCESSING
        ):
            return EventType.JOB_START


        if (
            current == MachineState.PROCESSING
            and next_state == MachineState.IDLE
        ):
            return EventType.JOB_COMPLETED

       
        if next_state == MachineState.FAULTED:
            return EventType.FAILURE_DETECTED

   
        if (
            current == MachineState.FAULTED
            and next_state == MachineState.REPAIR
        ):
            return EventType.REPAIR_STARTED

    
        if (
            current == MachineState.REPAIR
            and next_state in {
                MachineState.IDLE,
                MachineState.SETUP,
                MachineState.PROCESSING,
            }
        ):
            return EventType.REPAIR_COMPLETED

        raise ValueError(
            "No observable event mapping defined for "
            f"{current.name} -> {next_state.name}."
        )



    def convert_transition(
        self,
        transition: GeneratedTransition,
        event_id: int,
    ) -> Event:
     

        event_type = self.transition_to_event_type(transition)

        metadata = {}

        if event_type == EventType.REPAIR_COMPLETED:
            metadata["l3_next_state"] = transition.to_state.name

        return Event(
            timestamp=transition.timestamp,
            event_id=event_id,
            event_type=event_type,
            workstation_id=self.workstation_id,
            job_id=self.synthetic_job_id,
            metadata=metadata,
            simulation_id=self.simulation_id,
        )

   

    def convert_sequence(
        self,
        sequence: GeneratedSequence,
    ) -> List[Event]:
       

        if not sequence.transitions:
            raise ValueError(
                "Generated sequence contains no transitions."
            )

        events = []
        expected_current_state = sequence.initial_state

        for index, transition in enumerate(sequence.transitions):

    
            if transition.from_state != expected_current_state:
                raise ValueError(
                    "Discontinuous generated sequence at "
                    f"transition {index + 1}: expected "
                    f"{expected_current_state.name}, got "
                    f"{transition.from_state.name}."
                )

            event_id = self.initial_event_id + index

            event = self.convert_transition(
                transition=transition,
                event_id=event_id,
            )

            events.append(event)
            expected_current_state = transition.to_state

      
        if len(events) != len(sequence.transitions):
            raise RuntimeError(
                "Event count does not match transition count."
            )


        for previous, current in zip(events, events[1:]):
            if current.timestamp < previous.timestamp:
                raise ValueError(
                    "Event timestamps are not ordered."
                )

        return events




def convert_sequence_to_events(
    sequence: GeneratedSequence,
    workstation_id: str = "L3_MACHINE",
    simulation_id: str = "L3",
) -> List[Event]:
   

    adapter = EventAdapter(
        workstation_id=workstation_id,
        simulation_id=simulation_id,
    )

    return adapter.convert_sequence(sequence)



if __name__ == "__main__":

    from experiments.L3.system_a.transition_generator import (
        generate_transition_sequence,
    )

    TEST_SEED = 20261130
    TEST_TRANSITIONS = 20

    # Generate hidden System A sequence.
    sequence = generate_transition_sequence(
        number_of_transitions=TEST_TRANSITIONS,
        seed=TEST_SEED,
    )

    # Convert it into observable events.
    events = convert_sequence_to_events(sequence)

    print("\nL3 Event Adapter Test")
    print("---------------------")

    print(
        f"Ground-truth transitions: {len(sequence.transitions)}"
    )

    print(f"Generated events: {len(events)}")

    print("\nObservable events:\n")

    for event in events:
        metadata_text = ""

        if event.metadata:
            metadata_text = f" | Metadata={event.metadata}"

        print(
            f"{event.event_id:03d} | "
            f"{event.timestamp:6.1f} | "
            f"{event.event_type.name:<20}"
            f"{metadata_text}"
        )

    assert len(events) == TEST_TRANSITIONS
    assert len(events) == len(sequence.transitions)

    print("\nEvent count: VALID")
    print("Event ordering: VALID")
    print("Event adapter: SUCCESS")
