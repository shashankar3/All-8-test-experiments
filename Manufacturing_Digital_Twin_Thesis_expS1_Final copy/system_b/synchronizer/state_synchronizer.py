from common_model.models.machine_state import MachineState
from common_model.models.state_transitions import StateTransitions
from system_b.models.operational_state import OperationalState


class StateSynchronizer:
    

    def __init__(self, operational_state: OperationalState):
        self.state = operational_state
        self.pre_failure_state = None
        self.transition_validation_records = []
        self._transition_sequence = 0
        self._current_event = None

    @staticmethod
    def _state_name(state):
        if state is None:
            return None
        return getattr(state, "name", str(state))

    def _record_transition_decision(
        self,
        current_state,
        next_state,
        accepted,
        validation_required,
        reason,
    ):
        event = self._current_event
        self._transition_sequence += 1
        self.transition_validation_records.append({
            "decision_index": self._transition_sequence,
            "event_id": getattr(event, "event_id", None),
            "event_type": (
                getattr(getattr(event, "event_type", None), "name", None)
                if event is not None else None
            ),
            "timestamp": getattr(event, "timestamp", None),
            "from_state": self._state_name(current_state),
            "to_state": self._state_name(next_state),
            "accepted": bool(accepted),
            "validation_required": bool(validation_required),
            "reason": str(reason),
        })

    def get_transition_validation_records(self):
      
        return [dict(record) for record in self.transition_validation_records]

    def _transition_to(self, next_state: MachineState) -> None:
        current_state = self.state.machine_state

        if current_state == next_state:
            self._record_transition_decision(
                current_state,
                next_state,
                accepted=True,
                validation_required=False,
                reason="No state change requested",
            )
            return

        try:
            StateTransitions.validate(current_state, next_state)
        except ValueError as exc:
            self._record_transition_decision(
                current_state,
                next_state,
                accepted=False,
                validation_required=True,
                reason=exc,
            )
            raise

        self._record_transition_decision(
            current_state,
            next_state,
            accepted=True,
            validation_required=True,
            reason="Transition accepted by StateTransitions",
        )
        self.state.machine_state = next_state

    def synchronize(self, event):
        self._current_event = event
        event_type = event.event_type.name
        timestamp = event.timestamp

       
        self.state.simulation_time = timestamp

        if event_type == "JOB_ARRIVAL":
            self.state.queue_length += 1

        elif event_type == "JOB_START":
            self._transition_to(MachineState.PROCESSING)
            if self.state.queue_length > 0:
                self.state.queue_length -= 1
            self.state.current_job_id = event.job_id

        elif event_type == "SETUP_STARTED":
            self._transition_to(MachineState.SETUP)
            self.state.current_job_id = event.job_id

        elif event_type == "SETUP_COMPLETED":
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        elif event_type == "MACHINE_CYCLE_STARTED":
            self._transition_to(MachineState.PROCESSING)
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        elif event_type == "MACHINE_CYCLE_COMPLETED":
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        elif event_type == "FAILURE_DETECTED":
            interrupted_state = self.state.machine_state
            self._transition_to(MachineState.FAULTED)
            self.pre_failure_state = interrupted_state
            self.state.machine_failed = True
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        elif event_type == "REPAIR_STARTED":
            self._transition_to(MachineState.REPAIR)
            self.state.machine_failed = True
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        elif event_type == "REPAIR_COMPLETED":
            if self.pre_failure_state is not None:
                self._transition_to(self.pre_failure_state)
                self.pre_failure_state = None
            self.state.machine_failed = False
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        elif event_type == "JOB_COMPLETED":
            self._transition_to(MachineState.IDLE)
            self.state.current_job_id = None

        elif event_type == "WORKER_CHANGED":
            worker_id = getattr(event, "worker_id", None)
            if worker_id is not None:
                self.state.current_worker_id = worker_id
