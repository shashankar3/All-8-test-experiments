
from common_model.models.machine_state import MachineState
from common_model.models.state_transitions import StateTransitions
from system_b.models.operational_state import OperationalState


class StateSynchronizer:
   

    def __init__(self, operational_state: OperationalState):
        self.state = operational_state
        self.pre_failure_state = None

    def _transition_to(
        self,
        next_state: MachineState,
        timestamp: float,
    ) -> None:
     

        current_state = self.state.machine_state

        if current_state == next_state:
            return

        StateTransitions.validate(current_state, next_state)

        self.state.machine_state = next_state
        self.state.state_entry_time = float(timestamp)

    def synchronize(self, event):
       

        event_type = event.event_type.name
        timestamp = float(event.timestamp)

        # Synchronize simulation clock.
        self.state.simulation_time = timestamp

        # Update observable worker identity.
        event_worker_id = getattr(event, "worker_id", None)

        if event_worker_id is not None:
            self.state.set_worker(event_worker_id)

        # Job arrival.
        if event_type == "JOB_ARRIVAL":
            self.state.queue_length += 1

        # Processing starts.
        elif event_type == "JOB_START":
            if self.state.queue_length > 0:
                self.state.queue_length -= 1

            self._transition_to(
                MachineState.PROCESSING,
                timestamp,
            )
            self.state.current_job_id = event.job_id

        # Setup starts.
        elif event_type == "SETUP_STARTED":
            self._transition_to(
                MachineState.SETUP,
                timestamp,
            )
            self.state.current_job_id = event.job_id

        # Setup completion is not an operational-state transition.
        elif event_type == "SETUP_COMPLETED":
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        # Machine cycle started is informational.
        # JOB_START is responsible for entering PROCESSING.
        elif event_type == "MACHINE_CYCLE_STARTED":
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        # Machine cycle completion is informational.
        elif event_type == "MACHINE_CYCLE_COMPLETED":
            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        # Failure detected: remember the interrupted state.
        elif event_type == "FAILURE_DETECTED":
            self.pre_failure_state = self.state.machine_state

            self._transition_to(
                MachineState.FAULTED,
                timestamp,
            )

            self.state.machine_failed = True

            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        # Repair begins: FAULTED -> REPAIR.
        elif event_type == "REPAIR_STARTED":
            self._transition_to(
                MachineState.REPAIR,
                timestamp,
            )

            self.state.machine_failed = True

            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        # Repair completes: resume the interrupted state.
        elif event_type == "REPAIR_COMPLETED":
            self.state.machine_failed = False

            if self.pre_failure_state is not None:
                self._transition_to(
                    self.pre_failure_state,
                    timestamp,
                )
                self.pre_failure_state = None

            if event.job_id is not None:
                self.state.current_job_id = event.job_id

        # Job completion returns the machine to IDLE.
        elif event_type == "JOB_COMPLETED":
            self._transition_to(
                MachineState.IDLE,
                timestamp,
            )
            self.state.current_job_id = None

        # Worker changes update identity only.
        elif event_type == "WORKER_CHANGED":
            if event_worker_id is not None:
                self.state.set_worker(event_worker_id)
