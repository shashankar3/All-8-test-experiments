

from system_a.simulation.behaviour_engine import BehaviourEngine


class S1DeterministicBehaviourEngine(BehaviourEngine):
   

    def __init__(
        self,
        *args,
        planned_failure_states=None,
        workstation=None,
        idle_failure_delay=0.5,
        repair_response_duration=0.5,
        repair_duration=1.0,
        idle_failure_poll_interval=0.1,
        **kwargs,
    ):
        # Disable the parent's stochastic failure mechanism.
        kwargs["failure_probability"] = 0.0
        super().__init__(*args, **kwargs)

        self.planned_failure_states = [
            self._normalise_state(state)
            for state in (planned_failure_states or [])
        ]
        self.workstation = workstation

        self.idle_failure_delay = float(idle_failure_delay)
        self.repair_response_duration = float(
            repair_response_duration
        )
        self.repair_duration = float(repair_duration)
        self.idle_failure_poll_interval = float(
            idle_failure_poll_interval
        )

        if self.idle_failure_delay < 0:
            raise ValueError("idle_failure_delay must be non-negative")
        if self.repair_response_duration < 0:
            raise ValueError(
                "repair_response_duration must be non-negative"
            )
        if self.repair_duration < 0:
            raise ValueError("repair_duration must be non-negative")
        if self.idle_failure_poll_interval <= 0:
            raise ValueError(
                "idle_failure_poll_interval must be positive"
            )

        self.triggered_failures = []

    @staticmethod
    def _normalise_state(state):
      
        if hasattr(state, "name"):
            state = state.name
        return str(state).upper()

    def _current_state_name(self):
        if self.workstation is None:
            return None
        return self._normalise_state(
            self.workstation.machine_state
        )

    def _record_triggered_failure(self, state_name):

        record = {
            "state": state_name,
            "failure_index": len(self.triggered_failures) + 1,
        }
        self.triggered_failures.append(record)
        return record

    def should_fail(self, current_state=None):
      
        if not self.planned_failure_states:
            return False

        if current_state is None:
            return False

        current_state = self._normalise_state(current_state)
        next_target = self.planned_failure_states[0]

        if (
            next_target in {"SETUP", "PROCESSING"}
            and current_state == next_target
        ):
            self.planned_failure_states.pop(0)
            self._record_triggered_failure(current_state)
            return True

        return False

    def sample_idle_failure_wait_time(self):
       
        if not self.planned_failure_states:
            return float("inf")

        if self.planned_failure_states[0] == "IDLE":
            return self.idle_failure_delay

        return self.idle_failure_poll_interval

    def confirm_idle_failure_triggered(self):
       
        if not self.planned_failure_states:
            return False

        if self.planned_failure_states[0] != "IDLE":
            return False

        self.planned_failure_states.pop(0)
        self._record_triggered_failure("IDLE")
        return True

    def sample_failure_time(self, phase_duration):
      
        if phase_duration <= 0:
            return 0.0

        if phase_duration <= 0.2:
            return phase_duration

        return min(
            max(0.1, phase_duration * 0.4),
            phase_duration - 0.1,
        )

    def sample_worker_repair_response_time(self, worker_id):
        return self.repair_response_duration

    def sample_repair_time(self, worker_id):
        return self.repair_duration
