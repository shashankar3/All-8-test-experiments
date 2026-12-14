


from copy import deepcopy
from typing import Any, Dict, List

from common_model.models.event import Event

from experiments.E2E1 import config
from experiments.E2E1.common.seed_manager import SeedManager


class E2E1EventRouter:
    

    def __init__(
        self,
        ground_truth_recorder,
        adaptive_twin,
        static_twin,
        seed_manager: SeedManager,
        training_end: float = config.TRAINING_TIME,
        evaluation_end: float = config.SIMULATION_END_TIME,
    ) -> None:

        if ground_truth_recorder is None:
            raise ValueError(
                "ground_truth_recorder cannot be None."
            )

        if adaptive_twin is None:
            raise ValueError(
                "adaptive_twin cannot be None."
            )

        if static_twin is None:
            raise ValueError(
                "static_twin cannot be None."
            )

        if seed_manager is None:
            raise ValueError(
                "seed_manager cannot be None."
            )

        if training_end < 0:
            raise ValueError(
                "training_end cannot be negative."
            )

        if evaluation_end <= training_end:
            raise ValueError(
                "evaluation_end must be greater than training_end."
            )

        self.ground_truth_recorder = ground_truth_recorder

        self.adaptive_twin = adaptive_twin
        self.static_twin = static_twin

        self.seed_manager = seed_manager

        self.training_end = float(training_end)
        self.evaluation_end = float(evaluation_end)

      
        self.total_events = 0

        self.training_events = 0
        self.evaluation_events = 0
        self.post_evaluation_events = 0

        self.adaptive_events_received = 0
        self.static_events_received = 0

       
        self.adaptive_state_history: List[Dict[str, Any]] = []

   
        self.adaptive_diagnostics_history: List[Dict[str, Any]] = []

        self._evaluation_boundary_recorded = False

   

    def _deliver_to_adaptive(
        self,
        event: Event,
    ) -> Dict[str, Any]:
       

        with self.seed_manager.isolated_random_stream(
            "adaptive_twin"
        ):
            return self.adaptive_twin.receive(event)

    def _deliver_to_static(
        self,
        event: Event,
    ) -> None:
        

        with self.seed_manager.isolated_random_stream(
            "static_twin"
        ):
            self.static_twin.receive(event)



    def _get_adaptive_operational_state(self) -> Dict[str, Any]:
        

        operational_state = (
            self.adaptive_twin.get_operational_state()
        )

        machine_state = operational_state.machine_state

        if hasattr(machine_state, "value"):
            machine_state = machine_state.value
        else:
            machine_state = str(machine_state)

        return {
            "machine_state": machine_state,
            "current_job_id": deepcopy(
                operational_state.current_job_id
            ),
            "current_worker_id": deepcopy(
                operational_state.current_worker_id
            ),
            "queue_length": operational_state.queue_length,
            "machine_failed": operational_state.machine_failed,
            "simulation_time": float(
                operational_state.simulation_time
            ),
        }

    def _record_adaptive_state(
        self,
        timestamp: float,
        source: str,
        event_id: Any = None,
    ) -> None:
        

        state = self._get_adaptive_operational_state()

        snapshot = {
            "timestamp": float(timestamp),
            "source": source,
            "event_id": deepcopy(event_id),
            **state,
        }

        self.adaptive_state_history.append(snapshot)

    def record_evaluation_boundary(self) -> None:
      

        if self._evaluation_boundary_recorded:
            return

        self._record_adaptive_state(
            timestamp=self.training_end,
            source="EVALUATION_BOUNDARY",
            event_id=None,
        )

        self._evaluation_boundary_recorded = True

    def get_adaptive_diagnostics_history(
        self,
    ) -> List[Dict[str, Any]]:
       
        return deepcopy(self.adaptive_diagnostics_history)

    def get_adaptive_state_history(
        self,
    ) -> List[Dict[str, Any]]:
     

        return deepcopy(self.adaptive_state_history)

  

    def receive(
        self,
        event: Event,
    ) -> Dict[str, Any]:
      

      

        if not isinstance(event, Event):
            raise TypeError(
                "E2E1EventRouter.receive() expects an Event object."
            )

        timestamp = float(event.timestamp)

   

        self.ground_truth_recorder.record_event(event)

        self.total_events += 1

    

        if timestamp < self.training_end:

            self._deliver_to_adaptive(event)
            self._deliver_to_static(event)

            self.adaptive_events_received += 1
            self.static_events_received += 1

            self.training_events += 1

            phase = "TRAINING"

            adaptive_received = True
            static_received = True

   
  

        elif timestamp < self.evaluation_end:

          
            self.record_evaluation_boundary()

   
            adaptive_result = self._deliver_to_adaptive(event)

            event_type = getattr(event.event_type, "name", str(event.event_type))
            self.adaptive_diagnostics_history.append({
                "timestamp": timestamp,
                "event_type": event_type,
                "job_id": deepcopy(event.job_id),
                **(adaptive_result if isinstance(adaptive_result, dict) else {}),
            })

 
            self._record_adaptive_state(
                timestamp=timestamp,
                source="EVALUATION_EVENT",
                event_id=event.event_id,
            )

  

            self.adaptive_events_received += 1

            self.evaluation_events += 1

            phase = "EVALUATION"

            adaptive_received = True
            static_received = False



        else:

  

            self.post_evaluation_events += 1

            phase = "POST_EVALUATION"

            adaptive_received = False
            static_received = False

        return {
            "event_id": event.event_id,
            "timestamp": timestamp,
            "phase": phase,
            "ground_truth_recorded": True,
            "adaptive_received": adaptive_received,
            "static_received": static_received,
        }

 

    def summary(self) -> Dict[str, Any]:
       

        return {
            "total_events": self.total_events,

            "training_events": self.training_events,
            "evaluation_events": self.evaluation_events,
            "post_evaluation_events": self.post_evaluation_events,

            "adaptive_events_received": (
                self.adaptive_events_received
            ),

            "static_events_received": (
                self.static_events_received
            ),

            "ground_truth_event_count": (
                self.ground_truth_recorder.event_count
            ),

            "adaptive_state_snapshots": len(
                self.adaptive_state_history
            ),

            "adaptive_diagnostic_records": len(
                self.adaptive_diagnostics_history
            ),

            "evaluation_boundary_recorded": (
                self._evaluation_boundary_recorded
            ),

            "training_end": self.training_end,
            "evaluation_end": self.evaluation_end,
        }
