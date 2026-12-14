

from copy import deepcopy


def _state_name(value):

    if value is None:
        return None
    return getattr(value, "name", str(value))


class TwinStateRecorder:


    def __init__(self, replication, scenario):
        self.replication = replication
        self.scenario = scenario
        self.snapshots = []

    def record(self, event, operational_state):
        snapshot = {
            "replication": self.replication,
            "scenario": self.scenario,
            "timestamp": float(event.timestamp),
            "event_id": event.event_id,
            "event_type": event.event_type.name,
            "machine_state": _state_name(
                operational_state.machine_state
            ),
            "current_job_id": operational_state.current_job_id,
            "current_worker_id": operational_state.current_worker_id,
            "queue_length": int(operational_state.queue_length),
            "machine_failed": bool(operational_state.machine_failed),
        }

        self.snapshots.append(snapshot)
        return snapshot

    def get_snapshots(self):
        return list(self.snapshots)


class SimplifiedEventMapper:
   

    def __init__(self, replication, scenario):
        self.replication = replication
        self.scenario = scenario

        self.machine_state = "IDLE"
        self.current_job_id = None
        self.current_worker_id = None
        self.queue_length = 0
        self.machine_failed = False

        self.snapshots = []

    def receive(self, event):
        event_type = event.event_type.name

        if event_type == "JOB_ARRIVAL":
            self.queue_length += 1

        elif event_type == "SETUP_STARTED":
            self.machine_state = "SETUP"
            self.current_job_id = event.job_id

        elif event_type == "JOB_START":
            self.machine_state = "PROCESSING"
            self.current_job_id = event.job_id
            self.queue_length = max(0, self.queue_length - 1)

        elif event_type == "JOB_COMPLETED":
            self.machine_state = "IDLE"
            self.current_job_id = None

        elif event_type == "FAILURE_DETECTED":
            self.machine_state = "FAULTED"
            self.machine_failed = True
            if event.job_id is not None:
                self.current_job_id = event.job_id

        elif event_type == "REPAIR_STARTED":
            self.machine_state = "REPAIR"
            self.machine_failed = True

        elif event_type == "REPAIR_COMPLETED":
           
            self.machine_state = "IDLE"
            self.machine_failed = False

        elif event_type == "WORKER_CHANGED":
            if event.worker_id is not None:
                self.current_worker_id = str(event.worker_id)

        if event.worker_id is not None:
            self.current_worker_id = str(event.worker_id)

        self.snapshots.append({
            "replication": self.replication,
            "scenario": self.scenario,
            "timestamp": float(event.timestamp),
            "event_id": event.event_id,
            "event_type": event_type,
            "machine_state": self.machine_state,
            "current_job_id": self.current_job_id,
            "current_worker_id": self.current_worker_id,
            "queue_length": self.queue_length,
            "machine_failed": self.machine_failed,
        })

    def get_snapshots(self):
        return list(self.snapshots)


class S1EventReceiverAdapter:
  

    def __init__(
        self,
        digital_twin,
        replication,
        scenario,
    ):
        self.digital_twin = digital_twin

        self.twin_recorder = TwinStateRecorder(
            replication=replication,
            scenario=scenario,
        )

        self.baseline = SimplifiedEventMapper(
            replication=replication,
            scenario=scenario,
        )

    def receive(self, event):
       
        result = self.digital_twin.receive(event)

      
        self.twin_recorder.record(
            event,
            self.digital_twin.operational_state,
        )

        
        self.baseline.receive(event)

        return result

    def get_twin_snapshots(self):
        return self.twin_recorder.get_snapshots()

    def get_baseline_snapshots(self):
        return self.baseline.get_snapshots()