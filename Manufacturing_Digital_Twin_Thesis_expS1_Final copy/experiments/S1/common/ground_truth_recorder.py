

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class GroundTruthSnapshot:
    replication: int
    scenario: str
    timestamp: float
    event_id: Optional[int]
    event_type: Optional[str]

    machine_state: str
    current_job_id: Optional[int]
    current_worker_id: Optional[str]

    queue_length: int
    machine_failed: bool

    pre_failure_state: Optional[str]
    failure_cycle: int
    failure_event_id: Optional[int]


class GroundTruthRecorder:

    def __init__(
        self,
        replication: int,
        scenario: str,
    ):
        self.replication = replication
        self.scenario = scenario

        # Current operational context
        self.machine_state = "IDLE"
        self.current_job_id = None
        self.current_worker_id = None

       
        self.queue_length = 0

        # Failure tracking
        self.machine_failed = False
        self.pre_failure_state = None
        self.failure_cycle = 0

        # Event identifiers and pre-failure context for the active cycle.
        self.failure_event_id = None
        self.repair_started_event_id = None
        self.repair_completed_event_id = None
        self.pre_failure_context = None

       
        self.repair_in_progress = False

        # Event and snapshot history
        self.event_history = []
        self.snapshots = []

        # Restoration evaluation records
        self.restoration_records = []

    # =====================================================
    # EVENT RECORDING
    # =====================================================

    def record_event(self, event, workstation=None):

        event_type = event.event_type.name
        timestamp = float(event.timestamp)

        # -------------------------------------------------
        # Capture state immediately before a failure.
        # -------------------------------------------------

        if event_type == "FAILURE_DETECTED":

            self.failure_cycle += 1

            self.pre_failure_state = self.machine_state
            self.failure_event_id = event.event_id
            self.repair_started_event_id = None
            self.repair_completed_event_id = None
            self.pre_failure_context = {
                "job_id": self.current_job_id,
                "worker_id": self.current_worker_id,
                "queue_length": self.queue_length,
                "machine_failed": self.machine_failed,
            }

            self.machine_failed = True
            self.repair_in_progress = False

            self.machine_state = "FAULTED"

        # -------------------------------------------------
        # Repair starts.
        # -------------------------------------------------

        elif event_type == "REPAIR_STARTED":

            self.repair_started_event_id = event.event_id
            self.machine_state = "REPAIR"
            self.machine_failed = True
            self.repair_in_progress = True

        # -------------------------------------------------
        # Repair completes.
        #
        # The actual restored state is finalised by
        # record_post_state_update(), after System A
        # updates its internal machine_state.
        # -------------------------------------------------

        elif event_type == "REPAIR_COMPLETED":

            self.repair_completed_event_id = event.event_id
            self.machine_failed = False
            self.repair_in_progress = False

        # -------------------------------------------------
        # Normal operational transitions.
        # -------------------------------------------------

        elif event_type == "SETUP_STARTED":

            self.machine_state = "SETUP"
            self.current_job_id = event.job_id

        elif event_type == "JOB_START":

            self.machine_state = "PROCESSING"
            self.current_job_id = event.job_id

            if self.queue_length > 0:
                self.queue_length -= 1

        elif event_type == "JOB_COMPLETED":

            self.machine_state = "IDLE"
            self.current_job_id = None

        # -------------------------------------------------
        # Queue tracking.
        # -------------------------------------------------

        elif event_type == "JOB_ARRIVAL":

            self.queue_length += 1

        # -------------------------------------------------
        # Worker tracking.
        # -------------------------------------------------

        if event_type == "WORKER_CHANGED":

            worker_id = getattr(
                event,
                "worker_id",
                None,
            )

            if worker_id is not None:
                self.current_worker_id = str(
                    worker_id
                )

        elif event.worker_id is not None:

            self.current_worker_id = str(
                event.worker_id
            )

        

        if workstation is not None:

            worker = getattr(
                workstation,
                "active_worker",
                None,
            )

            if worker is not None:
                self.current_worker_id = str(
                    worker.worker_id
                )

        # -------------------------------------------------
        # Store the event independently.
        # -------------------------------------------------

        self.event_history.append({

            "replication": self.replication,
            "scenario": self.scenario,

            "timestamp": timestamp,
            "event_id": event.event_id,
            "event_type": event_type,

            "event_job_id": event.job_id,
            "event_worker_id": event.worker_id,

            "ground_truth_state": (
                self.machine_state
            ),

            "current_job_id": (
                self.current_job_id
            ),

            "current_worker_id": (
                self.current_worker_id
            ),

            "queue_length": (
                self.queue_length
            ),

            "machine_failed": (
                self.machine_failed
            ),

            "failure_cycle": self.failure_cycle,
            "failure_event_id": self.failure_event_id,
            "repair_started_event_id": self.repair_started_event_id,
            "repair_completed_event_id": self.repair_completed_event_id,

        })

        # Record the event-boundary snapshot.
        self._record_snapshot(
            event=event,
        )

 

    def record_post_state_update(
        self,
        event,
        workstation,
        current_job_id=None,
    ):
       

        event_type = event.event_type.name

        # Read the actual System A machine state.
        actual_state = str(
            workstation.machine_state
        )

       
        if self.repair_in_progress:

            self.machine_state = "REPAIR"

        else:

            self.machine_state = actual_state

        # Update active job context.
        if current_job_id is not None:

            self.current_job_id = current_job_id

        elif event_type in {
            "JOB_COMPLETED",
        }:

            self.current_job_id = None

        elif event.job_id is not None and event.job_id >= 0:

            self.current_job_id = event.job_id

        # Update worker from actual System A.
        worker = getattr(
            workstation,
            "active_worker",
            None,
        )

        if worker is not None:

            self.current_worker_id = str(
                worker.worker_id
            )

       
        if event_type == "REPAIR_COMPLETED":

            restored_state = self.machine_state

            self.restoration_records.append({

                "replication": self.replication,
                "scenario": self.scenario,

                "failure_cycle": self.failure_cycle,

                # Explicit linkage to the exact event sequence.
                "failure_event_id": self.failure_event_id,
                "repair_started_event_id": self.repair_started_event_id,
                "repair_event_id": event.event_id,
                "repair_completed_event_id": event.event_id,

                "pre_failure_state": self.pre_failure_state,
                "restored_state": restored_state,

                # Context captured immediately before FAILURE_DETECTED.
                "pre_failure_job_id": (
                    self.pre_failure_context.get("job_id")
                    if self.pre_failure_context else None
                ),
                "pre_failure_worker_id": (
                    self.pre_failure_context.get("worker_id")
                    if self.pre_failure_context else None
                ),
                "pre_failure_queue_length": (
                    self.pre_failure_context.get("queue_length")
                    if self.pre_failure_context else None
                ),
                "pre_failure_machine_failed": (
                    self.pre_failure_context.get("machine_failed")
                    if self.pre_failure_context else None
                ),

                "restoration_correct": (
                    restored_state
                    == self.pre_failure_state
                ),

                "timestamp": float(
                    event.timestamp
                ),

                "job_id": self.current_job_id,

                "worker_id": self.current_worker_id,

                "restored_job_id": self.current_job_id,
                "restored_worker_id": self.current_worker_id,
                "restored_queue_length": self.queue_length,
                "restored_machine_failed": self.machine_failed,

            })

            # Clear cycle-specific data only after recording the result.
            self.pre_failure_state = None
            self.failure_event_id = None
            self.repair_started_event_id = None
            self.repair_completed_event_id = None
            self.pre_failure_context = None

        self._record_snapshot(
            event=event,
        )

    # =====================================================
    # SNAPSHOT
    # =====================================================

    def _record_snapshot(self, event=None):

        snapshot = GroundTruthSnapshot(

            replication=self.replication,
            scenario=self.scenario,

            timestamp=(
                float(event.timestamp)
                if event is not None
                else 0.0
            ),

            event_id=(
                event.event_id
                if event is not None
                else None
            ),

            event_type=(
                event.event_type.name
                if event is not None
                else None
            ),

            machine_state=self.machine_state,

            current_job_id=self.current_job_id,

            current_worker_id=self.current_worker_id,

            queue_length=self.queue_length,

            machine_failed=self.machine_failed,

            pre_failure_state=self.pre_failure_state,

            failure_cycle=self.failure_cycle,
            failure_event_id=self.failure_event_id,

        )

        self.snapshots.append(
            asdict(snapshot)
        )

    # =====================================================
    # ACCESSORS
    # =====================================================

    def get_event_history(self):

        return list(self.event_history)

    def get_snapshots(self):

        return list(self.snapshots)

    def get_restoration_records(self):

        return list(self.restoration_records)

    def get_current_state(self):

        return self.machine_state

    def get_pre_failure_state(self):

        return self.pre_failure_state

    def get_failure_count(self):

        return self.failure_cycle
