

from copy import deepcopy
from typing import Any, Dict, List, Optional

from common_model.models.event import Event


class GroundTruthRecorder:
    

    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = []

  

    def record_event(self, event: Event) -> None:
       

        if not isinstance(event, Event):
            raise TypeError(
                "record_event() expects a "
                "common_model.models.event.Event object."
            )

        event_type = event.event_type

        if hasattr(event_type, "value"):
            event_type = event_type.value

        record = {
            "timestamp": float(event.timestamp),
            "event_id": deepcopy(event.event_id),
            "event_type": deepcopy(event_type),
            "workstation_id": deepcopy(event.workstation_id),
            "job_id": deepcopy(event.job_id),
            "metadata": deepcopy(event.metadata),
            "simulation_id": deepcopy(event.simulation_id),
        }

        self._records.append(record)

 

    def get_records(self) -> List[Dict[str, Any]]:
       

        return deepcopy(self._records)

    def get_records_between(
        self,
        start_time: float,
        end_time: float,
        include_start: bool = True,
        include_end: bool = False,
    ) -> List[Dict[str, Any]]:
      

        if end_time < start_time:
            raise ValueError(
                "end_time must be greater than or equal "
                "to start_time."
            )

        selected = []

        for record in self._records:
            timestamp = record["timestamp"]

            after_start = (
                timestamp >= start_time
                if include_start
                else timestamp > start_time
            )

            before_end = (
                timestamp <= end_time
                if include_end
                else timestamp < end_time
            )

            if after_start and before_end:
                selected.append(record)

        return deepcopy(selected)


    @property
    def event_count(self) -> int:
        return len(self._records)

    @property
    def first_event_time(self) -> Optional[float]:
        if not self._records:
            return None

        return self._records[0]["timestamp"]

    @property
    def last_event_time(self) -> Optional[float]:
        if not self._records:
            return None

        return self._records[-1]["timestamp"]

    def get_event_counts_by_type(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}

        for record in self._records:
            event_type = str(record["event_type"])

            counts[event_type] = (
                counts.get(event_type, 0) + 1
            )

        return counts

    def get_events_without_job_id(
        self,
    ) -> List[Dict[str, Any]]:
       

        return deepcopy([
            record
            for record in self._records
            if record["job_id"] is None
        ])

    def clear(self) -> None:
        self._records.clear()

    def summary(self) -> Dict[str, Any]:
        return {
            "event_count": self.event_count,
            "first_event_time": self.first_event_time,
            "last_event_time": self.last_event_time,
            "events_without_job_id": len(
                self.get_events_without_job_id()
            ),
            "event_counts_by_type": (
                self.get_event_counts_by_type()
            ),
        }
