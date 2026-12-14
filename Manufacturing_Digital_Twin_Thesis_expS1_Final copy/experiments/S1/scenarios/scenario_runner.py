


from __future__ import annotations

import random
from typing import Any, Dict

import simpy

from system_a.models.workstation import Workstation
from system_a.simulation.worker_generator import WorkerGenerator
from system_a.simulation.job_generator import JobGenerator
from system_b.digital_twin import DigitalTwin

from experiments.S1 import config

from experiments.S1.common.ground_truth_recorder import (
    GroundTruthRecorder,
)

from experiments.S1.common.twin_state_recorder import (
    S1EventReceiverAdapter,
)

from experiments.S1.scenarios.normal_operation import (
    start_normal_operation,
)

from experiments.S1.scenarios.repeated_failures import (
    start_repeated_failures,
)

from experiments.S1.scenarios.failure_scenarios import (
    S1DeterministicBehaviourEngine,
)




def _configure_digital_twin() -> DigitalTwin:
   

    digital_twin = DigitalTwin()

    receiver = digital_twin.event_receiver

    receiver.disable_learning()
    receiver.disable_validation()
    receiver.disable_adaptation()
    receiver.disable_rolling_prediction()

    return digital_twin



def _start_scenario(
    env: simpy.Environment,
    scenario_config: Dict[str, Any],
    job_generator: JobGenerator,
    initial_job_delay: float,
):
    

    failure_cycles = int(
        scenario_config.get("failure_cycles", 0)
    )

    if failure_cycles > 1:
        return start_repeated_failures(
            env=env,
            job_generator=job_generator,
            initial_delay=initial_job_delay,
        )

    return start_normal_operation(
        env=env,
        job_generator=job_generator,
        initial_delay=initial_job_delay,
    )


class _EventCountStoppingAdapter:
   

    def __init__(
        self,
        env,
        adapter,
        target_event_count,
        stop_event,
        ground_truth_recorder,
        expected_failures,
    ):
        self.env = env
        self.adapter = adapter
        self.target_event_count = int(target_event_count)
        self.stop_event = stop_event
        self.ground_truth_recorder = ground_truth_recorder
        self.expected_failures = int(expected_failures)
        self.event_count = 0
        self._stop_check_scheduled = False

    def receive(self, event):
        result = self.adapter.receive(event)
        self.event_count += 1

        if (
            self.event_count >= self.target_event_count
            and not self.stop_event.triggered
            and not self._stop_check_scheduled
        ):
            self._stop_check_scheduled = True
            self.env.process(self._check_completion_after_event())

        return result

    def _check_completion_after_event(self):

        yield self.env.timeout(0)
        self._stop_check_scheduled = False

        if self.stop_event.triggered:
            return

        if self.event_count < self.target_event_count:
            return

        events = self.ground_truth_recorder.get_event_history()
        actual_failures = sum(
            1 for item in events
            if item.get("event_type") == "FAILURE_DETECTED"
        )
        completed_restorations = len(
            self.ground_truth_recorder.get_restoration_records()
        )

        cycles_complete = (
            actual_failures == self.expected_failures
            and completed_restorations == self.expected_failures
        )

        if cycles_complete:
            self.stop_event.succeed()




def run_scenario_replication(
    scenario_name: str,
    scenario_config: Dict[str, Any],
    replication: int,
    seed: int,
    simulation_horizon: float,
    min_interarrival_time: float = config.MIN_INTERARRIVAL_TIME,
    max_interarrival_time: float = config.MAX_INTERARRIVAL_TIME,
    target_event_count: int | None = None,
) -> Dict[str, Any]:
    

    
    min_interarrival_time = float(
        scenario_config.get("min_interarrival_time", min_interarrival_time)
    )
    max_interarrival_time = float(
        scenario_config.get("max_interarrival_time", max_interarrival_time)
    )

   
    if simulation_horizon <= 0:
        raise ValueError(
            "simulation_horizon must be greater than zero."
        )

    if min_interarrival_time <= 0:
        raise ValueError(
            "min_interarrival_time must be greater than zero."
        )

    if max_interarrival_time < min_interarrival_time:
        raise ValueError(
            "max_interarrival_time must be >= min_interarrival_time."
        )

    if replication < 1:
        raise ValueError(
            "replication must be a positive integer."
        )

    if target_event_count is not None and target_event_count <= 0:
        raise ValueError(
            "target_event_count must be a positive integer when supplied."
        )

    

    random.seed(seed)

    

    env = simpy.Environment()

   

    ground_truth_recorder = GroundTruthRecorder(
        replication=replication,
        scenario=scenario_name,
    )

    

    worker_generator = WorkerGenerator(
        seed=seed,
    )

    
    planned_failure_states = list(
        scenario_config.get(
            "planned_failure_states",
            [],
        )
    )

    
    if not planned_failure_states:

        expected_state = scenario_config.get(
            "expected_interrupted_state"
        )

        if (
            expected_state is not None
            and scenario_config.get("failure_enabled", False)
        ):
            planned_failure_states = [expected_state]

    behaviour_engine = S1DeterministicBehaviourEngine(
        worker_profiles=worker_generator.get_worker_profiles(),

        planned_failure_states=planned_failure_states,

        idle_failure_delay=float(
            scenario_config.get(
                "idle_failure_delay",
                config.IDLE_FAILURE_DELAY,
            )
        ),

        repair_response_duration=float(
            scenario_config.get(
                "repair_response_duration",
                config.REPAIR_RESPONSE_DURATION,
            )
        ),

        repair_duration=float(
            scenario_config.get(
                "repair_duration",
                config.REPAIR_DURATION,
            )
        ),
    )

   

    digital_twin = _configure_digital_twin()

    
    event_adapter = S1EventReceiverAdapter(
        digital_twin=digital_twin,
        replication=replication,
        scenario=scenario_name,
    )

    twin_recorder = event_adapter.twin_recorder
    baseline_mapper = event_adapter.baseline

    event_count_stop = (
        env.event()
        if target_event_count is not None
        else None
    )

    workstation_event_receiver = event_adapter

    if target_event_count is not None:
        workstation_event_receiver = _EventCountStoppingAdapter(
            env=env,
            adapter=event_adapter,
            target_event_count=target_event_count,
            stop_event=event_count_stop,
            ground_truth_recorder=ground_truth_recorder,
            expected_failures=len(planned_failure_states),
        )

    
    workstation = Workstation(
        env=env,
        workstation_id="S1_WORKSTATION",
        behaviour_engine=behaviour_engine,
        workers=worker_generator.get_workers(),
        worker_job_limit_sampler=(
            worker_generator.sample_worker_job_limit
        ),
        event_receiver=workstation_event_receiver,
        ground_truth_recorder=ground_truth_recorder,
    )

    
    behaviour_engine.workstation = workstation

    

    job_generator = JobGenerator(
        env=env,
        workstation=workstation,
        min_interarrival_time=min_interarrival_time,
        max_interarrival_time=max_interarrival_time,
    )

    

    initial_job_delay = float(
        scenario_config.get(
            "initial_job_delay",
            0.0,
        )
    )

    _start_scenario(
        env=env,
        scenario_config=scenario_config,
        job_generator=job_generator,
        initial_job_delay=initial_job_delay,
    )

    

    if target_event_count is None:
        env.run(until=simulation_horizon)
        stop_reason = "simulation_horizon"
    else:
        
        horizon_event = env.timeout(simulation_horizon)
        env.run(until=event_count_stop | horizon_event)

        if event_count_stop.triggered:
            stop_reason = "target_event_count_and_cycles_complete"
        else:
            stop_reason = "simulation_horizon_before_completion"

    

    ground_truth_events = (
        ground_truth_recorder.get_event_history()
    )

    ground_truth_snapshots = (
        ground_truth_recorder.get_snapshots()
    )

    twin_snapshots = (
        twin_recorder.get_snapshots()
    )

    baseline_snapshots = (
        baseline_mapper.get_snapshots()
    )

    restoration_records = (
        ground_truth_recorder.get_restoration_records()
    )

    
    transition_validation_records = (
        digital_twin.state_synchronizer.get_transition_validation_records()
    )

    
    scheduled_failure_triggers = list(
        behaviour_engine.triggered_failures
    )

    
    actual_failure_events = [
        event
        for event in ground_truth_events
        if event.get("event_type") == "FAILURE_DETECTED"
    ]

    actual_failure_count = len(actual_failure_events)

    expected_failures = len(
        planned_failure_states
    )

   
    remaining_failure_plan = list(
        behaviour_engine.planned_failure_states
    )
    failure_plan_complete = len(remaining_failure_plan) == 0
    triggered_failure_count = len(scheduled_failure_triggers)

    
    completed_jobs = sum(
        1
        for event in ground_truth_events
        if event.get("event_type") == "JOB_COMPLETED"
    )

    generated_jobs = job_generator.job_counter

    

    return {
        "scenario": scenario_name,

        "replication": replication,

        "seed": seed,

        "simulation_horizon": simulation_horizon,

        "ground_truth_snapshots": (
            ground_truth_snapshots
        ),

        "ground_truth_events": (
            ground_truth_events
        ),

        "twin_snapshots": (
            twin_snapshots
        ),

        "baseline_snapshots": (
            baseline_snapshots
        ),

        "restoration_records": (
            restoration_records
        ),

        "transition_validation_records": (
            transition_validation_records
        ),

        "diagnostics": {

            "expected_failures": expected_failures,

            "scheduled_failure_triggers": (
                scheduled_failure_triggers
            ),

            "scheduled_failure_trigger_count": (
                len(scheduled_failure_triggers)
            ),

            "actual_failure_events": (
                actual_failure_events
            ),

            "actual_failure_count": (
                actual_failure_count
            ),

            "remaining_failure_plan": (
                remaining_failure_plan
            ),

            "completed_restoration_count": (
                len(restoration_records)
            ),

            "required_restoration_count": expected_failures,

            "failure_plan_complete": failure_plan_complete,

            "triggered_failure_count": triggered_failure_count,

            "failure_repair_cycles_complete": (
                failure_plan_complete
                and triggered_failure_count == expected_failures
                and actual_failure_count == expected_failures
                and len(restoration_records) == expected_failures
            ),

            "generated_jobs": generated_jobs,

            "completed_jobs": completed_jobs,

            "event_count": len(ground_truth_events),

            "received_event_count": (
                workstation_event_receiver.event_count
                if isinstance(
                    workstation_event_receiver,
                    _EventCountStoppingAdapter,
                )
                else len(ground_truth_events)
            ),

            "target_event_count": target_event_count,

            "target_event_count_reached": (
                target_event_count is not None
                and len(ground_truth_events) >= target_event_count
            ),

            "event_count_exact_match": (
                target_event_count is not None
                and len(ground_truth_events) == target_event_count
            ),

            "event_count_overshoot": (
                None
                if target_event_count is None
                else max(0, len(ground_truth_events) - target_event_count)
            ),

            "event_count_difference": (
                None
                if target_event_count is None
                else len(ground_truth_events) - target_event_count
            ),

            "stop_reason": stop_reason,

            "simulation_end_time": float(env.now),
        },
    }
