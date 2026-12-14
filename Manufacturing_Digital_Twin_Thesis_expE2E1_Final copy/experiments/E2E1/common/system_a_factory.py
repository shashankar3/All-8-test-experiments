

from dataclasses import dataclass
from typing import Any

import simpy

from system_a.models.workstation import Workstation

from system_a.simulation.worker_generator import (
    WorkerGenerator,
    WorkerGenerationParameters,
)

from system_a.simulation.job_generator import (
    JobGenerator,
)

from experiments.E2E1 import config

from experiments.E2E1.common.seed_manager import (
    SeedManager,
)

from experiments.E2E1.common.drifting_behaviour_engine import (
    E2E1BehaviourEngine,
)


@dataclass
class SystemAComponents:
   

    env: simpy.Environment

    worker_generator: WorkerGenerator

    behaviour_engine: E2E1BehaviourEngine

    workstation: Workstation

    job_generator: JobGenerator

    event_receiver: Any

    scenario_id: str

    processing_time_scale: float

 

    def summary(self) -> dict:
      

        hidden_state = (
            self.behaviour_engine.get_hidden_state()
        )

        return {
            "simulation_time": float(self.env.now),

            "scenario_id": self.scenario_id,

            "workers_generated": len(
                self.worker_generator.get_workers()
            ),

            "jobs_generated": (
                self.job_generator.job_counter
            ),

            "events_generated": len(
                self.workstation.event_log
            ),

            "completed_jobs": (
                self.behaviour_engine.completed_jobs
            ),

            "gradual_drift_per_job": (
                self.behaviour_engine.drift_per_job
            ),

            "processing_time_scale": (
                self.behaviour_engine
                .get_processing_time_scale()
            ),

            "current_mean_processing_time": (
                hidden_state[
                    "current_mean_processing_time"
                ]
            ),
        }


class SystemAFactory:
    

    @staticmethod
    def create(
        seed_manager: SeedManager,
        event_receiver,
        scenario_id: str,
    ) -> SystemAComponents:
        

        if seed_manager is None:
            raise ValueError(
                "seed_manager cannot be None."
            )

        if event_receiver is None:
            raise ValueError(
                "event_receiver cannot be None."
            )

        if scenario_id not in config.SCENARIOS:
            raise ValueError(
                f"Unknown E2E1 scenario_id: {scenario_id!r}. "
                f"Available scenarios: {sorted(config.SCENARIOS)}"
            )

        scenario = config.SCENARIOS[scenario_id]
        processing_time_scale = float(
            scenario["processing_duration_scale"]
        )

        baseline = config.SYSTEM_A_BASELINE

        seed_manager.seed_system_a()

   

        env = simpy.Environment()

      

        worker_parameters = WorkerGenerationParameters(
            number_of_workers=int(
                baseline["number_of_workers"]
            )
        )

        worker_generator = WorkerGenerator(
            parameters=worker_parameters,
            seed=(
                seed_manager
                .get_worker_generation_seed()
            ),
        )

        workers = worker_generator.get_workers()

        worker_profiles = (
            worker_generator.get_worker_profiles()
        )

     

        behaviour_engine = E2E1BehaviourEngine(
            processing_time_mean=float(
                baseline["processing_time_mean"]
            ),

            processing_time_std=float(
                baseline["processing_time_std"]
            ),

           
            drift_per_job=0.0,

            failure_probability=float(
                baseline["failure_probability"]
            ),

            response_time_mean=float(
                baseline["response_time_mean"]
            ),

            response_time_std=float(
                baseline["response_time_std"]
            ),

            repair_time_mean=float(
                baseline["repair_time_mean"]
            ),

            repair_time_std=float(
                baseline["repair_time_std"]
            ),

            worker_profiles=worker_profiles,

      
            processing_time_scale=processing_time_scale,
        )



        if behaviour_engine.drift_per_job != 0.0:
            raise RuntimeError(
                "E2E1 requires drift_per_job=0.0. "
                "Gradual drift has not been disabled."
            )

        if abs(
            behaviour_engine.get_processing_time_scale()
            - processing_time_scale
        ) > 1e-12:
            raise RuntimeError(
                "System A did not start with the configured scenario scale."
            )

 

        workstation = Workstation(
            env=env,

            workstation_id=str(
                baseline.get(
                    "workstation_id",
                    "WS_01",
                )
            ),

            behaviour_engine=behaviour_engine,

            workers=workers,

            worker_job_limit_sampler=(
                worker_generator.sample_worker_job_limit
            ),

            event_receiver=event_receiver,
        )

  

        job_generator = JobGenerator(
            env=env,

            workstation=workstation,

            min_interarrival_time=float(
                baseline["min_interarrival_time"]
            ),

            max_interarrival_time=float(
                baseline["max_interarrival_time"]
            ),
        )

   

        env.process(
            job_generator.generate_jobs()
        )

 

        return SystemAComponents(
            env=env,

            worker_generator=worker_generator,

            behaviour_engine=behaviour_engine,

            workstation=workstation,

            job_generator=job_generator,

            event_receiver=event_receiver,

            scenario_id=scenario_id,

            processing_time_scale=processing_time_scale,
        )
