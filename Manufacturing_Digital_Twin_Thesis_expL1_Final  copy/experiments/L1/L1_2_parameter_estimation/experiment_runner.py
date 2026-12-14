

import contextlib
import io
import random

import numpy as np
import simpy

from common_model.models.event_type import EventType
from common_model.models.job import Job

from system_a.simulation.behaviour_engine import BehaviourEngine
from system_a.models.workstation import Workstation
from system_a.simulation.worker_generator import (
    WorkerGenerator,
    WorkerGenerationParameters,
)

from system_b.estimation.feature_extractor import FeatureExtractor

from experiments.L1.L1_2_parameter_estimation.config import (
    BASE_RANDOM_SEED,
    DISTRIBUTION_CONFIGS,
    NUM_REPLICATIONS,
    SAMPLE_SIZES,
    validate_configuration,
)

from experiments.L1.L1_2_parameter_estimation.parameter_evaluator import (
    ParameterEvaluator,
)




class FeatureExtractorReceiver:
  

    def __init__(self, feature_extractor):

        self.feature_extractor = feature_extractor

    def receive(self, event):

        self.feature_extractor.observe(event)




class ExperimentRunner:

    def __init__(self):

        validate_configuration()

        self.evaluator = ParameterEvaluator()



    @staticmethod
    def _create_seed(
        distribution_index,
        sample_size,
        replication,
    ):
       

        seed_sequence = np.random.SeedSequence(
            [
                BASE_RANDOM_SEED,
                distribution_index,
                sample_size,
                replication,
            ]
        )

        return int(
            seed_sequence.generate_state(1)[0]
        )

  

    @staticmethod
    def _validate_event_timeline(
        event_log,
        samples,
        sample_size,
    ):
      

      

        previous_timestamp = -float("inf")

        for event in event_log:

            timestamp = float(event.timestamp)

            if timestamp < previous_timestamp - 1e-9:

                raise RuntimeError(
                    "System A event log is not chronological. "
                    f"Event {event.event_id} has timestamp "
                    f"{timestamp}, following "
                    f"{previous_timestamp}."
                )

            previous_timestamp = timestamp



        job_timeline = {}

        for event in event_log:

            if event.event_type not in (
                EventType.JOB_START,
                EventType.JOB_COMPLETED,
            ):

                continue

            job_id = event.job_id

            if job_id is None:

                raise RuntimeError(
                    "A processing event has no job ID."
                )

            if job_id not in job_timeline:

                job_timeline[job_id] = {
                    "start": None,
                    "completed": None,
                }

            if event.event_type == EventType.JOB_START:

                if job_timeline[job_id]["start"] is not None:

                    raise RuntimeError(
                        f"Job {job_id} has multiple JOB_START events."
                    )

                job_timeline[job_id]["start"] = float(
                    event.timestamp
                )

            elif event.event_type == EventType.JOB_COMPLETED:

                if job_timeline[job_id]["completed"] is not None:

                    raise RuntimeError(
                        f"Job {job_id} has multiple JOB_COMPLETED events."
                    )

                job_timeline[job_id]["completed"] = float(
                    event.timestamp
                )



        expected_job_ids = set(
            range(1, sample_size + 1)
        )

        actual_job_ids = set(job_timeline.keys())

        if actual_job_ids != expected_job_ids:

            raise RuntimeError(
                "The event log contains an unexpected set of job IDs. "
                f"Expected {sorted(expected_job_ids)}, "
                f"received {sorted(actual_job_ids)}."
            )



        completed_job_ids = [
            event.job_id
            for event in event_log
            if event.event_type == EventType.JOB_COMPLETED
        ]

        if len(completed_job_ids) != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} JOB_COMPLETED events, "
                f"received {len(completed_job_ids)}."
            )

        event_durations = []

        timeline_records = []

        for job_id in completed_job_ids:

            start_time = job_timeline[job_id]["start"]

            completion_time = job_timeline[job_id]["completed"]

            if start_time is None or completion_time is None:

                raise RuntimeError(
                    f"Job {job_id} is missing a start or completion event."
                )

            if completion_time <= start_time:

                raise RuntimeError(
                    f"Job {job_id} has an invalid processing interval: "
                    f"start={start_time}, completion={completion_time}."
                )

            duration = completion_time - start_time

            event_durations.append(duration)

            timeline_records.append({
                "job_id": job_id,
                "start": start_time,
                "completed": completion_time,
                "duration": duration,
            })

        event_durations = np.asarray(
            event_durations,
            dtype=float,
        )



        samples = np.asarray(
            samples,
            dtype=float,
        )

        if len(samples) != len(event_durations):

            raise RuntimeError(
                "The number of System B observations does not "
                "match the number of reconstructed System A durations."
            )

        if not np.allclose(
            samples,
            event_durations,
            rtol=1e-8,
            atol=1e-8,
        ):

            maximum_difference = float(
                np.max(
                    np.abs(samples - event_durations)
                )
            )

            raise RuntimeError(
                "System A event-derived durations do not match "
                "System B FeatureExtractor observations. "
                f"Maximum difference: {maximum_difference:.12f}."
            )

        return timeline_records



    @staticmethod
    def _print_timeline_diagnostics(
        timeline_records,
        simulation_end_time,
    ):
     

        print("\n      EVENT TIMELINE VALIDATION")

        print(
            f"      Simulation time: "
            f"0.000 -> {simulation_end_time:.3f}"
        )

        print(
            f"      Completed jobs: {len(timeline_records)}"
        )

        print(
            "      System A event durations match "
            "System B extracted durations."
        )

        number_to_show = min(
            3,
            len(timeline_records),
        )

        indices_to_show = list(
            range(number_to_show)
        )


        if len(timeline_records) > 6:

            indices_to_show.extend(
                range(
                    len(timeline_records) - 3,
                    len(timeline_records),
                )
            )

        elif len(timeline_records) > 3:

            indices_to_show.extend(
                range(
                    3,
                    len(timeline_records),
                )
            )

        for index in indices_to_show:

            record = timeline_records[index]

            print(
                f"      Job {record['job_id']:>3}: "
                f"START={record['start']:>10.3f} | "
                f"COMPLETED={record['completed']:>10.3f} | "
                f"DURATION={record['duration']:>8.3f}"
            )



    @staticmethod
    def _simulate_processing_observations(
        distribution_name,
        true_parameters,
        sample_size,
        seed,
        show_timeline=False,
    ):
     


        random.seed(seed)



        env = simpy.Environment()

    

        worker_parameters = WorkerGenerationParameters(
            number_of_workers=1,
            min_jobs_per_worker=sample_size + 1,
            max_jobs_per_worker=sample_size + 1,
        )

        worker_generator = WorkerGenerator(
            parameters=worker_parameters,
            seed=seed,
        )

        workers = worker_generator.get_workers()

        worker_profiles = (
            worker_generator.get_worker_profiles()
        )



        behaviour_engine = BehaviourEngine(
            processing_time_mean=float(
                true_parameters.get("mu", 10.0)
            ),

            processing_time_std=float(
                true_parameters.get("sigma", 1.0)
            ),

            drift_per_job=0.0,

            failure_probability=0.0,

            worker_profiles=worker_profiles,

            processing_distribution=distribution_name,

            processing_distribution_params=dict(
                true_parameters
            ),

            processing_drift_enabled=False,

            worker_processing_enabled=False,
        )



        feature_extractor = FeatureExtractor()

        event_receiver = FeatureExtractorReceiver(
            feature_extractor
        )

   

        with contextlib.redirect_stdout(
            io.StringIO()
        ):

            workstation = Workstation(
                env=env,

                workstation_id="L1.2",

                behaviour_engine=behaviour_engine,

                workers=workers,

                worker_job_limit_sampler=(
                    worker_generator.sample_worker_job_limit
                ),

                event_receiver=event_receiver,

                failures_enabled=False,
            )

            # Submit exactly sample_size jobs.
            for job_id in range(1, sample_size + 1):

                job = Job(
                    job_id=job_id,
                    arrival_time=env.now,
                )

                workstation.emit_event(
                    event_type=EventType.JOB_ARRIVAL,
                    job_id=job_id,
                )

                env.process(
                    workstation.process_job(job)
                )

            # Execute the complete simulation.
            env.run()



        samples = np.asarray(
            feature_extractor.processing_times,
            dtype=float,
        )

   

        if len(samples) != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} processing observations "
                f"from FeatureExtractor, received {len(samples)}."
            )

  

        if not np.all(np.isfinite(samples)):

            raise RuntimeError(
                "FeatureExtractor returned non-finite observations."
            )

        if np.any(samples <= 0.0):

            raise RuntimeError(
                "FeatureExtractor returned non-positive "
                "processing durations."
            )



        completed_jobs = sum(
            1
            for event in workstation.event_log
            if event.event_type == EventType.JOB_COMPLETED
        )

        if completed_jobs != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} completed jobs, "
                f"System A completed {completed_jobs}."
            )


        timeline_records = (
            ExperimentRunner._validate_event_timeline(
                event_log=workstation.event_log,
                samples=samples,
                sample_size=sample_size,
            )
        )


        if show_timeline:

            ExperimentRunner._print_timeline_diagnostics(
                timeline_records=timeline_records,
                simulation_end_time=env.now,
            )

        return samples



    def run(self):


        results = []

        total_runs = (
            len(DISTRIBUTION_CONFIGS)
            * len(SAMPLE_SIZES)
            * NUM_REPLICATIONS
        )

        completed_runs = 0

        print("\n" + "=" * 70)
        print("L1.2 - PARAMETER ESTIMATION ACCURACY")
        print("=" * 70)

        print(
            f"Distribution families: {len(DISTRIBUTION_CONFIGS)}"
        )

        print(
            f"Sample sizes: {SAMPLE_SIZES}"
        )

        print(
            f"Replications per configuration: {NUM_REPLICATIONS}"
        )

        print(
            f"Total planned replications: {total_runs}"
        )

        print("=" * 70)


  

        for distribution_index, (
            distribution_name,
            distribution_config,
        ) in enumerate(DISTRIBUTION_CONFIGS.items()):

            true_parameters = (
                distribution_config["true_parameters"]
            )

            estimated_parameter_names = (
                distribution_config["estimated_parameters"]
            )

            print(
                f"\n\nDISTRIBUTION: {distribution_name.upper()}"
            )

            print(
                f"True parameters: {true_parameters}"
            )

       

            for sample_size in SAMPLE_SIZES:

                print(
                    f"\n  Sample size: {sample_size}"
                )

                configuration_results = []

    

                for replication in range(
                    1,
                    NUM_REPLICATIONS + 1,
                ):

                    seed = self._create_seed(
                        distribution_index=distribution_index,
                        sample_size=sample_size,
                        replication=replication,
                    )

                    try:

                    

                        samples = (
                            self._simulate_processing_observations(
                                distribution_name=distribution_name,
                                true_parameters=true_parameters,
                                sample_size=sample_size,
                                seed=seed,

                    
                                show_timeline=(replication == 1),
                            )
                        )

              

                        evaluation = self.evaluator.evaluate(
                            samples=samples,

                            distribution_name=distribution_name,

                            true_parameters=true_parameters,

                            estimated_parameter_names=(
                                estimated_parameter_names
                            ),
                        )

                    except Exception as error:

                        raise RuntimeError(
                            "\nL1.2 replication failed.\n"
                            f"Distribution: {distribution_name}\n"
                            f"Sample size: {sample_size}\n"
                            f"Replication: {replication}\n"
                            f"Seed: {seed}\n"
                            f"Original error: {error}"
                        ) from error

        

                    evaluation.update({

                        "distribution": distribution_name,

                        "sample_size": sample_size,

                        "replication": replication,

                        "seed": seed,

                    })

                    results.append(evaluation)

                    configuration_results.append(
                        evaluation
                    )

                    completed_runs += 1

          

                    print(
                        f"    [{completed_runs}/{total_runs}] "
                        f"Replication {replication}/{NUM_REPLICATIONS} "
                        f"completed | Seed: {seed}"
                    )

          

                print(
                    f"\n  Completed {NUM_REPLICATIONS} independent "
                    f"replications for {distribution_name}, "
                    f"n={sample_size}."
                )

                for parameter_name in estimated_parameter_names:

                    estimated_values = np.asarray(
                        [
                            result[
                                f"estimated_{parameter_name}"
                            ]
                            for result in configuration_results
                        ],
                        dtype=float,
                    )

                    true_value = float(
                        true_parameters[parameter_name]
                    )

                    mean_estimate = float(
                        np.mean(estimated_values)
                    )

                    bias = mean_estimate - true_value

                    rmse = float(
                        np.sqrt(
                            np.mean(
                                (estimated_values - true_value) ** 2
                            )
                        )
                    )

                    print(
                        f"    {parameter_name}: "
                        f"True={true_value:.6f} | "
                        f"Mean estimate={mean_estimate:.6f} | "
                        f"Bias={bias:.6f} | "
                        f"RMSE={rmse:.6f}"
                    )



        print("\n" + "=" * 70)
        print("L1.2 EXPERIMENT EXECUTION COMPLETED")
        print("=" * 70)

        print(
            f"Completed replications: {completed_runs}/{total_runs}"
        )

        print(
            f"Total result records: {len(results)}"
        )

        print("=" * 70)

        return results