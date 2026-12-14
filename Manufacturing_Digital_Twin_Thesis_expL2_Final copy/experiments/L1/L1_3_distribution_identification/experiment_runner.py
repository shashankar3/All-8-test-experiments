

import contextlib
import csv
import io
import json
import random

from pathlib import Path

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

from experiments.L1.L1_3_distribution_identification.config import (
    BASE_RANDOM_SEED,
    CANDIDATE_DISTRIBUTIONS,
    DISTRIBUTION_CONFIGS,
    FAILURES_ENABLED,
    NUM_REPLICATIONS,
    PROCESSING_DRIFT_ENABLED,
    RESULTS_DIR,
    SAMPLE_SIZES,
    SAVE_RAW_RESULTS,
    WORKER_PROCESSING_ENABLED,
    validate_configuration,
)

from experiments.L1.L1_3_distribution_identification.distribution_identifier import (
    DistributionIdentifier,
)

from experiments.L1.L1_3_distribution_identification.experiment_evaluator import (
    ExperimentEvaluator,
)




class FeatureExtractorReceiver:
  

    def __init__(self, feature_extractor: FeatureExtractor):

        self.feature_extractor = feature_extractor

    def receive(self, event):

        self.feature_extractor.observe(event)




class ExperimentRunner:
   

    def __init__(self):

        validate_configuration()

        self.identifier = DistributionIdentifier()

        self.evaluator = ExperimentEvaluator()

        self.results = []

   

    @staticmethod
    def _create_seed(
        distribution_index: int,
        sample_size: int,
        replication: int,
    ) -> int:
        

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
      

        job_timeline = {}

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

        

            if event.event_type == EventType.JOB_START:

                job_id = event.job_id

                if job_id in job_timeline:

                    raise RuntimeError(
                        f"Duplicate JOB_START event for job {job_id}."
                    )

                job_timeline[job_id] = {
                    "start": timestamp,
                    "completion": None,
                }

            elif event.event_type == EventType.JOB_COMPLETED:

                job_id = event.job_id

                if job_id not in job_timeline:

                    raise RuntimeError(
                        f"JOB_COMPLETED without JOB_START "
                        f"for job {job_id}."
                    )

                if job_timeline[job_id]["completion"] is not None:

                    raise RuntimeError(
                        f"Duplicate JOB_COMPLETED event "
                        f"for job {job_id}."
                    )

                job_timeline[job_id]["completion"] = timestamp

   

        reconstructed_durations = []

        for job_id in sorted(job_timeline):

            start_time = job_timeline[job_id]["start"]

            completion_time = job_timeline[job_id]["completion"]

            if completion_time is None:

                raise RuntimeError(
                    f"Job {job_id} did not complete."
                )

            duration = completion_time - start_time

            if duration <= 0.0:

                raise RuntimeError(
                    f"Invalid processing duration for job {job_id}: "
                    f"{duration}."
                )

            reconstructed_durations.append(duration)

        reconstructed_durations = np.asarray(
            reconstructed_durations,
            dtype=float,
        )


        if len(reconstructed_durations) != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} reconstructed durations, "
                f"received {len(reconstructed_durations)}."
            )

        if len(samples) != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} FeatureExtractor observations, "
                f"received {len(samples)}."
            )

     

        if not np.allclose(
            reconstructed_durations,
            samples,
            rtol=1e-9,
            atol=1e-9,
        ):

            raise RuntimeError(
                "FeatureExtractor observations do not match "
                "the independently reconstructed event durations."
            )




    @staticmethod
    def _simulate_processing_observations(
        distribution_name: str,
        true_parameters: dict,
        sample_size: int,
        seed: int,
    ) -> np.ndarray:
     

     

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

            processing_drift_enabled=PROCESSING_DRIFT_ENABLED,
        )


        feature_extractor = FeatureExtractor()

        event_receiver = FeatureExtractorReceiver(
            feature_extractor
        )


        workstation = Workstation(
            env=env,

            workstation_id="L1.3",

            behaviour_engine=behaviour_engine,

            workers=workers,

            worker_job_limit_sampler=(
                worker_generator.sample_worker_job_limit
            ),

            event_receiver=event_receiver,

            failures_enabled=FAILURES_ENABLED,

            worker_processing_enabled=WORKER_PROCESSING_ENABLED,
        )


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



        with contextlib.redirect_stdout(
            io.StringIO()
        ):

            env.run()

       

        completed_jobs = sum(
            1
            for event in workstation.event_log
            if event.event_type == EventType.JOB_COMPLETED
        )

        if completed_jobs != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} completed jobs, "
                f"but System A completed {completed_jobs}."
            )

 

        samples = np.asarray(
            feature_extractor.processing_times,
            dtype=float,
        )



        if len(samples) != sample_size:

            raise RuntimeError(
                f"Expected {sample_size} processing observations "
                f"from FeatureExtractor, but received {len(samples)}."
            )

        if not np.all(np.isfinite(samples)):

            raise RuntimeError(
                "FeatureExtractor returned non-finite "
                "processing observations."
            )

        if np.any(samples <= 0.0):

            raise RuntimeError(
                "FeatureExtractor returned non-positive "
                "processing durations."
            )

     

        ExperimentRunner._validate_event_timeline(
            event_log=workstation.event_log,
            samples=samples,
            sample_size=sample_size,
        )

        return samples



    @staticmethod
    def _calculate_true_family_parameter_errors(
        true_distribution: str,
        true_parameters: dict,
        candidate_results: dict,
    ):
       

        true_candidate = candidate_results.get(
            true_distribution
        )

        if not true_candidate:

            return None, None

        estimated_parameters = true_candidate.get(
            "estimated_parameters"
        )

        if estimated_parameters is None:

            return None, None

        parameter_names = (
            DISTRIBUTION_CONFIGS[true_distribution][
                "estimated_parameters"
            ]
        )

        errors = {}

        for parameter_name in parameter_names:

            true_value = float(
                true_parameters[parameter_name]
            )

            estimated_value = estimated_parameters.get(
                parameter_name
            )

            if estimated_value is None:

                errors[parameter_name] = None

            else:

                errors[parameter_name] = (
                    float(estimated_value) - true_value
                )

        return estimated_parameters, errors

    # ========================================================
    # RAW RESULT STORAGE
    # ========================================================

    @staticmethod
    def _save_raw_results(results):
       

        if not results:
            return None

        output_directory = (
            Path(__file__).resolve().parent
            / RESULTS_DIR
            / "raw"
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_directory
            / "L1_3_replication_results.csv"
        )

        fieldnames = list(results[0].keys())

        with output_path.open(
            mode="w",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for result in results:

                row = {}

                for key, value in result.items():

                    if isinstance(value, (dict, list, tuple)):

                        row[key] = json.dumps(value)

                    else:

                        row[key] = value

                writer.writerow(row)

        return output_path

    # ========================================================
    # COMPLETE EXPERIMENT
    # ========================================================

    def run(self) -> list:
        

        results = []

        total_runs = (
            len(DISTRIBUTION_CONFIGS)
            * len(SAMPLE_SIZES)
            * NUM_REPLICATIONS
        )

        completed_runs = 0

        print("\n" + "=" * 70)
        print("L1.3 — DISTRIBUTION IDENTIFICATION")
        print("=" * 70)

        print(
            f"Generating distributions: "
            f"{len(DISTRIBUTION_CONFIGS)}"
        )

        print(
            f"Candidate distributions: "
            f"{CANDIDATE_DISTRIBUTIONS}"
        )

        print(
            f"Sample sizes: {SAMPLE_SIZES}"
        )

        print(
            f"Replications per configuration: "
            f"{NUM_REPLICATIONS}"
        )

        print(
            f"Total planned simulation runs: {total_runs}"
        )

        print("=" * 70)

        # ----------------------------------------------------
        # Iterate over true generating distributions
        # ----------------------------------------------------

        for distribution_index, (
            distribution_name,
            distribution_config,
        ) in enumerate(DISTRIBUTION_CONFIGS.items()):

            true_parameters = (
                distribution_config["true_parameters"]
            )

            print(
                f"\nGenerating distribution: "
                f"{distribution_name.upper()}"
            )

            # ------------------------------------------------
            # Iterate over sample sizes
            # ------------------------------------------------

            for sample_size in SAMPLE_SIZES:

                print(
                    f"\n  Sample size: {sample_size}"
                )

                # --------------------------------------------
                # Independent replications
                # --------------------------------------------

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
                            )
                        )

                       

                        identification_result = (
                            self.identifier.identify(samples)
                        )

                 

                        evaluator_input = dict(
                            identification_result
                        )

                        evaluator_input["ks_statistic"] = (
                            identification_result[
                                "selected_ks_statistic"
                            ]
                        )
                
                        
                        evaluation = self.evaluator.evaluate(
                            true_distribution=distribution_name,

                            identification_result=evaluator_input,

                            replication=replication,

                            sample_size=sample_size,

                            seed=seed,

                     
                            samples=samples,

                            true_parameters=true_parameters,
                        )
                                            

           

                        true_family_estimates, parameter_errors = (
                            self._calculate_true_family_parameter_errors(
                                true_distribution=distribution_name,
                                true_parameters=true_parameters,
                                candidate_results=(
                                    identification_result[
                                        "candidate_results"
                                    ]
                                ),
                            )
                        )

              
         

                        evaluation.update({

                            "true_parameters": (
                                true_parameters.copy()
                            ),

                            "selected_parameters": (
                                identification_result[
                                    "selected_parameters"
                                ]
                            ),

                            "true_family_estimated_parameters": (
                                true_family_estimates
                            ),

                            "true_family_parameter_errors": (
                                parameter_errors
                            ),

                            "sample_mean": float(
                                np.mean(samples)
                            ),

                            "sample_std": float(
                                np.std(samples, ddof=1)
                            ),

                        })

                    except Exception as error:

                        raise RuntimeError(
                            "\nL1.3 replication failed.\n"
                            f"Generating distribution: {distribution_name}\n"
                            f"Sample size: {sample_size}\n"
                            f"Replication: {replication}\n"
                            f"Seed: {seed}\n"
                            f"Original error: {error}"
                        ) from error

                    results.append(evaluation)

                    completed_runs += 1

 
                    selected = evaluation[
                        "selected_distribution"
                    ]

                    correct = (
                        "CORRECT"
                        if evaluation["correct_identification"]
                        else "INCORRECT"
                    )

                    print(
                        f"    [{completed_runs}/{total_runs}] "
                        f"Replication {replication}/{NUM_REPLICATIONS} "
                        f"| Selected: {selected} "
                        f"| {correct} "
                        f"| Seed: {seed}"
                    )



        self.results = results

        if SAVE_RAW_RESULTS:

            output_path = self._save_raw_results(
                results
            )

            print(
                f"\nRaw results saved to:\n{output_path}"
            )



        correct_identifications = sum(
            result["correct_identification"]
            for result in results
        )

        overall_accuracy = (
            correct_identifications / len(results) * 100.0
            if results
            else 0.0
        )

        print("\n" + "=" * 70)
        print("L1.3 EXPERIMENT COMPLETED")
        print("=" * 70)

        print(
            f"Completed simulation runs: "
            f"{len(results)}/{total_runs}"
        )

        print(
            f"Overall identification accuracy: "
            f"{overall_accuracy:.2f}%"
        )

        print("=" * 70)

        return results
