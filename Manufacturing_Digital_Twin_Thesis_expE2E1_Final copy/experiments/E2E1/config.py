from pathlib import Path
import math



EXPERIMENT_NAME = "E2E1_Full_Adaptive_vs_Static"
EXPERIMENT_ID = "E2E1"


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parent

COMMON_DIR = EXPERIMENT_ROOT / "common"

RESULTS_DIR = EXPERIMENT_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
AGGREGATED_DIR = RESULTS_DIR / "aggregated"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"


def ensure_output_directories():
  

    for directory in (
        RAW_DIR,
        AGGREGATED_DIR,
        PLOTS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )



TRAINING_TIME = 1000.0

EVALUATION_TIME = 200.0

EVALUATION_START_TIME = TRAINING_TIME

SIMULATION_END_TIME = (
    TRAINING_TIME + EVALUATION_TIME
)



NUM_REPLICATIONS = 20




BASE_RANDOM_SEED = 20261208


SEED_STREAM_OFFSETS = {
    "system_a_python": 1_000,
    "worker_generation": 2_000,
    "adaptive_twin": 3_000,
    "static_twin": 4_000,
}

REPLICATION_STRIDE = 100_000


def get_replication_seed(
    replication_index: int,
    stream_name: str,
) -> int:
  

    if stream_name not in SEED_STREAM_OFFSETS:
        raise ValueError(
            f"Unknown random stream: {stream_name}"
        )

    if (
        isinstance(replication_index, bool)
        or not isinstance(replication_index, int)
    ):
        raise TypeError(
            "replication_index must be an integer."
        )

    if replication_index < 0:
        raise ValueError(
            "replication_index cannot be negative."
        )

    return (
        BASE_RANDOM_SEED
        + replication_index * REPLICATION_STRIDE
        + SEED_STREAM_OFFSETS[stream_name]
    )



SYSTEM_A_BASELINE = {
    "number_of_workers": 5,

    "workstation_id": "WS_01",

    "processing_time_mean": 10.0,
    "processing_time_std": 1.0,


    "drift_per_job": 0.0,

    "failure_probability": 0.25,

    "response_time_mean": 2.0,
    "response_time_std": 0.4,

    "repair_time_mean": 3.0,
    "repair_time_std": 0.5,

    "min_interarrival_time": 12.0,
    "max_interarrival_time": 24.0,
}




SCENARIOS = {
    "E2E1_01": {
        "description": "Persistent +20% processing-duration change from t=0",
        "drift_fraction": 0.20,
        "processing_duration_scale": 1.20,
    },

    "E2E1_02": {
        "description": "Persistent +40% processing-duration change from t=0",
        "drift_fraction": 0.40,
        "processing_duration_scale": 1.40,
    },

    "E2E1_03": {
        "description": "Persistent -20% processing-duration change from t=0",
        "drift_fraction": -0.20,
        "processing_duration_scale": 0.80,
    },

    "E2E1_04": {
        "description": "Persistent -40% processing-duration change from t=0",
        "drift_fraction": -0.40,
        "processing_duration_scale": 0.60,
    },
}





ADAPTIVE_MODE = "SLIDING_WINDOW_ADAPTIVE_VALIDATION"

STATIC_MODE = "OPEN_LOOP_STATIC"


ADAPTIVE_WINDOW_SIZE = 20




CONFIDENCE_LEVEL = 0.95



PAIRED_DIFFERENCE_CONVENTION = (
    "static_error_minus_adaptive_error"
)




RAW_RESULTS_FILENAME = (
    "e2e1_raw_results.csv"
)

REPLICATION_RESULTS_FILENAME = (
    "e2e1_replication_results.csv"
)

AGGREGATED_RESULTS_FILENAME = (
    "e2e1_aggregated_results.csv"
)

PAIRED_RESULTS_FILENAME = (
    "e2e1_paired_comparisons.csv"
)

GROUND_TRUTH_FILENAME = (
    "e2e1_ground_truth_events.csv"
)

PREDICTION_RECORDS_FILENAME = (
    "e2e1_prediction_records.csv"
)




def validate_config():
  

   

    if (
        isinstance(NUM_REPLICATIONS, bool)
        or not isinstance(NUM_REPLICATIONS, int)
        or NUM_REPLICATIONS < 2
    ):
        raise ValueError(
            "NUM_REPLICATIONS must be an integer of at least 2."
        )

  

    if (
        not math.isfinite(TRAINING_TIME)
        or TRAINING_TIME <= 0
    ):
        raise ValueError(
            "TRAINING_TIME must be finite and positive."
        )

    if (
        not math.isfinite(EVALUATION_TIME)
        or EVALUATION_TIME <= 0
    ):
        raise ValueError(
            "EVALUATION_TIME must be finite and positive."
        )

    if EVALUATION_START_TIME != TRAINING_TIME:
        raise ValueError(
            "Evaluation must begin at the training boundary."
        )

    if SIMULATION_END_TIME != (
        TRAINING_TIME + EVALUATION_TIME
    ):
        raise ValueError(
            "SIMULATION_END_TIME is inconsistent."
        )

  

    required_parameters = (
        "number_of_workers",
        "workstation_id",
        "processing_time_mean",
        "processing_time_std",
        "drift_per_job",
        "failure_probability",
        "response_time_mean",
        "response_time_std",
        "repair_time_mean",
        "repair_time_std",
        "min_interarrival_time",
        "max_interarrival_time",
    )

    for parameter in required_parameters:
        if parameter not in SYSTEM_A_BASELINE:
            raise ValueError(
                f"Missing System A parameter: {parameter}"
            )

    if SYSTEM_A_BASELINE["number_of_workers"] < 1:
        raise ValueError(
            "At least one worker is required."
        )

    if SYSTEM_A_BASELINE["processing_time_mean"] <= 0:
        raise ValueError(
            "Processing-time mean must be positive."
        )

    if SYSTEM_A_BASELINE["processing_time_std"] < 0:
        raise ValueError(
            "Processing-time standard deviation cannot be negative."
        )

    if SYSTEM_A_BASELINE["drift_per_job"] != 0.0:
        raise ValueError(
            "Background per-job drift must be disabled in E2E1."
        )

    if not (
        0.0 <= SYSTEM_A_BASELINE["failure_probability"] <= 1.0
    ):
        raise ValueError(
            "Failure probability must be between 0 and 1."
        )

    if (
        SYSTEM_A_BASELINE["min_interarrival_time"] <= 0
        or SYSTEM_A_BASELINE["max_interarrival_time"]
        < SYSTEM_A_BASELINE["min_interarrival_time"]
    ):
        raise ValueError(
            "Invalid job inter-arrival configuration."
        )

 

    if len(SCENARIOS) != 4:
        raise ValueError(
            "E2E1 must contain exactly four drift scenarios."
        )

    expected_scales = {
        "E2E1_01": 1.20,
        "E2E1_02": 1.40,
        "E2E1_03": 0.80,
        "E2E1_04": 0.60,
    }

    if set(SCENARIOS) != set(expected_scales):
        raise ValueError(
            "Unexpected E2E1 scenario definitions."
        )

    for scenario_id, expected_scale in expected_scales.items():

        actual_scale = SCENARIOS[scenario_id][
            "processing_duration_scale"
        ]

        if not math.isclose(
            actual_scale,
            expected_scale,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Incorrect processing-duration scale "
                f"for {scenario_id}."
            )

        drift_fraction = float(
            SCENARIOS[scenario_id]["drift_fraction"]
        )
        if not math.isclose(
            actual_scale,
            1.0 + drift_fraction,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"The percentage change and scale factor disagree for {scenario_id}."
            )

        if actual_scale <= 0:
            raise ValueError(
                f"Invalid scale factor for {scenario_id}."
            )

   

    if not 0.0 < CONFIDENCE_LEVEL < 1.0:
        raise ValueError(
            "CONFIDENCE_LEVEL must be between 0 and 1."
        )



    expected_seed_streams = {
        "system_a_python",
        "worker_generation",
        "adaptive_twin",
        "static_twin",
    }
    if set(SEED_STREAM_OFFSETS) != expected_seed_streams:
        raise ValueError(
            "Seed stream names must match SeedManager's four streams."
        )

    if len(set(SEED_STREAM_OFFSETS.values())) != len(SEED_STREAM_OFFSETS):
        raise ValueError("Random seed stream offsets must be unique.")

    if REPLICATION_STRIDE <= max(SEED_STREAM_OFFSETS.values()):
        raise ValueError(
            "REPLICATION_STRIDE must exceed every stream offset."
        )

    return True


validate_config()
