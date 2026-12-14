

from pathlib import Path
import math



EXPERIMENT_NAME = "P1_1_Rolling_vs_Open_Loop"
EXPERIMENT_ID = "P1_1"



PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parent

COMMON_DIR = EXPERIMENT_ROOT / "common"

RAW_DIR = EXPERIMENT_ROOT / "raw"
AGGREGATED_DIR = EXPERIMENT_ROOT / "aggregated"
PLOTS_DIR = EXPERIMENT_ROOT / "plots"
RESULTS_DIR = EXPERIMENT_ROOT / "results"

OUTPUT_FILE = RESULTS_DIR / "output.txt"


def ensure_output_directories():
 

    for directory in (
        RAW_DIR,
        AGGREGATED_DIR,
        PLOTS_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )




PILOT_REPLICATIONS = 3
MAIN_REPLICATIONS = 20
MAX_REPLICATIONS = 30


RUN_MODE = "main"

if RUN_MODE == "pilot":

    NUM_REPLICATIONS = PILOT_REPLICATIONS

elif RUN_MODE == "main":

    NUM_REPLICATIONS = MAIN_REPLICATIONS

else:

    raise ValueError(
        "RUN_MODE must be either 'pilot' or 'main'."
    )




BASE_RANDOM_SEED = 20261203

SEED_STREAM_OFFSETS = {
    "worker_generation": 1000,
    "machine_behaviour": 2000,
    "workstation": 3000,
    "job_arrivals": 4000,
    "markov_prediction": 5000,
    "duration_prediction": 6000,
}


def get_replication_seed(
    replication_index,
    stream_name,
):
   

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
        + replication_index * 100_000
        + SEED_STREAM_OFFSETS[stream_name]
    )




TRAINING_OBSERVATION_LEVELS = (
    20,
    50,
    100,
)

EVALUATION_TRANSITIONS = 100

REQUIRED_TRANSITIONS = (
    max(TRAINING_OBSERVATION_LEVELS)
    + EVALUATION_TRANSITIONS
)


MAX_SIMPY_STEPS = 5_000_000




APPROACH_ROLLING = "rolling"
APPROACH_OPEN_LOOP = "open_loop"

PREDICTION_APPROACHES = (
    APPROACH_ROLLING,
    APPROACH_OPEN_LOOP,
)




MARKOV_STRATEGY = "most_probable_state"

DURATION_STRATEGY = "sampling"

BEHAVIOUR_STRATEGY = "global"

DURATION_FORECAST_HORIZONS = (
    2.0,
    5.0,
    10.0,
)

PREDICTION_INTERVAL_COVERAGE = 0.90




SCENARIO_LOW_VARIABILITY = "low_variability"
SCENARIO_MEDIUM_VARIABILITY = "medium_variability"
SCENARIO_HIGH_VARIABILITY = "high_variability"

SCENARIOS = (
    SCENARIO_LOW_VARIABILITY,
    SCENARIO_MEDIUM_VARIABILITY,
    SCENARIO_HIGH_VARIABILITY,
)

SCENARIO_PARAMETERS = {

    SCENARIO_LOW_VARIABILITY: {
        "failure_probability": 0.10,
        "processing_drift_per_job": 0.05,
    },

    SCENARIO_MEDIUM_VARIABILITY: {
        "failure_probability": 0.25,
        "processing_drift_per_job": 0.20,
    },

    SCENARIO_HIGH_VARIABILITY: {
        "failure_probability": 0.40,
        "processing_drift_per_job": 0.40,
    },
}



SYSTEM_A_BASELINE = {

    "number_of_workers": 5,

    "workstation_id": "WS_01",

    "processing_time_mean": 10.0,
    "processing_time_std": 1.0,
    "processing_drift_per_job": 0.20,

    "failure_probability": 0.25,

    "response_time_mean": 2.0,
    "response_time_std": 0.4,

    "repair_time_mean": 3.0,
    "repair_time_std": 0.5,

    "min_interarrival_time": 12.0,
    "max_interarrival_time": 24.0,
}


# =========================================================
# MACHINE STATES
# =========================================================

MACHINE_STATES = (
    "IDLE",
    "SETUP",
    "PROCESSING",
    "FAULTED",
    "REPAIR",
)


# =========================================================
# EXPERIMENT CONTROL
# =========================================================

ENABLE_DRIFT_DETECTION = False
ENABLE_ADAPTATION = False
ENABLE_SLIDING_WINDOW = False

FREEZE_LEARNING_DURING_EVALUATION = True


# =========================================================
# METRIC AND STATISTICAL SETTINGS
# =========================================================

TIMING_ERROR_TOLERANCES = (
    1.0,
    2.0,
    5.0,
)

CONFIDENCE_LEVEL = 0.95

CALCULATE_PAIRED_COMPARISONS = True

# Paired difference convention:
# rolling metric - open-loop metric


# =========================================================
# RESULT FILE NAMES
# =========================================================

RAW_RESULTS_FILENAME = (
    "p1_1_prediction_records.csv"
)

REPLICATION_RESULTS_FILENAME = (
    "p1_1_replication_results.csv"
)

AGGREGATED_RESULTS_FILENAME = (
    "p1_1_aggregated_results.csv"
)

PAIRED_COMPARISONS_FILENAME = (
    "p1_1_paired_comparisons.csv"
)

CONFUSION_MATRIX_FILENAME = (
    "p1_1_confusion_matrices.csv"
)

PREDICTION_AUDIT_FILENAME = (
    "p1_1_prediction_audit.csv"
)



SCENARIO_CONFIGURATIONS = SCENARIO_PARAMETERS

MIN_EVALUATION_TRANSITIONS = EVALUATION_TRANSITIONS

STATE_PREDICTION_STRATEGY = MARKOV_STRATEGY

DURATION_PREDICTION_STRATEGY = DURATION_STRATEGY

# reporting.py expects this name.
PREDICTION_RESULTS_FILENAME = RAW_RESULTS_FILENAME

# reporting.py expects this name.
TIMING_TOLERANCES = TIMING_ERROR_TOLERANCES



def validate_config():
   

    # -----------------------------------------------------
    # Replications
    # -----------------------------------------------------

    if NUM_REPLICATIONS < 1:

        raise ValueError(
            "At least one replication is required."
        )

    if NUM_REPLICATIONS > MAX_REPLICATIONS:

        raise ValueError(
            f"NUM_REPLICATIONS cannot exceed {MAX_REPLICATIONS}."
        )

    if PILOT_REPLICATIONS < 1:
        raise ValueError("PILOT_REPLICATIONS must be positive.")

    if MAIN_REPLICATIONS < 2:
        raise ValueError(
            "MAIN_REPLICATIONS must be at least 2 for "
            "replication-level uncertainty estimation."
        )

    # -----------------------------------------------------
    # Training and evaluation
    # -----------------------------------------------------

    if not TRAINING_OBSERVATION_LEVELS:

        raise ValueError(
            "Training observation levels cannot be empty."
        )

    if any(
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        for value in TRAINING_OBSERVATION_LEVELS
    ):

        raise ValueError(
            "Training observation levels must be positive integers."
        )

    if len(set(TRAINING_OBSERVATION_LEVELS)) != len(
        TRAINING_OBSERVATION_LEVELS
    ):

        raise ValueError(
            "Training observation levels must be unique."
        )

    if EVALUATION_TRANSITIONS < 1:

        raise ValueError(
            "EVALUATION_TRANSITIONS must be positive."
        )

    if REQUIRED_TRANSITIONS != (
        max(TRAINING_OBSERVATION_LEVELS)
        + EVALUATION_TRANSITIONS
    ):

        raise ValueError(
            "REQUIRED_TRANSITIONS is inconsistent with the "
            "training and evaluation settings."
        )

    # -----------------------------------------------------
    # Prediction approaches
    # -----------------------------------------------------

    if len(PREDICTION_APPROACHES) != 2:

        raise ValueError(
            "P1.1 must contain exactly two prediction approaches."
        )

    if set(PREDICTION_APPROACHES) != {
        APPROACH_ROLLING,
        APPROACH_OPEN_LOOP,
    }:

        raise ValueError(
            "P1.1 approaches must be rolling and open_loop."
        )

    # -----------------------------------------------------
    # Scenarios
    # -----------------------------------------------------

    if set(SCENARIOS) != set(SCENARIO_PARAMETERS):

        raise ValueError(
            "Every scenario must have exactly one parameter definition."
        )

    for scenario_name, values in SCENARIO_PARAMETERS.items():

        if "failure_probability" not in values:

            raise ValueError(
                f"Missing failure_probability in {scenario_name}."
            )

        if "processing_drift_per_job" not in values:

            raise ValueError(
                f"Missing processing_drift_per_job in {scenario_name}."
            )

        probability = values["failure_probability"]
        drift = values["processing_drift_per_job"]

        if (
            not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
        ):

            raise ValueError(
                f"Invalid failure_probability in {scenario_name}."
            )

        if (
            not isinstance(drift, (int, float))
            or not math.isfinite(drift)
            or drift < 0.0
        ):

            raise ValueError(
                f"Invalid processing drift in {scenario_name}."
            )

    # -----------------------------------------------------
    # Baseline System A settings
    # -----------------------------------------------------

    required_baseline_parameters = (
        "number_of_workers",
        "workstation_id",
        "processing_time_mean",
        "processing_time_std",
        "processing_drift_per_job",
        "failure_probability",
        "response_time_mean",
        "response_time_std",
        "repair_time_mean",
        "repair_time_std",
        "min_interarrival_time",
        "max_interarrival_time",
    )

    for parameter in required_baseline_parameters:

        if parameter not in SYSTEM_A_BASELINE:

            raise ValueError(
                f"Missing System A baseline parameter: {parameter}"
            )

    if SYSTEM_A_BASELINE["number_of_workers"] < 1:

        raise ValueError(
            "At least one worker must be configured."
        )

    if SYSTEM_A_BASELINE["processing_time_mean"] <= 0:

        raise ValueError(
            "Processing time mean must be positive."
        )

    if SYSTEM_A_BASELINE["processing_time_std"] < 0:

        raise ValueError(
            "Processing time standard deviation cannot be negative."
        )

    if (
        SYSTEM_A_BASELINE["min_interarrival_time"]
        <= 0
    ):

        raise ValueError(
            "Minimum interarrival time must be positive."
        )

    if (
        SYSTEM_A_BASELINE["max_interarrival_time"]
        < SYSTEM_A_BASELINE["min_interarrival_time"]
    ):

        raise ValueError(
            "Maximum interarrival time must be greater than or "
            "equal to minimum interarrival time."
        )

    # -----------------------------------------------------
    # Prediction settings
    # -----------------------------------------------------

    if not 0.0 < PREDICTION_INTERVAL_COVERAGE < 1.0:

        raise ValueError(
            "Prediction interval coverage must be between 0 and 1."
        )

    if not DURATION_FORECAST_HORIZONS:

        raise ValueError(
            "Duration forecast horizons cannot be empty."
        )

    if any(
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in DURATION_FORECAST_HORIZONS
    ):

        raise ValueError(
            "Duration forecast horizons must be finite positive values."
        )

    # -----------------------------------------------------
    # Statistical settings
    # -----------------------------------------------------

    if not 0.0 < CONFIDENCE_LEVEL < 1.0:

        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    if not TIMING_ERROR_TOLERANCES:

        raise ValueError(
            "Timing error tolerances cannot be empty."
        )

    if any(
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in TIMING_ERROR_TOLERANCES
    ):

        raise ValueError(
            "Timing error tolerances must be finite positive values."
        )

    # -----------------------------------------------------
    # Experiment controls
    # -----------------------------------------------------

    if ENABLE_DRIFT_DETECTION or ENABLE_ADAPTATION:

        raise ValueError(
            "Drift detection and adaptation must remain disabled in P1.1."
        )

    if ENABLE_SLIDING_WINDOW:

        raise ValueError(
            "Sliding-window adaptation must remain disabled in P1.1."
        )

    if not FREEZE_LEARNING_DURING_EVALUATION:

        raise ValueError(
            "The behavioural model must remain frozen during P1.1 evaluation."
        )

    # -----------------------------------------------------
    # Simulation safety
    # -----------------------------------------------------

    if MAX_SIMPY_STEPS < 1:

        raise ValueError(
            "MAX_SIMPY_STEPS must be positive."
        )

    return True


validate_config()
