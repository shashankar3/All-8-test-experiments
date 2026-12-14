

from pathlib import Path



EXPERIMENT_NAME = "S1_State_Context_Reconstruction"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "experiments" / "S1" / "results"

RAW_DIR = RESULTS_DIR / "raw"
AGGREGATED_DIR = RESULTS_DIR / "aggregated"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"

OUTPUT_FILE = REPORTS_DIR / "output.txt"



NUM_REPLICATIONS = 30

BASE_RANDOM_SEED = 20261201

def get_seed(scenario_index: int, replication_index: int) -> int:
    
    return (
        BASE_RANDOM_SEED
        + scenario_index * NUM_REPLICATIONS
        + replication_index
    )



SCENARIOS = {
    "S1_A_NORMAL": {
        "description": "Normal operation without failures",
        "planned_failure_states": [],
        "expected_interrupted_state": None,
        "initial_job_delay": 0.0,
    },

    "S1_B_IDLE_FAILURE": {
        "description": "One failure during IDLE",
        "planned_failure_states": ["IDLE"],
        "expected_interrupted_state": "IDLE",
        "initial_job_delay": 5.0,
    },

    "S1_C_SETUP_FAILURE": {
        "description": "One failure during SETUP",
        "planned_failure_states": ["SETUP"],
        "expected_interrupted_state": "SETUP",
        "initial_job_delay": 0.0,
    },

    "S1_D_PROCESSING_FAILURE": {
        "description": "One failure during PROCESSING",
        "planned_failure_states": ["PROCESSING"],
        "expected_interrupted_state": "PROCESSING",
        "initial_job_delay": 0.0,
    },

    "S1_E_REPEATED_FAILURES": {
        "description": (
            "Repeated failures during SETUP, PROCESSING, "
            "and SETUP in a subsequent job"
        ),
        "planned_failure_states": [
            "SETUP",
            "PROCESSING",
            "SETUP",
        ],
        "expected_interrupted_state": None,
        "initial_job_delay": 0.0,
    },
}



SIMULATION_HORIZON = 240.0

MIN_INTERARRIVAL_TIME = 8.0
MAX_INTERARRIVAL_TIME = 20.0

IDLE_FAILURE_DELAY = 0.5
REPAIR_RESPONSE_DURATION = 0.5
REPAIR_DURATION = 1.0



CONFIDENCE_LEVEL = 0.95

STATE_VALUES = [
    "IDLE",
    "SETUP",
    "PROCESSING",
    "FAULTED",
    "REPAIR",
]


PILOT_NUM_REPLICATIONS = 2
PILOT_EVENT_COUNT_LEVELS = (100, 250, 500)
PILOT_FAILURE_CYCLES = 5
PILOT_MIXED_FAILURE_SEQUENCE = ("SETUP", "PROCESSING", "SETUP")


PILOT_RESULTS_DIR = (
    PROJECT_ROOT / "experiments" / "S1" / "results" / "pilot"
)
PILOT_RAW_DIR = PILOT_RESULTS_DIR / "raw"
PILOT_AGGREGATED_DIR = PILOT_RESULTS_DIR / "aggregated"
PILOT_PLOTS_DIR = PILOT_RESULTS_DIR / "plots"
PILOT_REPORTS_DIR = PILOT_RESULTS_DIR / "reports"
PILOT_OUTPUT_FILE = PILOT_REPORTS_DIR / "output.txt"


def get_simulation_horizon(target_event_count: int) -> float:
    if target_event_count <= 0:
        raise ValueError("target_event_count must be positive.")
    return max(
        SIMULATION_HORIZON,
        float(target_event_count) * MAX_INTERARRIVAL_TIME * 2.0
        + 100.0,
    )


def build_pilot_scenario_matrix():
    
    configurations = {}

    for event_count in PILOT_EVENT_COUNT_LEVELS:
        name = f"S1_PILOT_NORMAL__N{event_count}"
        configurations[name] = {
            "description": f"Pilot normal operation; target {event_count} events",
            "scenario_type": "normal",
            "planned_failure_states": [],
            "expected_interrupted_state": None,
            "initial_job_delay": 0.0,
            "target_event_count": event_count,
            "failure_state": None,
            "failure_cycles": 0,
        }

    for failure_state in ("IDLE", "SETUP", "PROCESSING"):
        name = f"S1_PILOT_{failure_state}__N100__CYCLES5"
        configurations[name] = {
            "description": (
                f"Pilot: five failure/repair cycles during {failure_state}"
            ),
            "scenario_type": "failure",
            "planned_failure_states": [
                failure_state
            ] * PILOT_FAILURE_CYCLES,
            "expected_interrupted_state": failure_state,
            "initial_job_delay": (
                20.0 if failure_state == "IDLE" else 0.0
            ),
    
            "min_interarrival_time": (
                40.0 if failure_state == "IDLE" else MIN_INTERARRIVAL_TIME
            ),
            "max_interarrival_time": (
                50.0 if failure_state == "IDLE" else MAX_INTERARRIVAL_TIME
            ),
            "target_event_count": 100,
            "failure_state": failure_state,
            "failure_cycles": PILOT_FAILURE_CYCLES,
        }

    name = "S1_PILOT_MIXED__N100__CYCLES3"
    configurations[name] = {
        "description": (
            "Pilot mixed failures: SETUP -> PROCESSING -> SETUP"
        ),
        "scenario_type": "mixed_repeated_failure",
        "planned_failure_states": list(PILOT_MIXED_FAILURE_SEQUENCE),
        "expected_interrupted_state": None,
        "initial_job_delay": 0.0,
        "target_event_count": 100,
        "failure_state": "MIXED",
        "failure_cycles": len(PILOT_MIXED_FAILURE_SEQUENCE),
    }

    return configurations


def get_pilot_seed(configuration_index: int, replication_index: int) -> int:
    if configuration_index < 0:
        raise ValueError("configuration_index must be non-negative.")
    if not 0 <= replication_index < PILOT_NUM_REPLICATIONS:
        raise ValueError(
            "replication_index must be between 0 and "
            "PILOT_NUM_REPLICATIONS - 1."
        )

    return (
        BASE_RANDOM_SEED
        + 1_000_000
        + configuration_index * PILOT_NUM_REPLICATIONS
        + replication_index
    )


def create_pilot_output_directories():
    for directory in (
        PILOT_RAW_DIR,
        PILOT_AGGREGATED_DIR,
        PILOT_PLOTS_DIR,
        PILOT_REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)




def create_output_directories():


    for directory in (
        RAW_DIR,
        AGGREGATED_DIR,
        PLOTS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)



EVENT_COUNT_LEVELS = (100, 250, 500)

FAILURE_STATE_LEVELS = ("IDLE", "SETUP", "PROCESSING")


FAILURE_CYCLE_LEVELS = (1, 3, 5)


MIXED_FAILURE_SEQUENCE = ("SETUP", "PROCESSING", "SETUP")

EXPECTED_CONFIGURATION_COUNT = (
    len(EVENT_COUNT_LEVELS)
    + len(EVENT_COUNT_LEVELS)
      * len(FAILURE_STATE_LEVELS)
      * len(FAILURE_CYCLE_LEVELS)
    + len(EVENT_COUNT_LEVELS)
)


def build_scenario_matrix():
   

    configurations = {}

    for event_count in EVENT_COUNT_LEVELS:
        name = f"S1_A_NORMAL__N{event_count}"

        configurations[name] = {
            "description": (
                f"Normal operation; stop after {event_count} generated events"
            ),
            "scenario_type": "normal",
            "planned_failure_states": [],
            "expected_interrupted_state": None,
            "initial_job_delay": 0.0,
            "target_event_count": event_count,
            "failure_state": None,
            "failure_cycles": 0,
        }

    for event_count in EVENT_COUNT_LEVELS:
        for failure_state in FAILURE_STATE_LEVELS:
            for failure_cycles in FAILURE_CYCLE_LEVELS:
                name = (
                    f"S1_FAILURE__N{event_count}"
                    f"__STATE_{failure_state}"
                    f"__CYCLES_{failure_cycles}"
                )

                configurations[name] = {
                    "description": (
                        f"{failure_cycles} failure/repair cycle(s) during "
                        f"{failure_state}; target {event_count} generated events"
                    ),
                    "scenario_type": "failure",
                    "planned_failure_states": [
                        failure_state
                    ] * failure_cycles,
                    "expected_interrupted_state": failure_state,
                    "initial_job_delay": (
                        20.0 if failure_state == "IDLE" else 0.0
                    ),
                    "min_interarrival_time": (
                        40.0 if failure_state == "IDLE" else MIN_INTERARRIVAL_TIME
                    ),
                    "max_interarrival_time": (
                        50.0 if failure_state == "IDLE" else MAX_INTERARRIVAL_TIME
                    ),
                    "target_event_count": event_count,
                    "failure_state": failure_state,
                    "failure_cycles": failure_cycles,
                }

  
    for event_count in EVENT_COUNT_LEVELS:
        name = f"S1_MIXED_REPEATED__N{event_count}"

        configurations[name] = {
            "description": (
                "Three mixed-state failure/repair cycles in the sequence "
                "SETUP -> PROCESSING -> SETUP; "
                f"target {event_count} generated events"
            ),
            "scenario_type": "mixed_repeated_failure",
            "planned_failure_states": list(MIXED_FAILURE_SEQUENCE),
            "expected_interrupted_state": None,
            "initial_job_delay": 0.0,
            "target_event_count": event_count,
            "failure_state": "MIXED",
            "failure_cycles": len(MIXED_FAILURE_SEQUENCE),
        }

    if len(configurations) != EXPECTED_CONFIGURATION_COUNT:
        raise RuntimeError(
            "S1 scenario matrix construction failed: "
            f"expected {EXPECTED_CONFIGURATION_COUNT} configurations, "
            f"created {len(configurations)}."
        )

    return configurations


def get_replication_seed(configuration_index: int, replication_index: int) -> int:
  
    if configuration_index < 0:
        raise ValueError("configuration_index must be non-negative.")
    if not 0 <= replication_index < NUM_REPLICATIONS:
        raise ValueError(
            "replication_index must be between 0 and NUM_REPLICATIONS - 1."
        )

    return (
        BASE_RANDOM_SEED
        + configuration_index * NUM_REPLICATIONS
        + replication_index
    )
