


from dataclasses import dataclass
from math import isfinite
from typing import Optional

from system_a.simulation.worker_generator import (
    WorkerGenerationParameters,
)




LOW_VARIABILITY = "low_variability"
MEDIUM_VARIABILITY = "medium_variability"
HIGH_VARIABILITY = "high_variability"

VALID_SCENARIOS = (
    LOW_VARIABILITY,
    MEDIUM_VARIABILITY,
    HIGH_VARIABILITY,
)




BASE_SYSTEM_A_PARAMETERS = {
    "processing_time_mean": 10.0,
    "processing_time_std": 1.0,

    "drift_per_job": 0.0,

    "failure_probability": 0.25,

    "response_time_mean": 2.0,
    "response_time_std": 0.4,

    "repair_time_mean": 3.0,
    "repair_time_std": 0.5,
}




BASE_WORKER_PARAMETERS = WorkerGenerationParameters()




SCENARIO_DEFINITIONS = {

    LOW_VARIABILITY: {
        "failure_probability": 0.10,
        "processing_drift_per_job": 0.05,

        "description": (
            "Low-variability operating scenario with a lower "
            "configured failure-check probability and gradual "
            "processing-time drift."
        ),
    },

    MEDIUM_VARIABILITY: {
        "failure_probability": 0.25,
        "processing_drift_per_job": 0.20,

        "description": (
            "Medium-variability operating scenario with "
            "intermediate failure-check probability and "
            "processing-time drift."
        ),
    },

    HIGH_VARIABILITY: {
        "failure_probability": 0.40,
        "processing_drift_per_job": 0.40,

        "description": (
            "High-variability operating scenario with a higher "
            "configured failure-check probability and stronger "
            "processing-time drift."
        ),
    },
}



@dataclass(frozen=True)
class ScenarioConfiguration:
 

    scenario_name: str

    behaviour_parameters: dict

    worker_parameters: WorkerGenerationParameters

    description: str


# =========================================================
# VALIDATION HELPERS
# =========================================================

def _validate_finite(
    value: float,
    parameter_name: str,
) -> None:

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):

        raise ValueError(
            f"{parameter_name} must be a numeric value."
        )

    if not isfinite(numeric_value):

        raise ValueError(
            f"{parameter_name} must be finite."
        )


def _validate_probability(
    value: float,
    parameter_name: str,
) -> None:

    _validate_finite(
        value,
        parameter_name,
    )

    numeric_value = float(value)

  

    if not 0.0 <= numeric_value < 1.0:

        raise ValueError(
            f"{parameter_name} must be in the interval [0, 1)."
        )


def _validate_non_negative(
    value: float,
    parameter_name: str,
) -> None:

    _validate_finite(
        value,
        parameter_name,
    )

    if float(value) < 0.0:

        raise ValueError(
            f"{parameter_name} cannot be negative."
        )


def _validate_positive(
    value: float,
    parameter_name: str,
) -> None:

    _validate_finite(
        value,
        parameter_name,
    )

    if float(value) <= 0.0:

        raise ValueError(
            f"{parameter_name} must be greater than zero."
        )


def _validate_behaviour_parameters(
    parameters: dict,
) -> None:
  

    positive_parameters = (
        "processing_time_mean",
        "response_time_mean",
        "repair_time_mean",
    )

    non_negative_parameters = (
        "processing_time_std",
        "response_time_std",
        "repair_time_std",
        "drift_per_job",
    )

    for name in positive_parameters:

        _validate_positive(
            parameters[name],
            name,
        )

    for name in non_negative_parameters:

        _validate_non_negative(
            parameters[name],
            name,
        )

    _validate_probability(
        parameters["failure_probability"],
        "failure_probability",
    )



def create_scenario(
    scenario_name: str,
    processing_drift_per_job: Optional[float] = None,
    failure_probability: Optional[float] = None,
    worker_parameters: Optional[
        WorkerGenerationParameters
    ] = None,
) -> ScenarioConfiguration:
   

  
    if scenario_name not in VALID_SCENARIOS:

        raise ValueError(
            f"Unknown P1.1 scenario: {scenario_name}. "
            f"Valid scenarios: {list(VALID_SCENARIOS)}"
        )

    definition = SCENARIO_DEFINITIONS[scenario_name]

  

    selected_failure_probability = (
        definition["failure_probability"]
        if failure_probability is None
        else failure_probability
    )

    selected_processing_drift = (
        definition["processing_drift_per_job"]
        if processing_drift_per_job is None
        else processing_drift_per_job
    )

  

    _validate_probability(
        selected_failure_probability,
        "failure_probability",
    )

    _validate_non_negative(
        selected_processing_drift,
        "processing_drift_per_job",
    )

    # -----------------------------------------------------
    # Build BehaviourEngine parameters
    # -----------------------------------------------------

    behaviour_parameters = (
        BASE_SYSTEM_A_PARAMETERS.copy()
    )

    behaviour_parameters["failure_probability"] = float(
        selected_failure_probability
    )


    behaviour_parameters["drift_per_job"] = float(
        selected_processing_drift
    )


    behaviour_parameters["processing_time_mean"] = (
        BASE_SYSTEM_A_PARAMETERS["processing_time_mean"]
    )

    behaviour_parameters["processing_time_std"] = (
        BASE_SYSTEM_A_PARAMETERS["processing_time_std"]
    )

    # -----------------------------------------------------
    # Resolve worker parameters
    # -----------------------------------------------------

    selected_worker_parameters = (
        BASE_WORKER_PARAMETERS
        if worker_parameters is None
        else worker_parameters
    )

    if not isinstance(
        selected_worker_parameters,
        WorkerGenerationParameters,
    ):

        raise TypeError(
            "worker_parameters must be an instance of "
            "WorkerGenerationParameters."
        )

    # -----------------------------------------------------
    # Validate complete BehaviourEngine configuration
    # -----------------------------------------------------

    _validate_behaviour_parameters(
        behaviour_parameters
    )

    # -----------------------------------------------------
    # Scenario description
    # -----------------------------------------------------

    description = definition["description"]

    if (
        failure_probability is not None
        or processing_drift_per_job is not None
    ):

        description += (
            " One or more scenario parameters were explicitly "
            "overridden for this configuration."
        )

    # -----------------------------------------------------
    # Return scenario
    # -----------------------------------------------------

    return ScenarioConfiguration(

        scenario_name=scenario_name,

        behaviour_parameters=behaviour_parameters,

        worker_parameters=selected_worker_parameters,

        description=description,
    )




def create_low_variability_scenario():

    return create_scenario(
        LOW_VARIABILITY
    )


def create_medium_variability_scenario():

    return create_scenario(
        MEDIUM_VARIABILITY
    )


def create_high_variability_scenario():

    return create_scenario(
        HIGH_VARIABILITY
    )




def get_available_scenarios() -> list[str]:
   

    return [
        LOW_VARIABILITY,
        MEDIUM_VARIABILITY,
        HIGH_VARIABILITY,
    ]


def get_scenario_definition(
    scenario_name: str,
) -> dict:
    

    if scenario_name not in SCENARIO_DEFINITIONS:

        raise ValueError(
            f"Unknown P1.1 scenario: {scenario_name}"
        )

    return SCENARIO_DEFINITIONS[
        scenario_name
    ].copy()
