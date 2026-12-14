


EXPERIMENT_NAME = "L1.2_Parameter_Estimation"

SAMPLE_SIZES = (20,50, 100, 200)

NUM_REPLICATIONS = 30

BASE_RANDOM_SEED = 20261126



DISTRIBUTION_CONFIGS = {

    "normal": {
        "true_parameters": {
            "mu": 10.0,
            "sigma": 2.0,
        },
        "estimated_parameters": (
            "mu",
            "sigma",
        ),
    },

    "lognormal": {
        "true_parameters": {
            "shape": 0.3,
            "loc": 0.0,
            "scale": 10.0,
        },
        "estimated_parameters": (
            "shape",
            "scale",
        ),
    },

    "gamma": {
        "true_parameters": {
            "shape": 4.0,
            "loc": 0.0,
            "scale": 2.5,
        },
        "estimated_parameters": (
            "shape",
            "scale",
        ),
    },

    "weibull": {
        "true_parameters": {
            "shape": 2.0,
            "loc": 0.0,
            "scale": 12.0,
        },
        "estimated_parameters": (
            "shape",
            "scale",
        ),
    },

    "exponential": {
        "true_parameters": {
            "loc": 0.0,
            "scale": 10.0,
        },
        "estimated_parameters": (
            "scale",
        ),
    },

}




RESULTS_DIRECTORY = "results"

RAW_RESULTS_DIRECTORY = "raw"

AGGREGATED_RESULTS_DIRECTORY = "aggregated"

PLOTS_DIRECTORY = "plots"



def validate_configuration():

    if NUM_REPLICATIONS < 2:
        raise ValueError(
            "At least two replications are required."
        )

    if not SAMPLE_SIZES:
        raise ValueError(
            "At least one sample size must be configured."
        )

    if any(n < 2 for n in SAMPLE_SIZES):
        raise ValueError(
            "Every sample size must be at least two."
        )

    if not DISTRIBUTION_CONFIGS:
        raise ValueError(
            "No distributions have been configured."
        )

    for name, config in DISTRIBUTION_CONFIGS.items():

        if "true_parameters" not in config:
            raise ValueError(
                f"Missing true parameters for {name}."
            )

        if "estimated_parameters" not in config:
            raise ValueError(
                f"Missing estimated parameters for {name}."
            )


if __name__ == "__main__":

    validate_configuration()

    print("L1.2 configuration validated.")

    print(
        f"Distribution families: "
        f"{len(DISTRIBUTION_CONFIGS)}"
    )

    print(
        f"Sample sizes: {SAMPLE_SIZES}"
    )

    print(
        f"Replications per configuration: "
        f"{NUM_REPLICATIONS}"
    )

    print(
        f"Total configurations: "
        f"{len(DISTRIBUTION_CONFIGS) * len(SAMPLE_SIZES)}"
    )

    print(
        f"Total replications: "
        f"{len(DISTRIBUTION_CONFIGS) * len(SAMPLE_SIZES) * NUM_REPLICATIONS}"
    )
