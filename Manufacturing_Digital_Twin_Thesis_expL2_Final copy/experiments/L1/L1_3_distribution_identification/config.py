


EXPERIMENT_NAME = "L1.3_Distribution_Identification"



SAMPLE_SIZES = (20, 50, 100, 200)

NUM_REPLICATIONS = 30

BASE_RANDOM_SEED = 20261129


CANDIDATE_DISTRIBUTIONS = (
    "normal",
    "lognormal",
    "gamma",
    "weibull",
    "exponential",
)



DISTRIBUTION_CONFIGS = {
    "normal": {
        "true_parameters": {
            "mu": 10.0,
            "sigma": 2.0,
        },
        "estimated_parameters": ("mu", "sigma"),
    },

    "lognormal": {
        "true_parameters": {
            "shape": 0.3,
            "loc": 0.0,
            "scale": 10.0,
        },
        "estimated_parameters": ("shape", "scale"),
    },

    "gamma": {
        "true_parameters": {
            "shape": 4.0,
            "loc": 0.0,
            "scale": 2.5,
        },
        "estimated_parameters": ("shape", "scale"),
    },

    "weibull": {
        "true_parameters": {
            "shape": 2.0,
            "loc": 0.0,
            "scale": 12.0,
        },
        "estimated_parameters": ("shape", "scale"),
    },

    "exponential": {
        "true_parameters": {
            "loc": 0.0,
            "scale": 10.0,
        },
        "estimated_parameters": ("scale",),
    },
}



# Positive-valued distributions use a fixed zero location.
FIXED_LOCATION = 0.0

# Candidate ranking criterion.
SELECTION_CRITERION = "ks_statistic"



PROCESSING_DRIFT_ENABLED = False
WORKER_PROCESSING_ENABLED = False
FAILURES_ENABLED = False



RESULTS_DIR = "results"

SAVE_RAW_RESULTS = True
SAVE_AGGREGATED_RESULTS = True
GENERATE_PLOTS = True




def validate_configuration():

    if NUM_REPLICATIONS < 2:
        raise ValueError(
            "NUM_REPLICATIONS must be at least 2."
        )

    if not SAMPLE_SIZES:
        raise ValueError(
            "SAMPLE_SIZES cannot be empty."
        )

    if any(size < 2 for size in SAMPLE_SIZES):
        raise ValueError(
            "All sample sizes must be at least 2."
        )

    if set(CANDIDATE_DISTRIBUTIONS) != set(DISTRIBUTION_CONFIGS):
        raise ValueError(
            "Candidate distributions and ground-truth "
            "distribution configurations do not match."
        )

    for distribution, config in DISTRIBUTION_CONFIGS.items():

        if "true_parameters" not in config:
            raise ValueError(
                f"Missing true parameters for {distribution}."
            )

        if "estimated_parameters" not in config:
            raise ValueError(
                f"Missing estimated parameters for {distribution}."
            )

    return True


if __name__ == "__main__":
    validate_configuration()
    print(f"{EXPERIMENT_NAME}: configuration is valid.")
