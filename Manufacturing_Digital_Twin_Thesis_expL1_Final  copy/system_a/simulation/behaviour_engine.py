
import math
import random


class BehaviourEngine:
   

    SUPPORTED_PROCESSING_DISTRIBUTIONS = {
        "normal",
        "lognormal",
        "gamma",
        "weibull",
        "exponential",
    }

    def __init__(
        self,
        processing_time_mean: float = 10.0,
        processing_time_std: float = 1.0,
        drift_per_job: float = 0.2,

 

        processing_distribution: str = "normal",
        processing_distribution_params: dict | None = None,

    

        processing_drift_enabled: bool = True,
        worker_processing_enabled: bool = True,

 

        failure_probability: float = 0.25,

        response_time_mean: float = 2.0,
        response_time_std: float = 0.4,

        repair_time_mean: float = 3.0,
        repair_time_std: float = 0.5,

    

        worker_profiles: dict[str, dict] | None = None,
    ):


        self.processing_time_mean = (
            processing_time_mean
        )

        self.processing_time_std = (
            processing_time_std
        )

        self.drift_per_job = drift_per_job

        # Number of completed jobs
        self.completed_jobs = 0

    

        self.processing_distribution = (
            str(processing_distribution).lower()
        )

        if (
            self.processing_distribution
            not in self.SUPPORTED_PROCESSING_DISTRIBUTIONS
        ):
            raise ValueError(
                f"Unsupported processing distribution: "
                f"'{processing_distribution}'. "
                f"Supported distributions: "
                f"{sorted(self.SUPPORTED_PROCESSING_DISTRIBUTIONS)}"
            )

        self.processing_distribution_params = (
            self._validate_processing_distribution_params(
                processing_distribution_params
            )
        )

    

        self.processing_drift_enabled = bool(
            processing_drift_enabled
        )

        self.worker_processing_enabled = bool(
            worker_processing_enabled
        )

    

        self.failure_probability = (
            failure_probability
        )

        self.response_time_mean = (
            response_time_mean
        )

        self.response_time_std = (
            response_time_std
        )

        self.repair_time_mean = (
            repair_time_mean
        )

        self.repair_time_std = (
            repair_time_std
        )

  

        self.worker_profiles = (
            worker_profiles
            if worker_profiles is not None
            else {}
        )

    # =====================================================
    # Processing Distribution Validation
    # =====================================================

    def _validate_processing_distribution_params(
        self,
        params: dict | None,
    ) -> dict:
       

        if params is None:

            return {}

        if not isinstance(params, dict):

            raise TypeError(
                "processing_distribution_params "
                "must be a dictionary or None."
            )

        params = dict(params)

        # -------------------------------------------------
        # Normal distribution
        # -------------------------------------------------

        if self.processing_distribution == "normal":

            mu = params.get(
                "mu",
                self.processing_time_mean,
            )

            sigma = params.get(
                "sigma",
                self.processing_time_std,
            )

            if sigma <= 0:

                raise ValueError(
                    "Normal distribution sigma must be positive."
                )

            return {
                "mu": float(mu),
                "sigma": float(sigma),
            }

        # -------------------------------------------------
        # Positive-support distributions
        # -------------------------------------------------

        location = params.get("loc", 0.0)

        if float(location) != 0.0:

            raise ValueError(
                "The location parameter must be zero "
                "for L1.2 processing distributions."
            )

        if self.processing_distribution == "exponential":

            scale = params.get("scale")

            if scale is None or float(scale) <= 0:

                raise ValueError(
                    "Exponential distribution requires "
                    "a positive scale parameter."
                )

            return {
                "loc": 0.0,
                "scale": float(scale),
            }

        shape = params.get("shape")
        scale = params.get("scale")

        if shape is None or float(shape) <= 0:

            raise ValueError(
                f"{self.processing_distribution} "
                "distribution requires a positive shape parameter."
            )

        if scale is None or float(scale) <= 0:

            raise ValueError(
                f"{self.processing_distribution} "
                "distribution requires a positive scale parameter."
            )

        return {
            "shape": float(shape),
            "loc": 0.0,
            "scale": float(scale),
        }



    def sample_processing_time(self) -> float:
      

        # -------------------------------------------------
        # Calculate processing-time drift
        # -------------------------------------------------

        drift = 0.0

        if self.processing_drift_enabled:

            drift = (
                self.completed_jobs
                * self.drift_per_job
            )

        # -------------------------------------------------
        # Normal distribution
        # -------------------------------------------------

        if self.processing_distribution == "normal":

            if self.processing_distribution_params:

                mu = self.processing_distribution_params["mu"]
                sigma = self.processing_distribution_params["sigma"]

            else:

                mu = self.processing_time_mean
                sigma = self.processing_time_std

            sampled_time = random.gauss(
                mu + drift,
                sigma,
            )

        # -------------------------------------------------
        # Lognormal distribution
        # -------------------------------------------------

        elif self.processing_distribution == "lognormal":

            params = self.processing_distribution_params

            sampled_time = random.lognormvariate(
                math.log(params["scale"]),
                params["shape"],
            )

            sampled_time += drift

        # -------------------------------------------------
        # Gamma distribution
        # -------------------------------------------------

        elif self.processing_distribution == "gamma":

            params = self.processing_distribution_params

            sampled_time = random.gammavariate(
                params["shape"],
                params["scale"],
            )

            sampled_time += drift

        # -------------------------------------------------
        # Weibull distribution
        # -------------------------------------------------

        elif self.processing_distribution == "weibull":

            params = self.processing_distribution_params

            sampled_time = random.weibullvariate(
                params["scale"],
                params["shape"],
            )

            sampled_time += drift

        # -------------------------------------------------
        # Exponential distribution
        # -------------------------------------------------

        elif self.processing_distribution == "exponential":

            params = self.processing_distribution_params

            sampled_time = random.expovariate(
                1.0 / params["scale"]
            )

            sampled_time += drift

        else:

            raise RuntimeError(
                "Unexpected processing distribution."
            )

      

        if (
            self.processing_distribution == "normal"
            and not self.processing_distribution_params
        ):

            return max(
                0.1,
                sampled_time,
            )

        return max(
            0.0,
            sampled_time,
        )

    # =====================================================
    # Worker Behaviour
    # =====================================================

    def _get_worker_profile(
        self,
        worker_id: str,
    ) -> dict:
       

        if worker_id not in self.worker_profiles:

            raise KeyError(
                f"No behavioural profile exists for worker "
                f"'{worker_id}'."
            )

        return self.worker_profiles[
            worker_id
        ]

    # -----------------------------------------------------
    # Setup time
    # -----------------------------------------------------

    def sample_setup_time(
        self,
        worker_id: str,
    ) -> float:
        

        profile = self._get_worker_profile(
            worker_id
        )

        sampled_time = random.gauss(
            profile["setup_mean"],
            profile["setup_std"],
        )

        return max(
            0.1,
            sampled_time,
        )

 

    def sample_worker_processing_time(
        self,
        worker_id: str,
    ) -> float:
       

        if not self.worker_processing_enabled:

            return 0.0

        profile = self._get_worker_profile(
            worker_id
        )

        sampled_time = random.gauss(
            profile[
                "worker_processing_mean"
            ],
            profile[
                "worker_processing_std"
            ],
        )

        return max(
            0.0,
            sampled_time,
        )



    def sample_worker_repair_response_time(
        self,
        worker_id: str,
    ) -> float:
       

        profile = self._get_worker_profile(
            worker_id
        )

        sampled_time = random.gauss(
            profile[
                "repair_response_mean"
            ],
            profile[
                "repair_response_std"
            ],
        )

        return max(
            0.1,
            sampled_time,
        )

 

    def should_fail(self) -> bool:
       

        return (
            random.random()
            < self.failure_probability
        )

    # -----------------------------------------------------

    def sample_idle_failure_wait_time(self) -> float:
       

        if self.failure_probability <= 0:
            return float("inf")

        if self.failure_probability >= 1:
            return 0.0

        reference_time = max(
            0.1,
            self.processing_time_mean,
        )

       

        hazard_rate = (
            -math.log(
                1.0 - self.failure_probability
            ) / reference_time
        )

        # Exponential time-to-failure.

        return random.expovariate(
            hazard_rate
        )

    # -----------------------------------------------------

    def sample_failure_time(
        self,
        processing_time: float,
    ) -> float:
       

        if processing_time <= 0:
            return 0.0

        if processing_time <= 0.2:
            return processing_time

        return random.uniform(
            0.1,
            processing_time - 0.1,
        )

    # -----------------------------------------------------

    def sample_response_time(self) -> float:
       

        sampled_time = random.gauss(
            self.response_time_mean,
            self.response_time_std,
        )

        return max(
            0.1,
            sampled_time,
        )

    # -----------------------------------------------------

    def sample_repair_time(
        self,
        worker_id: str,
    ) -> float:
       

        machine_repair_time = random.gauss(
            self.repair_time_mean,
            self.repair_time_std,
        )

        profile = self._get_worker_profile(
            worker_id
        )

        worker_repair_adjustment = random.gauss(
            profile[
                "repair_adjustment_mean"
            ],
            profile[
                "repair_adjustment_std"
            ],
        )

        sampled_time = (
            machine_repair_time
            + worker_repair_adjustment
        )

        return max(
            0.1,
            sampled_time,
        )

 

    def job_completed(self):
       

        self.completed_jobs += 1

 

    def get_hidden_state(self):
      

        return {
            "current_mean_processing_time": (
                self.processing_time_mean
                + self.completed_jobs
                * self.drift_per_job
            ),
            "completed_jobs": self.completed_jobs,
            "processing_distribution": (
                self.processing_distribution
            ),
            "processing_drift_enabled": (
                self.processing_drift_enabled
            ),
            "worker_processing_enabled": (
                self.worker_processing_enabled
            ),
        }
