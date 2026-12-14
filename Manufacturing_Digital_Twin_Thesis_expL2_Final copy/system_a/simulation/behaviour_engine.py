import math
import random


class BehaviourEngine:
    

    def __init__(
        self,
        processing_time_mean: float = 10.0,
        processing_time_std: float = 1.0,
        drift_per_job: float = 0.2,

        # -------------------------------------------------
        # Failure behaviour
        # -------------------------------------------------

        failure_probability: float = 0.25,

        response_time_mean: float = 2.0,
        response_time_std: float = 0.4,

        repair_time_mean: float = 3.0,
        repair_time_std: float = 0.5,

        # -------------------------------------------------
        # Generated worker behaviour
        # -------------------------------------------------

        worker_profiles: dict[str, dict] | None = None,

        # -------------------------------------------------
        # Processing-time distribution (L1.3 support)
        # -------------------------------------------------

        processing_distribution: str = "normal",
        processing_distribution_params: dict | None = None,
        processing_drift_enabled: bool = True,
    ):

        # =================================================
        # Machine behaviour
        # =================================================

        self.processing_time_mean = processing_time_mean
        self.processing_time_std = processing_time_std
        self.drift_per_job = drift_per_job

      
        self.processing_distribution = str(
            processing_distribution
        ).strip().lower()

        supported_distributions = {
            "normal",
            "lognormal",
            "gamma",
            "weibull",
            "exponential",
        }

        if self.processing_distribution not in supported_distributions:
            raise ValueError(
                "Unsupported processing_distribution "
                f"'{processing_distribution}'. Expected one of "
                f"{sorted(supported_distributions)}."
            )

        self.processing_drift_enabled = bool(
            processing_drift_enabled
        )

        if processing_distribution_params is None:
            if self.processing_distribution == "normal":
                processing_distribution_params = {
                    "mu": processing_time_mean,
                    "sigma": processing_time_std,
                }
            else:
                raise ValueError(
                    "processing_distribution_params must be supplied "
                    "for non-Normal processing distributions."
                )

        self.processing_distribution_params = dict(
            processing_distribution_params
        )

        self._validate_processing_distribution_params()

        # Number of completed jobs
        self.completed_jobs = 0

        # =================================================
        # Failure behaviour
        # =================================================

        self.failure_probability = failure_probability
        self.response_time_mean = response_time_mean
        self.response_time_std = response_time_std
        self.repair_time_mean = repair_time_mean
        self.repair_time_std = repair_time_std

        # =================================================
        # Worker behaviour
        # =================================================

      
        self.worker_profiles = (
            worker_profiles
            if worker_profiles is not None
            else {}
        )

    # =====================================================
    # Machine Processing Behaviour
    # =====================================================

    def _validate_processing_distribution_params(self) -> None:
   

        params = self.processing_distribution_params

        def require_finite(name: str, value) -> float:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Processing distribution parameter '{name}' "
                    "must be a finite number."
                ) from None

            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"Processing distribution parameter '{name}' "
                    "must be finite."
                )

            return numeric_value

        family = self.processing_distribution

        if family == "normal":
            mu = params.get(
                "mu",
                params.get("mean", self.processing_time_mean)
            )

            sigma = params.get(
                "sigma",
                params.get("std", self.processing_time_std)
            )

            mu = require_finite("mu", mu)
            sigma = require_finite("sigma", sigma)

            if sigma <= 0:
                raise ValueError(
                    "Normal distribution sigma must be greater than zero."
                )

            normalized = {
                "mu": mu,
                "sigma": sigma,
            }

        else:
            shape = None

            if family in {"lognormal", "gamma", "weibull"}:
                shape = require_finite(
                    "shape",
                    params.get("shape")
                )

                if shape <= 0:
                    raise ValueError(
                        f"{family.capitalize()} distribution shape "
                        "must be greater than zero."
                    )

            scale = require_finite(
                "scale",
                params.get("scale")
            )

            if scale <= 0:
                raise ValueError(
                    f"{family.capitalize()} distribution scale "
                    "must be greater than zero."
                )

            loc = require_finite(
                "loc",
                params.get("loc", 0.0)
            )

            normalized = {
                "loc": loc,
                "scale": scale,
            }

            if shape is not None:
                normalized["shape"] = shape

        self.processing_distribution_params = normalized

    def sample_processing_time(self) -> float:
       

        params = self.processing_distribution_params
        family = self.processing_distribution

        drift = (
            self.completed_jobs * self.drift_per_job
            if self.processing_drift_enabled
            else 0.0
        )

        if family == "normal":

            sampled_time = random.gauss(
                params["mu"] + drift,
                params["sigma"],
            )

        elif family == "lognormal":

            sampled_time = (
                params["loc"]
                + random.lognormvariate(
                    math.log(params["scale"]),
                    params["shape"],
                )
                + drift
            )

        elif family == "gamma":

            sampled_time = (
                params["loc"]
                + random.gammavariate(
                    params["shape"],
                    params["scale"],
                )
                + drift
            )

        elif family == "weibull":

            sampled_time = (
                params["loc"]
                + random.weibullvariate(
                    params["scale"],
                    params["shape"],
                )
                + drift
            )

        elif family == "exponential":

            sampled_time = (
                params["loc"]
                + random.expovariate(
                    1.0 / params["scale"]
                )
                + drift
            )

        else:
            raise RuntimeError(
                f"Unsupported processing distribution: {family}"
            )

        return max(0.1, sampled_time)



    def _get_worker_profile(
        self,
        worker_id: str,
    ) -> dict:
       

        if worker_id not in self.worker_profiles:
            raise KeyError(
                f"No behavioural profile exists for worker "
                f"'{worker_id}'."
            )

        return self.worker_profiles[worker_id]

 

    def sample_setup_time(
        self,
        worker_id: str,
    ) -> float:
       

        profile = self._get_worker_profile(worker_id)

        sampled_time = random.gauss(
            profile["setup_mean"],
            profile["setup_std"],
        )

        return max(0.1, sampled_time)

    # -----------------------------------------------------
    # Worker processing contribution
    # -----------------------------------------------------

    def sample_worker_processing_time(
        self,
        worker_id: str,
    ) -> float:
       

        profile = self._get_worker_profile(worker_id)

        sampled_time = random.gauss(
            profile["worker_processing_mean"],
            profile["worker_processing_std"],
        )

        return max(0.0, sampled_time)

    # -----------------------------------------------------
    # Worker repair response
    # -----------------------------------------------------

    def sample_worker_repair_response_time(
        self,
        worker_id: str,
    ) -> float:
       

        profile = self._get_worker_profile(worker_id)

        sampled_time = random.gauss(
            profile["repair_response_mean"],
            profile["repair_response_std"],
        )

        return max(0.1, sampled_time)

    # =====================================================
    # Failure Behaviour
    # =====================================================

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

        # P(failure within reference_time) = p
        # => lambda = -ln(1-p) / reference_time
        hazard_rate = (
            -math.log(
                1.0 - self.failure_probability
            ) / reference_time
        )

        # Exponential time-to-failure.
        return random.expovariate(hazard_rate)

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

        return max(0.1, sampled_time)

    # -----------------------------------------------------

    def sample_repair_time(
        self,
        worker_id: str,
    ) -> float:
       

        machine_repair_time = random.gauss(
            self.repair_time_mean,
            self.repair_time_std,
        )

        profile = self._get_worker_profile(worker_id)

        worker_repair_adjustment = random.gauss(
            profile["repair_adjustment_mean"],
            profile["repair_adjustment_std"],
        )

        sampled_time = (
            machine_repair_time
            + worker_repair_adjustment
        )

        return max(0.1, sampled_time)

    # =====================================================
    # Job Completion
    # =====================================================

    def job_completed(self):
      

        self.completed_jobs += 1



    def get_hidden_state(self):
       

        return {
            "current_mean_processing_time": (
                self.processing_time_mean
                + (
                    self.completed_jobs * self.drift_per_job
                    if self.processing_drift_enabled
                    else 0.0
                )
            ),
            "completed_jobs": self.completed_jobs,
        }