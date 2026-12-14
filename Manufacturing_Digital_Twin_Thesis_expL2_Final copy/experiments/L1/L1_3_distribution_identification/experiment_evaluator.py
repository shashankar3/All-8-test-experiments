


from typing import Any, Dict, Optional

import numpy as np
from scipy import stats


class ExperimentEvaluator:

    SUPPORTED_DISTRIBUTIONS = (
        "normal",
        "lognormal",
        "gamma",
        "weibull",
        "exponential",
    )

    FIXED_BASELINE_DISTRIBUTION = "normal"


    CDF_GRID_POINTS = 20001

    # Quantile limits used to construct the comparison interval.
    CDF_LOWER_QUANTILE = 1e-6
    CDF_UPPER_QUANTILE = 1.0 - 1e-6

    def __init__(self):
        pass

    # =========================================================
    # VALIDATION
    # =========================================================

    @staticmethod
    def _normalise_distribution_name(name: str) -> str:

        if not isinstance(name, str):
            raise TypeError(
                "Distribution name must be a string."
            )

        normalised_name = name.strip().lower()

        if normalised_name not in ExperimentEvaluator.SUPPORTED_DISTRIBUTIONS:
            raise ValueError(
                f"Unsupported distribution: {name}. "
                f"Supported distributions: "
                f"{ExperimentEvaluator.SUPPORTED_DISTRIBUTIONS}"
            )

        return normalised_name

    @staticmethod
    def _extract_ks_statistic(
        candidate_result: Any,
    ) -> Optional[float]:

        if candidate_result is None:
            return None

        if isinstance(candidate_result, dict):
            value = candidate_result.get("ks_statistic")
        else:
            value = getattr(
                candidate_result,
                "ks_statistic",
                None,
            )

        if value is None:
            return None

        return float(value)



    @staticmethod
    def _build_distribution(
        distribution_name: str,
        parameters: dict,
    ):
      

        distribution_name = (
            ExperimentEvaluator._normalise_distribution_name(
                distribution_name
            )
        )

        if not isinstance(parameters, dict):
            raise TypeError(
                "Distribution parameters must be a dictionary."
            )

        if distribution_name == "normal":

            mu = float(parameters["mu"])
            sigma = float(parameters["sigma"])

            if sigma <= 0.0:
                raise ValueError(
                    "Normal sigma must be positive."
                )

            return stats.norm(
                loc=mu,
                scale=sigma,
            )

        if distribution_name == "lognormal":

            shape = float(parameters["shape"])
            loc = float(parameters.get("loc", 0.0))
            scale = float(parameters["scale"])

            if shape <= 0.0 or scale <= 0.0:
                raise ValueError(
                    "Lognormal shape and scale must be positive."
                )

            return stats.lognorm(
                s=shape,
                loc=loc,
                scale=scale,
            )

        if distribution_name == "gamma":

            shape = float(parameters["shape"])
            loc = float(parameters.get("loc", 0.0))
            scale = float(parameters["scale"])

            if shape <= 0.0 or scale <= 0.0:
                raise ValueError(
                    "Gamma shape and scale must be positive."
                )

            return stats.gamma(
                a=shape,
                loc=loc,
                scale=scale,
            )

        if distribution_name == "weibull":

            shape = float(parameters["shape"])
            loc = float(parameters.get("loc", 0.0))
            scale = float(parameters["scale"])

            if shape <= 0.0 or scale <= 0.0:
                raise ValueError(
                    "Weibull shape and scale must be positive."
                )

            return stats.weibull_min(
                c=shape,
                loc=loc,
                scale=scale,
            )

        if distribution_name == "exponential":

            loc = float(parameters.get("loc", 0.0))
            scale = float(parameters["scale"])

            if scale <= 0.0:
                raise ValueError(
                    "Exponential scale must be positive."
                )

            return stats.expon(
                loc=loc,
                scale=scale,
            )

        raise ValueError(
            f"Unsupported distribution: {distribution_name}"
        )



    @classmethod
    def _calculate_cdf_distance(
        cls,
        true_distribution,
        fitted_distribution,
    ) -> float:
        

        lower_probability = cls.CDF_LOWER_QUANTILE
        upper_probability = cls.CDF_UPPER_QUANTILE

        quantiles = []

        for distribution in (
            true_distribution,
            fitted_distribution,
        ):

            lower = float(
                distribution.ppf(lower_probability)
            )

            upper = float(
                distribution.ppf(upper_probability)
            )

            if not np.isfinite(lower) or not np.isfinite(upper):
                raise ValueError(
                    "Could not construct a finite CDF comparison interval."
                )

            quantiles.extend([lower, upper])

        x_min = min(quantiles)
        x_max = max(quantiles)

        if x_max <= x_min:
            raise ValueError(
                "Invalid CDF comparison interval."
            )

        x_values = np.linspace(
            x_min,
            x_max,
            cls.CDF_GRID_POINTS,
        )

        true_cdf = true_distribution.cdf(x_values)

        fitted_cdf = fitted_distribution.cdf(x_values)

        absolute_differences = np.abs(
            true_cdf - fitted_cdf
        )

        distance = float(
            np.max(absolute_differences)
        )

        if not np.isfinite(distance):
            raise ValueError(
                "CDF distance calculation returned a non-finite value."
            )

        return distance

   

    def _evaluate_representation(
        self,
        samples,
        true_distribution_name,
        true_parameters,
        selected_distribution_name,
        candidate_results,
    ):
        

        samples = np.asarray(
            samples,
            dtype=float,
        )

        if samples.ndim != 1 or len(samples) < 2:
            raise ValueError(
                "Representation evaluation requires at least "
                "two one-dimensional observations."
            )

        if not np.all(np.isfinite(samples)):
            raise ValueError(
                "Samples contain non-finite values."
            )

     -

        true_distribution = self._build_distribution(
            true_distribution_name,
            true_parameters,
        )


        fixed_mu, fixed_sigma = stats.norm.fit(samples)

        fixed_normal_parameters = {
            "mu": float(fixed_mu),
            "sigma": float(fixed_sigma),
        }

        fixed_normal_distribution = stats.norm(
            loc=fixed_mu,
            scale=fixed_sigma,
        )



        selected_candidate = candidate_results.get(
            selected_distribution_name
        )

        if not isinstance(selected_candidate, dict):
            raise ValueError(
                "Selected candidate result is missing or invalid."
            )

        selected_parameters = selected_candidate.get(
            "estimated_parameters"
        )

        if not isinstance(selected_parameters, dict):
            raise ValueError(
                "Selected candidate does not contain valid "
                "estimated parameters."
            )

        selected_fitted_distribution = self._build_distribution(
            selected_distribution_name,
            selected_parameters,
        )

   
        fixed_normal_distance = self._calculate_cdf_distance(
            true_distribution,
            fixed_normal_distribution,
        )

        selected_candidate_distance = self._calculate_cdf_distance(
            true_distribution,
            selected_fitted_distribution,
        )


        representation_improvement = (
            fixed_normal_distance
            - selected_candidate_distance
        )

        return {
            "fixed_baseline_distribution": "normal",

            "fixed_normal_estimated_parameters": (
                fixed_normal_parameters
            ),

            "fixed_normal_true_cdf_distance": (
                fixed_normal_distance
            ),

            "selected_candidate_true_cdf_distance": (
                selected_candidate_distance
            ),

            "representation_improvement": (
                representation_improvement
            ),
        }



    def evaluate(
        self,
        true_distribution: str,
        identification_result: Dict[str, Any],
        replication: int,
        sample_size: int,
        seed: Optional[int] = None,
        samples=None,
        true_parameters=None,
    ) -> Dict[str, Any]:
   

        true_distribution = self._normalise_distribution_name(
            true_distribution
        )

        if not isinstance(identification_result, dict):
            raise TypeError(
                "identification_result must be a dictionary."
            )

        selected_distribution = identification_result.get(
            "selected_distribution"
        )

        if selected_distribution is None:
            raise ValueError(
                "Identification result does not contain "
                "'selected_distribution'."
            )

        selected_distribution = self._normalise_distribution_name(
            selected_distribution
        )

        if replication < 1:
            raise ValueError(
                "Replication number must be at least 1."
            )

        if sample_size < 2:
            raise ValueError(
                "Sample size must be at least 2."
            )

        if identification_result.get("sample_size") is not None:

            identified_sample_size = int(
                identification_result["sample_size"]
            )

            if identified_sample_size != sample_size:
                raise ValueError(
                    "Sample-size mismatch: evaluator received "
                    f"{sample_size}, but the identifier reports "
                    f"{identified_sample_size}."
                )



        correctly_identified = (
            selected_distribution == true_distribution
        )

   

        candidate_results = identification_result.get(
            "candidate_results",
            {},
        )

        if not isinstance(candidate_results, dict):
            raise TypeError(
                "'candidate_results' must be a dictionary."
            )

        ks_statistics = {}

        for distribution in self.SUPPORTED_DISTRIBUTIONS:

            candidate_result = candidate_results.get(
                distribution
            )

            ks_statistics[
                f"ks_{distribution}"
            ] = self._extract_ks_statistic(
                candidate_result
            )

        selected_ks_statistic = identification_result.get(
            "ks_statistic"
        )

        if selected_ks_statistic is None:
            selected_ks_statistic = identification_result.get(
                "selected_ks_statistic"
            )

        if selected_ks_statistic is not None:
            selected_ks_statistic = float(
                selected_ks_statistic
            )

  

        result = {
            "replication": int(replication),
            "seed": seed,
            "true_distribution": true_distribution,
            "selected_distribution": selected_distribution,
            "sample_size": int(sample_size),
            "correct_identification": int(
                correctly_identified
            ),
            "selected_ks_statistic": selected_ks_statistic,
        }

        result.update(ks_statistics)



        if samples is None:
            raise ValueError(
                "Samples must be supplied for representation evaluation."
            )

        if true_parameters is None:
            raise ValueError(
                "True parameters must be supplied for representation evaluation."
            )

        representation_results = self._evaluate_representation(
            samples=samples,
            true_distribution_name=true_distribution,
            true_parameters=true_parameters,
            selected_distribution_name=selected_distribution,
            candidate_results=candidate_results,
        )

        result.update(representation_results)

        return result
