
import numpy as np
from scipy import stats

from system_b.estimation.distribution_fitter import DistributionFitter
from system_b.estimation.goodness_of_fit import GoodnessOfFit


class DistributionIdentifier:
  

    CANDIDATE_DISTRIBUTIONS = (
        "normal",
        "lognormal",
        "gamma",
        "weibull",
        "exponential",
    )

    def __init__(self):

        self.distribution_fitter = DistributionFitter()
        self.goodness_of_fit = GoodnessOfFit()

  

    @staticmethod
    def _validate_samples(samples):
     

        if samples is None:
            raise ValueError(
                "Processing-time samples cannot be None."
            )

        samples = np.asarray(
            samples,
            dtype=float,
        )

        samples = samples[
            np.isfinite(samples)
        ]

        if len(samples) < 2:
            raise ValueError(
                "At least two valid observations are required."
            )

        if np.any(samples <= 0.0):
            raise ValueError(
                "Processing-time observations must be positive."
            )

        return samples



    @staticmethod
    def _fit_candidate_parameters(
        distribution_name,
        samples,
    ):
      

        if distribution_name == "normal":

            mu, sigma = stats.norm.fit(samples)

            return {
                "mu": float(mu),
                "sigma": float(sigma),
            }

        elif distribution_name == "lognormal":

            shape, loc, scale = stats.lognorm.fit(
                samples,
                floc=0,
            )

            return {
                "shape": float(shape),
                "loc": float(loc),
                "scale": float(scale),
            }

        elif distribution_name == "gamma":

            shape, loc, scale = stats.gamma.fit(
                samples,
                floc=0,
            )

            return {
                "shape": float(shape),
                "loc": float(loc),
                "scale": float(scale),
            }

        elif distribution_name == "weibull":

            shape, loc, scale = stats.weibull_min.fit(
                samples,
                floc=0,
            )

            return {
                "shape": float(shape),
                "loc": float(loc),
                "scale": float(scale),
            }

        elif distribution_name == "exponential":

            loc, scale = stats.expon.fit(
                samples,
                floc=0,
            )

            return {
                "loc": float(loc),
                "scale": float(scale),
            }

        else:

            raise ValueError(
                f"Unsupported distribution: {distribution_name}"
            )

 

    def _fit_single_candidate(
        self,
        distribution_name,
        samples,
    ):
       

        try:

         

            estimated_parameters = (
                self._fit_candidate_parameters(
                    distribution_name,
                    samples,
                )
            )

            

            fitted_distributions = (
                self.distribution_fitter.fit({
                    distribution_name: estimated_parameters
                })
            )

            if distribution_name not in fitted_distributions:
                return None

            fitted_distribution = (
                fitted_distributions[distribution_name]
            )

      

            result = self.goodness_of_fit.evaluate(
                samples,
                {
                    distribution_name: fitted_distribution
                },
            )

            if result is None:
                return None

            return {
                "distribution": distribution_name,
                "estimated_parameters": estimated_parameters,
                "ks_statistic": result["ks_statistic"],
                "p_value": result["p_value"],
                "distribution_object": fitted_distribution,
            }

        except Exception as error:

            return {
                "distribution": distribution_name,
                "estimated_parameters": None,
                "ks_statistic": None,
                "p_value": None,
                "distribution_object": None,
                "error": str(error),
            }


    def identify(self, samples):
    

        samples = self._validate_samples(samples)

        candidate_results = {}

        fitted_distributions = {}

      

        for distribution_name in self.CANDIDATE_DISTRIBUTIONS:

            result = self._fit_single_candidate(
                distribution_name,
                samples,
            )

            candidate_results[distribution_name] = result

            if (
                result is not None
                and result["ks_statistic"] is not None
                and result["distribution_object"] is not None
            ):

                fitted_distributions[
                    distribution_name
                ] = result["distribution_object"]

 

        valid_candidates = [
            result
            for result in candidate_results.values()
            if (
                result is not None
                and result["ks_statistic"] is not None
            )
        ]

        if not valid_candidates:

            raise RuntimeError(
                "Distribution identification failed: "
                "no candidate produced a valid KS statistic."
            )

        best_candidate = min(
            valid_candidates,
            key=lambda result: result["ks_statistic"],
        )

        return {
            "selected_distribution": (
                best_candidate["distribution"]
            ),

            "selected_ks_statistic": (
                best_candidate["ks_statistic"]
            ),

            "selected_parameters": (
                best_candidate["estimated_parameters"]
            ),

            "candidate_results": candidate_results,

            "fitted_distributions": fitted_distributions,

            "sample_size": len(samples),
        }
