

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


class MoMEstimator:
   

    @staticmethod
    def estimate(samples, distribution_name):
        samples = np.asarray(samples, dtype=float)

        if samples.size < 2:
            raise ValueError("MoM requires at least two observations.")

        if not np.all(np.isfinite(samples)):
            raise ValueError("Samples contain non-finite values.")

        if np.any(samples <= 0):
            raise ValueError("Processing durations must be positive.")

        mean = float(np.mean(samples))
        variance = float(np.var(samples, ddof=0))

        if mean <= 0 or variance <= 0:
            raise ValueError(
                "MoM requires a positive mean and variance."
            )

        if distribution_name == "normal":
            return {
                "mu": mean,
                "sigma": float(np.sqrt(variance)),
            }

        if distribution_name == "lognormal":
            sigma_squared = np.log1p(variance / (mean ** 2))
            shape = float(np.sqrt(sigma_squared))

            scale = float(
                np.exp(np.log(mean) - sigma_squared / 2.0)
            )

            return {
                "shape": shape,
                "scale": scale,
            }

        if distribution_name == "gamma":
            shape = mean ** 2 / variance
            scale = variance / mean

            return {
                "shape": float(shape),
                "scale": float(scale),
            }

        if distribution_name == "weibull":
            target = 1.0 + variance / (mean ** 2)
            log_target = np.log(target)

            def shape_equation(shape):
                return (
                    gammaln(1.0 + 2.0 / shape)
                    - 2.0 * gammaln(1.0 + 1.0 / shape)
                    - log_target
                )

            lower = 0.05
            upper = 1000.0

            if shape_equation(lower) * shape_equation(upper) >= 0:
                raise RuntimeError(
                    "Could not bracket the Weibull MoM shape solution."
                )

            shape = float(
                brentq(
                    shape_equation,
                    lower,
                    upper,
                    xtol=1e-12,
                    rtol=1e-12,
                )
            )

            scale = float(
                mean / np.exp(gammaln(1.0 + 1.0 / shape))
            )

            return {
                "shape": shape,
                "scale": scale,
            }

        if distribution_name == "exponential":
            return {
                "scale": mean,
            }

        raise ValueError(
            f"Unsupported distribution: {distribution_name}"
        )
