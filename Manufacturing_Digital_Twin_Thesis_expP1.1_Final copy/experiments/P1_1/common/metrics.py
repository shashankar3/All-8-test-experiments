


import math
from typing import Dict, Iterable, Optional, Tuple

from scipy.integrate import quad


class P1Metrics:

  

    @staticmethod
    def _finite_non_negative(value, name):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a finite number.")

        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"{name} must be finite and non-negative."
            )

        return value

    @staticmethod
    def _finite_probability(value, name):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a finite number.")

        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{name} must be finite and between 0 and 1."
            )

        return value

    @staticmethod
    def _validate_time_values(
        elapsed_time,
        actual_remaining_time=None,
    ):
        elapsed_time = P1Metrics._finite_non_negative(
            elapsed_time,
            "elapsed_time",
        )

        if actual_remaining_time is not None:
            actual_remaining_time = (
                P1Metrics._finite_non_negative(
                    actual_remaining_time,
                    "actual_remaining_time",
                )
            )

        return elapsed_time, actual_remaining_time

    @staticmethod
    def _get_survival_probability(
        distribution,
        elapsed_time,
    ):
        survival = float(distribution.sf(elapsed_time))

        if not math.isfinite(survival):
            return 0.0

        return max(0.0, min(1.0, survival))

    @staticmethod
    def _conditional_survival(
        distribution,
        elapsed_time,
        additional_time,
        survival_at_elapsed,
    ):
        survival = float(
            distribution.sf(elapsed_time + additional_time)
        )

        if not math.isfinite(survival):
            return float("nan")

        probability = survival / survival_at_elapsed

        return max(0.0, min(1.0, probability))

  

    @staticmethod
    def conditional_survival_probability(
        distribution,
        elapsed_time: float,
        additional_time: float,
    ) -> float:

        elapsed_time, _ = P1Metrics._validate_time_values(
            elapsed_time
        )

        additional_time = P1Metrics._finite_non_negative(
            additional_time,
            "additional_time",
        )

        survival_at_elapsed = (
            P1Metrics._get_survival_probability(
                distribution,
                elapsed_time,
            )
        )

        if survival_at_elapsed <= 0:
            return float("nan")

        return P1Metrics._conditional_survival(
            distribution,
            elapsed_time,
            additional_time,
            survival_at_elapsed,
        )

    @staticmethod
    def conditional_exit_probability(
        distribution,
        elapsed_time: float,
        horizon: float,
    ) -> float:

        horizon = P1Metrics._finite_non_negative(
            horizon,
            "horizon",
        )

        survival = P1Metrics.conditional_survival_probability(
            distribution,
            elapsed_time,
            horizon,
        )

        if not math.isfinite(survival):
            return float("nan")

        return max(0.0, min(1.0, 1.0 - survival))

 

    @staticmethod
    def calculate_nll(
        distribution,
        elapsed_time: float,
        actual_remaining_time: float,
    ) -> float:

        elapsed_time, actual_remaining_time = (
            P1Metrics._validate_time_values(
                elapsed_time,
                actual_remaining_time,
            )
        )

        survival_at_elapsed = (
            P1Metrics._get_survival_probability(
                distribution,
                elapsed_time,
            )
        )

        if survival_at_elapsed <= 0:
            return float("nan")

        # NLL based on a continuous probability density.
        # Do not substitute a discrete PMF for a PDF.
        pdf = getattr(distribution, "pdf", None)

        if not callable(pdf):
            return float("nan")

        total_time = elapsed_time + actual_remaining_time
        density = float(pdf(total_time))

        if not math.isfinite(density) or density <= 0:
            return float("inf")

        conditional_density = (
            density / survival_at_elapsed
        )

        if (
            not math.isfinite(conditional_density)
            or conditional_density <= 0
        ):
            return float("inf")

        return -math.log(conditional_density)

   

    @staticmethod
    def calculate_crps(
        distribution,
        elapsed_time: float,
        actual_remaining_time: float,
        integration_limit: Optional[float] = None,
    ) -> float:

        elapsed_time, actual_remaining_time = (
            P1Metrics._validate_time_values(
                elapsed_time,
                actual_remaining_time,
            )
        )

        survival_at_elapsed = (
            P1Metrics._get_survival_probability(
                distribution,
                elapsed_time,
            )
        )

        if survival_at_elapsed <= 0:
            return float("nan")

        if integration_limit is None:
            upper_limit = float("inf")
        else:
            try:
                upper_limit = float(integration_limit)
            except (TypeError, ValueError):
                raise ValueError(
                    "integration_limit must be numeric."
                )

            if (
                math.isnan(upper_limit)
                or upper_limit <= actual_remaining_time
            ):
                raise ValueError(
                    "integration_limit must be greater than "
                    "actual_remaining_time."
                )

            # Positive infinity is allowed.
            if upper_limit < 0:
                raise ValueError(
                    "integration_limit cannot be negative."
                )

        def conditional_survival(remaining_time):

            value = P1Metrics._conditional_survival(
                distribution,
                elapsed_time,
                remaining_time,
                survival_at_elapsed,
            )

            if not math.isfinite(value):
                raise ArithmeticError(
                    "Non-finite conditional survival "
                    "probability during CRPS integration."
                )

            return value

     

        try:
            first_integral, _ = quad(
                lambda r: (
                    1.0 - conditional_survival(r)
                ) ** 2,
                0.0,
                actual_remaining_time,
                epsabs=1e-7,
                epsrel=1e-6,
                limit=100,
            )

            second_integral, _ = quad(
                lambda r: conditional_survival(r) ** 2,
                actual_remaining_time,
                upper_limit,
                epsabs=1e-7,
                epsrel=1e-6,
                limit=100,
            )

        except (
            ArithmeticError,
            ValueError,
            OverflowError,
        ):
            return float("nan")

        crps = first_integral + second_integral

        if not math.isfinite(crps):
            return float("nan")

        return max(0.0, float(crps))

   

    @staticmethod
    def calculate_prediction_interval(
        distribution,
        elapsed_time: float,
        interval_coverage: float = 0.90,
    ) -> Tuple[float, float]:

        elapsed_time, _ = P1Metrics._validate_time_values(
            elapsed_time
        )

        try:
            interval_coverage = float(interval_coverage)
        except (TypeError, ValueError):
            raise ValueError(
                "interval_coverage must be numeric."
            )

        if (
            not math.isfinite(interval_coverage)
            or not 0.0 < interval_coverage < 1.0
        ):
            raise ValueError(
                "interval_coverage must be between 0 and 1."
            )

        survival_at_elapsed = (
            P1Metrics._get_survival_probability(
                distribution,
                elapsed_time,
            )
        )

        if survival_at_elapsed <= 0:
            return float("nan"), float("nan")

        alpha = 1.0 - interval_coverage

        lower_quantile = alpha / 2.0
        upper_quantile = 1.0 - alpha / 2.0

        lower_survival = (
            survival_at_elapsed * (1.0 - lower_quantile)
        )

        upper_survival = (
            survival_at_elapsed * (1.0 - upper_quantile)
        )

        lower_total_time = float(
            distribution.isf(lower_survival)
        )

        upper_total_time = float(
            distribution.isf(upper_survival)
        )

        if (
            not math.isfinite(lower_total_time)
            or not math.isfinite(upper_total_time)
        ):
            return float("nan"), float("nan")

        lower_remaining = max(
            0.0,
            lower_total_time - elapsed_time,
        )

        upper_remaining = max(
            0.0,
            upper_total_time - elapsed_time,
        )

        if lower_remaining > upper_remaining:
            return float("nan"), float("nan")

        return lower_remaining, upper_remaining

    @staticmethod
    def calculate_interval_metrics(
        lower_bound: float,
        upper_bound: float,
        actual_remaining_time: float,
    ) -> Dict[str, float]:

        lower_bound = P1Metrics._finite_non_negative(
            lower_bound,
            "lower_bound",
        )

        upper_bound = P1Metrics._finite_non_negative(
            upper_bound,
            "upper_bound",
        )

        actual_remaining_time = (
            P1Metrics._finite_non_negative(
                actual_remaining_time,
                "actual_remaining_time",
            )
        )

        if lower_bound > upper_bound:
            raise ValueError(
                "lower_bound cannot exceed upper_bound."
            )

        return {
            "interval_covered": float(
                lower_bound
                <= actual_remaining_time
                <= upper_bound
            ),
            "interval_width": upper_bound - lower_bound,
        }

    # =========================================================
    # Brier Score
    # =========================================================

    @staticmethod
    def calculate_brier_score(
        predicted_probability: float,
        actual_outcome: bool,
    ) -> float:

        probability = P1Metrics._finite_probability(
            predicted_probability,
            "predicted_probability",
        )

        observed = 1.0 if actual_outcome else 0.0

        return (probability - observed) ** 2

    # =========================================================
    # Complete probabilistic evaluation
    # =========================================================

    @staticmethod
    def calculate_survival_scores(
        distribution,
        elapsed_time: float,
        actual_remaining_time: float,
        horizons: Iterable[float] = (2.0, 5.0, 10.0),
        interval_coverage: float = 0.90,
    ) -> Dict:

        elapsed_time, actual_remaining_time = (
            P1Metrics._validate_time_values(
                elapsed_time,
                actual_remaining_time,
            )
        )

        interval_coverage = float(interval_coverage)

        if (
            not math.isfinite(interval_coverage)
            or not 0.0 < interval_coverage < 1.0
        ):
            raise ValueError(
                "interval_coverage must be between 0 and 1."
            )

        nll = P1Metrics.calculate_nll(
            distribution,
            elapsed_time,
            actual_remaining_time,
        )

        crps = P1Metrics.calculate_crps(
            distribution,
            elapsed_time,
            actual_remaining_time,
        )

        lower_bound, upper_bound = (
            P1Metrics.calculate_prediction_interval(
                distribution,
                elapsed_time,
                interval_coverage,
            )
        )

        if (
            math.isfinite(lower_bound)
            and math.isfinite(upper_bound)
        ):
            interval_metrics = (
                P1Metrics.calculate_interval_metrics(
                    lower_bound,
                    upper_bound,
                    actual_remaining_time,
                )
            )
        else:
            interval_metrics = {
                "interval_covered": float("nan"),
                "interval_width": float("nan"),
            }

        horizon_probabilities = {}
        horizon_actual_indicators = {}
        horizon_brier_scores = {}

        for horizon in horizons:

            horizon = P1Metrics._finite_non_negative(
                horizon,
                "horizon",
            )

            probability = (
                P1Metrics.conditional_exit_probability(
                    distribution,
                    elapsed_time,
                    horizon,
                )
            )

            actual_outcome = (
                actual_remaining_time <= horizon
            )

            key = str(float(horizon))

            horizon_probabilities[key] = probability

            horizon_actual_indicators[key] = float(
                actual_outcome
            )

            if math.isfinite(probability):
                horizon_brier_scores[key] = (
                    P1Metrics.calculate_brier_score(
                        probability,
                        actual_outcome,
                    )
                )
            else:
                horizon_brier_scores[key] = float("nan")

        return {
            "nll": nll,
            "negative_log_likelihood": nll,
            "crps": crps,

            "interval_covered": interval_metrics[
                "interval_covered"
            ],
            "interval_width": interval_metrics[
                "interval_width"
            ],

            "interval_lower": lower_bound,
            "interval_upper": upper_bound,
            "interval_coverage_target": interval_coverage,

            "horizon_probabilities": horizon_probabilities,
            "horizon_actual_indicators": (
                horizon_actual_indicators
            ),
            "horizon_brier_scores": horizon_brier_scores,
        }

    # =========================================================
    # Aggregation helpers
    # =========================================================

    @staticmethod
    def calculate_mean(
        values: Iterable[float],
    ) -> float:

        valid_values = []

        for value in values:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue

            if not math.isnan(number):
                valid_values.append(number)

        if not valid_values:
            return float("nan")

        return sum(valid_values) / len(valid_values)

    @staticmethod
    def calculate_metric_summary(
        values: Iterable[float],
    ) -> Dict[str, float]:

        valid_values = []

        for value in values:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue

            if not math.isnan(number):
                valid_values.append(number)

        if not valid_values:
            return {
                "count": 0,
                "mean": float("nan"),
                "std": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
            }

        mean_value = (
            sum(valid_values) / len(valid_values)
        )

        if (
            len(valid_values) > 1
            and all(math.isfinite(v) for v in valid_values)
        ):
            variance = sum(
                (value - mean_value) ** 2
                for value in valid_values
            ) / (len(valid_values) - 1)

            std_value = math.sqrt(variance)
        else:
            std_value = float("nan")

        return {
            "count": len(valid_values),
            "mean": mean_value,
            "std": std_value,
            "min": min(valid_values),
            "max": max(valid_values),
        }
