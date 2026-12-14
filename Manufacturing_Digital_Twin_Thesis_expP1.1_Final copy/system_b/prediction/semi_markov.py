
import math


class SemiMarkov:
   

    def __init__(self, rng=None):
       

        self.rng = rng

  

    def __sample_duration(
        self,
        distribution,
        mean_time,
    ):
      

        # Validate learned mean.
        valid_mean = None

        if mean_time is not None:

            try:
                mean_time = float(mean_time)

                if (
                    math.isfinite(mean_time)
                    and mean_time >= 0.0
                ):
                    valid_mean = mean_time

            except (
                TypeError,
                ValueError,
                FloatingPointError,
            ):
                valid_mean = None

        # Near-zero duration.
        ZERO_TIME_THRESHOLD = 1e-6

        if (
            valid_mean is not None
            and valid_mean <= ZERO_TIME_THRESHOLD
        ):
            return valid_mean

        # Sample from learned distribution.
        if distribution is not None:

            try:
                distribution_object = (
                    distribution.get("distribution_object")
                )

                if distribution_object is not None:

                    if self.rng is not None:
                        sampled_time = float(
                            distribution_object.rvs(
                                random_state=self.rng
                            )
                        )
                    else:
                        sampled_time = float(
                            distribution_object.rvs()
                        )

                    # Validate sampled value.
                    if (
                        math.isfinite(sampled_time)
                        and sampled_time >= 0.0
                    ):

                        # Guard against pathological samples.
                        if (
                            valid_mean is not None
                            and valid_mean > 0.0
                        ):

                            MAX_MEAN_MULTIPLIER = 10.0

                            maximum_reasonable_time = (
                                valid_mean
                                * MAX_MEAN_MULTIPLIER
                            )

                            if (
                                sampled_time
                                <= maximum_reasonable_time
                            ):
                                return sampled_time

                        else:
                            return sampled_time

            except (
                AttributeError,
                ValueError,
                TypeError,
                KeyError,
                FloatingPointError,
            ):
                pass

        # Fallback to learned mean.
        if valid_mean is not None:
            return valid_mean

        return None

    # =====================================================
    # Extract Fitted Distribution
    # =====================================================

    @staticmethod
    def __get_distribution_object(distribution):
       

        if not isinstance(distribution, dict):
            return None

        return distribution.get("distribution_object")

    # =====================================================
    # Conditional Survival Probability
    # =====================================================

    def get_conditional_survival_probability(
        self,
        distribution,
        elapsed_time,
        additional_time,
    ):
       

        try:
            elapsed_time = float(elapsed_time)
            additional_time = float(additional_time)

            if (
                not math.isfinite(elapsed_time)
                or not math.isfinite(additional_time)
                or elapsed_time < 0.0
                or additional_time < 0.0
            ):
                return None

            distribution_object = (
                self.__get_distribution_object(distribution)
            )

            if distribution_object is None:
                return None

            survival_at_elapsed = float(
                distribution_object.sf(elapsed_time)
            )

            survival_at_future = float(
                distribution_object.sf(
                    elapsed_time + additional_time
                )
            )

            if (
                not math.isfinite(survival_at_elapsed)
                or not math.isfinite(survival_at_future)
                or survival_at_elapsed <= 0.0
            ):
                return None

            probability = (
                survival_at_future / survival_at_elapsed
            )

            return min(
                1.0,
                max(0.0, probability),
            )

        except (
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
        ):
            return None

    # =====================================================
    # Probability of Leaving Current State
    # =====================================================

    def get_probability_of_transition(
        self,
        distribution,
        elapsed_time,
        horizon,
    ):
       

        survival_probability = (
            self.get_conditional_survival_probability(
                distribution,
                elapsed_time,
                horizon,
            )
        )

        if survival_probability is None:
            return None

        return 1.0 - survival_probability

    # =====================================================
    # Conditional Remaining-Time Quantile
    # =====================================================

    def get_remaining_time_quantile(
        self,
        distribution,
        elapsed_time,
        quantile,
    ):
        

        try:
            elapsed_time = float(elapsed_time)
            quantile = float(quantile)

            if (
                not math.isfinite(elapsed_time)
                or elapsed_time < 0.0
                or not 0.0 < quantile < 1.0
            ):
                return None

            distribution_object = (
                self.__get_distribution_object(distribution)
            )

            if distribution_object is None:
                return None

            survival_at_elapsed = float(
                distribution_object.sf(elapsed_time)
            )

            if (
                not math.isfinite(survival_at_elapsed)
                or survival_at_elapsed <= 0.0
            ):
                return None

            target_survival = (
                survival_at_elapsed * (1.0 - quantile)
            )

            total_duration_quantile = float(
                distribution_object.isf(target_survival)
            )

            if (
                not math.isfinite(total_duration_quantile)
                or total_duration_quantile < elapsed_time
            ):
                return None

            remaining_time = (
                total_duration_quantile - elapsed_time
            )

            return max(0.0, remaining_time)

        except (
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
        ):
            return None

    # =====================================================
    # Sample Conditional Remaining Time
    # =====================================================

    def sample_remaining_time(
        self,
        distribution,
        elapsed_time,
    ):
       

        try:
            elapsed_time = float(elapsed_time)

            if (
                not math.isfinite(elapsed_time)
                or elapsed_time < 0.0
            ):
                return None

            distribution_object = (
                self.__get_distribution_object(distribution)
            )

            if distribution_object is None:
                return None

            survival_at_elapsed = float(
                distribution_object.sf(elapsed_time)
            )

            if (
                not math.isfinite(survival_at_elapsed)
                or survival_at_elapsed <= 0.0
            ):
                return None

            if self.rng is not None:
                random_value = float(self.rng.random())
            else:
                import random
                random_value = random.random()

            # Avoid exact endpoints of the probability range.
            random_value = min(
                1.0 - 1e-12,
                max(1e-12, random_value),
            )

            target_survival = (
                survival_at_elapsed * (1.0 - random_value)
            )

            total_duration = float(
                distribution_object.isf(target_survival)
            )

            if (
                not math.isfinite(total_duration)
                or total_duration < elapsed_time
            ):
                return None

            return max(
                0.0,
                total_duration - elapsed_time,
            )

        except (
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
        ):
            return None

    # =====================================================
    # Conditional Survival Forecast
    # =====================================================

    def predict_remaining_time(
        self,
        distribution,
        elapsed_time,
        horizons=(2.0, 5.0, 10.0),
        interval_coverage=0.90,
    ):
        

        try:
            elapsed_time = float(elapsed_time)
            interval_coverage = float(interval_coverage)

            if (
                not math.isfinite(elapsed_time)
                or elapsed_time < 0.0
                or not 0.0 < interval_coverage < 1.0
            ):
                return None

            lower_quantile = (
                1.0 - interval_coverage
            ) / 2.0

            upper_quantile = (
                1.0 + interval_coverage
            ) / 2.0

            median_remaining_time = (
                self.get_remaining_time_quantile(
                    distribution,
                    elapsed_time,
                    0.50,
                )
            )

            lower_bound = (
                self.get_remaining_time_quantile(
                    distribution,
                    elapsed_time,
                    lower_quantile,
                )
            )

            upper_bound = (
                self.get_remaining_time_quantile(
                    distribution,
                    elapsed_time,
                    upper_quantile,
                )
            )

            if (
                median_remaining_time is None
                or lower_bound is None
                or upper_bound is None
            ):
                return None

            forecast = {
                "elapsed_time": elapsed_time,
                "median_remaining_time": median_remaining_time,
                "interval_lower": lower_bound,
                "interval_upper": upper_bound,
                "interval_coverage": interval_coverage,
                "horizon_probabilities": {},
                "horizon_survival_probabilities": {},
                "sampled_remaining_time": None,
            }

            for horizon in horizons:
                horizon = float(horizon)

                if (
                    not math.isfinite(horizon)
                    or horizon < 0.0
                ):
                    continue

                transition_probability = (
                    self.get_probability_of_transition(
                        distribution,
                        elapsed_time,
                        horizon,
                    )
                )

                survival_probability = (
                    self.get_conditional_survival_probability(
                        distribution,
                        elapsed_time,
                        horizon,
                    )
                )

                forecast[
                    "horizon_probabilities"
                ][horizon] = transition_probability

                forecast[
                    "horizon_survival_probabilities"
                ][horizon] = survival_probability

           

            return forecast

        except (
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
        ):
            return None

    # =====================================================
    # Machine-State Holding Time
    # =====================================================

    def sample_holding_time(
        self,
        current_state,
        behaviour_model,
    ):
        

        distribution = None
        mean_time = None

        if current_state.name == "IDLE":
            distribution = behaviour_model.idle_distribution
            mean_time = behaviour_model.mean_idle_time

        elif current_state.name == "SETUP":
            distribution = behaviour_model.setup_distribution
            mean_time = behaviour_model.mean_setup_time

        elif current_state.name == "PROCESSING":
            distribution = (
                behaviour_model.processing_distribution
            )
            mean_time = behaviour_model.processing_mean

        elif current_state.name == "FAULTED":
            distribution = (
                behaviour_model.fault_response_distribution
            )
            mean_time = behaviour_model.mean_fault_response_time

        elif current_state.name == "REPAIR":
            distribution = behaviour_model.repair_distribution
            mean_time = behaviour_model.mean_repair_time

        else:
            return None

        return self.__sample_duration(
            distribution,
            mean_time,
        )

 

    def sample_interarrival_time(
        self,
        behaviour_model,
    ):
      

        distribution = (
            behaviour_model.interarrival_distribution
        )

        mean_time = (
            behaviour_model.mean_interarrival_time
        )

        return self.__sample_duration(
            distribution,
            mean_time,
        )

    # =====================================================
    # Setup Time
    # =====================================================

    def sample_setup_time(
        self,
        behaviour_model,
    ):
        

        distribution = (
            behaviour_model.setup_distribution
        )

        mean_time = (
            behaviour_model.mean_setup_time
        )

        return self.__sample_duration(
            distribution,
            mean_time,
        )
