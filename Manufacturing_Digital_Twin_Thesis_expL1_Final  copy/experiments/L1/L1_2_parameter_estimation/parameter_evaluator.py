

import numpy as np

from system_b.estimation.parameter_estimator import ParameterEstimator

from experiments.L1.L1_2_parameter_estimation.mom_estimator import (
    MoMEstimator,
)


class ParameterEvaluator:

    def __init__(self):
        self.estimator = ParameterEstimator()
        self.mom_estimator = MoMEstimator()

    def evaluate(
        self,
        samples,
        distribution_name,
        true_parameters,
        estimated_parameter_names,
    ):

        samples = np.asarray(samples, dtype=float)

        if samples.size < 2:
            raise ValueError(
                "Cannot evaluate fewer than two observations."
            )

        if not np.all(np.isfinite(samples)):
            raise ValueError(
                "Samples contain non-finite values."
            )

      

        all_mle_estimates = self.estimator.estimate(samples)

        if distribution_name not in all_mle_estimates:
            raise KeyError(
                f"MLE did not return {distribution_name}."
            )

        mle_estimates = all_mle_estimates[distribution_name]

        if mle_estimates is None:
            raise ValueError(
                f"MLE failed for {distribution_name}."
            )

   


        mom_estimates = self.mom_estimator.estimate(
            samples=samples,
            distribution_name=distribution_name,
        )

        result = {
            "distribution": distribution_name,
            "sample_count": int(samples.size),
        }


        for parameter_name in estimated_parameter_names:

            if parameter_name not in true_parameters:
                raise KeyError(
                    f"Missing true parameter: {parameter_name}"
                )

            if parameter_name not in mle_estimates:
                raise KeyError(
                    f"MLE missing parameter: {parameter_name}"
                )

            if parameter_name not in mom_estimates:
                raise KeyError(
                    f"MoM missing parameter: {parameter_name}"
                )

            true_value = float(
                true_parameters[parameter_name]
            )

            methods = {
                "mle": float(mle_estimates[parameter_name]),
                "mom": float(mom_estimates[parameter_name]),
            }

            for method_name, estimate in methods.items():

                error = estimate - true_value
                absolute_error = abs(error)

                relative_error = (
                    absolute_error / abs(true_value)
                    if true_value != 0
                    else np.nan
                )

       
                result[
                    f"{method_name}_estimated_{parameter_name}"
                ] = estimate

                result[
                    f"{method_name}_error_{parameter_name}"
                ] = error

                result[
                    f"{method_name}_absolute_error_{parameter_name}"
                ] = absolute_error

                result[
                    f"{method_name}_relative_error_{parameter_name}"
                ] = relative_error

        
                if method_name == "mle":

                    result[
                        f"estimated_{parameter_name}"
                    ] = estimate

                    result[
                        f"error_{parameter_name}"
                    ] = error

                    result[
                        f"absolute_error_{parameter_name}"
                    ] = absolute_error

                    result[
                        f"relative_error_{parameter_name}"
                    ] = relative_error

            result[
                f"true_{parameter_name}"
            ] = true_value

        return result