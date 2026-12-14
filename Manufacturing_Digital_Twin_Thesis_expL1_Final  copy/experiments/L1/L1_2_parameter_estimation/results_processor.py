


import numpy as np
from scipy import stats


class ResultsProcessor:


    CONFIDENCE_LEVEL = 0.95

    @staticmethod
    def _confidence_interval(values, confidence=0.95):


        values = np.asarray(values, dtype=float)

        values = values[np.isfinite(values)]

        n = len(values)

        if n < 2:
            return np.nan, np.nan

        mean = float(np.mean(values))

        standard_error = float(
            stats.sem(values)
        )

        critical_value = stats.t.ppf(
            (1 + confidence) / 2,
            df=n - 1,
        )

        margin = critical_value * standard_error

        return (
            mean - margin,
            mean + margin,
        )

    def process(self, raw_results: list) -> list:
       

        if not raw_results:
            raise ValueError(
                "No raw results supplied."
            )


        groups = {}

        for record in raw_results:

            required_fields = (
                "distribution",
                "sample_count",
            )

            for field in required_fields:

                if field not in record:
                    raise KeyError(
                        f"Missing required field: {field}"
                    )

            key = (
                record["distribution"],
                record["sample_count"],
            )

            groups.setdefault(
                key,
                [],
            ).append(record)

        aggregated_results = []

      

        for (
            distribution,
            sample_size,
        ), records in groups.items():

            parameter_names = [
                key[len("estimated_"):]
                for key in records[0]
                if key.startswith("estimated_")
            ]

            if not parameter_names:

                raise ValueError(
                    f"No estimated parameters found for "
                    f"{distribution}, sample size {sample_size}."
                )

  

            for parameter_name in parameter_names:

                required_fields = (
                    f"true_{parameter_name}",
                    f"estimated_{parameter_name}",
                    f"error_{parameter_name}",
                )

                for record in records:

                    for field in required_fields:

                        if field not in record:

                            raise KeyError(
                                f"Missing field '{field}' "
                                f"for {distribution}, "
                                f"sample size {sample_size}."
                            )

                true_values = np.asarray(
                    [
                        record[f"true_{parameter_name}"]
                        for record in records
                    ],
                    dtype=float,
                )

                estimates = np.asarray(
                    [
                        record[f"estimated_{parameter_name}"]
                        for record in records
                    ],
                    dtype=float,
                )

                errors = np.asarray(
                    [
                        record[f"error_{parameter_name}"]
                        for record in records
                    ],
                    dtype=float,
                )

           

                valid = (
                    np.isfinite(true_values)
                    & np.isfinite(estimates)
                    & np.isfinite(errors)
                )

                true_values = true_values[valid]
                estimates = estimates[valid]
                errors = errors[valid]

                n = len(estimates)

                if n < 2:

                    raise ValueError(
                        f"Insufficient valid replications for "
                        f"{distribution}, sample size {sample_size}, "
                        f"parameter {parameter_name}."
                    )

             
        

                if not np.allclose(
                    true_values,
                    true_values[0],
                ):

                    raise ValueError(
                        f"Inconsistent ground-truth values for "
                        f"{distribution}, {parameter_name}."
                    )

                true_value = float(
                    true_values[0]
                )

         

                mean_estimate = float(
                    np.mean(estimates)
                )

                bias = float(
                    np.mean(errors)
                )

                rmse = float(
                    np.sqrt(
                        np.mean(errors ** 2)
                    )
                )

                estimate_std = float(
                    np.std(
                        estimates,
                        ddof=1,
                    )
                )

                mean_absolute_error = float(
                    np.mean(
                        np.abs(errors)
                    )
                )

   

                if true_value != 0:

                    signed_relative_errors = (
                        errors / abs(true_value)
                    )

                    absolute_relative_errors = (
                        np.abs(errors) / abs(true_value)
                    )

                    mean_signed_relative_error = float(
                        np.mean(signed_relative_errors)
                    )

                    mean_absolute_relative_error = float(
                        np.mean(absolute_relative_errors)
                    )

                else:

                    mean_signed_relative_error = np.nan

                    mean_absolute_relative_error = np.nan

             

                estimate_ci_lower, estimate_ci_upper = (
                    self._confidence_interval(
                        estimates,
                        self.CONFIDENCE_LEVEL,
                    )
                )

                bias_ci_lower, bias_ci_upper = (
                    self._confidence_interval(
                        errors,
                        self.CONFIDENCE_LEVEL,
                    )
                )

   

                aggregated_results.append({

                    "distribution": distribution,

                    "sample_size": sample_size,

                    "parameter": parameter_name,

                    "true_value": true_value,

                    "num_replications": n,

                    "mean_estimate": mean_estimate,

                    "estimate_std": estimate_std,

                    "estimate_ci_lower": estimate_ci_lower,

                    "estimate_ci_upper": estimate_ci_upper,

                    "bias": bias,

                    "bias_ci_lower": bias_ci_lower,

                    "bias_ci_upper": bias_ci_upper,

                    "mean_absolute_error": mean_absolute_error,

                    "mean_signed_relative_error": (
                        mean_signed_relative_error
                    ),

                    "mean_absolute_relative_error": (
                        mean_absolute_relative_error
                    ),

                    "rmse": rmse,

                })

        return aggregated_results
