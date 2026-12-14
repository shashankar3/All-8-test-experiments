


import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, Optional, Sequence

from scipy.stats import t


class P1MetricsAggregator:

    DEFAULT_GROUP_FIELDS = (
        "scenario",
        "training_observations",
        "prediction_approach",
    )

    DEFAULT_METRIC_FIELDS = (
        "state_accuracy",
        "timing_mae",
        "timing_rmse",
        "timing_bias",
        "timing_median_absolute_error",
        "timing_coverage",
        "unconditional_timing_mae",
        "unconditional_timing_rmse",
        "unconditional_timing_bias",
        "unconditional_timing_coverage",
        "nll",
        "crps",
        "interval_covered",
        "interval_width",
    )

 

    @staticmethod
    def _to_float(value) -> Optional[float]:
       
        if value is None:
            return None

        if isinstance(value, bool):
            return float(value)

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None

        return number if math.isfinite(number) else None

    @classmethod
    def _finite_values(cls, values):
        return [
            numeric
            for value in values
            if (numeric := cls._to_float(value)) is not None
        ]

    @staticmethod
    def _mean(values):
        return mean(values) if values else float("nan")

    @staticmethod
    def _standard_deviation(values):
        if len(values) < 2:
            return float("nan")

        if not all(math.isfinite(value) for value in values):
            return float("nan")

        return stdev(values)

    @classmethod
    def _confidence_interval(
        cls,
        values: Sequence[float],
        confidence_level: float = 0.95,
    ) -> Dict[str, float]:

        if not 0 < confidence_level < 1:
            raise ValueError(
                "confidence_level must be between 0 and 1."
            )

        values = cls._finite_values(values)
        n = len(values)

        if n == 0:
            return {
                "mean": float("nan"),
                "std": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "ci_margin": float("nan"),
                "n": 0,
            }

        average = mean(values)

        if n == 1:
            return {
                "mean": average,
                "std": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "ci_margin": float("nan"),
                "n": 1,
            }

        standard_deviation = stdev(values)
        standard_error = standard_deviation / math.sqrt(n)

        critical_value = float(
            t.ppf(
                0.5 + confidence_level / 2.0,
                df=n - 1,
            )
        )

        margin = critical_value * standard_error

        return {
            "mean": average,
            "std": standard_deviation,
            "ci_lower": average - margin,
            "ci_upper": average + margin,
            "ci_margin": margin,
            "n": n,
        }



    @staticmethod
    def _metadata(record):
        metadata = record.get("extra_metadata")
        return metadata if isinstance(metadata, dict) else {}

    @classmethod
    def _get_field(cls, record, *names, default=None):
        
        metadata = cls._metadata(record)

        for name in names:
            value = record.get(name)

            if value is not None:
                return value

            value = metadata.get(name)

            if value is not None:
                return value

        return default

    @classmethod
    def _scenario(cls, record):
        return cls._get_field(
            record,
            "scenario",
            "scenario_name",
        )

    @classmethod
    def _approach(cls, record):
        return cls._get_field(
            record,
            "prediction_approach",
            "approach",
        )

    @classmethod
    def _training_observations(cls, record):
        return cls._get_field(
            record,
            "training_observations",
            "number_of_training_observations",
        )

    @classmethod
    def _replication_id(cls, record):
      
        return cls._get_field(
            record,
            "replication_id",
            "replication_index",
            "replication",
        )

    @classmethod
    def _group_key(cls, record, group_fields):
        values = []

        for field in group_fields:

            if field == "scenario":
                values.append(cls._scenario(record))

            elif field == "prediction_approach":
                values.append(cls._approach(record))

            elif field == "training_observations":
                values.append(cls._training_observations(record))

            else:
                values.append(cls._get_field(record, field))

        return tuple(values)

    @staticmethod
    def _group_dict(group_key, group_fields):
        return dict(zip(group_fields, group_key))

    @classmethod
    def _prediction_approach(cls, record):
        return cls._approach(record)

    @classmethod
    def _is_timing_eligible(cls, record):
        
        explicit = cls._get_field(
            record,
            "timing_eligible",
        )

        if explicit is not None:
            return explicit is True or explicit == 1

        state_correct = cls._get_field(
            record,
            "state_correct",
        )

        return (
            record.get("duration_strategy") == "sampling"
            and state_correct in (True, 1, 1.0)
            and record.get("predicted_transition_time") is not None
        )



    @classmethod
    def _state_metrics(cls, records):
        
        outcomes = []
        confusion = defaultdict(int)

        requested_values = []
        for record in records:
            requested = cls._to_float(cls._get_field(
                record,
                "n_evaluation_transitions_requested",
                "evaluation_transitions",
            ))
            if requested is not None and requested >= 0:
                requested_values.append(int(requested))

            correct = cls._get_field(record, "state_correct")
            if isinstance(correct, bool):
                outcomes.append(float(correct))
            else:
                numeric = cls._to_float(correct)
                if numeric in (0.0, 1.0):
                    outcomes.append(numeric)

            predicted = cls._get_field(
                record, "predicted_next_state", "predicted_state"
            )
            actual = cls._get_field(
                record, "actual_next_state", "actual_state"
            )
            if predicted is not None and actual is not None:
                confusion[(str(actual), str(predicted))] += 1

        evaluated_count = len(outcomes)
        correct_count = int(sum(outcomes))
        generated_count = len(records)
        requested_count = max(requested_values) if requested_values else None

     
        if requested_count is not None and requested_count > 0:
            missing_adjusted_accuracy = correct_count / requested_count
            prediction_coverage = min(1.0, generated_count / requested_count)
            missing_count = max(0, requested_count - evaluated_count)
        else:
            missing_adjusted_accuracy = float("nan")
            prediction_coverage = float("nan")
            missing_count = None

        return {
            "n_predictions_generated": generated_count,
            "n_evaluation_transitions_requested": requested_count,
            "n_predictions_missing_or_unevaluated": missing_count,
            "prediction_coverage": prediction_coverage,
            "state_prediction_count": evaluated_count,
            "state_correct_count": correct_count,
            "state_incorrect_count": evaluated_count - correct_count,
            "state_accuracy": (
                correct_count / evaluated_count if evaluated_count else float("nan")
            ),
            "state_accuracy_with_missing_as_incorrect": missing_adjusted_accuracy,
        }, confusion

  

    @classmethod
    def _timing_metrics(
        cls,
        records,
        tolerances=(1.0, 2.0, 5.0),
    ):
       

   

        eligible_records = [
            record
            for record in records
            if cls._is_timing_eligible(record)
        ]

        conditional_errors = []

        for record in eligible_records:

            error = cls._to_float(
                cls._get_field(
                    record,
                    "timing_error",
                )
            )

            if error is not None:
                conditional_errors.append(error)

      

        unconditional_errors = []

        for record in records:

            predicted_time = cls._to_float(
                cls._get_field(
                    record,
                    "predicted_transition_time",
                )
            )

            actual_time = cls._to_float(
                cls._get_field(
                    record,
                    "actual_transition_time",
                )
            )

            if (
                predicted_time is None
                or actual_time is None
            ):
                continue

            unconditional_errors.append(
                actual_time - predicted_time
            )

     

        def calculate_statistics(errors, prefix):

            absolute_errors = [
                abs(error)
                for error in errors
            ]

            if absolute_errors:

                sorted_absolute = sorted(absolute_errors)

                n = len(sorted_absolute)
                middle = n // 2

                if n % 2:
                    median_absolute = sorted_absolute[middle]
                else:
                    median_absolute = (
                        sorted_absolute[middle - 1]
                        + sorted_absolute[middle]
                    ) / 2.0

                result = {
                    f"{prefix}_mae": mean(absolute_errors),

                    f"{prefix}_rmse": math.sqrt(
                        mean(error ** 2 for error in errors)
                    ),

                    f"{prefix}_bias": mean(errors),

                    f"{prefix}_median_absolute_error": (
                        median_absolute
                    ),
                }

            else:

                result = {
                    f"{prefix}_mae": float("nan"),
                    f"{prefix}_rmse": float("nan"),
                    f"{prefix}_bias": float("nan"),
                    f"{prefix}_median_absolute_error": float("nan"),
                }

            for tolerance in tolerances:

                numeric_tolerance = cls._to_float(
                    tolerance
                )

                if (
                    numeric_tolerance is None
                    or numeric_tolerance < 0
                ):
                    raise ValueError(
                        "Timing tolerances must be finite "
                        "and non-negative."
                    )

                key = (
                    f"{prefix}_within_"
                    f"{numeric_tolerance:g}_seconds"
                )

                result[key] = (
                    sum(
                        abs(error) <= numeric_tolerance
                        for error in errors
                    ) / len(errors)
                    if errors
                    else float("nan")
                )

            return result

     

        total_predictions = len(records)

        result = {
            "timing_eligible_count": len(eligible_records),
            "timing_count": len(conditional_errors),

            "timing_coverage": (
                len(eligible_records) / total_predictions
                if total_predictions
                else float("nan")
            ),

            "timing_valid_error_coverage": (
                len(conditional_errors) / total_predictions
                if total_predictions
                else float("nan")
            ),

            "unconditional_timing_eligible_count": (
                len(unconditional_errors)
            ),

            "unconditional_timing_coverage": (
                len(unconditional_errors) / total_predictions
                if total_predictions
                else float("nan")
            ),
        }

        result.update(
            calculate_statistics(
                conditional_errors,
                "timing",
            )
        )

        result.update(
            calculate_statistics(
                unconditional_errors,
                "unconditional_timing",
            )
        )

        return result



    @classmethod
    def _probabilistic_metrics(cls, records):

        result = {}

        metric_aliases = {
            "nll": (
                "nll",
                "negative_log_likelihood",
            ),
            "crps": (
                "crps",
            ),
            "interval_covered": (
                "interval_covered",
            ),
            "interval_width": (
                "interval_width",
            ),
        }

        for output_name, aliases in metric_aliases.items():

            values = []

            for record in records:

                value = cls._get_field(
                    record,
                    *aliases,
                )

                if value is None:

                    scores = record.get(
                        "probabilistic_scores"
                    )

                    if isinstance(scores, dict):
                        value = cls._get_field(
                            scores,
                            *aliases,
                        )

                numeric = cls._to_float(value)

                if numeric is not None:
                    values.append(numeric)

            result[f"{output_name}_count"] = len(values)

            result[output_name] = (
                mean(values)
                if values
                else float("nan")
            )

       
        horizon_values = defaultdict(list)

        for record in records:

            score_dict = record.get(
                "probabilistic_scores"
            )

            if not isinstance(score_dict, dict):
                score_dict = record

            scores = score_dict.get(
                "horizon_brier_scores",
                {},
            )

            if not isinstance(scores, dict):
                continue

            for horizon, value in scores.items():

                numeric = cls._to_float(value)

                if numeric is not None:
                    horizon_values[str(horizon)].append(numeric)

        for horizon, values in horizon_values.items():

            result[
                f"brier_score_{horizon}_seconds"
            ] = mean(values)

            result[
                f"brier_score_{horizon}_seconds_count"
            ] = len(values)

        return result

 

    @classmethod
    def aggregate_replication(
        cls,
        records: Iterable[Dict],
        replication_id=None,
        timing_tolerances=(1.0, 2.0, 5.0),
    ):

        records = list(records)

     
        completed_records = []
        for record in records:
            completed = cls._get_field(record, "evaluation_completed")
            if completed is False or completed == 0 or (
                isinstance(completed, str)
                and completed.strip().lower() in {"false", "0", "no"}
            ):
                continue
            completed_records.append(record)
        records = completed_records

        result = {
            "replication_id": replication_id,
            "prediction_record_count": len(records),
        }

        state_result, confusion = cls._state_metrics(records)

        result.update(state_result)

        result.update(
            cls._timing_metrics(
                records,
                tolerances=timing_tolerances,
            )
        )

        result.update(
            cls._probabilistic_metrics(records)
        )

      
        for (actual, predicted), count in confusion.items():

            result[
                f"confusion__actual_{actual}__predicted_{predicted}"
            ] = count

        return result



    @classmethod
    def aggregate_replications(
        cls,
        replication_results: Iterable[Dict],
        confidence_level=0.95,
    ):

        replication_results = list(replication_results)

        result = {
            "number_of_replications": len(replication_results),
        }

        if not replication_results:
            return result

        excluded = {
            "replication_id",
            "prediction_record_count",
        }

        metric_names = set()

        for replication in replication_results:
            metric_names.update(replication.keys())

        for metric_name in sorted(metric_names - excluded):

         
            if metric_name.startswith("confusion__"):
                continue

            values = []

            for replication in replication_results:

                numeric = cls._to_float(
                    replication.get(metric_name)
                )

                if numeric is not None:
                    values.append(numeric)

            if not values:
                continue

            summary = cls._confidence_interval(
                values,
                confidence_level,
            )


            bounded_proportions = {
                "state_accuracy",
                "state_accuracy_with_missing_as_incorrect",
                "prediction_coverage",
                "timing_coverage",
                "timing_valid_error_coverage",
                "unconditional_timing_coverage",
                "timing_within_1_seconds",
                "timing_within_2_seconds",
                "timing_within_5_seconds",
                "unconditional_timing_within_1_seconds",
                "unconditional_timing_within_2_seconds",
                "unconditional_timing_within_5_seconds",
                "interval_covered",
            }
            nonnegative_metrics = {
                "timing_mae", "timing_rmse", "timing_median_absolute_error",
                "unconditional_timing_mae", "unconditional_timing_rmse",
                "unconditional_timing_median_absolute_error",
                "interval_width", "nll", "crps",
            }

            if metric_name in bounded_proportions:
                summary["ci_lower"] = max(0.0, summary["ci_lower"])
                summary["ci_upper"] = min(1.0, summary["ci_upper"])
            elif metric_name in nonnegative_metrics:
                summary["ci_lower"] = max(0.0, summary["ci_lower"])

            result[f"{metric_name}_mean"] = summary["mean"]
            result[f"{metric_name}_std"] = summary["std"]
            result[f"{metric_name}_ci_lower"] = summary["ci_lower"]
            result[f"{metric_name}_ci_upper"] = summary["ci_upper"]
            result[f"{metric_name}_ci_margin"] = summary["ci_margin"]
            result[f"{metric_name}_replication_count"] = summary["n"]

        return result



    @classmethod
    def aggregate_experiment(
        cls,
        records: Iterable[Dict],
        group_fields=DEFAULT_GROUP_FIELDS,
        replication_field="replication_id",
        confidence_level=0.95,
        timing_tolerances=(1.0, 2.0, 5.0),
        expected_replications: Optional[Iterable[Dict]] = None,
    ):
       

        records = list(records)

        expected_replications = (
            list(expected_replications)
            if expected_replications is not None
            else None
        )

        config_groups = defaultdict(list)

        for record in records:

            config_groups[
                cls._group_key(record, group_fields)
            ].append(record)

        expected_by_config = defaultdict(dict)

        if expected_replications is not None:

            for expected in expected_replications:

                key = cls._group_key(
                    expected,
                    group_fields,
                )

                replication_id = cls._get_field(
                    expected,
                    replication_field,
                    "replication_id",
                    "replication_index",
                    "replication",
                )

                if replication_id is not None:
                    expected_by_config[key][replication_id] = expected

        all_config_keys = set(config_groups.keys())

        if expected_replications is not None:
            all_config_keys.update(expected_by_config.keys())

        replication_output = []
        aggregated_output = []

        for config_key in sorted(
            all_config_keys,
            key=lambda item: tuple(str(v) for v in item),
        ):

            config_records = config_groups.get(
                config_key,
                [],
            )

            replication_groups = defaultdict(list)

            for record in config_records:

                replication_id = cls._get_field(
                    record,
                    replication_field,
                    "replication_id",
                    "replication_index",
                    "replication",
                )

                if replication_id is not None:
                    replication_groups[replication_id].append(record)

            if expected_replications is not None:
                expected_ids = list(
                    expected_by_config[config_key].keys()
                )
            else:
                expected_ids = list(
                    replication_groups.keys()
                )

            configuration_replications = []

            for replication_id in sorted(
                expected_ids,
                key=lambda value: str(value),
            ):

                replication_records = replication_groups.get(
                    replication_id,
                    [],
                )

                replication_metrics = cls.aggregate_replication(
                    replication_records,
                    replication_id=replication_id,
                    timing_tolerances=timing_tolerances,
                )

                replication_metrics.update(
                    cls._group_dict(
                        config_key,
                        group_fields,
                    )
                )

                replication_metrics["replication_status"] = (
                    "completed_with_records"
                    if replication_records
                    else "missing_or_failed"
                )

                replication_output.append(
                    replication_metrics
                )

                configuration_replications.append(
                    replication_metrics
                )

            successful = [
                result
                for result in configuration_replications
                if (
                    result["prediction_record_count"] > 0
                    and result.get("replication_status")
                    == "completed_with_records"
                )
            ]

            aggregate_metrics = cls.aggregate_replications(
                successful,
                confidence_level=confidence_level,
            )

            aggregate_metrics.update(
                cls._group_dict(
                    config_key,
                    group_fields,
                )
            )

            aggregate_metrics["planned_replications"] = (
                len(configuration_replications)
            )

            aggregate_metrics["replications_with_records"] = (
                len(successful)
            )

            aggregate_metrics["missing_or_failed_replications"] = (
                len(configuration_replications) - len(successful)
            )

            aggregated_output.append(
                aggregate_metrics
            )

        confusion_output = cls._build_confusion_matrices(
            replication_output,
            group_fields,
        )

        paired_output = cls._paired_comparisons(
            replication_output,
            group_fields,
        )

        return {
            "replication_results": replication_output,
            "aggregated_results": aggregated_output,
            "paired_comparisons": paired_output,
            "confusion_matrices": confusion_output,
        }

  

    @classmethod
    def _build_confusion_matrices(
        cls,
        replication_results,
        group_fields,
    ):
       

        matrices = defaultdict(
            lambda: defaultdict(int)
        )

        for replication in replication_results:

            config_key = cls._group_key(
                replication,
                group_fields,
            )

            for field, value in replication.items():

                if not field.startswith("confusion__"):
                    continue

                try:
                    count = int(value)
                except (TypeError, ValueError, OverflowError):
                    continue

                matrices[config_key][field] += count

        output = []

        for config_key, counts in matrices.items():

            row = cls._group_dict(
                config_key,
                group_fields,
            )

            row.update(counts)
            output.append(row)

        return output

   

    @classmethod
    def _paired_comparisons(
        cls,
        replication_results,
        group_fields,
    ):
       

        base_fields = tuple(
            field
            for field in group_fields
            if field != "prediction_approach"
        )

        grouped = defaultdict(dict)

        for result in replication_results:

            approach = cls._prediction_approach(result)

            if approach not in ("rolling", "open_loop"):
                continue

            base_key = cls._group_key(
                result,
                base_fields,
            )

            replication_id = cls._replication_id(
                result
            )

            if replication_id is None:
                continue

            grouped[
                (base_key, replication_id)
            ][approach] = result

        metric_names = (
            "state_accuracy",
            "state_accuracy_with_missing_as_incorrect",
            "prediction_coverage",
            "timing_mae",
            "timing_rmse",
            "timing_bias",
            "timing_coverage",
            "unconditional_timing_mae",
            "unconditional_timing_rmse",
            "unconditional_timing_bias",
            "unconditional_timing_coverage",
        )

        differences = defaultdict(
            lambda: defaultdict(list)
        )

        complete_pair_counts = defaultdict(int)

        for (base_key, replication_id), approaches in grouped.items():

            if (
                "rolling" not in approaches
                or "open_loop" not in approaches
            ):
                continue

            rolling = approaches["rolling"]
            open_loop = approaches["open_loop"]

            complete_pair_counts[base_key] += 1

            for metric in metric_names:

                rolling_value = cls._to_float(
                    rolling.get(metric)
                )

                open_loop_value = cls._to_float(
                    open_loop.get(metric)
                )

                if (
                    rolling_value is None
                    or open_loop_value is None
                ):
                    continue

                differences[base_key][metric].append(
                    rolling_value - open_loop_value
                )

        output = []

        for base_key in sorted(
            complete_pair_counts.keys(),
            key=lambda item: tuple(str(v) for v in item),
        ):

            row = cls._group_dict(
                base_key,
                base_fields,
            )

            row["complete_paired_replications"] = (
                complete_pair_counts[base_key]
            )

            for metric in metric_names:

                values = differences[base_key].get(
                    metric,
                    [],
                )

                row[f"{metric}_paired_count"] = len(values)

                if not values:

                    row[
                        f"{metric}_delta_rolling_minus_open_loop"
                    ] = float("nan")

                    row[f"{metric}_delta_std"] = float("nan")
                    row[f"{metric}_delta_ci_lower"] = float("nan")
                    row[f"{metric}_delta_ci_upper"] = float("nan")

                    continue

                summary = cls._confidence_interval(
                    values,
                    confidence_level=0.95,
                )

                row[
                    f"{metric}_delta_rolling_minus_open_loop"
                ] = summary["mean"]

                row[f"{metric}_delta_std"] = summary["std"]

                lower = summary["ci_lower"]
                upper = summary["ci_upper"]

                if metric in {
                    "state_accuracy",
                    "state_accuracy_with_missing_as_incorrect",
                    "prediction_coverage",
                    "timing_coverage",
                }:
                    lower = max(-1.0, lower)
                    upper = min(1.0, upper)

                row[f"{metric}_delta_ci_lower"] = lower
                row[f"{metric}_delta_ci_upper"] = upper

            output.append(row)

        return output


    @staticmethod
    def save_csv(
        records: Iterable[Dict],
        output_path: str,
    ):

        records = list(records)

        if not records:
            return

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fieldnames = []

        for record in records:

            for field in record:

                if field not in fieldnames:
                    fieldnames.append(field)

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(records)

    @classmethod
    def save_aggregated_results(
        cls,
        aggregation_result,
        replication_output_path,
        aggregated_output_path,
        paired_output_path=None,
        confusion_output_path=None,
    ):

        cls.save_csv(
            aggregation_result.get(
                "replication_results",
                [],
            ),
            replication_output_path,
        )

        cls.save_csv(
            aggregation_result.get(
                "aggregated_results",
                [],
            ),
            aggregated_output_path,
        )

        if paired_output_path:

            cls.save_csv(
                aggregation_result.get(
                    "paired_comparisons",
                    [],
                ),
                paired_output_path,
            )

        if confusion_output_path:

            cls.save_csv(
                aggregation_result.get(
                    "confusion_matrices",
                    [],
                ),
                confusion_output_path,
            )
