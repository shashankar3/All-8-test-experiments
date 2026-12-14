


from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
from typing import Any, Optional


=

def read_csv(path: Path) -> list[dict[str, Any]]:
  

    path = Path(path)

    if not path.exists():
        return []

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        reader = csv.DictReader(handle)

        return [
            {
                key: _normalize_csv_value(value)
                for key, value in row.items()
            }
            for row in reader
        ]


def _normalize_csv_value(value):
    

    if value is None:
        return None

    if not isinstance(value, str):
        return value

    value = value.strip()

    if value == "":
        return None

    lowered = value.lower()

    if lowered in ("true", "yes"):
        return True

    if lowered in ("false", "no"):
        return False

    if lowered in ("none", "null"):
        return None

    if (
        value.startswith("{")
        or value.startswith("[")
        or value.startswith('"')
    ):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            pass

       
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, (dict, list, tuple)):
                return parsed

        except (ValueError, SyntaxError):
            pass

  
    try:
        if value.lstrip("+-").isdigit():
            return int(value)
    except (ValueError, TypeError):
        pass

    # Then finite floating-point values.
    try:
        number = float(value)

        if math.isfinite(number):
            return number

    except (ValueError, TypeError, OverflowError):
        pass

    return value


def _csv_safe(value):


    if value is None:
        return ""

    if isinstance(value, float):

        if not math.isfinite(value):
            return ""

        return value

    if isinstance(value, (dict, list, tuple, set)):

        if isinstance(value, set):
            value = sorted(value, key=str)

        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    if hasattr(value, "item"):

        try:
            return _csv_safe(value.item())
        except (ValueError, TypeError):
            pass

    return value


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write dictionaries to CSV."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = list(rows or [])

    if not rows:

        path.write_text(
            "",
            encoding="utf-8",
        )

        return

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row.keys()
    ))

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: _csv_safe(value)
                for key, value in row.items()
            })


=

def _import_aggregator():


    from experiments.P1_1.common.metrics_aggregator import (
        P1MetricsAggregator,
    )

    return P1MetricsAggregator


def aggregate_results(
    raw_prediction_csv: Path,
    replication_output_csv: Path,
    aggregate_output_csv: Path,
    paired_output_csv: Optional[Path] = None,
    expected_replications=None,
    group_fields=None,
    confidence_level: float = 0.95,
    timing_tolerances=(1.0, 2.0, 5.0),
):
    

    P1MetricsAggregator = _import_aggregator()

    raw_records = read_csv(
        raw_prediction_csv
    )

    if not raw_records:

        raise FileNotFoundError(
            "No raw prediction records were found at: "
            f"{raw_prediction_csv}"
        )

    if group_fields is None:

        group_fields = (
            "scenario",
            "training_observations",
            "prediction_approach",
        )

    # Normalize the expected replication roster too.
    if expected_replications is not None:

        expected_replications = [
            {
                key: _normalize_csv_value(value)
                for key, value in record.items()
            }
            for record in expected_replications
        ]

    # ------------------------------------------------------------
    # Central aggregation
    # ------------------------------------------------------------

    aggregation_result = (
        P1MetricsAggregator.aggregate_experiment(
            records=raw_records,
            group_fields=group_fields,
            replication_field="replication_id",
            confidence_level=confidence_level,
            timing_tolerances=timing_tolerances,
            expected_replications=expected_replications,
        )
    )

    if not isinstance(aggregation_result, dict):

        raise TypeError(
            "P1MetricsAggregator.aggregate_experiment() "
            "must return a dictionary."
        )

    replication_rows = aggregation_result.get(
        "replication_results",
        [],
    )

    aggregate_rows = aggregation_result.get(
        "aggregated_results",
        [],
    )

    paired_rows = aggregation_result.get(
        "paired_comparisons",
        [],
    )

    confusion_rows = aggregation_result.get(
        "confusion_matrices",
        [],
    )

    if not replication_rows and not aggregate_rows:

        raise ValueError(
            "The aggregator returned no replication-level or "
            "configuration-level results. Check the raw record "
            "schema and expected replication roster."
        )

    # ------------------------------------------------------------
    # Export results
    # ------------------------------------------------------------

    write_csv(
        replication_output_csv,
        replication_rows,
    )

    write_csv(
        aggregate_output_csv,
        aggregate_rows,
    )

    if paired_output_csv is not None:

        write_csv(
            paired_output_csv,
            paired_rows,
        )

    return {
        "replication_results": replication_rows,
        "aggregate_results": aggregate_rows,
        "paired_comparisons": paired_rows,
        "confusion_matrices": confusion_rows,
        "audit": aggregation_result.get(
            "audit",
            {},
        ),
    }



def create_reports(
    raw_prediction_csv: Path,
    replication_output_csv: Path,
    aggregate_output_csv: Path,
    paired_output_csv: Path,
    plots_dir: Path,
    expected_replications=None,
    group_fields=None,
    confidence_level: float = 0.95,
    timing_tolerances=(1.0, 2.0, 5.0),
):
    

    raw_prediction_csv = Path(raw_prediction_csv)
    replication_output_csv = Path(replication_output_csv)
    aggregate_output_csv = Path(aggregate_output_csv)
    paired_output_csv = Path(paired_output_csv)
    plots_dir = Path(plots_dir)

    # ------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------

    results = aggregate_results(
        raw_prediction_csv=raw_prediction_csv,
        replication_output_csv=replication_output_csv,
        aggregate_output_csv=aggregate_output_csv,
        paired_output_csv=paired_output_csv,
        expected_replications=expected_replications,
        group_fields=group_fields,
        confidence_level=confidence_level,
        timing_tolerances=timing_tolerances,
    )

    # ------------------------------------------------------------
    # Generate plots
    # ------------------------------------------------------------

    from experiments.P1_1.common.plotting import (
        generate_p1_plots,
    )

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nGenerating P1.1 composite plots..."
    )

    generate_p1_plots(
        raw_prediction_csv=raw_prediction_csv,
        scored_evaluation_csv=raw_prediction_csv,
        replication_csv=replication_output_csv,
        output_dir=plots_dir,
        paired_csv=paired_output_csv,
    )

    # ------------------------------------------------------------
    # Validate plot output
    # ------------------------------------------------------------

    generated_plots = list(
        plots_dir.glob("*.png")
    )

    if not generated_plots:

        raise RuntimeError(
            "P1.1 reporting completed aggregation, but no PNG "
            "plots were generated. Check plotting.py."
        )

    print(
        f"Generated PNG files: {len(generated_plots)}"
    )

    for plot_path in sorted(generated_plots):

        print(
            f"  - {plot_path.name}"
        )

    return results


# ================================================================
# Main entry point
# ================================================================

def main() -> None:

    from experiments.P1_1 import config

    config.ensure_output_directories()

    raw_prediction_csv = (
        config.RAW_DIR
        / config.PREDICTION_RESULTS_FILENAME
    )

    replication_output_csv = (
        config.RESULTS_DIR
        / config.REPLICATION_RESULTS_FILENAME
    )

    aggregate_output_csv = (
        config.AGGREGATED_DIR
        / config.AGGREGATED_RESULTS_FILENAME
    )

    paired_output_csv = (
        config.AGGREGATED_DIR
        / config.PAIRED_RESULTS_FILENAME
    )

    expected_replications = getattr(
        config,
        "EXPECTED_REPLICATIONS",
        None,
    )

    group_fields = (
        "scenario",
        "training_observations",
        "prediction_approach",
    )

    confidence_level = getattr(
        config,
        "CONFIDENCE_LEVEL",
        0.95,
    )

    timing_tolerances = getattr(
        config,
        "TIMING_TOLERANCES",
        (1.0, 2.0, 5.0),
    )

    results = create_reports(
        raw_prediction_csv=raw_prediction_csv,
        replication_output_csv=replication_output_csv,
        aggregate_output_csv=aggregate_output_csv,
        paired_output_csv=paired_output_csv,
        plots_dir=config.PLOTS_DIR,
        expected_replications=expected_replications,
        group_fields=group_fields,
        confidence_level=confidence_level,
        timing_tolerances=timing_tolerances,
    )

    print(
        "\nP1.1 reporting complete:"
        f"\n  Replication rows: "
        f"{len(results['replication_results'])}"
        f"\n  Aggregate rows: "
        f"{len(results['aggregate_results'])}"
        f"\n  Paired comparison rows: "
        f"{len(results['paired_comparisons'])}"
        f"\n  Confusion matrix rows: "
        f"{len(results['confusion_matrices'])}"
    )


if __name__ == "__main__":
    main()
