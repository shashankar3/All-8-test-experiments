

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from datetime import datetime, timezone

import pandas as pd

from experiments.E2E1 import config
from experiments.E2E1.common.aggregation import build_statistical_tables
from experiments.E2E1.common.plotting import generate_all_plots


CSV_NAMES = {
    "raw_results": "raw_results.csv",
    "replication_results": "replication_results.csv",
    "state_mismatch_time_series": "state_mismatch_time_series.csv",
    "per_state_mismatch": "per_state_mismatch.csv",
    "transition_timing_errors": "transition_timing_errors.csv",
    "duration_errors": "duration_errors.csv",
    "drift_detection_results": "drift_detection_results.csv",
    "parameter_estimation": "parameter_estimation_results.csv",
    "paired_comparisons": "paired_comparisons.csv",
    "aggregated_results": "aggregated_results.csv",
    "relative_improvements": "relative_improvements.csv",
}


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _summary_text(raw: pd.DataFrame, aggregates: pd.DataFrame, paired: pd.DataFrame, plots: List[str]) -> str:
    lines = [
        "E2E1 EXPERIMENT SUMMARY",
        "=" * 72,
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Experiment: {config.EXPERIMENT_NAME}",
        f"Configured scenarios: {', '.join(config.SCENARIOS)}",
        f"Scenarios present in this output: {', '.join(sorted(raw['scenario_id'].dropna().astype(str).unique())) if not raw.empty and 'scenario_id' in raw else 'none'}",
        "Output scope: pilot/partial run" if raw.empty or raw.groupby("scenario_id")["replication_index"].nunique().min() < config.NUM_REPLICATIONS or set(raw["scenario_id"].dropna().astype(str).unique()) != set(config.SCENARIOS) else "Output scope: configured full run",
        f"Configured replications per scenario: {config.NUM_REPLICATIONS}",
        f"Training interval: [0, {config.TRAINING_TIME})",
        f"Evaluation interval: [{config.EVALUATION_START_TIME}, {config.SIMULATION_END_TIME})",
        "Scenario processing-duration scale is active from simulation time zero.",
        "No distinct drift-onset time or stable-control false-alarm rate is assumed.",
        "Paired difference convention: static error - adaptive error (positive favours adaptive).",
        "Statistical unit: independent System A replication.",
        "",
        "REPLICATION COUNTS",
        "-" * 72,
    ]
    if not raw.empty:
        counts = raw.groupby(["scenario_id", "architecture"])["replication_index"].nunique()
        for (scenario, architecture), count in counts.items():
            lines.append(f"{scenario} | {architecture}: {count} replications")
    lines.extend(["", "AGGREGATED METRICS", "-" * 72])
    if not aggregates.empty:
        chosen = aggregates[
            aggregates.metric.isin([
                "state_mismatch_percent", "transition_mae", "transition_rmse",
                "duration_mae", "duration_rmse", "parameter_abs_error_final",
            ])
            & (aggregates["n"] > 0)
        ]
        for row in chosen.itertuples():
            lines.append(
                f"{row.scenario_id} | {row.comparison} | {row.architecture} | {row.metric}: "
                f"mean={row.mean:.6g}, SD={row.std:.6g}, "
                f"95% CI=[{row.ci_lower:.6g}, {row.ci_upper:.6g}], n={row.n}"
            )
    lines.extend(["", "PLOT OUTPUTS", "-" * 72])
    lines.extend(plots)
    lines.extend(["", "INTERPRETATION NOTES", "-" * 72,
        "Transition-sequence accuracy is reported separately from time-weighted state mismatch.",
        "Duration metrics describe static open-loop holding-time forecasts only. For adaptive rolling one-step predictions, holding-time error is algebraically identical to transition timing error and is not reported twice.",
        "Static duration comparison: the first forecast uses the actual residual duration from the evaluation boundary; subsequent forecasts use complete durations between consecutive actual transitions.",
        "The static evaluator uses strict chronological ordinal matching and does not realign after divergence.",
        "An active adaptive prediction at t=1200 is censored/pending, not scored as an error.",
        "Detection and adaptation event counts are descriptive; no drift-onset detection delay is calculated because the scenario scale is active from t=0.",
        "False-alarm rates are not estimated because this four-scenario design has no stable-control condition.",
    ])
    return "\n".join(lines) + "\n"


def write_reporting_outputs(
    raw_rows: List[dict],
    detail_tables: Dict[str, List[dict]],
    output_root: Path | None = None,
    confidence_level: float | None = None,
) -> Dict[str, str]:
    """Write all CSVs, statistics, eight plots and summary text.

    raw_rows: two architecture rows per completed replication.
    detail_tables: lists keyed by the table names returned by
                   metrics.build_replication_tables().
    """
    config.ensure_output_directories()
    output_root = Path(output_root or config.RESULTS_DIR)
    output_root.mkdir(parents=True, exist_ok=True)
    confidence_level = confidence_level or config.CONFIDENCE_LEVEL

    frames: Dict[str, pd.DataFrame] = {
        key: pd.DataFrame(detail_tables.get(key, []))
        for key in (
            "state_mismatch_time_series", "per_state_mismatch",
            "transition_timing_errors", "duration_errors",
            "drift_detection_results", "parameter_estimation",
        )
    }
    frames["raw_results"] = pd.DataFrame(raw_rows)

    statistics = build_statistical_tables(frames["raw_results"], confidence_level)
    frames.update(statistics)

    output_paths: Dict[str, str] = {}
    for key, filename in CSV_NAMES.items():
        frame = frames.get(key, pd.DataFrame())
        # Raw/detail tables are stored under raw; statistical summaries under aggregated.
        if key in {"raw_results", "replication_results", "state_mismatch_time_series",
                   "per_state_mismatch", "transition_timing_errors", "duration_errors",
                   "drift_detection_results", "parameter_estimation"}:
            directory = output_root / "raw"
        else:
            directory = output_root / "aggregated"
        path = directory / filename
        _write_csv(frame, path)
        output_paths[key] = str(path)

    plot_dir = output_root / "plots"
    plot_paths = generate_all_plots(frames, plot_dir)
    output_paths["plots"] = str(plot_dir)

    summary = _summary_text(
        frames["raw_results"], frames["aggregated_results"],
        frames["paired_comparisons"], plot_paths,
    )
    summary_path = output_root / "experiment_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    output_paths["experiment_summary"] = str(summary_path)

    return output_paths
