

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from experiments.E2E1 import config
from experiments.E2E1.common.plotting import generate_all_plots
from experiments.E2E1.common.reporting import CSV_NAMES, _summary_text


RAW_TABLES = {
    "raw_results": "raw_results",
    "replication_results": "replication_results",
    "state_mismatch_time_series": "state_mismatch_time_series",
    "per_state_mismatch": "per_state_mismatch",
    "transition_timing_errors": "transition_timing_errors",
    "duration_errors": "duration_errors",
    "drift_detection_results": "drift_detection_results",
    "parameter_estimation": "parameter_estimation",
}

AGGREGATED_TABLES = {
    "paired_comparisons": "paired_comparisons",
    "aggregated_results": "aggregated_results",
    "relative_improvements": "relative_improvements",
}


def _load_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required existing result CSV not found: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def regenerate(results_dir: Path) -> dict[str, str]:
    results_dir = Path(results_dir)
    raw_dir = results_dir / "raw"
    aggregated_dir = results_dir / "aggregated"

    tables: dict[str, pd.DataFrame] = {}
    for key, filename_key in RAW_TABLES.items():
        filename = CSV_NAMES[filename_key]
        tables[key] = _load_csv(raw_dir / filename, required=(key == "raw_results"))

    for key, filename_key in AGGREGATED_TABLES.items():
        filename = CSV_NAMES[filename_key]
        tables[key] = _load_csv(aggregated_dir / filename, required=(key in {"paired_comparisons", "aggregated_results"}))

    raw = tables["raw_results"]
    if raw.empty:
        raise ValueError("raw_results.csv is empty; refusing to generate a misleading summary.")

    scenario_ids = sorted(raw["scenario_id"].dropna().astype(str).unique())
    replication_counts = raw.groupby("scenario_id")["replication_index"].nunique().to_dict()
    print("Existing result data:")
    print(f"  Scenarios: {scenario_ids}")
    print(f"  Replications per scenario: {replication_counts}")
    print(f"  Architecture rows: {len(raw)}")
    print("  Simulation execution: NOT invoked")

    plot_dir = results_dir / "plots"
    plot_paths = generate_all_plots(tables, plot_dir)

    summary_text = _summary_text(
        raw,
        tables["aggregated_results"],
        tables["paired_comparisons"],
        plot_paths,
    )
    summary_path = results_dir / "experiment_summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "plots": str(plot_dir),
        "experiment_summary": str(summary_path),
        "plot_count": str(len(plot_paths)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate E2E1 plots and summary from existing CSV results only."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(config.RESULTS_DIR),
        help="E2E1 results directory containing raw/ and aggregated/ subfolders.",
    )
    args = parser.parse_args()

    try:
        outputs = regenerate(args.results_dir)
    except Exception as exc:
        print(f"REPORT REGENERATION FAILED: {exc}", file=sys.stderr)
        raise

    print("\nREPORT REGENERATION COMPLETED")
    for key, value in outputs.items():
        print(f"{key}: {value}")
    print("No simulation replications were executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
