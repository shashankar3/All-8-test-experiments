

from __future__ import annotations

from typing import Dict, List, Tuple
import math

import pandas as pd
from scipy.stats import t as student_t

from experiments.E2E1.common.metrics import METRIC_COLUMNS, PAIRED_METRICS, IMPROVEMENT_METRICS


def _mean_ci(values: pd.Series, confidence_level: float) -> Dict[str, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    n = int(clean.count())
    if n == 0:
        return {"n": 0, "mean": math.nan, "std": math.nan, "ci_lower": math.nan, "ci_upper": math.nan}
    mean = float(clean.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "std": math.nan, "ci_lower": math.nan, "ci_upper": math.nan}
    std = float(clean.std(ddof=1))
    critical = float(student_t.ppf((1.0 + confidence_level) / 2.0, df=n - 1))
    half_width = critical * std / math.sqrt(n)
    return {"n": n, "mean": mean, "std": std, "ci_lower": mean - half_width, "ci_upper": mean + half_width}


def build_statistical_tables(raw_results: pd.DataFrame, confidence_level: float = 0.95) -> Dict[str, pd.DataFrame]:
   
    required = {"scenario_id", "replication_index", "architecture"}
    missing = required.difference(raw_results.columns)
    if missing:
        raise KeyError(f"raw_results is missing columns: {sorted(missing)}")

    replication_results = raw_results.copy()
    paired_rows: List[dict] = []
    improvement_rows: List[dict] = []
    aggregate_rows: List[dict] = []

    for metric in METRIC_COLUMNS:
        if metric not in raw_results.columns:
            continue
        for (scenario_id, architecture), group in raw_results.groupby(["scenario_id", "architecture"], dropna=False):
            summary = _mean_ci(group[metric], confidence_level)
            aggregate_rows.append({
                "scenario_id": scenario_id, "comparison": "architecture",
                "architecture": architecture, "metric": metric,
                **summary, "confidence_level": confidence_level,
            })

    for scenario_id, scenario_group in raw_results.groupby("scenario_id"):
        wide = scenario_group.pivot(index="replication_index", columns="architecture")
        if "static" not in wide.columns.get_level_values(1) or "adaptive" not in wide.columns.get_level_values(1):
            continue
        for metric in PAIRED_METRICS:
            if metric not in scenario_group.columns:
                continue
            static_values = wide[(metric, "static")] if (metric, "static") in wide else pd.Series(dtype=float)
            adaptive_values = wide[(metric, "adaptive")] if (metric, "adaptive") in wide else pd.Series(dtype=float)
            for replication_index in sorted(set(static_values.index).intersection(adaptive_values.index)):
                static_value = pd.to_numeric(pd.Series([static_values.loc[replication_index]]), errors="coerce").iloc[0]
                adaptive_value = pd.to_numeric(pd.Series([adaptive_values.loc[replication_index]]), errors="coerce").iloc[0]
                if pd.isna(static_value) or pd.isna(adaptive_value):
                    difference = math.nan
                    improvement = math.nan
                else:
                    difference = float(static_value - adaptive_value)
                    improvement = (difference / abs(float(static_value)) * 100.0) if float(static_value) != 0.0 else math.nan
                paired_rows.append({
                    "scenario_id": scenario_id, "replication_index": int(replication_index),
                    "metric": metric, "static_value": static_value,
                    "adaptive_value": adaptive_value, "paired_difference_static_minus_adaptive": difference,
                })
                if metric in IMPROVEMENT_METRICS:
                    improvement_rows.append({
                        "scenario_id": scenario_id, "replication_index": int(replication_index),
                        "metric": metric, "static_value": static_value,
                        "adaptive_value": adaptive_value, "relative_improvement_percent": improvement,
                    })

            paired_metric_values = [row["paired_difference_static_minus_adaptive"] for row in paired_rows if row["scenario_id"] == scenario_id and row["metric"] == metric]
            summary = _mean_ci(pd.Series(paired_metric_values, dtype=float), confidence_level)
            aggregate_rows.append({
                "scenario_id": scenario_id, "comparison": "paired_difference",
                "architecture": "static_minus_adaptive", "metric": metric,
                **summary, "confidence_level": confidence_level,
            })

    paired_df = pd.DataFrame(paired_rows)
    improvement_df = pd.DataFrame(improvement_rows)

   
    if not improvement_df.empty:
        aggregate_improvement = []
        for (scenario_id, metric), group in improvement_df.groupby(["scenario_id", "metric"]):
            summary = _mean_ci(group["relative_improvement_percent"], confidence_level)
            aggregate_improvement.append({
                "record_type": "aggregate", "scenario_id": scenario_id,
                "replication_index": math.nan, "metric": metric,
                "static_value": math.nan, "adaptive_value": math.nan,
                "relative_improvement_percent": summary["mean"],
                "n": summary["n"], "std": summary["std"],
                "ci_lower": summary["ci_lower"], "ci_upper": summary["ci_upper"],
            })
        improvement_df.insert(0, "record_type", "replication")
        improvement_df = pd.concat([improvement_df, pd.DataFrame(aggregate_improvement)], ignore_index=True)

    return {
        "replication_results": replication_results,
        "paired_comparisons": paired_df,
        "aggregated_results": pd.DataFrame(aggregate_rows),
        "relative_improvements": improvement_df,
    }
