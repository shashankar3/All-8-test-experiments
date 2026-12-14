

from __future__ import annotations

from pathlib import Path
from typing import Dict
import math
import warnings

import pandas as pd
import matplotlib.pyplot as plt


ARCH_ORDER = ["adaptive", "static"]
STATE_ORDER = ["IDLE", "SETUP", "PROCESSING", "FAULTED", "REPAIR"]


def _save(fig, output_dir: Path, filename: str) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible with tight_layout",
            category=UserWarning,
        )
        fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _read(tables: Dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    return tables.get(name, pd.DataFrame()).copy()


def _scenario_order(df: pd.DataFrame):
    if df.empty or "scenario_id" not in df:
        return []
    return sorted(df["scenario_id"].dropna().unique())


def _plot_timing_over_time(tables, out):
    data = _read(tables, "transition_timing_errors")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    scenarios = _scenario_order(data)
    if not scenarios:
        scenarios = [None]
    for ax, scenario in zip(axes.flat, scenarios):
        subset = data if scenario is None else data[data.scenario_id == scenario]
        if subset.empty:
            ax.text(0.5, 0.5, "No timing observations", ha="center", va="center", transform=ax.transAxes)
        else:
            subset = subset.copy()
            subset["time_bin"] = (pd.to_numeric(subset.actual_time, errors="coerce") // 10) * 10
            rolling_parts = []
            for (architecture, replication_index), replication in subset.groupby(["architecture", "replication_index"]):
                replication = replication.sort_values("actual_time").copy()
                replication["rolling_mae"] = replication["absolute_timing_error"].rolling(window=5, min_periods=1).mean()
                replication["time_bin"] = (pd.to_numeric(replication.actual_time, errors="coerce") // 10) * 10
                rolling_parts.append(replication[["architecture", "time_bin", "rolling_mae"]])
            rolling = pd.concat(rolling_parts, ignore_index=True) if rolling_parts else pd.DataFrame()
            grouped = rolling.groupby(["architecture", "time_bin"])["rolling_mae"].mean().reset_index() if not rolling.empty else rolling
            for architecture in ARCH_ORDER:
                line = grouped[grouped.architecture == architecture].sort_values("time_bin") if not grouped.empty else grouped
                if not line.empty:
                    ax.plot(line.time_bin, line.rolling_mae, marker="o", markersize=3, label=architecture)
            ax.axvline(1000, linestyle="--", linewidth=1)
            ax.set_title(scenario or "All scenarios")
            ax.set_ylabel("Binned mean absolute timing error (s)")
            ax.legend()
        ax.set_xlabel("Simulation time")
    fig.suptitle("E2E1 — Transition timing error over evaluation time (10-unit bins)")
    return _save(fig, out, "01_timing_error_over_time.png")


def _plot_state_mismatch_over_time(tables, out):
    data = _read(tables, "state_mismatch_time_series")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    scenarios = _scenario_order(data) or [None]
    for ax, scenario in zip(axes.flat, scenarios):
        subset = data if scenario is None else data[data.scenario_id == scenario]
        if subset.empty:
            ax.text(0.5, 0.5, "No state timeline", ha="center", va="center", transform=ax.transAxes)
        else:
            subset = subset.copy()
            subset["start_time"] = pd.to_numeric(subset.start_time, errors="coerce")
            subset["end_time"] = pd.to_numeric(subset.end_time, errors="coerce")
            bins = list(range(1000, 1201, 5))
            for architecture in ARCH_ORDER:
                arch = subset[subset.architecture == architecture]
                x, y = [], []
                for left, right in zip(bins[:-1], bins[1:]):
                    total = mismatch = 0.0
                    for row in arch.itertuples():
                        overlap = max(0.0, min(right, row.end_time) - max(left, row.start_time))
                        total += overlap
                        if bool(row.mismatch):
                            mismatch += overlap
                    if total > 0:
                        x.append((left + right) / 2.0)
                        y.append(mismatch / total * 100.0)
                if x:
                    ax.plot(x, y, marker="o", markersize=2, label=architecture)
            ax.set_title(scenario or "All scenarios")
            ax.legend()
        ax.set_xlabel("Simulation time")
        ax.set_ylabel("State mismatch (%)")
    fig.suptitle("E2E1 — Time-weighted operational-state mismatch over time")
    return _save(fig, out, "02_state_mismatch_over_time.png")


def _plot_scenario_timing_mae(tables, out):
    agg = _read(tables, "aggregated_results")
    subset = agg[(agg.comparison == "architecture") & (agg.metric == "transition_mae")] if not agg.empty else agg
    fig, ax = plt.subplots(figsize=(10, 6))
    if subset.empty:
        ax.text(0.5, 0.5, "No aggregated timing MAE", ha="center", va="center", transform=ax.transAxes)
    else:
        subset = subset.drop_duplicates(subset=["scenario_id", "architecture"], keep="last")
        scenarios = _scenario_order(subset)
        positions = list(range(len(scenarios)))
        width = 0.35
        for offset, architecture in enumerate(ARCH_ORDER):
            part = subset[subset.architecture == architecture].set_index("scenario_id")
            means = [part.loc[s, "mean"] if s in part.index else math.nan for s in scenarios]
            bar_positions = [p + (offset - 0.5) * width for p in positions]
            ax.bar(bar_positions, means, width=width, label=architecture)
            
            for scenario, x_position in zip(scenarios, bar_positions):
                if scenario not in part.index:
                    continue
                row = part.loc[scenario]
                if (
                    pd.notna(row.get("ci_lower"))
                    and pd.notna(row.get("ci_upper"))
                    and int(row.get("n", 0)) >= 2
                ):
                    lower = max(0.0, float(row["mean"] - row["ci_lower"]))
                    upper = max(0.0, float(row["ci_upper"] - row["mean"]))
                    ax.errorbar(
                        [x_position],
                        [row["mean"]],
                        yerr=[[lower], [upper]],
                        fmt="none",
                        capsize=3,
                        linewidth=1,
                    )
        ax.set_xticks(positions, scenarios)
        ax.legend()
    ax.set_ylabel("Evaluation-period transition timing MAE (s)")
    ax.set_title("E2E1 — Evaluation-period timing MAE by processing-duration scenario")
    return _save(fig, out, "03_evaluation_timing_mae_by_scenario.png")


def _plot_paired_improvement(tables, out):
    paired = _read(tables, "paired_comparisons")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes, ["state_mismatch_percent", "transition_mae"], ["State mismatch difference", "Transition MAE difference"]):
        subset = paired[paired.metric == metric] if not paired.empty else paired
        scenarios = _scenario_order(subset)
        values = [subset[subset.scenario_id == scenario]["paired_difference_static_minus_adaptive"].dropna().tolist() for scenario in scenarios]
        if scenarios and any(values):
            ax.boxplot(values, labels=scenarios, showmeans=True)
            ax.axhline(0, linestyle="--", linewidth=1)
        else:
            ax.text(0.5, 0.5, "No paired comparisons", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_ylabel("Static error − adaptive error (positive favours adaptive)")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("E2E1 — Paired fidelity improvement across replications")
    return _save(fig, out, "04_paired_fidelity_improvement.png")


def _plot_per_state_heatmap(tables, out):
    data = _read(tables, "per_state_mismatch")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, architecture in zip(axes, ARCH_ORDER):
        subset = data[data.architecture == architecture] if not data.empty else data
        if subset.empty:
            ax.text(0.5, 0.5, "No per-state data", ha="center", va="center", transform=ax.transAxes)
            continue
        pivot = subset.pivot_table(index="scenario_id", columns="state", values="mismatch_percent", aggfunc="mean")
        pivot = pivot.reindex(columns=[state for state in STATE_ORDER if state in pivot.columns])
        image = ax.imshow(pivot.values, aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=30)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_title(architecture)
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                value = pivot.iloc[i, j]
                if pd.notna(value):
                    ax.text(j, i, f"{value:.1f}", ha="center", va="center")
    if not data.empty:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="Mean per-state mismatch (%)")
    fig.suptitle("E2E1 — Per-state operational representation mismatch")
    return _save(fig, out, "05_per_state_mismatch_heatmap.png")


def _plot_error_distributions(tables, out):
    timing = _read(tables, "transition_timing_errors")
    duration = _read(tables, "duration_errors")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, data, column, title in [
        (axes[0], timing, "absolute_timing_error", "Absolute transition timing error (s)"),
        (axes[1], duration[duration.architecture == "static"] if not duration.empty else duration,
         "absolute_duration_error", "Static open-loop holding-time error (s)"),
    ]:
        labels, values = [], []
        if not data.empty:
            for scenario in _scenario_order(data):
                for architecture in ARCH_ORDER:
                    selected = data[(data.scenario_id == scenario) & (data.architecture == architecture)][column].dropna().tolist()
                    if selected:
                        labels.append(f"{scenario}\n{architecture}")
                        values.append(selected)
        if values:
            ax.boxplot(values, labels=labels, showfliers=False)
            ax.tick_params(axis="x", rotation=35)
        else:
            ax.text(0.5, 0.5, "No error observations", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_ylabel("Absolute error (s)")
    axes[1].text(
        0.02, 0.98,
        "Adaptive rolling holding-time error is identical to its transition-time error; not plotted twice.",
        transform=axes[1].transAxes,
        ha="left", va="top", fontsize=8, wrap=True,
    )
    fig.suptitle("E2E1 — Transition timing and static holding-time error distributions")
    return _save(fig, out, "06_timing_duration_error_distributions.png")


def _plot_adaptation_timeline(tables, out):
    data = _read(tables, "drift_detection_results")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    scenarios = _scenario_order(data) or [None]
    for ax, scenario in zip(axes.flat, scenarios):
        subset = data if scenario is None else data[data.scenario_id == scenario]
        if subset.empty:
            ax.text(0.5, 0.5, "No diagnostic events", ha="center", va="center", transform=ax.transAxes)
        else:
            subset = subset.copy()
            subset["timestamp"] = pd.to_numeric(subset.timestamp, errors="coerce")
            for flag, label in [("behaviour_drift_detected", "Behaviour drift alarms"), ("behaviour_adaptation_successful", "Successful behaviour updates"), ("transition_drift_detected", "Transition drift alarms"), ("transition_adaptation_triggered", "Transition adaptation triggers")]:
                selected = subset[subset[flag].fillna(False).astype(bool)]
                if not selected.empty:
                    ax.scatter(selected.timestamp, [label] * len(selected), marker="|", s=90, label=label)
            ax.set_title(scenario or "All scenarios")
            ax.legend(fontsize=7, loc="best")
        ax.set_xlabel("Simulation time")
        ax.set_xlim(1000, 1200)
    fig.suptitle("E2E1 — Drift-monitoring and adaptation events (no assumed drift-onset marker)")
    return _save(fig, out, "07_drift_detection_adaptation_timeline.png")


def _plot_relative_improvement(tables, out):
    
    data = _read(tables, "relative_improvements")
    data = data[data.record_type == "replication"] if not data.empty and "record_type" in data else data
    selected_metrics = ["state_mismatch_percent", "transition_mae"]
    labels = ["State mismatch", "Transition MAE"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for ax, metric, label in zip(axes, selected_metrics, labels):
        subset = data[data.metric == metric] if not data.empty else data
        scenarios = _scenario_order(subset)
        values = [
            subset[subset.scenario_id == scenario]["relative_improvement_percent"].dropna().tolist()
            for scenario in scenarios
        ]
        if scenarios and any(values):
            ax.boxplot(values, labels=scenarios, showmeans=True, showfliers=False)
            ax.axhline(0, linestyle="--", linewidth=1)
        else:
            ax.text(0.5, 0.5, "No improvement values", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Relative improvement (%) — positive favours adaptive")
    fig.suptitle("E2E1 — Relative improvement in primary fidelity metrics")
    return _save(fig, out, "08_relative_fidelity_improvement.png")


def generate_all_plots(tables: Dict[str, pd.DataFrame], output_dir: Path) -> List[str]:
    """Generate all eight agreed figures and return their file paths."""
    output_dir = Path(output_dir)
    functions = [
        _plot_timing_over_time,
        _plot_state_mismatch_over_time,
        _plot_scenario_timing_mae,
        _plot_paired_improvement,
        _plot_per_state_heatmap,
        _plot_error_distributions,
        _plot_adaptation_timeline,
        _plot_relative_improvement,
    ]
    return [function(tables, output_dir) for function in functions]
