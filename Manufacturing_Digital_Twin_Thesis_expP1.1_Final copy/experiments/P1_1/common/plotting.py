
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

APPROACHES = ("rolling", "open_loop")
STATES = ("IDLE", "SETUP", "PROCESSING", "FAULTED", "REPAIR")
SCENARIO_ORDER = ("low_variability", "medium_variability", "high_variability")


def _read_csv(path):
    if path is None or not Path(path).exists():
        return []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _num(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _truth(value):
    return value is True or str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def _first(row, names):
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    return None


def _approach(row):
    value = _first(
        row,
        ("prediction_approach", "approach", "evaluation_approach"),
    )
    if value is None:
        return None

    value = (
        str(value).strip().lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    aliases = {
        "online": "rolling",
        "closed_loop": "rolling",
        "openloop": "open_loop",
        "no_rolling": "open_loop",
        "non_rolling": "open_loop",
    }
    return aliases.get(value, value)


def _scenario(row):
    value = _first(row, ("scenario", "scenario_name"))
    return str(value) if value is not None else None


def _obs(row):
    return _num(
        _first(
            row,
            ("training_observations", "observation_count", "training_level"),
        )
    )


def _rep(row):
    value = _first(
        row,
        ("replication", "replication_id", "replication_index"),
    )
    return str(value) if value is not None else None


def _filter(
    rows,
    scenario=None,
    observations=None,
    approach=None,
    replication=None,
):
    result = []

    for row in rows:
        if scenario is not None and _scenario(row) != scenario:
            continue

        if (
            observations is not None
            and _obs(row) != float(observations)
        ):
            continue

        if approach is not None and _approach(row) != approach:
            continue

        if replication is not None and _rep(row) != str(replication):
            continue

        result.append(row)

    return result


def _scenarios(rows):
    found = list(
        dict.fromkeys(
            x for x in (_scenario(r) for r in rows) if x
        )
    )

    return sorted(
        found,
        key=lambda x: (
            SCENARIO_ORDER.index(x)
            if x in SCENARIO_ORDER
            else 99,
            x,
        ),
    )


def _observation_levels(rows):
    return sorted(
        {
            x for x in (_obs(r) for r in rows)
            if x is not None
        }
    )


def _summary(values, bounds=None):
  
    clean = [
        float(v)
        for v in values
        if v is not None and math.isfinite(float(v))
    ]

    if not clean:
        return None, None, None, 0

    avg = mean(clean)

    if len(clean) < 2:
        return avg, None, None, len(clean)

    from scipy.stats import t

    margin = (
        float(t.ppf(0.975, len(clean) - 1))
        * stdev(clean)
        / math.sqrt(len(clean))
    )

    lower = avg - margin
    upper = avg + margin

    if bounds:
        if bounds[0] is not None:
            lower = max(bounds[0], lower)
        if bounds[1] is not None:
            upper = min(bounds[1], upper)

    return avg, lower, upper, len(clean)


def _metric(row, name):
    aliases = {
        "state_accuracy": (
            "state_accuracy_with_missing_as_incorrect",
            "state_accuracy_with_missing_as_incorrect_mean",
        ),
        "timing_mae": ("timing_mae", "timing_mae_mean"),
        "timing_rmse": ("timing_rmse", "timing_rmse_mean"),
    }

    return _num(_first(row, aliases.get(name, (name,))))


def _rep_metric_summary(
    rows,
    scenario,
    obs,
    approach,
    metric,
    bounds=None,
):
    selected = _filter(
        rows,
        scenario=scenario,
        observations=obs,
        approach=approach,
    )

    values = [_metric(row, metric) for row in selected]
    return _summary(values, bounds)


# ---------------------------------------------------------------------
# Figure 1: State prediction accuracy
# ---------------------------------------------------------------------

def _plot_state_accuracy(replications, path):
    scenarios = _scenarios(replications)

    if not scenarios:
        return False

    fig, axes = plt.subplots(
        1,
        len(scenarios),
        figsize=(6.2 * len(scenarios), 5.2),
        squeeze=False,
    )

    plotted = False

    for i, scenario in enumerate(scenarios):
        ax = axes[0, i]

        obs_levels = _observation_levels(
            _filter(replications, scenario=scenario)
        )

        for approach in APPROACHES:
            xs, ys, lows, highs, ns = [], [], [], [], []

            for obs in obs_levels:
                avg, low, high, n = _rep_metric_summary(
                    replications,
                    scenario,
                    obs,
                    approach,
                    "state_accuracy",
                    (0.0, 1.0),
                )

                if avg is None:
                    continue

                xs.append(obs)
                ys.append(avg * 100.0)
                ns.append(n)

                lows.append(
                    (avg - low) * 100.0 if low is not None else 0.0
                )
                highs.append(
                    (high - avg) * 100.0 if high is not None else 0.0
                )

            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[lows, highs],
                    marker="o",
                    capsize=4,
                    label=approach.replace("_", " ").title(),
                )

                for x, y, n in zip(xs, ys, ns):
                    ax.annotate(
                        f"n={n}",
                        (x, y),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                    )

                plotted = True

        ax.set_title(scenario.replace("_", " ").title())
        ax.set_xlabel("Training observations")
        ax.set_ylabel("State accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_xticks(obs_levels)
        ax.grid(True, alpha=0.25)

    if not plotted:
        plt.close(fig)
        return False

    axes[0, 0].legend(loc="best")

    fig.suptitle(
        "State prediction accuracy (missing predictions counted incorrect)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return True


# ---------------------------------------------------------------------
# Figure 2: Timing MAE and RMSE
# ---------------------------------------------------------------------

def _timing_coverage_note(replications, scenarios):
    parts = []

    for scenario in scenarios:
        for obs in _observation_levels(
            _filter(replications, scenario=scenario)
        ):
            for approach in APPROACHES:
                selected = _filter(
                    replications,
                    scenario,
                    obs,
                    approach,
                )

                eligible = sum(
                    _num(r.get("timing_eligible_count")) or 0
                    for r in selected
                )

                generated = sum(
                    _num(r.get("n_predictions_generated")) or 0
                    for r in selected
                )

                requested = sum(
                    _num(r.get("n_evaluation_transitions_requested")) or 0
                    for r in selected
                )

                within_generated = (
                    100.0 * eligible / generated
                    if generated else 0.0
                )

                overall = (
                    100.0 * eligible / requested
                    if requested else 0.0
                )

                parts.append(
                    f"{scenario}/{int(obs)}/{approach}: "
                    f"{int(eligible)}/{int(generated)} generated "
                    f"({within_generated:.1f}%), "
                    f"{overall:.1f}% of requested"
                )

    return "Timing coverage: " + " | ".join(parts)


def _plot_timing_metrics(replications, path):
    scenarios = _scenarios(replications)

    if not scenarios:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    specs = (
        ("timing_mae", "Timing MAE", "MAE (simulation-time units)"),
        ("timing_rmse", "Timing RMSE", "RMSE (simulation-time units)"),
    )

    plotted = False

    for ax, (metric, title, ylabel) in zip(axes, specs):
        for scenario in scenarios:
            obs_levels = _observation_levels(
                _filter(replications, scenario=scenario)
            )

            for approach in APPROACHES:
                xs, ys, lows, highs = [], [], [], []

                for obs in obs_levels:
                    avg, low, high, n = _rep_metric_summary(
                        replications,
                        scenario,
                        obs,
                        approach,
                        metric,
                        (0.0, None),
                    )

                    if avg is None:
                        continue

                    xs.append(obs)
                    ys.append(avg)

                    lows.append(
                        avg - low if low is not None else 0.0
                    )
                    highs.append(
                        high - avg if high is not None else 0.0
                    )

                if xs:
                    label = (
                        f"{scenario.replace('_', ' ').title()} — "
                        f"{approach.replace('_', ' ').title()}"
                    )

                    ax.errorbar(
                        xs,
                        ys,
                        yerr=[lows, highs],
                        marker="o",
                        capsize=3,
                        linewidth=1.4,
                        label=label,
                    )

                    plotted = True

        ax.set_title(title)
        ax.set_xlabel("Training observations")
        ax.set_ylabel(ylabel)
        ax.set_xticks(_observation_levels(replications))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)

    if not plotted:
        plt.close(fig)
        return False

    axes[0].legend(fontsize=7, loc="best")

    fig.suptitle(
        "Timing prediction errors "
        "(95% replication-level t intervals, lower bound clipped at zero)"
    )

    fig.text(
        0.5,
        0.012,
        _timing_coverage_note(replications, scenarios),
        ha="center",
        va="bottom",
        fontsize=6.5,
        wrap=True,
    )

    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return True


# ---------------------------------------------------------------------
# Figure 3: Timing error distributions
# ---------------------------------------------------------------------

def _timing_error(row):
    eligible = row.get("timing_eligible")

    if eligible not in (None, "") and not _truth(eligible):
        return None

    return _num(
        _first(
            row,
            ("timing_error", "signed_timing_error"),
        )
    )


def _plot_timing_distributions(evaluations, path):
    scenarios = _scenarios(evaluations)
    obs_levels = _observation_levels(evaluations)

    groups = []
    labels = []

    for scenario in scenarios:
        for obs in obs_levels:
            for approach in APPROACHES:
                rows = _filter(
                    evaluations,
                    scenario,
                    obs,
                    approach,
                )

                errors = [
                    value
                    for value in (_timing_error(r) for r in rows)
                    if value is not None
                ]

                if errors:
                    groups.append(errors)

                    labels.append(
                        f"{scenario.replace('_variability', '').replace('_', ' ')}\n"
                        f"{int(obs)} obs\n"
                        f"{'Roll' if approach == 'rolling' else 'Open'}\n"
                        f"n={len(errors)}"
                    )

    if not groups:
        return False

    fig, ax = plt.subplots(
        figsize=(max(14, len(groups) * 0.68), 6.5)
    )

    positions = list(range(1, len(groups) + 1))

    ax.boxplot(
        groups,
        positions=positions,
        showmeans=True,
        showfliers=True,
    )

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        fontsize=7,
    )

    ax.set_ylabel("Signed timing error (simulation-time units)")
    ax.set_title(
        "Conditional timing-error distributions "
        "(only correct next-state predictions)"
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return True


# ---------------------------------------------------------------------
# Figure 4: Five-state confusion matrices
# ---------------------------------------------------------------------

def _confusion_matrix(rows):
    counts = {
        (actual, predicted): 0
        for actual in STATES
        for predicted in STATES
    }

    for row in rows:
        actual = str(
            _first(row, ("actual_next_state", "actual_state")) or ""
        ).upper()

        predicted = str(
            _first(row, ("predicted_next_state", "predicted_state")) or ""
        ).upper()

        if actual in STATES and predicted in STATES:
            counts[(actual, predicted)] += 1

    return [
        [counts[(actual, predicted)] for predicted in STATES]
        for actual in STATES
    ]


def _plot_confusion_matrices(evaluations, path):
    scenarios = _scenarios(evaluations)
    obs_levels = _observation_levels(evaluations)

    configs = []

    for scenario in scenarios:
        for obs in obs_levels:
            for approach in APPROACHES:
                selected = _filter(
                    evaluations,
                    scenario,
                    obs,
                    approach,
                )

                if selected:
                    matrix = _confusion_matrix(selected)
                    total = sum(sum(row) for row in matrix)

                    configs.append(
                        (scenario, obs, approach, matrix, total)
                    )

    if not configs:
        return False

    ncols = 3
    nrows = math.ceil(len(configs) / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(15, 3.15 * nrows),
        squeeze=False,
    )

    vmax = max(
        (
            max(max(row) for row in matrix)
            for _, _, _, matrix, _ in configs
        ),
        default=1,
    )

    image = None

    for ax in axes.flat:
        ax.axis("off")

    for i, (scenario, obs, approach, matrix, total) in enumerate(configs):
        ax = axes.flat[i]
        ax.axis("on")

        image = ax.imshow(
            matrix,
            vmin=0,
            vmax=max(1, vmax),
            cmap="viridis",
            aspect="auto",
        )

        ax.set_xticks(range(len(STATES)))
        ax.set_xticklabels(
            STATES,
            rotation=35,
            ha="right",
            fontsize=7,
        )

        ax.set_yticks(range(len(STATES)))
        ax.set_yticklabels(STATES, fontsize=7)

        ax.set_xlabel("Predicted state", fontsize=8)
        ax.set_ylabel("Actual state", fontsize=8)

        ax.set_title(
            f"{scenario.replace('_', ' ').title()} | "
            f"{int(obs)} obs | {approach}\nN={total}",
            fontsize=8,
        )

        for r in range(len(STATES)):
            for c in range(len(STATES)):
                value = matrix[r][c]

                ax.text(
                    c,
                    r,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if value < vmax * 0.55 else "black",
                )

    
    cax = fig.add_axes([0.92, 0.16, 0.015, 0.70])

    fig.colorbar(
        image,
        cax=cax,
        label="Prediction count",
    )

    fig.suptitle(
        "Five-state confusion matrices "
        "(same colour scale across all panels)",
        fontsize=13,
    )

    fig.subplots_adjust(
        left=0.06,
        right=0.90,
        bottom=0.06,
        top=0.94,
        hspace=0.55,
        wspace=0.35,
    )

    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return True


# ---------------------------------------------------------------------
# Figure 5: Paired illustrative prediction timeline
# ---------------------------------------------------------------------

def _plot_example_timeline(rows, path):
   

    grouped = {}

    for row in rows:
        key = (
            _rep(row),
            _scenario(row),
            _obs(row),
        )

        grouped.setdefault(
            key,
            {"rolling": [], "open_loop": []},
        )

        approach = _approach(row)

        if approach in APPROACHES:
            grouped[key][approach].append(row)

    candidates = []

    for key, approaches in grouped.items():
        if approaches["rolling"] and approaches["open_loop"]:
            candidates.append(
                (
                    min(
                        len(approaches["rolling"]),
                        len(approaches["open_loop"]),
                    ),
                    key,
                    approaches,
                )
            )

    if not candidates:
        return False

    _, key, approaches = max(
        candidates,
        key=lambda item: item[0],
    )

    def prediction_index(row):
        return _num(
            _first(
                row,
                ("prediction_index", "prediction_number", "evaluation_index"),
            )
        )

    def indexed(rows_for_approach):
        result = {}

        for row in rows_for_approach:
            idx = prediction_index(row)

            if idx is not None:
                result[int(idx)] = row

        return result

    rolling = indexed(approaches["rolling"])
    open_loop = indexed(approaches["open_loop"])

    common_indices = sorted(
        set(rolling) & set(open_loop)
    )

    xs = []
    actual_times = []
    rolling_times = []
    open_loop_times = []

    for idx in common_indices:
        rolling_row = rolling[idx]
        open_loop_row = open_loop[idx]

        actual_rolling = _num(
            _first(
                rolling_row,
                ("actual_transition_time", "actual_time"),
            )
        )

        actual_open_loop = _num(
            _first(
                open_loop_row,
                ("actual_transition_time", "actual_time"),
            )
        )

        predicted_rolling = _num(
            _first(
                rolling_row,
                ("predicted_transition_time", "predicted_time"),
            )
        )

        predicted_open_loop = _num(
            _first(
                open_loop_row,
                ("predicted_transition_time", "predicted_time"),
            )
        )

        if any(
            value is None
            for value in (
                actual_rolling,
                actual_open_loop,
                predicted_rolling,
                predicted_open_loop,
            )
        ):
            continue

     
        if not math.isclose(
            actual_rolling,
            actual_open_loop,
            rel_tol=1e-8,
            abs_tol=1e-6,
        ):
            continue

        xs.append(idx)
        actual_times.append(actual_rolling)
        rolling_times.append(predicted_rolling)
        open_loop_times.append(predicted_open_loop)

    if not xs:
        return False

    fig, ax = plt.subplots(figsize=(12, 5.5))

    ax.plot(
        xs,
        actual_times,
        marker=".",
        linewidth=1.5,
        label="Actual transition time",
    )

    ax.plot(
        xs,
        rolling_times,
        marker=".",
        linewidth=1.2,
        label="Rolling prediction",
    )

    ax.plot(
        xs,
        open_loop_times,
        marker=".",
        linewidth=1.2,
        label="Open-loop prediction",
    )

    ax.set_xlabel("Prediction index")
    ax.set_ylabel("Simulation timestamp")

    ax.set_title(
        f"Paired prediction timeline — {key[1]} — "
        f"{int(key[2])} observations — replication {key[0]}"
    )

    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return True




def generate_p1_plots(
    raw_prediction_csv,
    scored_evaluation_csv,
    replication_csv,
    output_dir,
    paired_csv=None,
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

   
    for old_plot in output.glob("*.png"):
        old_plot.unlink()

    predictions = _read_csv(raw_prediction_csv)
    evaluations = _read_csv(scored_evaluation_csv)
    replications = _read_csv(replication_csv)

    if not replications:
        raise ValueError(
            "Replication-level CSV is missing or empty; "
            "cannot create P1.1 inferential plots."
        )

    plot_specs = (
        (
            "01_state_prediction_accuracy.png",
            lambda p: _plot_state_accuracy(replications, p),
        ),
        (
            "02_timing_prediction_errors.png",
            lambda p: _plot_timing_metrics(replications, p),
        ),
        (
            "03_timing_error_distributions.png",
            lambda p: _plot_timing_distributions(evaluations, p),
        ),
        (
            "04_state_confusion_matrices.png",
            lambda p: _plot_confusion_matrices(evaluations, p),
        ),
        (
            "05_example_prediction_timeline.png",
            lambda p: _plot_example_timeline(
                evaluations if evaluations else predictions,
                p,
            ),
        ),
    )

    generated = []

    for filename, plot_function in plot_specs:
        if plot_function(output / filename):
            generated.append(filename)

    print(
        f"P1.1 plotting complete: {len(generated)} figure(s) generated."
    )

    for filename in generated:
        print(f"  - {filename}")

    if len(generated) != 5:
        print(
            "WARNING: Not all five agreed P1.1 figures were generated."
        )

    return generated
