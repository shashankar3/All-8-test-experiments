

import math
from statistics import mean, stdev, NormalDist


def _t_critical_95(df):
  
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:
        return NormalDist().inv_cdf(0.975)


def summarise(values, confidence_level=0.95):
   
    clean = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]

    n = len(clean)

    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "ci_lower": None,
            "ci_upper": None,
        }

    average = mean(clean)

    if n == 1:
        return {
            "n": 1,
            "mean": average,
            "std": None,
            "ci_lower": None,
            "ci_upper": None,
        }

    standard_deviation = stdev(clean)
    standard_error = standard_deviation / math.sqrt(n)

    if confidence_level != 0.95:
        try:
            from scipy.stats import t
            alpha = 1.0 - confidence_level
            critical = float(t.ppf(1.0 - alpha / 2.0, n - 1))
        except ImportError:
            critical = NormalDist().inv_cdf(
                0.5 + confidence_level / 2.0
            )
    else:
        critical = _t_critical_95(n - 1)

    margin = critical * standard_error

    return {
        "n": n,
        "mean": average,
        "std": standard_deviation,
        "ci_lower": average - margin,
        "ci_upper": average + margin,
    }


def aggregate_replication_results(
    replication_rows,
    group_fields=("scenario",),
    metric_fields=None,
    confidence_level=0.95,
):
    
    if not replication_rows:
        return []

    if metric_fields is None:
        excluded = {
            "scenario",
            "replication",
            "seed",
            "description",
        }

        metric_fields = [
            key
            for key, value in replication_rows[0].items()
            if key not in excluded
            and isinstance(value, (int, float))
            and value is not None
        ]

    groups = {}

    for row in replication_rows:
        key = tuple(row.get(field) for field in group_fields)
        groups.setdefault(key, []).append(row)

    aggregated = []

    for key, rows in groups.items():
        output = {
            field: value
            for field, value in zip(group_fields, key)
        }

        output["replications"] = len(rows)

        for metric in metric_fields:
            stats = summarise(
                [row.get(metric) for row in rows],
                confidence_level=confidence_level,
            )

            for stat_name, stat_value in stats.items():
                output[f"{metric}_{stat_name}"] = stat_value

        aggregated.append(output)

    return aggregated