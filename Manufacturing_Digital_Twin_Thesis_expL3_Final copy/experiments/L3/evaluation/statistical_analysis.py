


import math
from statistics import mean, stdev
from typing import Dict, Iterable, Optional



T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _clean_values(values: Iterable[float]) -> list[float]:


    cleaned = []

    for value in values:
        numeric_value = float(value)

        if math.isnan(numeric_value):
            continue

        if not math.isfinite(numeric_value):
            raise ValueError("Statistical input contains an infinite value.")

        cleaned.append(numeric_value)

    return cleaned


def _t_critical_95(degrees_of_freedom: int) -> float:


    if degrees_of_freedom < 1:
        raise ValueError("Degrees of freedom must be at least 1.")

    if degrees_of_freedom in T_CRITICAL_95:
        return T_CRITICAL_95[degrees_of_freedom]

    # For larger samples, use scipy when available.
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, degrees_of_freedom))
    except ImportError:
        # Large-sample normal approximation.
        return 1.96


def calculate_statistics(
    values: Iterable[float],
    confidence: float = 0.95,
) -> Dict[str, Optional[float]]:
  

    cleaned = _clean_values(values)

    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence level must be between 0 and 1.")

    n = len(cleaned)

    if n == 0:
        raise ValueError("No valid replication results supplied.")

    average = mean(cleaned)

    if n == 1:
        return {
            "n": 1,
            "mean": average,
            "std": None,
            "confidence_level": confidence,
            "ci_lower": None,
            "ci_upper": None,
            "margin_of_error": None,
        }

    sample_std = stdev(cleaned)
    standard_error = sample_std / math.sqrt(n)

    if confidence == 0.95:
        critical_value = _t_critical_95(n - 1)
    else:
        # General confidence levels require scipy.
        try:
            from scipy.stats import t
            critical_value = float(
                t.ppf((1.0 + confidence) / 2.0, n - 1)
            )
        except ImportError as exc:
            raise ImportError(
                "Install scipy to calculate confidence intervals "
                "at confidence levels other than 95%."
            ) from exc

    margin = critical_value * standard_error

    return {
        "n": n,
        "mean": average,
        "std": sample_std,
        "confidence_level": confidence,
        "ci_lower": average - margin,
        "ci_upper": average + margin,
        "margin_of_error": margin,
    }


def analyse_metric_by_sample_size(
    results_by_sample_size: Dict[int, Iterable[float]],
) -> Dict[int, Dict[str, Optional[float]]]:
  

    summary = {}

    for sample_size, values in results_by_sample_size.items():
        summary[sample_size] = calculate_statistics(values)

    return summary


if __name__ == "__main__":

    demonstration_values = [
        0.12, 0.10, 0.11, 0.09, 0.13,
        0.10, 0.12, 0.11, 0.10, 0.09,
        0.12, 0.11, 0.10, 0.13, 0.11,
        0.09, 0.10, 0.12, 0.11, 0.10,
        0.13, 0.12, 0.09, 0.11, 0.10,
        0.12, 0.11, 0.10, 0.09, 0.12,
    ]

    summary = calculate_statistics(demonstration_values)

    print("Demonstration only — not actual L3 results")
    for key, value in summary.items():
        print(f"{key}: {value}")
