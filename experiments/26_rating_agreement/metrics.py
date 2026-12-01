"""Reliability of a complete items-by-raters matrix on the integer scale 1–5."""
from itertools import combinations

import krippendorff
import numpy as np


def disagreement_components(matrix):
    x = np.asarray(matrix)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isin(x, np.arange(1, 6)).all():
        raise ValueError("Expected an N × M matrix of scores 1–5 with M >= 2")
    n, m = x.shape
    j, k = np.array(list(combinations(range(m), 2))).T
    scores = np.arange(1, 6)
    # Each row is one rater's empirical category distribution on the fixed scale.
    x = x.astype(int)
    freq = (x[:, :, None] == scores).sum(axis=0) / max(n, 1)
    delta = abs(x[:, j] - x[:, k])
    grid = abs(scores[:, None] - scores)
    result = {}
    counts = (x[:, :, None] == scores).sum(axis=(0, 1))
    for metric, observed, distance in (
        ("conger", delta != 0, grid != 0),
        ("conger_linear", delta, grid),
        ("conger_quadratic", delta**2, grid**2),
    ):
        # Conger = 1 - Do/De. NumPy averages independent marginal draws
        # over distinct rater pairs; normalization occurs only after averaging.
        expected = np.einsum("pa,ab,pb->p", freq[j], distance, freq[k]).mean()
        do = observed.mean() if n else np.nan
        de = expected if n else np.nan
        result[metric] = (do, de, 1 - do / de if de > 0 else np.nan)
        if metric != "conger_linear":
            level = "nominal" if metric == "conger" else "interval"
            # Without replacement: self-pairs contribute zero to the numerator.
            total = x.size
            pooled = counts @ distance @ counts / (total * (total - 1)) if n else np.nan
            alpha = (krippendorff.alpha(reliability_data=x.T, value_domain=scores,
                                        level_of_measurement=level)
                     if pooled > 0 else np.nan)
            result["alpha_" + level] = (do, pooled, alpha)
    return result


def agreement(matrix):
    return {key: value for key, (_, _, value) in disagreement_components(matrix).items()}
