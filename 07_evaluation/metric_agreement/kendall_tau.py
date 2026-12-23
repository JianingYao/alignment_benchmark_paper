"""Kendall tau-b for simulated pairwise method rankings.

Input: long scores with dataset, slice1, slice2, method, metric and value.
Filter to screened pairs before ranking. For each metric pair use at least
three shared methods. Take medians within datasets and then across datasets.
Example: kendall_agreement(scores, lower_is_better=["rmse"])
"""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def kendall_agreement(scores, *, lower_is_better=(), min_methods=3, pairs=None):
    data = scores.copy()
    if pairs is not None:
        keys = ["orientation", "slice1", "slice2"]
        data = data.merge(pairs[keys], on=keys, validate="many_to_one")
    if min_methods < 2:
        raise ValueError("Kendall tau requires at least two methods.")
    data["value"] = pd.to_numeric(data.value).astype(float)
    data.loc[data.metric.isin(lower_is_better), "value"] *= -1
    group = ["dataset", "slice1", "slice2"]
    rows = []
    for key, frame in data.groupby(group):
        wide = frame.pivot(index="method", columns="metric", values="value")
        for left, right in combinations(wide.columns, 2):
            pair = wide[[left, right]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) < min_methods:
                continue
            tau = kendalltau(pair[left], pair[right], variant="b").statistic
            if np.isfinite(tau):
                rows.append((*key, left, right, len(pair), tau))
    if not rows:
        raise ValueError("No eligible comparisons with nonconstant ranks.")
    metrics = ["metric1", "metric2"]
    per_pair = pd.DataFrame(rows, columns=group + metrics + ["n_algorithms", "kendall_tau_b"])
    by_condition = per_pair.groupby(["dataset"] + metrics, as_index=False).agg(
        median_tau_b=("kendall_tau_b", "median"), n_pairs=("kendall_tau_b", "size"),
        min_algorithms=("n_algorithms", "min"), max_algorithms=("n_algorithms", "max"))
    overall = by_condition.groupby(metrics, as_index=False).agg(
        median_tau_b=("median_tau_b", "median"), n_conditions=("dataset", "size"))
    return per_pair, by_condition, overall
