"""Positional accuracy of simulated pairs, reconstructions and atlas registration.

Inputs are row-matched arrays in physical units. For simulated slices project
truth onto the cutting plane first. Use the fitted alignment's reference for
pairs, bins for mixed resolutions and the preceding slice for local 3D error.
CCF coordinates are already in the reference frame (AP, DV, ML in mm).
Example: compute_pairwise_rmse(true_ref, aligned_ref, true_query, aligned_query)
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from utils.inputs import points
from .centroid_position_error import centroid_position_error
from .flip_detection import is_reflected
from .rotation_error import rotation_error


def _matched(truth, prediction, dim=None):
    x, y = points(truth, dim), points(prediction, dim)
    if x.shape != y.shape:
        raise ValueError("Match coordinate rows by observation ID before scoring.")
    return x, y


def compute_rmse(truth, prediction):
    """Root mean squared Euclidean distance, with no division by dimension."""
    x, y = _matched(truth, prediction)
    return float(np.sqrt(np.mean(np.sum((x-y)**2, axis=1))))


def compute_ccf_rmse(truth, prediction, axes=("AP", "DV", "ML")):
    x, y = _matched(truth, prediction, 3)
    if len(axes) != 3 or len(set(axes)) != 3:
        raise ValueError("Three different axis names are required.")
    result = {f"rmse_{axis}_mm": compute_rmse(x[:, [i]], y[:, [i]]) for i, axis in enumerate(axes)}
    return dict(result, rmse_3D_mm=compute_rmse(x, y), n_evaluated=len(x))


@dataclass
class Similarity:
    q: np.ndarray
    scale: float
    shift: np.ndarray

    def inverse(self, aligned):
        return (aligned - self.shift) @ self.q.T / self.scale


def fit_similarity(truth, aligned, *, allow_reflection=False, allow_scale=True):
    """Fit aligned = scale * truth @ q + shift on the anchor only."""
    x, y = _matched(truth, aligned, 2)
    xc, yc = x - x.mean(0), y - y.mean(0)
    variance = np.sum(xc*xc)
    if variance == 0 or len(x) < 2:
        raise ValueError("Insufficient spatial variation for fitting.")
    u, singular, vt = np.linalg.svd(xc.T @ yc)
    signs = np.ones(2)
    if not allow_reflection and is_reflected(u @ vt):
        signs[-1] = -1
    q = (u * signs) @ vt
    scale = float(singular @ signs / variance) if allow_scale else 1.
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Invalid similarity scale.")
    return Similarity(q, scale, y.mean(0) - scale*x.mean(0) @ q)


def range_scale(raw, aligned):
    """Restore per-axis coordinate ranges from one view before fitting."""
    x, y = _matched(raw, aligned, 2)
    if np.any(np.ptp(x, axis=0) <= 0) or np.any(np.ptp(y, axis=0) <= 0):
        raise ValueError("Cannot restore a constant coordinate axis.")
    return np.ptp(x, axis=0) / np.ptp(y, axis=0)


def _radius(x):
    return compute_rmse(x, np.broadcast_to(x.mean(0), x.shape))


def reference_diagnostics(truth, aligned, transform, seed=2026):
    error = compute_rmse(truth, transform.inverse(aligned))
    fraction = error / _radius(truth)
    holdout = ratio = np.nan
    if len(truth) >= 30:
        order = np.random.default_rng(seed).permutation(len(truth))
        train, test = np.split(order, [len(order)//2])
        sub = fit_similarity(truth[train], aligned[train])
        holdout = compute_rmse(truth[test], sub.inverse(aligned[test]))
        ratio = holdout / _radius(truth[test])
    return dict(anchor_scale=transform.scale, anchor_fit_rmse_um=error,
                anchor_fit_rms_fraction=fraction, anchor_holdout_rmse_um=holdout,
                anchor_holdout_rms_fraction=ratio,
                anchor_status=("review_sparse_reference" if len(truth)<30 else
                               "pass" if max(fraction, ratio)<=0.01 else "review_reference_not_similarity"))


def compute_pairwise_rmse(ref_true, ref_aligned, moving_true, moving_aligned):
    """Express the moving section in the true reference frame without refitting it."""
    x, y = _matched(ref_true, ref_aligned, 2)
    a, b = _matched(moving_true, moving_aligned, 2)
    t = fit_similarity(x, y)
    error = compute_rmse(a, t.inverse(b))
    return dict(moving_relative_mse_true_frame_xy=error**2, rmse_um=error,
                **reference_diagnostics(x, y, t))


def select_reference(sections, scales=None):
    """For two unfixed views select by held-out anchor residual, then in-sample fit."""
    if len(sections) != 2:
        raise ValueError("Expected two (truth, aligned) views.")
    candidates = []
    for i in range(2):
        x, y = sections[i]
        a, b = sections[1-i]
        scale = 1 if scales is None else scales[i]
        record = compute_pairwise_rmse(x, np.asarray(y)*scale, a, np.asarray(b)*scale)
        if not np.isfinite(record["anchor_holdout_rms_fraction"]):
            raise ValueError("Anchor selection requires at least 30 observations in each view.")
        candidates.append(dict(reference=i, **record))
    return min(candidates, key=lambda r: (r["anchor_holdout_rms_fraction"], r["anchor_fit_rms_fraction"]))


def cross_resolution_rmse(groups, anchor):
    """Map each resolution name to (truth, aligned). Use the same anchor for all groups."""
    if len(groups)<2 or anchor not in groups:
        raise ValueError("Provide an anchor and at least one other group.")
    x, y = _matched(*groups[anchor], 2)
    t = fit_similarity(x, y)
    rows = []
    for key, (a, b) in groups.items():
        a, b = _matched(a, b, 2)
        rows.append(dict(group=key, n_obs=len(a), rmse_um=compute_rmse(a, t.inverse(b))))
    table = pd.DataFrame(rows)
    return table, dict(rmse_um=_pooled(table), moving_rmse_um=_pooled(table[table.group!=anchor]),
                       macro_group_rmse_um=table.rmse_um.mean(), **reference_diagnostics(x, y, t))


def _pooled(table):
    return float(np.sqrt(np.average(table.rmse_um**2, weights=table.n_obs)))


def reconstruction_scores(sections):
    """Ordered (truth, aligned) pairs. Return directional diagnostics and six summaries.

    The common frame may be reflected. Local forward uses the preceding slice.
    Global anchors use the first and last slice. Slice indices are zero based.
    """
    views = [_matched(*s, 2) for s in sections]
    if len(views)<2:
        raise ValueError("At least two sections are required.")
    fits = [fit_similarity(x, y, allow_reflection=True) for x, y in views]
    last = len(views)-1
    rows = []
    for i in range(last):
        for name, ref, mov in [("local_forward", i, i+1), ("local_reverse", i+1, i),
                               ("global_first", 0, i+1), ("global_last", last, i)]:
            t = fits[ref]
            x, y = views[mov]
            predicted = t.inverse(y)
            offset, delta = centroid_position_error(x, predicted)
            q = fits[mov].q @ t.q.T
            angle = rotation_error(q)
            ref_x, ref_y = views[ref]
            ref_error = compute_rmse(ref_x, t.inverse(ref_y))
            rows.append(dict(scenario=name, pair=i, reference_slice=ref, moving_slice=mov,
                             n_obs=len(x), rmse_um=compute_rmse(x, predicted),
                             reference_rmse_um=ref_error, reference_rms_fraction=ref_error/_radius(ref_x),
                             rotation_error_deg=angle, abs_rotation_error_deg=abs(angle),
                             is_reflected=is_reflected(q), centroid_offset_um=offset,
                             centroid_delta_dim0_um=delta[0], centroid_delta_dim1_um=delta[1]))
    table = pd.DataFrame(rows)
    summary = {k: _pooled(v) if k.startswith("global") else v.rmse_um.median()
               for k, v in table.groupby("scenario")}
    summary["global_symmetric"] = np.sqrt((summary["global_first"]**2 + summary["global_last"]**2)/2)
    edges = table[table.scenario.str.startswith("local")].pivot(index="pair", columns="scenario", values="rmse_um")
    summary["local_symmetric"] = np.sqrt((edges**2).mean(axis=1)).median()
    return table, summary
