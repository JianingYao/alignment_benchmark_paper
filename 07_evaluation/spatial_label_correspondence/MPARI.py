"""Mean pairwise adjusted Rand index for mouse cortex reconstruction and simulated pairs.

Use aligned coordinates and domain or cell labels. Benchmark: Euclidean 5-NN,
nearest tied class, both directions. For cortex use consecutive_mpari with
max_per_slice=8000, seed=42. Simulated pairs use the retained rows without sampling.
Example: compute_mpari(x1, x2, domains1, domains2)
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from utils.inputs import labeled


def _transfer(x, y, a, b, k, metric):
    model = NearestNeighbors(n_neighbors=min(k, len(x)), metric=metric).fit(x)
    neighbors = a[model.kneighbors(y, return_distance=False)]
    # Select the first neighbor whose label has maximal support.
    pred = []
    for row in neighbors:
        _, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        pred.append(row[np.argmax(counts[inverse])])
    return float(adjusted_rand_score(b, pred)), float(np.mean(b == np.asarray(pred)))


def compute_mpari(coords_ref, coords_query, labels_ref, labels_query, *, k=5, metric="euclidean"):
    x, a = labeled(coords_ref, labels_ref)
    y, b = labeled(coords_query, labels_query)
    if k < 1:
        raise ValueError("k must be positive.")
    f, af = _transfer(x, y, a, b, k, metric)
    r, ar = _transfer(y, x, b, a, k, metric)
    return dict(mpari=(f+r)/2, ari_forward=f, ari_reverse=r,
                mean_label_transfer_accuracy=(af+ar)/2)


def consecutive_mpari(sections, *, max_per_slice=None, seed=42, **kwargs):
    """Yield one score per adjacent pair of ordered (coordinates, labels) tuples."""
    rng = np.random.default_rng(seed)
    previous = None
    for i, section in enumerate(sections):
        x, a = labeled(*section)
        if max_per_slice is not None and len(x) > max_per_slice:
            keep = rng.choice(len(x), max_per_slice, replace=False)
            x, a = x[keep], a[keep]
        if previous is not None:
            y, b = previous
            yield dict(slice1=i-1, slice2=i, **compute_mpari(y, x, b, a, **kwargs))
        previous = x, a
