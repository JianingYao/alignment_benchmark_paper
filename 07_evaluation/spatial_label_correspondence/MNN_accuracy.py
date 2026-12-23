"""Mutual nearest neighbor label accuracy.

Tasks: cortical layers in paired Visium sections, cell types in paired MERFISH
sections, mouse cortex reconstruction and simulated pairs (domains or cell types).
Provide two aligned coordinate matrices and their label vectors.
Benchmark search: HNSW L2, k=1,6,... up to 200, coverage target 0.8.
Example: compute_mnn_accuracy(x1, x2, layers1, layers2)
"""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from utils.inputs import labeled


def _neighbors(x, y, k, backend, threads):
    if backend == "hnsw":
        import hnswlib
        idx = hnswlib.Index(space="l2", dim=y.shape[1])
        idx.init_index(max_elements=len(y), ef_construction=100, M=16)
        idx.set_ef(10)
        if threads is not None:
            if threads < 1:
                raise ValueError("Thread count must be positive.")
            idx.set_num_threads(threads)
        idx.add_items(y)
        try:
            return idx.knn_query(x, k=k)[0], 0
        except RuntimeError as exc:
            if "contiguous 2D array" not in str(exc):
                raise
    elif backend != "exact":
        raise ValueError("Choose hnsw or exact.")
    model = NearestNeighbors(n_neighbors=k).fit(y)
    return model.kneighbors(x, return_distance=False), int(backend == "hnsw")


def _links(indices, size):
    n, k = indices.shape
    return csr_matrix((np.ones(n*k, dtype=bool), indices.ravel(),
                       np.arange(n+1)*k), shape=(n, size))


def compute_mnn_accuracy(coords_ref, coords_query, labels_ref, labels_query, *,
                         coverage_threshold=0.8, k=1, step_k=5, kmax=200, backend="hnsw", threads=None):
    """Coverage counts distinct anchors on the smaller side. Accuracy counts mutual edges."""
    x, a = labeled(coords_ref, labels_ref)
    y, b = labeled(coords_query, labels_query)
    swapped = len(x) > len(y)
    if swapped:
        x, y, a, b = y, x, b, a
    if x.shape[1] != y.shape[1] or not 0 < coverage_threshold <= 1:
        raise ValueError("Check coordinate dimensions and coverage threshold.")
    if not 1 <= k <= min(kmax, len(x)) or step_k < 1:
        raise ValueError("Invalid starting k, step or maximum.")
    fallbacks = 0
    for size in range(k, min(kmax, len(x))+1, step_k):
        xy, f = _neighbors(x, y, size, backend, threads)
        yx, g = _neighbors(y, x, size, backend, threads)
        fallbacks += f + g
        links = _links(xy, len(y)).multiply(_links(yx, len(x)).T)
        i, j = links.nonzero()
        coverage = round(len(np.unique(i))/len(x), 4)
        if coverage >= coverage_threshold:
            break
    return dict(coverage=coverage, accuracy=round(int((a[i] == b[j]).sum())/len(i), 4) if len(i) else 0.,
                k=size, n_edges=len(i), reference_side=2 if swapped else 1,
                threshold_met=coverage >= coverage_threshold, exact_fallbacks=fallbacks)


if __name__ == "__main__":
    from evaluate import main
    main(["mnn", *sys.argv[1:]])
