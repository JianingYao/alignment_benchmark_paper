"""Input validation shared by pairwise alignment, reconstruction and atlas registration."""
import numpy as np
import pandas as pd


def points(coords, dim=None):
    x = np.asarray(coords, dtype=float)
    if x.ndim != 2 or not x.size or (dim is not None and x.shape[1] != dim):
        raise ValueError("Expected a nonempty coordinate matrix with one row per observation.")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite coordinates. Filter the same rows from coordinates and labels.")
    return x


def labeled(coords, labels):
    x, y = points(coords), np.asarray(labels)
    if y.shape != (len(x),) or pd.isna(y).any():
        raise ValueError("Provide one nonmissing label per coordinate row.")
    return x, y.astype(str)


def read_section(path, coordinate_key, *, label_key=None, columns=None, obs_ids=None):
    """Load an H5AD in requested ID order. Select e.g. columns [1, 2] for a YZ plane."""
    import anndata as ad
    a = ad.read_h5ad(path)
    if obs_ids is not None:
        ids = pd.Index(obs_ids).astype(str)
        if not ids.is_unique or not a.obs_names.is_unique:
            raise ValueError("Observation IDs must be unique.")
        a = a[ids].copy()
    x = points(a.obsm[coordinate_key])
    if columns is not None:
        x = points(x[:, columns])
    return labeled(x, a.obs[label_key]) if label_key else (x, a)


def matched_coordinates(truth, prediction, id_key, truth_keys, prediction_keys):
    """Match coordinate tables by unique ID. Pass the intended evaluation cohort explicitly."""
    for frame in (truth, prediction):
        if frame[id_key].isna().any() or frame[id_key].duplicated().any():
            raise ValueError("Null or duplicate observation ID.")
    a, b = truth.set_index(id_key), prediction.set_index(id_key)
    if len(a) != len(b) or not a.index.isin(b.index).all():
        raise ValueError("Observation sets differ. Select a common cohort first.")
    return points(a[truth_keys]), points(b.loc[a.index, prediction_keys])
