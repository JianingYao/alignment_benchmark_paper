"""Gene expression similarity in aligned section pairs and consecutive stacks.

Tasks: paired Visium and MERFISH, cortex reconstruction, cross-resolution
pairwise and three-section registration, simulated pairs. Grid edges in input
units: Visium 500, MERFISH 250, HD-Xenium 300, simulation bin/cell/spot
100/300/200. For nonzero summaries use at least 50 joint grids (30 for paired
hypothalamus). Set min_grids_nz=0 to retain unfiltered pair tables.
Example: compute_grid_similarity(a, b, coord_key="xy", grid_size=200)
"""
from __future__ import annotations
from utils.inputs import points

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr
from sklearn.feature_selection import mutual_info_regression


GRID_SIZE_PX = {
    ("visium", "visium"):       500,
    ("visium", "visium_hd"):    500,
    ("visium", "xenium"):       500,
    ("visium_hd", "visium_hd"): 300,
    ("visium_hd", "xenium"):    300,
    ("xenium", "xenium"):       250,
    ("merfish", "merfish"):     250,
    ("bins", "bins"):                               100,
    ("cell_obs_sectioned", "cell_obs_sectioned"):   300,
    ("spots", "spots"):                             200,
    ("bins", "cell_obs_sectioned"):                 300,
    ("bins", "spots"):                              200,
    ("cell_obs_sectioned", "spots"):                300,
}


def _pair_key(tech1: str, tech2: str) -> tuple[str, str]:
    """Canonical sorted-tuple key so (a, b) and (b, a) hit the same entry."""
    return tuple(sorted([tech1, tech2]))  # type: ignore[return-value]


def _dense_column(X, col_idx: int) -> np.ndarray:
    """Extract one column from sparse or dense .X as a 1D float array."""
    col = X[:, col_idx]
    if sp.issparse(col):
        col = col.toarray()
    return np.asarray(col, dtype=np.float64).ravel()


def _grid_means(expr: np.ndarray, labels: np.ndarray, n_grids: int) -> np.ndarray:
    """Mean of `expr` per grid label (0..n_grids-1). Label -1 excluded."""
    out = np.zeros(n_grids, dtype=np.float64)
    counts = np.zeros(n_grids, dtype=np.int64)
    mask = labels >= 0
    np.add.at(out, labels[mask], expr[mask])
    np.add.at(counts, labels[mask], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(counts > 0, out / counts, 0.0)
    return out


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return np.nan
    r, _ = pearsonr(a, b)
    return float(r)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or a.size < 2:
        return np.nan
    return float(a @ b / (na * nb))


def _ssim(a: np.ndarray, b: np.ndarray, L: float = 1.0) -> float:
    """1-D SSIM on max-normalized vectors."""
    if a.size < 2:
        return np.nan
    amax, bmax = a.max(), b.max()
    if amax == 0 or bmax == 0:
        return np.nan
    a = a / amax
    b = b / bmax
    mu1, mu2 = a.mean(), b.mean()
    sigma1 = np.sqrt(((a - mu1) ** 2).mean())
    sigma2 = np.sqrt(((b - mu2) ** 2).mean())
    sigma12 = ((a - mu1) * (b - mu2)).mean()
    k1, k2 = 0.01, 0.03
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2
    C3 = C2 / 2
    l12 = (2 * mu1 * mu2 + C1) / (mu1 ** 2 + mu2 ** 2 + C1)
    c12 = (2 * sigma1 * sigma2 + C2) / (sigma1 ** 2 + sigma2 ** 2 + C2)
    denom = sigma1 * sigma2 + C3
    s12 = (sigma12 + C3) / denom if denom > 0 else np.nan
    return float(l12 * c12 * s12)


def _mi(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 4 or a.std() == 0 or b.std() == 0:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mi = mutual_info_regression(a.reshape(-1, 1), b, random_state=0)
        except ValueError:
            return np.nan
    return float(mi[0])


def assign_grid_labels(
    adata1,
    adata2,
    coord_key: str,
    cell_size_px: float,
    min_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Grid the shared extent and retain cells passing both occupancy thresholds."""
    if not np.isfinite(cell_size_px) or cell_size_px <= 0 or not 0 < min_fraction <= 1:
        raise ValueError("Invalid grid size or occupancy fraction.")
    c1 = points(adata1.obsm[coord_key], 2)
    c2 = points(adata2.obsm[coord_key], 2)
    x_min = max(c1[:, 0].min(), c2[:, 0].min())
    x_max = min(c1[:, 0].max(), c2[:, 0].max())
    y_min = max(c1[:, 1].min(), c2[:, 1].min())
    y_max = min(c1[:, 1].max(), c2[:, 1].max())

    if x_min >= x_max or y_min >= y_max:
        raise ValueError(
            f"Empty intersection bounding box: "
            f"x=[{x_min:.1f},{x_max:.1f}], y=[{y_min:.1f},{y_max:.1f}]. "
            f"Are the slices actually aligned in coord_key='{coord_key}'?"
        )

    n_cols = max(1, int(np.ceil((x_max - x_min) / cell_size_px)))
    n_rows = max(1, int(np.ceil((y_max - y_min) / cell_size_px)))

    x_edges = x_min + np.arange(n_cols + 1) * cell_size_px
    y_edges = y_min + np.arange(n_rows + 1) * cell_size_px

    x_edges[-1] = max(x_edges[-1], x_max) + 1e-6
    y_edges[-1] = max(y_edges[-1], y_max) + 1e-6

    def _cell_idx(coords: np.ndarray):
        ix = np.digitize(coords[:, 0], x_edges) - 1
        iy = np.digitize(coords[:, 1], y_edges) - 1
        in_box = (ix >= 0) & (ix < n_cols) & (iy >= 0) & (iy < n_rows)
        return ix, iy, in_box

    ix1, iy1, in_box1 = _cell_idx(c1)
    ix2, iy2, in_box2 = _cell_idx(c2)

    flat1 = np.where(in_box1, iy1 * n_cols + ix1, -1)
    flat2 = np.where(in_box2, iy2 * n_cols + ix2, -1)

    n_grid = n_rows * n_cols
    counts1 = np.bincount(flat1[flat1 >= 0], minlength=n_grid)
    counts2 = np.bincount(flat2[flat2 >= 0], minlength=n_grid)

    mean1 = float(counts1.mean()) if counts1.size else 0.0
    mean2 = float(counts2.mean()) if counts2.size else 0.0
    threshold = min(mean1, mean2) * min_fraction
    overlap_mask = (counts1 >= threshold) & (counts2 >= threshold)

    flat_to_label = np.full(n_grid, -1, dtype=np.int64)
    flat_to_label[overlap_mask] = np.arange(int(overlap_mask.sum()))

    labels1 = np.where(flat1 >= 0, flat_to_label[flat1], -1)
    labels2 = np.where(flat2 >= 0, flat_to_label[flat2], -1)

    return labels1, labels2, int(overlap_mask.sum())


def prepare_expression(adata, mode="as_is", layer=None):
    """Normalize over the full gene panel before subsetting. Simulation uses total_log1p."""
    if layer is None and mode == "as_is":
        return adata
    a = adata.copy()
    x = a.X if layer is None else a.layers[layer]
    if mode == "as_is":
        a.X = x
        return a
    if mode not in ("log1p", "total_log1p"):
        raise ValueError("Choose as_is, log1p or total_log1p.")
    x = sp.csr_matrix(x, dtype=float, copy=True)
    if not np.isfinite(x.data).all() or (x.data < 0).any():
        raise ValueError("Expected finite nonnegative expression.")
    if mode == "total_log1p":
        totals = np.asarray(x.sum(axis=1)).ravel()
        factors = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        x = (sp.diags(factors) @ x).tocsr()
    np.log1p(x.data, out=x.data)
    a.X = x
    return a


def compute_grid_similarity(slice1, slice2, *, coord_key, grid_size=None, tech1=None,
                            tech2=None, gene_list=None, min_fraction=0.5, min_grids_nz=0):
    """Use prepared AnnData.X matrices with unique gene names in common spatial units."""
    if not slice1.var_names.is_unique or not slice2.var_names.is_unique:
        raise ValueError("Gene names must be unique.")
    if slice1.n_obs > slice2.n_obs:
        slice1, slice2 = slice2, slice1
        tech1, tech2 = tech2, tech1
    key = _pair_key(tech1, tech2) if tech1 and tech2 else None
    if grid_size is None and key not in GRID_SIZE_PX:
        raise ValueError("Supply grid_size or two known technology names.")
    cell_size_px = float(grid_size if grid_size is not None else GRID_SIZE_PX[key])
    if not np.isfinite(cell_size_px) or cell_size_px <= 0:
        raise ValueError("Grid size must be positive.")
    labels1, labels2, n_grids = assign_grid_labels(
        slice1, slice2,
        coord_key=coord_key,
        cell_size_px=cell_size_px,
        min_fraction=min_fraction,
    )

    if n_grids < 5:
        warnings.warn(
            f"Only {n_grids} overlapping grid cells - metrics will be noisy. "
            f"Consider a smaller cell_size_px (currently {cell_size_px})."
        )

    cols = [
        "n_grids_all", "n_grids_nz",
        "pcc_all", "cos_sim_all", "ssim_all", "mi_all",
        "pcc_nz",  "cos_sim_nz",  "ssim_nz",  "mi_nz",
    ]
    if n_grids < 2:
        empty = pd.DataFrame(columns=cols)
        empty.attrs["cell_size_px"] = cell_size_px
        empty.attrs["n_grids_total"] = n_grids
        empty.attrs["tech_pair"] = key
        empty.attrs["canonical_order"] = (tech1, tech2)
        return empty

    if gene_list is None:
        gene_list = sorted(set(slice1.var_names) & set(slice2.var_names))
    else:
        missing = [g for g in gene_list
                   if g not in slice1.var_names or g not in slice2.var_names]
        if missing:
            warnings.warn(f"{len(missing)} genes absent from one or both slices; skipping.")
            missing_set = set(missing)
            gene_list = [g for g in gene_list if g not in missing_set]

    var1_idx = {g: i for i, g in enumerate(slice1.var_names)}
    var2_idx = {g: i for i, g in enumerate(slice2.var_names)}

    if not len(gene_list):
        raise ValueError("No shared genes.")
    rows = []
    for gene in gene_list:
        e1 = _dense_column(slice1.X, var1_idx[gene])
        e2 = _dense_column(slice2.X, var2_idx[gene])

        m1 = _grid_means(e1, labels1, n_grids)
        m2 = _grid_means(e2, labels2, n_grids)

        nz = (m1 > 0) & (m2 > 0)
        m1_nz, m2_nz = m1[nz], m2[nz]

        rows.append({
            "gene": gene,
            "n_grids_all": n_grids,
            "n_grids_nz": int(nz.sum()),
            "pcc_all":     _pcc(m1, m2),
            "cos_sim_all": _cos_sim(m1, m2),
            "ssim_all":    _ssim(m1, m2),
            "mi_all":      _mi(m1, m2),
            "pcc_nz":      _pcc(m1_nz, m2_nz),
            "cos_sim_nz":  _cos_sim(m1_nz, m2_nz),
            "ssim_nz":     _ssim(m1_nz, m2_nz),
            "mi_nz":       _mi(m1_nz, m2_nz),
        })

    df = pd.DataFrame(rows).set_index("gene")
    df.attrs["cell_size_px"] = cell_size_px
    df.attrs["n_grids_total"] = n_grids
    df.attrs["tech_pair"] = key
    df.attrs["canonical_order"] = (tech1, tech2)
    return df.loc[df.n_grids_nz >= min_grids_nz]


def compute_stack_similarity(adatas, *, coord_key, tech=None, grid_size=None,
                             gene_list=None, min_fraction=0.5, min_grids_nz=50):
    """Average consecutive scores per gene. Mask sparse pairs only for nonzero scores."""
    if len(adatas) < 2:
        raise ValueError("Provide at least two ordered sections.")
    techs = [tech] * len(adatas) if tech is None or isinstance(tech, str) else list(tech)
    if len(techs) != len(adatas):
        raise ValueError("Supply one technology per section.")
    shared = set.intersection(*(set(a.var_names) for a in adatas))
    genes = sorted(shared) if gene_list is None else [g for g in gene_list if g in shared]
    frames = []
    for i, (a, b) in enumerate(zip(adatas, adatas[1:])):
        score = compute_grid_similarity(a, b, tech1=techs[i], tech2=techs[i+1],
                                        coord_key=coord_key, gene_list=genes,
                                        grid_size=grid_size, min_fraction=min_fraction)
        score = score.reindex(genes).astype(float)
        score.loc[score.n_grids_nz < min_grids_nz, score.columns.str.endswith("_nz")] = np.nan
        frames.append(score)
    grouped = pd.concat(frames).groupby(level=0, sort=False)
    result = grouped.mean()
    result["n_pairs_total"] = len(frames)
    result["n_contributing_pairs"] = grouped.pcc_nz.count()
    return result.rename_axis("gene")
