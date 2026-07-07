"""
feature_similarity
==================

Grid-based per-gene similarity metrics for evaluating spatial transcriptomics
alignment quality.

Usage
-----
    from feature_similarity import compute_grid_similarity

    result = compute_grid_similarity(
        slice1_adata, slice2_adata,
        tech1="visium_hd", tech2="xenium",
        coord_key="spatial",
    )

`result` is a DataFrame indexed by gene with four metrics (Pearson correlation,
cosine similarity, 1-D SSIM, mutual information), each computed in two variants:

* `_all`: over all grids passing the density threshold.
* `_nz` : over grids where the grid-mean expression is > 0 in both slices.

The function is slice-order invariant: internally the slice with fewer
observations is forced to be slice1, so callers can pass arguments in any
order and get identical output.

Assumptions
-----------
* `adata.obsm[coord_key]` holds coordinates in a common unit across both
  slices. The default grid sizes in `GRID_SIZE_PX` are in the same unit,
  assumed to be H&E full-resolution pixels (~0.3 um/pixel).
* Both slices have already been aligned - this function evaluates alignment
  quality, it does not produce alignments.

Validated technology pairs
--------------------------
* (visium_hd, xenium): cell_size_px = 300 (~100 um). Tested on P2 colon.

Other pairs have default grid sizes in the lookup table but have NOT been
empirically validated. Tune per pair by inspecting
`result.attrs['n_grids_total']` before trusting results.

Adapted from https://github.com/Yunzhi-Yan/SABench/blob/main/FeatureSimilarity/GeneBased.ipynb

"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr
from sklearn.feature_selection import mutual_info_regression


# Grid cell edge length in coordinate units (pixels for H&E at ~0.3 um/pixel).
# Keyed by sorted technology-pair tuple.
GRID_SIZE_PX = {
    ("visium", "visium"):       500,    # was 900
    ("visium", "visium_hd"):    500,    # was 900
    ("visium", "xenium"):       500,    # was 900
    ("visium_hd", "visium_hd"): 300,
    ("visium_hd", "xenium"):    300,
    ("xenium", "xenium"):       250,
    ("merfish", "merfish"):     250,
    # sim data - same tech
    ("bins", "bins"):                               100,
    ("cell_obs_sectioned", "cell_obs_sectioned"):   300,
    ("spots", "spots"):                             200,
    # sim data - cross tech
    ("bins", "cell_obs_sectioned"):                 300,
    ("bins", "spots"):                              200,
    ("cell_obs_sectioned", "spots"):                300,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def assign_grid_labels(
    adata1,
    adata2,
    coord_key: str,
    cell_size_px: float,
    min_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Partition the intersection bounding box of two slices' coordinates into a
    regular grid of edge length `cell_size_px`, and label each spot with an
    integer grid id.

    A grid cell is "overlapping" iff *both* slices have at least
    `min_fraction * min(mean_occupancy_1, mean_occupancy_2)` points in it.
    Spots in overlapping cells receive a non-negative integer label; all
    others (non-overlapping cells, or outside the intersection bbox) get -1.

    Labels are shared across slices: label k in slice1 and label k in slice2
    refer to the same physical grid cell. Labels are renumbered 0..n_grids-1
    in row-major order over overlapping cells only (no gaps).

    Returns
    -------
    labels1 : (n_obs_1,) int array   -1 for non-overlap / outside
    labels2 : (n_obs_2,) int array
    n_grids : int                    number of overlapping grid cells
    """
    c1 = np.asarray(adata1.obsm[coord_key], dtype=np.float64)
    c2 = np.asarray(adata2.obsm[coord_key], dtype=np.float64)

    # Intersection bounding box (symmetric in slice order).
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

    # compute the amount of grids to have on the x and y axis 
    n_cols = max(1, int(np.ceil((x_max - x_min) / cell_size_px)))
    n_rows = max(1, int(np.ceil((y_max - y_min) / cell_size_px)))

    # Grid edges in x and y. Length n_cols+1 and n_rows+1, respectively.
    x_edges = x_min + np.arange(n_cols + 1) * cell_size_px
    y_edges = y_min + np.arange(n_rows + 1) * cell_size_px

    # Bin edges. The final edge is nudged just past x_max/y_max so points on
    # the boundary stay inside the last cell
    x_edges[-1] = max(x_edges[-1], x_max) + 1e-6
    y_edges[-1] = max(y_edges[-1], y_max) + 1e-6

    def _cell_idx(coords: np.ndarray):
        # np.digitize returns 1..n for values in the first..last bin; subtract 1.
        ix = np.digitize(coords[:, 0], x_edges) - 1
        iy = np.digitize(coords[:, 1], y_edges) - 1
        in_box = (ix >= 0) & (ix < n_cols) & (iy >= 0) & (iy < n_rows)
        return ix, iy, in_box

    # assings each spot/cell/bin to a grid cell, and identifies which spots are outside the intersection bbox
    # ix1, iy1, in_box1 are the column index, row index, and boolean mask for whether each spot in slice 1 is inside the intersection bbox
    ix1, iy1, in_box1 = _cell_idx(c1)
    ix2, iy2, in_box2 = _cell_idx(c2)

    # Flat cell index per spot, -1 if outside the intersection bbox. --> (0,1) --> 1 
    # converts the 2D grid cell indices (ix, iy) into a single flat index for easier counting. 
    # The flat index is computed as iy * n_cols + ix, which gives a unique index for each cell in row-major order. 
    # Spots outside the intersection bbox are assigned -1.
    flat1 = np.where(in_box1, iy1 * n_cols + ix1, -1)
    flat2 = np.where(in_box2, iy2 * n_cols + ix2, -1)

    # Occupancy per grid cell (how many cells or spots fall in each grid)
    n_grid = n_rows * n_cols 
    counts1 = np.bincount(flat1[flat1 >= 0], minlength=n_grid)
    counts2 = np.bincount(flat2[flat2 >= 0], minlength=n_grid)

    # Symmetric threshold: half the smaller of the two mean occupancies.
    mean1 = float(counts1.mean()) if counts1.size else 0.0
    mean2 = float(counts2.mean()) if counts2.size else 0.0
    threshold = min(mean1, mean2) * min_fraction
    overlap_mask = (counts1 >= threshold) & (counts2 >= threshold)

    # Renumber overlapping cells 0..n_grids-1; others -> -1.
    flat_to_label = np.full(n_grid, -1, dtype=np.int64)
    flat_to_label[overlap_mask] = np.arange(int(overlap_mask.sum()))

    labels1 = np.where(flat1 >= 0, flat_to_label[flat1], -1)
    labels2 = np.where(flat2 >= 0, flat_to_label[flat2], -1)

    return labels1, labels2, int(overlap_mask.sum())


def compute_grid_similarity(
    slice1,
    slice2,
    tech1: str,
    tech2: str,
    coord_key: str = "spatial",
    gene_list: Optional[Sequence[str]] = None,
    grid_size_table: Optional[dict] = None,
    min_fraction: float = 0.5,
) -> pd.DataFrame:
    """
    Compute per-gene grid-based similarity metrics between two aligned slices.

    Slice order is canonicalized internally: the slice with fewer observations
    (n_obs) is forced to be slice1. Callers can pass arguments in any order
    and get identical output.

    Four metrics are computed per gene, each in two variants:

    * `_all`: over all grid cells passing the density threshold.
    * `_nz` : over grids where the grid-mean is > 0 in both slices
              (use n_grids_nz as a sample-size sanity check).

    Parameters
    ----------
    slice1, slice2 : AnnData
        Aligned slices with coordinates in `obsm[coord_key]`.
    tech1, tech2 : {'visium', 'visium_hd', 'xenium'}
        Technology for each slice; order does not matter.
    coord_key : str
        Key in `obsm` for the spatial coordinates. Same key for both slices.
    gene_list : sequence of str, optional
        Genes to score. Default: intersection of var_names.
    grid_size_table : dict, optional
        Override for `GRID_SIZE_PX`. Same key format: sorted-tuple of techs.
    min_fraction : float, default 0.5
        Occupancy-threshold multiplier. A grid passes iff both slices have
        `>= min_fraction * min(mean_occupancy_1, mean_occupancy_2)` points.

    Returns
    -------
    pandas.DataFrame
        One row per gene. Columns:
            n_grids_all, n_grids_nz,
            pcc_all, cos_sim_all, ssim_all, mi_all,
            pcc_nz,  cos_sim_nz,  ssim_nz,  mi_nz
        `.attrs` contains: cell_size_px, n_grids_total, tech_pair,
        canonical_order.

    Example
    -------
    >>> from feature_similarity import compute_grid_similarity
    >>> import scanpy as sc
    >>> hd = sc.read_h5ad('.../Visium_HD_aligned.h5ad')
    >>> xe = sc.read_h5ad('.../Xenium_aligned.h5ad')
    >>> result = compute_grid_similarity(
    ...     hd, xe, tech1='visium_hd', tech2='xenium',
    ...     coord_key='spatial',
    ... )
    >>> # Filter sparse genes before aggregating
    >>> result[result.n_grids_nz >= 100][['pcc_nz', 'ssim_nz']].describe()
    """
    # Canonicalize order: sparser slice always goes first.
    if slice1.n_obs > slice2.n_obs:
        slice1, slice2 = slice2, slice1
        tech1, tech2 = tech2, tech1

    table = grid_size_table if grid_size_table is not None else GRID_SIZE_PX
    key = _pair_key(tech1, tech2)
    if key not in table:
        raise KeyError(
            f"No grid size registered for pair {key}. "
            f"Add it to GRID_SIZE_PX or pass a grid_size_table argument."
        )
    cell_size_px = float(table[key])

    # Sanity check: coord range should be much larger than the grid size.
    coord_range = max(
    np.ptp(np.asarray(slice1.obsm[coord_key])[:, 0]),
    np.ptp(np.asarray(slice2.obsm[coord_key])[:, 0]),)
    
    if coord_range < cell_size_px * 2:
        warnings.warn(
            f"Coordinate range ({coord_range:.2f}) is smaller than 2x the grid "
            f"size ({cell_size_px}). Are coordinates in the expected unit "
            f"(pixels)? The grid will have fewer than ~4 cells total."
        )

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

    # Resolve gene list.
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
    return df

def compute_stack_similarity(
    adatas: list,
    tech,                          # str or list[str], one per slice
    coord_key: str = "spatial",
    gene_list=None,
    grid_size_table=None,
    min_fraction: float = 0.5,
    min_grids_nz: int = 50,
) -> pd.DataFrame:
    """
    Compute per-gene grid-based similarity metrics averaged across all
    consecutive slice pairs in a stack.

    Parameters
    ----------
    adatas : list of AnnData
        Ordered slices. Consecutive pairs (i, i+1) are evaluated.
    tech : str or list of str
        Technology per slice. If str, applied to all slices.
    coord_key : str
        Key in obsm for spatial coordinates.
    gene_list : sequence of str, optional
        Genes to score. Default: intersection across all slices.
    min_grids_nz : int, default 50
        Minimum n_grids_nz for a pair to contribute to a gene's _nz average.
        Pairs below this threshold are masked to NaN for that gene.

    Returns
    -------
    pd.DataFrame
        Same schema as compute_grid_similarity, plus:
            n_pairs_total        : int   total consecutive pairs
            n_contributing_pairs : int   pairs contributing to each gene's _nz average
                                         (pairs where n_grids_nz >= min_grids_nz)
    """
    n_slices = len(adatas)
    if n_slices < 2:
        raise ValueError("Need at least 2 slices.")

    # Normalize tech to a list
    if isinstance(tech, str):
        techs = [tech] * n_slices
    else:
        if len(tech) != n_slices:
            raise ValueError(f"len(tech)={len(tech)} must equal len(adatas)={n_slices}.")
        techs = list(tech)

    n_pairs = n_slices - 1

    # Resolve gene list once: intersection across all slices
    if gene_list is None:
        gene_set = set(adatas[0].var_names)
        for a in adatas[1:]:
            gene_set &= set(a.var_names)
        gene_list = sorted(gene_set)

    # Collect per-pair DataFrames
    pair_dfs = []
    for i in range(n_pairs):
        df = compute_grid_similarity(
            adatas[i], adatas[i + 1],
            tech1=techs[i], tech2=techs[i + 1],
            coord_key=coord_key,
            gene_list=gene_list,
            grid_size_table=grid_size_table,
            min_fraction=min_fraction,
        )
        pair_dfs.append(df)

    # Metric columns to average
    all_cols = ["pcc_all", "cos_sim_all", "ssim_all", "mi_all"]
    nz_cols  = ["pcc_nz",  "cos_sim_nz",  "ssim_nz",  "mi_nz"]

    # Stack into 3D arrays: shape (n_pairs, n_genes)
    def _stack(col):
        return np.vstack([df[col].values for df in pair_dfs])  # (n_pairs, n_genes)

    # _all: straight nanmean across pairs
    all_arrays = {c: _stack(c) for c in all_cols}

    # _nz: mask pairs where n_grids_nz < min_grids_nz, then nanmean
    nz_grids = _stack("n_grids_nz")                          # (n_pairs, n_genes)
    nz_mask  = nz_grids < min_grids_nz                       # True = unreliable

    nz_arrays = {}
    for c in nz_cols:
        arr = _stack(c).copy()
        arr[nz_mask] = np.nan
        nz_arrays[c] = arr

    n_pairs_nz = (~nz_mask & ~np.isnan(_stack(nz_cols[0]))).sum(axis=0)  # (n_genes,)

    rows = {}
    for c in all_cols:
        rows[c] = np.nanmean(all_arrays[c], axis=0)
    for c in nz_cols:
        rows[c] = np.nanmean(nz_arrays[c], axis=0)

    # n_grids_all/nz: average across pairs (informational)
    rows["n_grids_all"] = np.nanmean(_stack("n_grids_all"), axis=0)

    # mask non-contributing pairs before averaging n_grids_nz
    nz_grids_masked = nz_grids.copy().astype(float)
    nz_grids_masked[nz_mask] = np.nan

    rows["n_grids_nz"] = np.nanmean(nz_grids_masked, axis=0)

    result = pd.DataFrame(rows, index=gene_list)
    result["n_pairs_total"]          = n_pairs
    result["n_contributing_pairs"]   = n_pairs_nz.astype(int)  # renamed from n_pairs_nz
    result.index.name = "gene"

    return result