from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Set

import anndata as ad
import hnswlib
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# --------------------------------------------------------------------
# MNN helper functions
# --------------------------------------------------------------------
# modified from https://github.com/zhoux85/STAligner/blob/85ca4ce34072a37b949733aa55a3d3854ed89038/STAligner/mnn_utils.py
def nn_approx(
    ds1: np.ndarray,
    ds2: np.ndarray,
    names1: Sequence[str],
    names2: Sequence[str],
    knn: int = 50,
) -> Set[Tuple[str, str]]:
    """
    Approximate kNN from ds1 to ds2 using HNSW (hnswlib).

    Returns a set of pairs (name_from_ds1, name_from_ds2) for all kNN edges.
    """
    dim = ds2.shape[1]
    num_elements = ds2.shape[0]

    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=num_elements, ef_construction=100, M=16)
    index.set_ef(10)
    index.add_items(ds2)

    ind, _ = index.knn_query(ds1, k=knn)

    match: Set[Tuple[str, str]] = set()
    for a_idx, neighbors in enumerate(ind):
        for b_idx in neighbors:
            match.add((names1[a_idx], names2[b_idx]))

    return match


def nn(
    ds1: np.ndarray,
    ds2: np.ndarray,
    names1: Sequence[str],
    names2: Sequence[str],
    knn: int = 50,
    metric_p: int = 2,
) -> Set[Tuple[str, str]]:
    """
    Exact kNN from ds1 to ds2 using sklearn NearestNeighbors.

    Returns a set of pairs (name_from_ds1, name_from_ds2) for all kNN edges.
    """
    nn_model = NearestNeighbors(knn, p=metric_p)
    nn_model.fit(ds2)
    ind = nn_model.kneighbors(ds1, return_distance=False)

    match: Set[Tuple[str, str]] = set()
    for a_idx, neighbors in enumerate(ind):
        for b_idx in neighbors:
            match.add((names1[a_idx], names2[b_idx]))

    return match


def mnn(
    ds1: np.ndarray,
    ds2: np.ndarray,
    names1: Sequence[str],
    names2: Sequence[str],
    knn: int = 20,
    approx: bool = True,
) -> Set[Tuple[str, str]]:
    """
    Compute mutual nearest neighbors between two datasets.

    Returns a set of pairs (name_from_ds1, name_from_ds2) that are
    mutual kNNs in both directions.
    """
    if approx:
        match1 = nn_approx(ds1, ds2, names1, names2, knn=knn)
        match2 = nn_approx(ds2, ds1, names2, names1, knn=knn)
    else:
        match1 = nn(ds1, ds2, names1, names2, knn=knn)
        match2 = nn(ds2, ds1, names2, names1, knn=knn)

    # Mutual means (a, b) is in match1 and (b, a) is in match2
    mutual = match1 & {(b, a) for (a, b) in match2}
    return mutual


# MNN dictionary over batches
def create_dictionary_mnn(
    adata: ad.AnnData,
    use_rep: str,
    batch_name: str,
    k: int = 50,
    approx: bool = True,
    verbose: int = 1,
    iter_comb: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Dict[str, List[str]]]:
    """
    Build a dictionary of MNN pairs between batches in adata.

    Parameters
    ----------
    adata
        AnnData object containing all batches.
    use_rep
        Key in `adata.obsm` to use as coordinates (e.g., 'spatial' or 'align_spatial').
    batch_name
        Column in `adata.obs` indicating batch/slice identity.
    k
        Number of neighbors (k) to use in the MNN search.
    approx
        If True, use HNSW-based approximate kNN (faster). If False, use exact kNN.
    verbose
        Verbosity level.
    iter_comb
        Optional list of (i, j) index pairs over batches to compute MNNs for.
        If None, all combinations are used.

    Returns
    -------
    mnns : dict
        Nested dict mapping:
        { "batch_i_batch_j": { cell_id_in_any_batch: [neighbor_cell_ids] } }
    """
    cell_names = adata.obs_names
    batch_series = adata.obs[batch_name]
    batch_values = batch_series.unique()

    datasets_cells: List[np.ndarray] = []
    for b in batch_values:
        datasets_cells.append(cell_names[batch_series == b])

    batch_names_df = pd.DataFrame(np.array(batch_values), columns=["batch"])
    mnns: Dict[str, Dict[str, List[str]]] = {}

    if iter_comb is None:
        iter_comb = list(itertools.combinations(range(len(datasets_cells)), 2))

    for comb in iter_comb:
        i, j = comb
        batch_i = batch_names_df.loc[i, "batch"]
        batch_j = batch_names_df.loc[j, "batch"]

        key_name = f"{batch_i}_{batch_j}"
        mnns[key_name] = {}
        if verbose > 0:
            print(f"Processing datasets ({i}, {j}) -> {batch_i}, {batch_j}")

        cells_i = list(datasets_cells[i])
        cells_j = list(datasets_cells[j])

        ds1 = adata[cells_j].obsm[use_rep]
        ds2 = adata[cells_i].obsm[use_rep]
        names1 = cells_j
        names2 = cells_i

        match = mnn(ds1, ds2, names1, names2, knn=k, approx=approx)

        # Build an undirected graph over all matched cell IDs
        G = nx.Graph()
        G.add_edges_from(match)

        node_names = np.array(G.nodes)
        adj = nx.adjacency_matrix(G)
        neighbor_indices = np.split(adj.indices, adj.indptr[1:-1])

        for idx, node in enumerate(node_names):
            neighbors = [node_names[n] for n in neighbor_indices[idx]]
            mnns[key_name][node] = neighbors

    return mnns

# --------------------------------------------------------------------
# Coordinate-based accuracy metric
# --------------------------------------------------------------------
# modified from https://github.com/YangLabHKUST/SRT_alignment_and_integration/blob/28a15c7a73a82a2f9a2efa917d8ca73096846cf1/codes_github/utils.py
def ratio_and_accuracy(
    adata1: ad.AnnData,
    adata2: ad.AnnData,
    slice1_name: str,
    slice2_name: str,
    k: int = 1,
    use_rep: str = "align_spatial",
    cluster_label: str = "annotation",
    ratio: float = 0.8,
    kmax: int = 200,
    step_k: int = 5,
) -> Tuple[float, float, str, str]:
    """
    Compute coordinate-based MNN accuracy between two aligned slices.

    Accuracy is defined as the proportion of MNN *pairs* whose cluster_label
    matches between the reference and target slice. The number of neighbors
    k is increased until at least `ratio` of reference spots participate
    in at least one MNN pair, or k exceeds kmax.

    Parameters
    ----------
    adata1
        First slice AnnData with aligned coordinates in `obsm[use_rep]`.
    adata2
        Second slice AnnData with aligned coordinates in `obsm[use_rep]`.
    slice1_name
        Name used to label the first slice in the concatenated AnnData
        (e.g., "151508").
    slice2_name
        Name used to label the second slice in the concatenated AnnData
        (e.g., "151507").
    k
        Initial k for MNN search.
    use_rep
        Key in `obsm` for coordinates (e.g., 'align_spatial').
    cluster_label
        Column in `.obs` containing the cell type / layer labels.
    ratio
        Minimum coverage threshold: proportion of reference spots that must
        be found as MNN spots (e.g., 0.8, 0.7, 0.5).
    kmax
        Maximum k to try.

    Returns
    -------
    coverage : float
        Final proportion of reference spots with at least one MNN match.
    accuracy : float
        Proportion of MNN pairs whose labels match between reference and target.
    slice_ref_name : str
        Name of the reference slice.
    slice_target_name : str
        Name of the target slice.
    """

    if adata1.shape[0] <= adata2.shape[0]:
        adata_ref = adata1
        adata_target = adata2
        slice_ref_name = slice1_name
        slice_target_name = slice2_name
    else:
        adata_ref = adata2
        adata_target = adata1
        slice_ref_name = slice2_name
        slice_target_name = slice1_name

    adata_target = adata_target.copy()
    adata_ref = adata_ref.copy()

    adata_target.obs_names = [
        f"{slice_target_name}_{x}" for x in adata_target.obs_names
    ]
    adata_ref.obs_names = [
        f"{slice_ref_name}_{x}" for x in adata_ref.obs_names
    ]

    ref_index = {name: idx for idx, name in enumerate(adata_ref.obs_names)}
    tgt_index = {name: idx for idx, name in enumerate(adata_target.obs_names)}

    ref_amount = len(ref_index)
    if ref_amount == 0:
        raise ValueError("adata_ref has no spots.")

    coverage = 0.0
    final_accuracy = 0.0

    while coverage < ratio and k <= kmax:
        batch_pair = ad.concat(
            [adata_target, adata_ref],
            label="batch_name",
            keys=[slice_target_name, slice_ref_name],
            join="outer",
        )

        mnn_dict = create_dictionary_mnn(
            batch_pair,
            use_rep=use_rep,
            batch_name="batch_name",
            k=k,
            approx=True,
            verbose=0,
            iter_comb=None,
        )

        # For two slices, there's only one key in mnn_dict
        mnn_key = list(mnn_dict.keys())[0]
        pairs_dict = mnn_dict[mnn_key]

        ref_spots = 0
        all_pairs = 0
        correct_pairs = 0

        for anchor, neighbors in pairs_dict.items():
            # Only evaluate anchors that belong to the reference slice
            if anchor not in ref_index:
                continue

            ref_spots += 1
            pos_ref = ref_index[anchor]
            ref_label = adata_ref.obs[cluster_label].iloc[pos_ref]

            for nb in neighbors:
                # Neighbor should belong to target slice
                if nb not in tgt_index:
                    continue
                pos_tgt = tgt_index[nb]
                tgt_label = adata_target.obs[cluster_label].iloc[pos_tgt]

                all_pairs += 1
                if ref_label == tgt_label:
                    correct_pairs += 1

        if ref_spots == 0 or all_pairs == 0:
            coverage = 0.0
            final_accuracy = 0.0
        else:
            coverage = round(ref_spots / ref_amount, 4)
            final_accuracy = round(correct_pairs / all_pairs, 4)

        if coverage < ratio:
            if k + step_k <= kmax:
                k += step_k
            else:
                break

    print(f"Final k neighbors used: {k}")
    return coverage, final_accuracy, slice_ref_name, slice_target_name

