#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MERFISH-friendly SPIRAL coordinate alignment utilities.

This module provides:
    - kl_divergence_backend: pairwise KL divergence helper using POT backend
    - CoordAlignment: R-free version of SPIRAL's coordinate alignment

Expected inputs for CoordAlignment
----------------------------------
input_file: [meta_file_list, coord_file_list, embed_file, cluster_file]

1. meta_file_list
   - list of CSV paths
   - each has index = cell IDs, column "batch" (can be anything; not strictly required
     if cluster_file already has batch info, but kept for compatibility).

2. coord_file_list
   - list of CSV paths
   - each has index = cell IDs, columns "x", "y".

3. embed_file
   - CSV path with index = cell IDs, columns = embedding dims (e.g., GTT_0, ...).

4. cluster_file
   - CSV path with index = cell IDs
   - columns: "clusters", "batch"
     (this is what you showed in your example:
        ,clusters,batch
        cell1,1,mouse_10_-0.04
        cell2,1,mouse_10_-0.04
        ...
      )

ub:
   - list of batch identifiers (e.g. ["mouse_10_-0.04", "mouse_10_-0.09"])
     that must match the "batch" column in cluster_file.

Result:
   - CoordAlignment.New_Coord:
       DataFrame indexed by cell IDs with columns ["x", "y", "clusters", "batch"]
       containing aligned coordinates for shared clusters, and original coordinates
       for non-shared clusters (no R/rpy2 required).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import ot


def kl_divergence_backend(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Returns pairwise KL divergence (over all pairs of samples) of two matrices X and Y.

    Uses POT backend for speed.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    Y : array-like, shape (m_samples, n_features)

    Returns
    -------
    D : np.ndarray, shape (n_samples, m_samples)
        Pairwise KL divergence matrix.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    assert X.shape[1] == Y.shape[1], "X and Y must have the same number of features."

    nx = ot.backend.get_backend(X, Y)

    X = X / nx.sum(X, axis=1, keepdims=True)
    Y = Y / nx.sum(Y, axis=1, keepdims=True)

    log_X = nx.log(X + 1e-15)
    log_Y = nx.log(Y + 1e-15)

    X_log_X = nx.einsum("ij,ij->i", X, log_X)
    X_log_X = nx.reshape(X_log_X, (1, X_log_X.shape[0]))
    D = X_log_X.T - nx.dot(X, log_Y.T)

    return nx.to_numpy(D)


class CoordAlignment:
    """
    R-free adaptation of SPIRAL's CoordAlignment.

    Workflow:
        1. Choose reference batch = batch with the largest number of clusters.
        2. For each other batch and each shared cluster:
            - compute GW coupling between the two clusters (embedding + spatial)
            - map target coordinates via barycentric projection (weighted_mean or mean).
        3. For spots not in any shared cluster, keep original coordinates.

    Parameters
    ----------
    input_file : list
        [meta_file_list, coord_file_list, embed_file, cluster_file]
        See module docstring for details.
    output_dirs : str
        Directory where intermediate files and final coordinates will be written.
    ub : list
        Batch labels (e.g., slice IDs) used in cluster_file's "batch" column.
    flags : str
        Suffix used in output file naming, e.g. "_mouse_10_-0.04_mouse_10_-0.09".
    clust_cate : str
        Name of cluster column (e.g., "louvain") – used only for output naming.
    R_dirs : str or None
        Ignored in this R-free version; kept for API compatibility.
    alpha : float, default: 0.5
        Weight between feature and spatial terms in GW.
    dissimilarity : {"euc", "euclidean", "kl"}, default "euc"
        Distance/dissimilarity on embeddings.
    norm : bool, default False
        Whether to normalize spatial distances by min positive distance.
    loss_fun : str, default "square_loss"
        GW loss function.
    nx : POT backend instance, default ot.backend.NumpyBackend()
        Backend used inside GW computations.
    numItermax : int, default 200
        Max iterations for solver.
    types : {"weighted_mean", "mean"}, default "weighted_mean"
        How to compute barycentric projection of target coordinates.
    """

    def __init__(
        self,
        input_file,
        output_dirs,
        ub,
        flags,
        clust_cate,
        R_dirs=None,  # kept for compatibility; not used
        alpha=0.5,
        dissimilarity="euc",
        norm=False,
        loss_fun="square_loss",
        nx=ot.backend.NumpyBackend(),
        numItermax=200,
        types="weighted_mean",
    ):
        super(CoordAlignment, self).__init__()

        meta_file, coord_file, embed_file, cluster_file = input_file

        self.output_dirs = output_dirs
        self.alpha = alpha
        self.numItermax = numItermax
        self.types = types
        self.norm = norm
        self.dissimilarity = dissimilarity.lower()
        self.flags = flags
        self.clust_cate = clust_cate
        self.loss_fun = loss_fun
        self.nx = nx

        self.meta, self.Coord, self.clusters, self.embed, self.ub = self.inputs(
            meta_file, coord_file, embed_file, cluster_file, ub
        )

        self.cc, self.ref_id = self.AlignClust(self.embed, self.Coord, self.ub)
        self.AlignPairs(self.Coord, self.ub, self.nx)
        self.AlignCoordShared(self.embed, self.Coord, self.cc, self.ub, self.types)
        self.AlignCoordSpecific(self.Coord, self.ub)

        # out_path = (
        #     self.output_dirs
        #     + "gtt_new_coordinate"
        #     + self.flags
        #     + "_"
        #     + self.clust_cate
        #     + ".csv"
        # )
        # self.New_Coord.to_csv(out_path)

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------
    def inputs(
        self,
        meta_file,
        coord_file,
        embed_file,
        cluster_file,
        ub,
        znoise_dim=4,
    ):
        """
        Load embedding, meta, coords, and cluster annotations.

        Assumes:
            - embed_file: CSV, index = cell IDs, columns = embedding dims
            - cluster_file: CSV, index = cell IDs, columns "clusters","batch"
            - coord_file_list: each CSV has index = cell IDs, cols "x","y"
            - meta_file_list: not strictly required for batch (we use clusters),
              but kept for compatibility.
        """
        # embedding
        embed = pd.read_csv(embed_file, header=0, index_col=0)
        # drop noise dims at front (SPIRAL structure: [z_noise | z_content])
        embed = embed.iloc[:, znoise_dim:]

        # meta (not strictly used for batch anymore, but returned)
        meta = pd.read_csv(meta_file[0], header=0, index_col=0)
        for i in np.arange(1, len(meta_file)):
            meta = pd.concat(
                (meta, pd.read_csv(meta_file[i], header=0, index_col=0))
            )

        # clusters + batch (this is the authoritative batch)
        clusters = pd.read_csv(cluster_file, header=0, index_col=0)

        # coordinates
        Coord = pd.read_csv(coord_file[0], header=0, index_col=0)
        for i in np.arange(1, len(coord_file)):
            Coord = pd.concat(
                (Coord, pd.read_csv(coord_file[i], header=0, index_col=0))
            )

        # keep only x,y; attach clusters and batch
        Coord = Coord.loc[:, ["x", "y"]]
        if "clusters" not in clusters.columns or "batch" not in clusters.columns:
            raise ValueError(
                "cluster_file must have columns 'clusters' and 'batch'. "
                f"Got columns: {list(clusters.columns)}"
            )

        missing_idx = np.setdiff1d(Coord.index, clusters.index)
        if len(missing_idx) > 0:
            raise ValueError(
                f"Some coord indices not found in cluster_file: {missing_idx[:5]} ..."
            )

        Coord.loc[:, "clusters"] = clusters.loc[Coord.index, "clusters"]
        Coord.loc[:, "batch"] = clusters.loc[Coord.index, "batch"]

        return meta, Coord, clusters, embed, ub

    # ------------------------------------------------------------------
    # Cluster alignment (choose reference batch & write intermediates)
    # ------------------------------------------------------------------
    def AlignClust(self, embed, Coord, ub):
        """
        Choose reference batch (max # of clusters) and write
        per-cluster embed/coord CSVs for each shared cluster pair.
        """
        cc = [[] for _ in np.arange(len(ub))]
        maxc = 0
        ref_id = None

        # Choose reference batch as one with the largest number of clusters
        for i in np.arange(len(ub)):
            n_clust = len(
                np.unique(Coord.loc[Coord.loc[:, "batch"] == ub[i], "clusters"].values)
            )
            if n_clust > maxc:
                ref_id = i
                maxc = n_clust

        if ref_id is None or maxc == 0:
            raise ValueError(
                "No clusters found for any batch in Coord; "
                "check that 'clusters' and 'batch' columns are correctly populated."
            )

        c1 = np.unique(
            Coord.loc[Coord.loc[:, "batch"] == ub[ref_id], "clusters"].values
        )
        if len(c1) == 0:
            raise ValueError(
                "Reference batch has no clusters; please check cluster_file."
            )

        # compute intersection of clusters between reference and each batch
        for i in np.arange(len(ub)):
            cc[i] = np.intersect1d(
                c1,
                np.unique(
                    Coord.loc[Coord.loc[:, "batch"] == ub[i], "clusters"].values
                ),
            )

        # write per-cluster embed/coord CSVs for each shared cluster between ref and others
        coord1 = Coord.loc[Coord.loc[:, "batch"] == ub[ref_id], :]
        for bb in np.setdiff1d(np.arange(len(ub)), ref_id):
            uc = cc[bb]
            coord2 = Coord.loc[Coord.loc[:, "batch"] == ub[bb], :]

            for clust in uc:
                coord1_ = coord1.loc[coord1.loc[:, "clusters"] == clust, :]
                coord2_ = coord2.loc[coord2.loc[:, "clusters"] == clust, :]

                embed1_ = embed.loc[coord1_.index, :]
                embed2_ = embed.loc[coord2_.index, :]

                embed1_.to_csv(
                    self.output_dirs
                    + "embed_"
                    + str(ub[ref_id])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv"
                )
                embed2_.to_csv(
                    self.output_dirs
                    + "embed_"
                    + str(ub[bb])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv"
                )
                coord1_.to_csv(
                    self.output_dirs
                    + "coord_"
                    + str(ub[ref_id])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv"
                )
                coord2_.to_csv(
                    self.output_dirs
                    + "coord_"
                    + str(ub[bb])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv"
                )

        # save clusters (x,y,clusters,batch) for reference
        Coord.iloc[:, 2:].to_csv(
            self.output_dirs + "gtt_clusters" + self.flags + ".csv"
        )

        return cc, ref_id

    # ------------------------------------------------------------------
    # Gromov–Wasserstein distance (modern POT API, no cg)
    # ------------------------------------------------------------------
    def gwd(self, M, C1, C2, p, q, G_init=None):
        """
        Compute GW-like coupling using POT's fused_gromov_wasserstein.

        This replaces the old ot.gromov.cg call, which is no longer
        available in recent POT versions.
        """
        # ensure everything is numpy for fused_gromov_wasserstein
        b = ot.backend.get_backend(M, C1, C2, p, q)
        M_np = b.to_numpy(M)
        C1_np = b.to_numpy(C1)
        C2_np = b.to_numpy(C2)
        p_np = b.to_numpy(p)
        q_np = b.to_numpy(q)

        G = ot.gromov.fused_gromov_wasserstein(
            M_np,
            C1_np,
            C2_np,
            p_np,
            q_np,
            loss_fun=self.loss_fun,
            alpha=self.alpha,
            G0=G_init,
            max_iter=self.numItermax,
            verbose=False,
        )
        return G

    # ------------------------------------------------------------------
    # Pair-wise alignment (per cluster, per batch)
    # ------------------------------------------------------------------
    def AlignPairs(self, clusters_df, ub, nx):
        """
        For each non-reference batch, and each shared cluster, compute GW
        coupling and store pi as CSV.
        """
        for i in np.setdiff1d(np.arange(len(ub)), self.ref_id):
            uc = np.intersect1d(
                clusters_df["clusters"][clusters_df["batch"] == ub[self.ref_id]],
                clusters_df["clusters"][clusters_df["batch"] == ub[i]],
            )

            for clust in uc:
                embed1 = pd.read_csv(
                    self.output_dirs
                    + "embed_"
                    + str(ub[self.ref_id])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv",
                    header=0,
                    index_col=0,
                )
                embed2 = pd.read_csv(
                    self.output_dirs
                    + "embed_"
                    + str(ub[i])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv",
                    header=0,
                    index_col=0,
                )
                coord1 = pd.read_csv(
                    self.output_dirs
                    + "coord_"
                    + str(ub[self.ref_id])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv",
                    header=0,
                    index_col=0,
                )
                coord2 = pd.read_csv(
                    self.output_dirs
                    + "coord_"
                    + str(ub[i])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv",
                    header=0,
                    index_col=0,
                )

                coord1 = coord1.loc[embed1.index, :]
                coord2 = coord2.loc[embed2.index, :]

                # spatial distances within each batch
                a = np.float64(nx.from_numpy(coord1.values[:, :2]))
                b = np.float64(nx.from_numpy(coord2.values[:, :2]))
                D1 = ot.dist(a, a, metric="euclidean")
                D2 = ot.dist(b, b, metric="euclidean")

                if self.norm:
                    D1 = D1 / nx.min(D1[D1 > 0])
                    D2 = D2 / nx.min(D2[D2 > 0])

                # embedding dissimilarity between batches
                X1, X2 = nx.from_numpy(embed1.values), nx.from_numpy(embed2.values)
                if self.dissimilarity in ("euclidean", "euc"):
                    M = ot.dist(X1, X2)
                else:
                    s1 = X1 + 1e-2
                    s2 = X2 + 1e-2
                    M = kl_divergence_backend(s1, s2)
                    M = nx.from_numpy(M)

                # uniform distributions over spots
                d1 = nx.ones((embed1.shape[0],)) / embed1.shape[0]
                d2 = nx.ones((embed2.shape[0],)) / embed2.shape[0]

                # initial coupling
                G0 = d1[:, None] * d2[None, :]

                res = self.gwd(M, D1, D2, d1, d2, G_init=G0)
                pi = pd.DataFrame(res, index=embed1.index, columns=embed2.index)

                pi.to_csv(
                    self.output_dirs
                    + "gwd_pi_"
                    + str(ub[self.ref_id])
                    + "_"
                    + str(ub[i])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv"
                )

    # ------------------------------------------------------------------
    # Shared-cluster coordinate mapping
    # ------------------------------------------------------------------
    def AlignCoordShared(self, embed, Coord, cc, ub, types):
        """
        Build New_Coord by aligning shared clusters from all non-reference batches.
        """
        coord1 = Coord.loc[Coord.loc[:, "batch"] == ub[self.ref_id], :]
        self.New_Coord = coord1.copy()

        for bb in np.setdiff1d(np.arange(len(ub)), self.ref_id):
            uc = cc[bb]
            coord2 = Coord.loc[Coord.loc[:, "batch"] == ub[bb], :]

            for clust in uc:
                coord1_ = coord1.loc[coord1.loc[:, "clusters"] == clust, :]
                coord2_ = coord2.loc[coord2.loc[:, "clusters"] == clust, :]

                embed1_ = embed.loc[coord1_.index, :]
                embed2_ = embed.loc[coord2_.index, :]

                pi = pd.read_csv(
                    self.output_dirs
                    + "gwd_pi_"
                    + str(ub[self.ref_id])
                    + "_"
                    + str(ub[bb])
                    + "_"
                    + str(clust)
                    + self.flags
                    + ".csv",
                    index_col=0,
                    header=0,
                )

                # ensure pi aligns with coord1_/coord2_ indices
                pi = pi.loc[coord1_.index, coord2_.index]

                new_coord2 = coord2_.copy()
                for i in np.arange(coord2_.shape[0]):
                    if types == "weighted_mean":
                        weights = np.array(pi.iloc[:, i], dtype=float).reshape(
                            1, pi.shape[0]
                        )
                        if weights.sum() == 0:
                            # fallback: mean of reference cluster
                            new_coord2.iloc[i, :2] = coord1_.iloc[:, :2].mean(axis=0)
                        else:
                            weights = weights / weights.sum()
                            ref_coords = coord1_.iloc[:, :2].values
                            new_coord2.iloc[i, :2] = np.matmul(weights, ref_coords)[0, :]
                    elif types == "mean":
                        idx = np.where(pi.iloc[:, i] != 0)[0]
                        if len(idx) == 0:
                            new_coord2.iloc[i, :2] = coord1_.iloc[:, :2].mean(axis=0)
                        else:
                            new_coord2.iloc[i, :2] = coord1_.iloc[idx, :2].mean(axis=0)
                    else:
                        raise ValueError(
                            f"Unknown types='{types}', expected 'weighted_mean' or 'mean'."
                        )

                self.New_Coord = pd.concat((self.New_Coord, new_coord2))

    # ------------------------------------------------------------------
    # Non-shared clusters: keep original coordinates
    # ------------------------------------------------------------------
    def AlignCoordSpecific(self, Coord, ub):
        """
        R-free replacement for the original Procrustes-based step.

        Strategy:
            - Ensure that any spot not in self.New_Coord yet is appended
              with its original (x,y,clusters,batch).
        """
        missing = np.setdiff1d(Coord.index, self.New_Coord.index)
        if len(missing) > 0:
            self.New_Coord = pd.concat((self.New_Coord, Coord.loc[missing, :]))
        # No R / Procrustes here; we simply keep original positions for
        # non-shared clusters.


__all__ = ["kl_divergence_backend", "CoordAlignment"]
