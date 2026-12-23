#!/usr/bin/env python

from __future__ import annotations

import numpy as np
import pandas as pd
import ot


def kl_divergence_backend(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Returns pairwise KL divergence (over all pairs of samples) of two matrices X and Y."""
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
    """R-free adaptation of SPIRAL's CoordAlignment."""

    def __init__(
        self,
        input_file,
        output_dirs,
        ub,
        flags,
        clust_cate,
        R_dirs=None,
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

    def inputs(
        self,
        meta_file,
        coord_file,
        embed_file,
        cluster_file,
        ub,
        znoise_dim=4,
    ):
        """Load embedding, meta, coords, and cluster annotations."""
        embed = pd.read_csv(embed_file, header=0, index_col=0)
        embed = embed.iloc[:, znoise_dim:]

        meta = pd.read_csv(meta_file[0], header=0, index_col=0)
        for i in np.arange(1, len(meta_file)):
            meta = pd.concat(
                (meta, pd.read_csv(meta_file[i], header=0, index_col=0))
            )

        clusters = pd.read_csv(cluster_file, header=0, index_col=0)

        Coord = pd.read_csv(coord_file[0], header=0, index_col=0)
        for i in np.arange(1, len(coord_file)):
            Coord = pd.concat(
                (Coord, pd.read_csv(coord_file[i], header=0, index_col=0))
            )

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

    def AlignClust(self, embed, Coord, ub):
        """
        Choose reference batch (max # of clusters) and write
        per-cluster embed/coord CSVs for each shared cluster pair.
        """
        cc = [[] for _ in np.arange(len(ub))]
        maxc = 0
        ref_id = None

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

        for i in np.arange(len(ub)):
            cc[i] = np.intersect1d(
                c1,
                np.unique(
                    Coord.loc[Coord.loc[:, "batch"] == ub[i], "clusters"].values
                ),
            )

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

        Coord.iloc[:, 2:].to_csv(
            self.output_dirs + "gtt_clusters" + self.flags + ".csv"
        )

        return cc, ref_id

    def gwd(self, M, C1, C2, p, q, G_init=None):
        """
        Compute GW-like coupling using POT's fused_gromov_wasserstein.

        This replaces the old ot.gromov.cg call, which is no longer
        available in recent POT versions.
        """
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

                a = np.float64(nx.from_numpy(coord1.values[:, :2]))
                b = np.float64(nx.from_numpy(coord2.values[:, :2]))
                D1 = ot.dist(a, a, metric="euclidean")
                D2 = ot.dist(b, b, metric="euclidean")

                if self.norm:
                    D1 = D1 / nx.min(D1[D1 > 0])
                    D2 = D2 / nx.min(D2[D2 > 0])

                X1, X2 = nx.from_numpy(embed1.values), nx.from_numpy(embed2.values)
                if self.dissimilarity in ("euclidean", "euc"):
                    M = ot.dist(X1, X2)
                else:
                    s1 = X1 + 1e-2
                    s2 = X2 + 1e-2
                    M = kl_divergence_backend(s1, s2)
                    M = nx.from_numpy(M)

                d1 = nx.ones((embed1.shape[0],)) / embed1.shape[0]
                d2 = nx.ones((embed2.shape[0],)) / embed2.shape[0]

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

                pi = pi.loc[coord1_.index, coord2_.index]

                new_coord2 = coord2_.copy()
                for i in np.arange(coord2_.shape[0]):
                    if types == "weighted_mean":
                        weights = np.array(pi.iloc[:, i], dtype=float).reshape(
                            1, pi.shape[0]
                        )
                        if weights.sum() == 0:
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

__all__ = ["kl_divergence_backend", "CoordAlignment"]
