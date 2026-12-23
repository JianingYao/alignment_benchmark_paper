#!/usr/bin/env python

import os
import argparse
from itertools import combinations
import json

import numpy as np
import pandas as pd
from tqdm import tqdm
import scanpy as sc
import anndata
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score
from gpsa import VariationalGPSA, rbf_kernel


def process_slice_use_existing_hvgs(adata: anndata.AnnData) -> anndata.AnnData:
    return adata


def select_smooth_genes_knn_r2(
    adata_ref: anndata.AnnData,
    candidate_genes: np.ndarray,
    n_genes_keep: int = 200,
    r2_threshold: float = 0.1,
    n_neighbors: int = 2,
) -> np.ndarray:
    """
    Among candidate_genes in adata_ref, compute KNN self-prediction R^2
    and keep the top n_genes_keep genes above r2_threshold.
    """
    ad = adata_ref[:, candidate_genes].copy()

    X = ad.obsm["spatial"]
    Y = np.asarray(ad.X.todense())

    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X)
    distances, indices = nbrs.kneighbors(X)

    preds = Y[indices[:, 1]]
    r2_vals = r2_score(Y, preds, multioutput="raw_values")

    idx_keep = np.where(r2_vals > r2_threshold)[0]
    if len(idx_keep) == 0:
        raise ValueError(
            "No genes passed the R^2 threshold; lower r2_threshold or check preprocessing."
        )

    gene_names = ad.var_names.to_numpy()
    gene_sel = gene_names[idx_keep]
    r2_sel = r2_vals[idx_keep]

    order = np.argsort(-r2_sel)
    gene_ordered = gene_sel[order]

    if n_genes_keep < len(gene_ordered):
        gene_ordered = gene_ordered[:n_genes_keep]

    return gene_ordered


def scale_spatial_coords(X: np.ndarray, max_val: float = 10.0) -> np.ndarray:
    X = X - X.min(0)
    X = X / X.max(0)
    return X * max_val


def build_pairwise_tensors(
    adata1: anndata.AnnData,
    adata2: anndata.AnnData,
    gene_names: np.ndarray,
    coords_key: str = "spatial",
    max_coord: float = 10.0,
    standardize: bool = True,
):
    """
    Restrict both slices to gene_names, build X, Y, and n_samples_list.
    """
    ad1 = adata1[:, gene_names].copy()
    ad2 = adata2[:, gene_names].copy()

    X1 = ad1.obsm[coords_key]
    X2 = ad2.obsm[coords_key]

    X1 = scale_spatial_coords(X1, max_val=max_coord)
    X2 = scale_spatial_coords(X2, max_val=max_coord)

    Y1 = np.asarray(ad1.X.todense())
    Y2 = np.asarray(ad2.X.todense())

    if standardize:
        Y1 = (Y1 - Y1.mean(0)) / (Y1.std(0) + 1e-8)
        Y2 = (Y2 - Y2.mean(0)) / (Y2.std(0) + 1e-8)

    X = np.vstack([X1, X2])
    Y = np.vstack([Y1, Y2])

    n_samples_list = [ad1.n_obs, ad2.n_obs]
    return X, Y, n_samples_list


def gpsa_align_pair(
    adata1: anndata.AnnData,
    adata2: anndata.AnnData,
    coords_key: str = "spatial",
    n_genes_keep: int = 10,
    r2_threshold: float = 0.0,
    m_G: int = 200,
    m_X_per_view: int = 200,
    n_epochs: int = 2000,
    print_every: int = 100,
    fixed_view_idx: int = 0,
    mean_function: str = "zero",
    device: str = "cpu",
):
    """
    Pairwise GPSA alignment between two slices (AnnData objects).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    s1 = process_slice_use_existing_hvgs(adata1)
    s2 = process_slice_use_existing_hvgs(adata2)

    shared_genes = s1.var_names.intersection(s2.var_names)
    if len(shared_genes) == 0:
        raise ValueError("No shared genes between slices after HVG subsetting.")
    s1 = s1[:, shared_genes].copy()
    s2 = s2[:, shared_genes].copy()

    candidate_genes = s1.var_names.to_numpy()
    genes_used = select_smooth_genes_knn_r2(
        s1,
        candidate_genes,
        n_genes_keep=n_genes_keep,
        r2_threshold=r2_threshold,
        n_neighbors=2,
    )

    X, Y, n_samples_list = build_pairwise_tensors(
        s1, s2, genes_used, coords_key=coords_key, max_coord=10.0, standardize=True
    )

    x = torch.from_numpy(X).float().to(device)
    y = torch.from_numpy(Y).float().to(device)

    data_dict = {
        "expression": {
            "spatial_coords": x,
            "outputs": y,
            "n_samples_list": n_samples_list,
        }
    }

    N_LATENT_GPS = {"expression": None}
    n_spatial_dims = X.shape[1]

    model = VariationalGPSA(
        data_dict,
        n_spatial_dims=n_spatial_dims,
        m_X_per_view=m_X_per_view,
        m_G=m_G,
        data_init=True,
        minmax_init=False,
        grid_init=False,
        n_latent_gps=N_LATENT_GPS,
        mean_function=mean_function,
        kernel_func_warp=rbf_kernel,
        kernel_func_data=rbf_kernel,
        fixed_view_idx=fixed_view_idx,
    ).to(device)

    view_idx, Ns, _, _ = model.create_view_idx_dict(data_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    def train_step():
        model.train()
        G_means, G_samples, F_latent_samples, F_samples = model.forward(
            X_spatial={"expression": x}, view_idx=view_idx, Ns=Ns, S=5
        )
        loss = model.loss_fn(data_dict, F_samples)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item(), G_means

    last_G_means = None
    for it in range(n_epochs):
        loss, last_G_means = train_step()
        if (it + 1) % print_every == 0:
            print(f"[GPSA] iter {it+1}/{n_epochs}, neg-ELBO={loss:.3e}")

    G_all = last_G_means["expression"].detach().cpu().numpy()
    idx1 = view_idx["expression"][0]
    idx2 = view_idx["expression"][1]

    aligned1 = G_all[idx1, :]
    aligned2 = G_all[idx2, :]

    adata1_aligned = adata1.copy()
    adata2_aligned = adata2.copy()
    adata1_aligned.obsm["gpsa_ccs"] = aligned1
    adata2_aligned.obsm["gpsa_ccs"] = aligned2

    return adata1_aligned, adata2_aligned, model, genes_used, G_all


def run_gpsa_for_pair(
    file_path1: str,
    file_path2: str,
    donor_id: str,
    base_output_dir: str,
    coords_key: str = "spatial",
    n_genes_keep: int = 10,
    r2_threshold: float = 0.1,
    m_G: int = 100,
    m_X_per_view: int = 100,
    n_epochs: int = 2000,
    print_every: int = 100,
    device: str = "cpu",
):
    """
    Run GPSA alignment for a single pair of slices and save outputs.
    """
    name1 = os.path.basename(file_path1).replace(".h5ad", "")
    name2 = os.path.basename(file_path2).replace(".h5ad", "")

    donor_dir = os.path.join(base_output_dir, donor_id)
    os.makedirs(donor_dir, exist_ok=True)

    pair_tag = f"{name1}__{name2}"
    pair_dir = os.path.join(donor_dir, pair_tag)
    os.makedirs(pair_dir, exist_ok=True)

    print(f"Running GPSA for donor={donor_id}, pair={pair_tag}")
    print(f"  slice1: {file_path1}")
    print(f"  slice2: {file_path2}")
    print(f"  outdir: {pair_dir}")

    adata1 = sc.read_h5ad(file_path1)
    adata2 = sc.read_h5ad(file_path2)

    adata1.obsm["spatial"] = np.column_stack(
        (adata1.obs["coord_x"].values, adata1.obs["coord_y"].values)
    )
    adata2.obsm["spatial"] = np.column_stack(
        (adata2.obs["coord_x"].values, adata2.obs["coord_y"].values)
    )

    (
        adata1_aligned,
        adata2_aligned,
        model,
        genes_used,
        G_all,
    ) = gpsa_align_pair(
        adata1,
        adata2,
        coords_key=coords_key,
        n_genes_keep=n_genes_keep,
        r2_threshold=r2_threshold,
        m_G=m_G,
        m_X_per_view=m_X_per_view,
        n_epochs=n_epochs,
        print_every=print_every,
        fixed_view_idx=0,
        mean_function="zero",
        device=device,
    )

    adata1_aligned.write(os.path.join(pair_dir, f"{name1}_gpsa_aligned.h5ad"))
    adata2_aligned.write(os.path.join(pair_dir, f"{name2}_gpsa_aligned.h5ad"))

    np.save(
        os.path.join(pair_dir, f"{name1}_gpsa_coords.npy"),
        adata1_aligned.obsm["gpsa_ccs"],
    )
    np.save(
        os.path.join(pair_dir, f"{name2}_gpsa_coords.npy"),
        adata2_aligned.obsm["gpsa_ccs"],
    )

    np.save(os.path.join(pair_dir, "gpsa_G_all.npy"), G_all)

    genes_path = os.path.join(pair_dir, "gpsa_genes_used.txt")
    with open(genes_path, "w") as f:
        for g in genes_used:
            f.write(str(g) + "\n")

    meta = {
        "donor": donor_id,
        "slice1": name1,
        "slice2": name2,
        "n_genes_used": int(len(genes_used)),
        "m_G": int(m_G),
        "m_X_per_view": int(m_X_per_view),
        "n_epochs": int(n_epochs),
        "coords_key": coords_key,
        "pair_dir": pair_dir,
        "device": device,
    }
    meta_path = os.path.join(pair_dir, "gpsa_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata1", type=str, required=True)
    parser.add_argument("--adata2", type=str, required=True)
    parser.add_argument("--donor-id", type=str, required=True)
    parser.add_argument("--base-output-dir", type=str, required=True)

    parser.add_argument("--coords-key", type=str, default="spatial")
    parser.add_argument("--n-genes-keep", type=int, default=10)
    parser.add_argument("--r2-threshold", type=float, default=0.1)
    parser.add_argument("--m-G", type=int, default=100)
    parser.add_argument("--m-X-per-view", type=int, default=100)
    parser.add_argument("--n-epochs", type=int, default=2000)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    run_gpsa_for_pair(
        file_path1=args.adata1,
        file_path2=args.adata2,
        donor_id=args.donor_id,
        base_output_dir=args.base_output_dir,
        coords_key=args.coords_key,
        n_genes_keep=args.n_genes_keep,
        r2_threshold=args.r2_threshold,
        m_G=args.m_G,
        m_X_per_view=args.m_X_per_view,
        n_epochs=args.n_epochs,
        print_every=args.print_every,
        device=args.device,
    )

if __name__ == "__main__":
    main()
