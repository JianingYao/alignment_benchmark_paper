#!/usr/bin/env python3
import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Tuple

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from gpsa import VariationalGPSA, rbf_kernel


def _sort_key(x):
    try:
        return float(x)
    except Exception:
        return str(x)


def sanitize_name(x: str) -> str:
    x = str(x)
    x = re.sub(r"[^A-Za-z0-9._-]+", "_", x)
    return x.strip("_") or "slice"


def load_slices(adata_path: str, spatial_key: str):
    adata = sc.read_h5ad(adata_path)

    if "slice_id" not in adata.obs:
        raise KeyError("adata.obs must contain 'slice_id'.")
    if spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm must contain '{spatial_key}'.")

    slice_ids = list(adata.obs["slice_id"].unique())
    slice_ids = sorted(slice_ids, key=_sort_key)
    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_ids]
    return adata, slice_ids, slices


def enumerate_pairs(n_total: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(n_total) for j in range(i + 1, n_total)]


def build_multislice_tensors_allgenes(
    slices: List[ad.AnnData],
    gene_names: np.ndarray,
    max_coord: float = 10.0,
    standardize: bool = True,
    coords_key: str = "spatial",
    use_float64: bool = False,
):
    """
    Restrict each slice to gene_names and stack into X, Y plus n_samples_list.
    Handles sparse X safely.
    """
    Xs, Ys, n_samples_list = [], [], []
    dtype_np = np.float64 if use_float64 else np.float32

    for s in slices:
        s_sub = s[:, gene_names].copy()

        X = np.asarray(s_sub.obsm[coords_key], dtype=dtype_np)
        if X.ndim != 2 or X.shape[1] < 2:
            raise ValueError(
                f"Expected 2D spatial coordinates in obsm['{coords_key}'], got shape {X.shape}."
            )

        X = X - X.min(0)
        X = X / (X.max(0) + 1e-12)
        X = X * max_coord

        Y = s_sub.X
        if sp.issparse(Y):
            Y = Y.toarray()
        else:
            Y = np.array(Y)

        Y = Y.astype(dtype_np, copy=False)

        if standardize:
            Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)

        Xs.append(X)
        Ys.append(Y)
        n_samples_list.append(s_sub.n_obs)

    X_all = np.vstack(Xs)
    Y_all = np.vstack(Ys)
    return X_all, Y_all, n_samples_list


def run_gpsa_alignment(
    models: List[ad.AnnData],
    spatial_key: str,
    key_added: str,
    device: str,
    m_G: int = 100,
    m_X_per_view: int = 100,
    n_epochs: int = 1000,
    lr: float = 1e-2,
    S: int = 5,
    max_coord: float = 10.0,
    standardize: bool = True,
    use_float64: bool = False,
    seed: int = 0,
    print_every: int = 100,
    cuda_sync: bool = True,
):
    """
    Run GPSA on the provided slices and write aligned canonical coords into
    models[i].obsm[key_added]. Returns aligned models plus metadata.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    proc_slices = []
    for s in models:
        ss = s.copy()
        ss.var_names_make_unique()
        ss.obsm[spatial_key] = np.asarray(ss.obsm[spatial_key])
        proc_slices.append(ss)

    shared_genes = proc_slices[0].var_names
    for ss in proc_slices[1:]:
        shared_genes = shared_genes.intersection(ss.var_names)
    if len(shared_genes) == 0:
        raise ValueError("No shared genes across slices.")
    genes_used = shared_genes.to_numpy()

    X_all, Y_all, n_samples_list = build_multislice_tensors_allgenes(
        proc_slices,
        genes_used,
        max_coord=max_coord,
        standardize=standardize,
        coords_key=spatial_key,
        use_float64=use_float64,
    )

    dtype_t = torch.float64 if use_float64 else torch.float32
    x = torch.from_numpy(X_all).to(dtype=dtype_t, device=device)
    y = torch.from_numpy(Y_all).to(dtype=dtype_t, device=device)

    data_dict = {
        "expression": {
            "spatial_coords": x,
            "outputs": y,
            "n_samples_list": n_samples_list,
        }
    }

    n_latent_gps = {"expression": None}
    model = VariationalGPSA(
        data_dict,
        n_spatial_dims=3,
        m_X_per_view=m_X_per_view,
        m_G=m_G,
        data_init=True,
        minmax_init=False,
        grid_init=False,
        n_latent_gps=n_latent_gps,
        mean_function="zero",
        kernel_func_warp=rbf_kernel,
        kernel_func_data=rbf_kernel,
        fixed_view_idx=None,
    ).to(device)

    if use_float64:
        model = model.double()

    view_idx, Ns, _, _ = model.create_view_idx_dict(data_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    last_G_means = None
    for it in range(n_epochs):
        model.train()
        last_G_means, _, _, F_samples = model.forward(
            X_spatial={"expression": x}, view_idx=view_idx, Ns=Ns, S=S
        )
        loss = model.loss_fn(data_dict, F_samples)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if print_every > 0 and ((it + 1) % print_every == 0 or (it + 1) == n_epochs):
            print(f"[GPSA] iter {it + 1}/{n_epochs}, neg-ELBO={float(loss.detach().cpu()):.6e}", flush=True)

    if device == "cuda" and cuda_sync and torch.cuda.is_available():
        torch.cuda.synchronize()

    G_all = last_G_means["expression"].detach().cpu().numpy()

    for i, ss in enumerate(proc_slices):
        idx = view_idx["expression"][i]
        proc_slices[i].obsm[key_added] = G_all[idx, :]

    return {
        "models": proc_slices,
        "G_all": G_all,
        "genes_used": genes_used,
        "view_idx": view_idx,
        "n_samples_list": n_samples_list,
    }


def save_pair_outputs(
    aligned_models: List[ad.AnnData],
    G_all: np.ndarray,
    genes_used: np.ndarray,
    pair_dir: Path,
    slice_names: List[str],
    spatial_key: str,
    key_added: str,
    device: str,
    m_G: int,
    m_X_per_view: int,
    n_epochs: int,
    lr: float,
    S: int,
    max_coord: float,
    standardize: bool,
    use_float64: bool,
    seed: int,
):
    pair_dir.mkdir(parents=True, exist_ok=True)

    for adata_aligned, name in zip(aligned_models, slice_names):
        adata_aligned.write(pair_dir / f"{name}_gpsa_aligned.h5ad")
        np.save(pair_dir / f"{name}_gpsa_coords.npy", adata_aligned.obsm[key_added])

    np.save(pair_dir / "gpsa_G_all.npy", G_all)

    with open(pair_dir / "gpsa_genes_used.txt", "w") as f:
        for g in genes_used:
            f.write(str(g) + "\n")

    meta = {
        "slice1": slice_names[0],
        "slice2": slice_names[1],
        "n_genes_used": int(len(genes_used)),
        "m_G": int(m_G),
        "m_X_per_view": int(m_X_per_view),
        "n_epochs": int(n_epochs),
        "lr": float(lr),
        "S": int(S),
        "spatial_key": spatial_key,
        "key_added": key_added,
        "pair_dir": str(pair_dir),
        "device": device,
        "max_coord": float(max_coord),
        "standardize": bool(standardize),
        "use_float64": bool(use_float64),
        "seed": int(seed),
        "n_obs": [int(x.n_obs) for x in aligned_models],
        "n_vars": [int(x.n_vars) for x in aligned_models],
    }
    with open(pair_dir / "gpsa_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Pairwise GPSA alignment for one slice pair.")
    p.add_argument("--adata_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--spatial_key", type=str, default="spatial")
    p.add_argument("--key_added", type=str, default="gpsa_ccs")
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--pair_index", type=int, default=None,
                   help="Index into all unordered slice pairs (i<j).")
    p.add_argument("--slice_i", type=int, default=None)
    p.add_argument("--slice_j", type=int, default=None)
    p.add_argument("--print_num_pairs", action="store_true",
                   help="Only print the number of unordered pairs and exit.")
    p.add_argument("--write_pair_table", action="store_true",
                   help="Write pair_table.tsv under output_dir and exit.")

    p.add_argument("--m_G", type=int, default=50)
    p.add_argument("--m_X_per_view", type=int, default=50)
    p.add_argument("--n_epochs", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--S", type=int, default=5)
    p.add_argument("--max_coord", type=float, default=10.0)
    p.add_argument("--standardize", action="store_true")
    p.add_argument("--no_standardize", dest="standardize", action="store_false")
    p.set_defaults(standardize=True)
    p.add_argument("--use_float64", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--print_every", type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.", flush=True)
        args.device = "cpu"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, slice_ids, slices = load_slices(args.adata_path, args.spatial_key)
    pairs = enumerate_pairs(len(slices))

    if args.print_num_pairs:
        print(len(pairs))
        return

    if args.write_pair_table:
        pair_table_path = output_dir / "pair_table.tsv"
        with open(pair_table_path, "w") as f:
            f.write("pair_index\tslice_i\tslice_j\tslice_id_i\tslice_id_j\n")
            for k, (i, j) in enumerate(pairs):
                f.write(f"{k}\t{i}\t{j}\t{slice_ids[i]}\t{slice_ids[j]}\n")
        print(f"Wrote {pair_table_path}")
        return

    if args.pair_index is not None:
        if args.pair_index < 0 or args.pair_index >= len(pairs):
            raise IndexError(f"pair_index={args.pair_index} out of range [0, {len(pairs)-1}].")
        i, j = pairs[args.pair_index]
    else:
        if args.slice_i is None or args.slice_j is None:
            raise ValueError("Provide either --pair_index or both --slice_i and --slice_j.")
        i, j = args.slice_i, args.slice_j
        if not (0 <= i < len(slices) and 0 <= j < len(slices)):
            raise IndexError(f"slice indices must be in [0, {len(slices)-1}].")
        if i == j:
            raise ValueError("slice_i and slice_j must be different.")
        if i > j:
            i, j = j, i

    sid1 = sanitize_name(slice_ids[i])
    sid2 = sanitize_name(slice_ids[j])
    pair_dir = output_dir / f"pair_{i}_{j}__{sid1}__{sid2}"
    pair_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running GPSA for pair ({i}, {j}) -> ({slice_ids[i]}, {slice_ids[j]})", flush=True)
    print(f"Output directory: {pair_dir}", flush=True)

    res = run_gpsa_alignment(
        models=[slices[i], slices[j]],
        spatial_key=args.spatial_key,
        key_added=args.key_added,
        device=args.device,
        m_G=args.m_G,
        m_X_per_view=args.m_X_per_view,
        n_epochs=args.n_epochs,
        lr=args.lr,
        S=args.S,
        max_coord=args.max_coord,
        standardize=args.standardize,
        use_float64=args.use_float64,
        seed=args.seed,
        print_every=args.print_every,
    )

    save_pair_outputs(
        aligned_models=res["models"],
        G_all=res["G_all"],
        genes_used=res["genes_used"],
        pair_dir=pair_dir,
        slice_names=[sid1, sid2],
        spatial_key=args.spatial_key,
        key_added=args.key_added,
        device=args.device,
        m_G=args.m_G,
        m_X_per_view=args.m_X_per_view,
        n_epochs=args.n_epochs,
        lr=args.lr,
        S=args.S,
        max_coord=args.max_coord,
        standardize=args.standardize,
        use_float64=args.use_float64,
        seed=args.seed,
    )

    print("Done.", flush=True)

if __name__ == "__main__":
    main()
