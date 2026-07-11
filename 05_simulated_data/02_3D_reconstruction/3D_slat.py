import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

# ---- RNGs ----
import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ---- Core libs ----
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# ---- scSLAT ----
import scSLAT
from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match, run_SLAT_multi
from scSLAT.model.prematch import icp, alpha_shape, rotate_via_numpy
from scSLAT.viz import match_3D_multi, hist, Sankey, build_3D


import cv2

# ---- Diagnostics (optional) ----
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version (PyTorch):", torch.version.cuda)

# ---- Misc ----
from itertools import combinations
import glob
from scipy.spatial import Delaunay
import argparse

# Compatibility patch
if not hasattr(Delaunay, "vertices"):
    Delaunay.vertices = property(lambda self: self.simplices)

from mpl_toolkits.mplot3d import Axes3D


print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run_pairwise(adata=None, 
                outdir=None,
                output_adata=None, 
                dataset=None):
    
    key_use = sorted(adata.obs["slice_id"].unique().tolist())

    # removing empty spots 
    filtered = []
    for sid, sub in adata.obs.groupby("slice_id"):
        a = adata[sub.index].copy()
        sc.pp.filter_cells(a, min_genes=10)
        sc.pp.filter_genes(a, min_cells=3)
        filtered.append(a)

    adata_merged = sc.concat(
            filtered,
            join="inner",          # keep only shared genes
            label="batch",         
            keys=key_use,
            uns_merge="unique"
        )
    
    adatas = []
    for key in key_use:
        mask = adata_merged.obs["slice_id"] == key
        n = mask.sum()
        if n == 0:
            print(f"WARNING: '{key}' has 0 cells, skipping.")
            continue
        adatas.append(adata_merged[mask].copy())
        print(f"  {key}: {n} cells")
    
    print(f"\n{len(adatas)} slices ready.")

    matching_list, zip_res = run_SLAT_multi(adatas, k_cutoff=10)
    
    for k, m in enumerate(matching_list):
        print(f"pair {k}: type={type(m)}, shape={np.array(m).shape}, "
          f"slice_a={adatas[k].n_obs}, slice_b={adatas[k+1].n_obs}")
        if hasattr(m, 'max'):
            print(f"  max value={m.max()}, min value={m.min()}")

    print("\nAssembling output...")


    # For each slice, store its forward match (to previous) and backward match (from next)
    # zip_res[i] = pair (adatas[i], adatas[i+1])
    #   best maps adatas[i+1] → adatas[i]

    n_slices = len(adatas)
    print("---------------------", n_slices, "slices ---------------------" )

    # Initialize obs columns on each adata
    for k, ad in enumerate(adatas):
        n = ad.shape[0]
        sid = key_use[k]
        
        # match to previous slice (filled when this slice is the query, i.e. zip_res[k-1])
        ad.obs["match_prev_slice"] = "none"
        ad.obs["match_prev_idx"] = -1
        ad.obs["match_prev_cosine"] = np.nan
        ad.obsm["spatial_match_prev"] = np.full((n, 2), np.nan)
        
        # match to next slice (filled when this slice is the reference, i.e. zip_res[k])
        ad.obs["match_next_slice"] = "none"
        ad.obs["match_next_idx"] = -1
        ad.obs["match_next_cosine"] = np.nan
        ad.obsm["spatial_match_next"] = np.full((n, 2), np.nan)

    for i, (best, index, similarity) in enumerate(zip_res):
        a1 = adatas[i]       # reference
        a2 = adatas[i + 1]   # query — best maps a2 → a1
        n1 = a1.shape[0]
        n2 = a2.shape[0]
        
        # Forward: every a2 cell gets a match into a1
        a2.obs["match_prev_slice"] = key_use[i]
        a2.obs["match_prev_idx"] = best.astype(int)
        a2.obs["match_prev_cosine"] = similarity[:, 0]
        a2.obsm["spatial_match_prev"] = a1.obsm["spatial"][best]
        
        # Reverse: a1 cells get best-matching a2 cell
        rev_idx = np.full(n1, -1, dtype=int)
        rev_sim = np.full(n1, -np.inf)
        for s2_idx, s1_idx in enumerate(best):
            sim = similarity[s2_idx, 0]
            if sim > rev_sim[s1_idx]:
                rev_idx[s1_idx] = s2_idx
                rev_sim[s1_idx] = sim
        
        has_match = rev_idx >= 0
        a1.obs["match_next_slice"] = key_use[i + 1]
        a1.obs["match_next_idx"] = rev_idx
        rev_cos = np.full(n1, np.nan)
        rev_cos[has_match] = rev_sim[has_match]
        a1.obs["match_next_cosine"] = rev_cos
        coords = np.full((n1, 2), np.nan)
        coords[has_match] = a2.obsm["spatial"][rev_idx[has_match]]
        a1.obsm["spatial_match_next"] = coords

    # Single concatenation
    adata_all = sc.concat(
        adatas,
        label="slice_id",
        keys=[str(k) for k in key_use],
        index_unique=None)

    for col in ["match_prev_slice", "match_next_slice"]:
        adata_all.obs[col] = adata_all.obs[col].astype(str)

    os.makedirs(output_adata, exist_ok=True)
    OUT_FILE = os.path.join(output_adata, f"SLAT_{dataset}_3D_reconstruction.h5ad") 
    print(f"Writing {OUT_FILE} ...")
    adata_all.write(OUT_FILE)
    print("Done.")

# loading all mice into the dataset
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        help="Dataset name without extension (e.g. bins_X, bins_Y, spots_Z)",
    )
    return ap.parse_args()


if __name__ == "__main__":
    import os
    import scanpy as sc

    args = parse_args()

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/3D/SLAT"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    
    # ---- choose alpha based on dataset type ----
    if dataset.startswith("bins_"):
        alpha = 90
    elif dataset.startswith("spots_"):
        alpha = 160
    elif dataset.startswith("cell_obs_sectioned_"):
        alpha = 200
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_pairwise(adata=adata, 
                outdir=outdir,
                output_adata=output_adata, 
                dataset=dataset)
