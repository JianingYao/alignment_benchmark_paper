
import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

n_threads = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
os.environ["OMP_NUM_THREADS"] = str(n_threads)
os.environ["MKL_NUM_THREADS"] = str(n_threads)
os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
os.environ["TORCH_NUM_THREADS"] = str(n_threads)


# ---- RNGs ----
import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# so also set explicitly:
torch.set_num_threads(n_threads)
torch.set_num_interop_threads(1)

# ---- Core libs ----
import scanpy as sc
import pandas as pd
import anndata as ad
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
                 output_adata=None,
                key_order=None,
                slice_number=None):

    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in key_order]

    for i, sl in enumerate(slices):
            sl.var_names_make_unique()
            sl.obs_names = sl.obs_names.astype(str) + f"_slice{i}"
            sc.pp.filter_cells(sl, min_genes=10)
            sc.pp.filter_genes(sl, min_cells=3)

    adata = sc.concat(slices, join="inner", label="batch", keys=key_order, uns_merge="unique")
    adata.obs["slice_id"] = adata.obs["batch"].astype(str)

    print("----------------------- ORDER", key_order, "-----------------------")
    print("----------------------- ORDER", adata.obs["slice_id"].unique(), "-----------------------")

    adatas = []
    for key in key_order:
        mask = adata.obs["slice_id"] == key
        n = mask.sum()
        if n == 0:
            print(f"WARNING: '{key}' has 0 cells, skipping.")
            continue
        adatas.append(adata[mask].copy())
        print(f"  {key}: {n} cells")
    
    print(f"\n{len(adatas)} slices ready.")

    matching_list, zip_res = run_SLAT_multi(adata, k_cutoff=10)


    # For each slice, store its forward match (to previous) and backward match (from next)
    # zip_res[i] = pair (adatas[i], adatas[i+1])
    #   best maps adatas[i+1] → adatas[i]

    n_slices = len(adatas)
    print("---------------------", n_slices, "slices ---------------------" )

    # Initialize obs columns on each adata
    for k, ad in enumerate(adatas):
        n = ad.shape[0]
        sid = key_order[k]
        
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
        a2.obs["match_prev_slice"] = key_order[i]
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
        a1.obs["match_next_slice"] = key_order[i + 1]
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
        keys=[str(k) for k in key_order],
        index_unique=None)

    for col in ["match_prev_slice", "match_next_slice"]:
        adata_all.obs[col] = adata_all.obs[col].astype(str)

    OUT_FILE = os.path.join(output_adata, f"Sim_SLAT_cross_tech_slice_{slice_number}.h5ad") 
    print(f"Writing {OUT_FILE} ...")
    adata_all.write(OUT_FILE)
    print("Done.")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        help="Dataset name without extension (e.g. bins_X, bins_Y, spots_Z)",
    )
    return ap.parse_args()

    
if __name__ == "__main__":
 
    args = parse_args()
    suffix = args.dataset  # "X", "Y", or "Z"
 
    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/cross_tech/slat"
 
    tech_configs = [
        ("bins",               f"bins_{suffix}",               20),
        ("cell_obs_sectioned", f"cell_obs_sectioned_{suffix}",  60),
        ("spots",              f"spots_{suffix}",              150),
    ]
 
    # load all three techs
    tech_adatas = {}
    for tech_label, dset_name, _ in tech_configs:
        path = os.path.join(input_dir, f"{dset_name}.h5ad")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        tech_adatas[tech_label] = sc.read_h5ad(path)
 
    # rad_cutoff dict keyed by tech label
    rad_cutoff_dict = {tech_label: rc for tech_label, _, rc in tech_configs}
 
    # get slice IDs (assumed shared across techs)
    first_tech = tech_configs[0][0]
    slice_ids = sorted(tech_adatas[first_tech].obs["slice_id"].unique().tolist())
 
    for sid in slice_ids:
        print(f"\n{'='*60}")
        print(f"Cross-tech alignment for slice {sid}, dataset {suffix}")
        print(f"{'='*60}")
 
        parts = []
        for tech_label, _, _ in tech_configs:
            ad_i = tech_adatas[tech_label][tech_adatas[tech_label].obs["slice_id"] == sid].copy()
            ad_i.obs["slice_id_number"]=ad_i.obs["slice_id"]
            ad_i.obs["slice_id"] = tech_label  # overwrite: slice_id = tech name
            parts.append(ad_i)
 
        adata_combined = ad.concat(parts)

        output_adata = os.path.join(base_outdir, f"adata_results_{suffix}")
        output_model = os.path.join(output_adata, f"model_outputs_{suffix}")
        os.makedirs(output_adata, exist_ok=True)
        os.makedirs(output_model, exist_ok=True)

        run_pairwise(adata= adata_combined,
                    output_adata=output_adata,
                    key_order= [tech_label for tech_label, _, _ in tech_configs],
                    slice_number=sid)