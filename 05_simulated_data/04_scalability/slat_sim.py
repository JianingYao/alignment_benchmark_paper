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
import anndata as ad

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
from typing import List, Dict, Any
from evaluation.scalability import scalability_call

# Compatibility patch
if not hasattr(Delaunay, "vertices"):
    Delaunay.vertices = property(lambda self: self.simplices)

from mpl_toolkits.mplot3d import Axes3D


print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")


def run_slat_alignment(
    adatas= None, 
    k_cutoff= None):

    matching_list, zip_res = run_SLAT_multi(adatas, k_cutoff=k_cutoff)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        help="Dataset name without extension (e.g. bins_X, bins_Y, spots_Z)",
    )
    ap.add_argument(
        "--output_csv",
        required=True,
        help="output csv")
    
    return ap.parse_args()



if __name__ == "__main__":

    args = parse_args()

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")
    
    adata=sc.read_h5ad(data_path)

    if dataset.startswith("bins_"):
        K_CUTOFF = 10
        data_type="bins"
    elif dataset.startswith("spots_"):
        K_CUTOFF = 10
        data_type="spots"
    elif dataset.startswith("cell_obs_sectioned_"):
        K_CUTOFF = 10
        data_type="cell_obs_sectioned"
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    # device name (GPU or CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on device:", device)

    slice_ids = sorted(adata.obs["slice_id"].unique(), key=lambda x: float(x))
    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_ids]
    n_total = len(slices)
    max_k = n_total

    print(f"Total slices: {n_total}")
    print(f"Slice IDs: {slice_ids}")

    # -------------------------
    # Benchmark loop (timed region is ONLY the align call)
    # -------------------------
    rows: List[Dict[str, Any]] = []
    
    # needed for early stopping on OOM - once we hit OOM, we stop trying larger k values
    oom_hit = False

    for k in range(2, max_k + 1):
        # slices contains our slices data 
        adatas = [s.copy() for s in slices[:k]]
        slice_range = f"0-{k-1}"
        section_to_align = slice_ids[:k]   
        section_to_align = [str(x) for x in list(section_to_align)]

        print("----------------- CURRENT SECTIONS --------------", section_to_align, "--------- SLICE RANGE -------", slice_range)

        # make obs names unique + tag batch
        for i, adata in enumerate(adatas):
            adata.var_names_make_unique()
            adata.obs_names = adata.obs_names.astype(str) + f"_slice{i}"
            sc.pp.filter_cells(adata, min_genes=10)
            sc.pp.filter_genes(adata, min_cells=3)
            if isinstance(adata.obsm["spatial"], pd.DataFrame):
                adata.obsm["spatial"] = adata.obsm["spatial"].to_numpy()

        try: 
            res = scalability_call(
                    run_slat_alignment,
                    adatas,
                    k_cutoff=K_CUTOFF,
                    sample_interval_s=0.05,
                    track_gpu=(device == "cuda"),
                    cuda_sync=True)
                
            row = {
                    "num_slices": k,
                    "slice_range": slice_range,
                    "align_time_min": res.elapsed_min,
                    "cpu_peak_mb": res.cpu_peak_mb,
                    "gpu_peak_mb": (res.gpu_peak_mb if res.gpu_peak_mb is not None else np.nan),
                }

        except (RuntimeError, MemoryError) as e:

            print(f"[k={k}] OOM: {e}")
            row = {
                "num_slices": k,
                "slice_range": slice_range,
                "align_time_min": np.nan,
                "cpu_peak_mb": np.nan,
                "gpu_peak_mb": np.nan,
                "status": f"OOM: {type(e).__name__}",
            }
            del adatas
            if device == "cuda":
                torch.cuda.empty_cache()
            oom_hit = True

        rows.append(row)  # always append, success or OOM

        if oom_hit:
            break

        print(
                    f"[k={k:02d} slices {slice_range}] "
                    f"time={row['align_time_min']:.4f} min | cpu_peak={row['cpu_peak_mb']:.1f} MB | "
                    f"gpu_peak={row['gpu_peak_mb'] if device=='cuda' else 'NA'}")

    # Save CSV
    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved CSV: {args.output_csv}")


