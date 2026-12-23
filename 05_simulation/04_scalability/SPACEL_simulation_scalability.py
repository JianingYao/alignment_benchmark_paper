import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

os.environ["R_HOME"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R"
os.environ["PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/lib:" + os.environ.get("LD_LIBRARY_PATH", "")

import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

from SPACEL.setting import set_environ_seed
set_environ_seed(SEED)

import scanpy as sc
from SPACEL import Spoint, Splane, Scube

import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
import glob
import anndata as ad

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version (PyTorch):", torch.version.cuda)

from itertools import combinations
import glob
import matplotlib.pyplot as plt

from collections import defaultdict
import argparse
from typing import List, Dict, Any
from resource_monitor import scalability_call


def run_clustering(adata_merged):
    adata_for_clusters = adata_merged.copy()
    sc.pp.normalize_total(adata_for_clusters, target_sum=1e4)
    sc.pp.log1p(adata_for_clusters)
    sc.pp.scale(adata_for_clusters, max_value=10)
    sc.tl.pca(adata_for_clusters, n_comps=30)
    sc.pp.neighbors(adata_for_clusters, n_neighbors=20, n_pcs=30)
    sc.tl.leiden(adata_for_clusters, resolution=0.6)
    return adata_for_clusters


def run_spacel_alignment(adata_merged= None, dataset_type=None):

        print("Using leiden clustering to generate cell type annotation for SPACEL input --------")
        adata_for_clusters = run_clustering(adata_merged)
        adata_merged.obs["leiden"] = adata_for_clusters.obs["leiden"].copy()

        Splane.utils.add_cell_type_composition(adata_merged, celltype_anno=adata_merged.obs['leiden'])

        adata_list = Splane.utils.split_ad(adata_merged,'slice_id')

        splane_model = Splane.init_model(adata_list, n_clusters=6,use_gpu=True,n_neighbors=25, gnn_dropout=0.5)
        splane_model.train(d_l=0.2)
        splane_model.identify_spatial_domain()

        Scube.align(adata_list,
                        cluster_key='spatial_domain',
                        n_neighbors = 15,
                        n_threads=4,
                        p=2)

        return  adata_list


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

    if dataset.startswith("bins_"):
        dataset_type = "bins"
    elif dataset.startswith("spots_"):
        dataset_type = "spots"
    elif dataset.startswith("cell_obs_sectioned_"):
        dataset_type = "cell_obs_sectioned"
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    adata=sc.read_h5ad(data_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on device:", device)

    slice_ids = sorted(adata.obs["slice_id"].unique(), key=lambda x: float(x))
    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_ids]
    n_total = len(slices)
    max_k = n_total

    print(f"Total slices: {n_total}")
    print(f"Slice IDs: {slice_ids}")

    rows: List[Dict[str, Any]] = []

    for k in range(2, max_k + 1):
        adatas = [s.copy() for s in slices[:k]]
        slice_range = f"0-{k-1}"
        section_to_align = slice_ids[:k]
        print("----------------- CURRENT SECTIONS --------------", section_to_align, "--------- SLICE RANGE -------", slice_range)

        for i, adata in enumerate(adatas):
            adata.var_names_make_unique()
            adata.obs_names = adata.obs_names.astype(str) + f"_slice{i}"
            sc.pp.filter_cells(adata, min_genes=10)
            sc.pp.filter_genes(adata, min_cells=3)

        adata_merged = ad.concat(
            adatas,
            join="inner",
            label="batch",
            keys=section_to_align,
            uns_merge="unique"
        )
        adata_merged.obs["slice_id"] = adata_merged.obs["batch"]

        res = scalability_call(
            run_spacel_alignment,
            adata_merged,
            dataset_type,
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
        rows.append(row)

        print(
            f"[k={k:02d} slices {slice_range}] "
            f"time={row['align_time_min']:.4f} min | cpu_peak={row['cpu_peak_mb']:.1f} MB | "
            f"gpu_peak={row['gpu_peak_mb'] if device=='cuda' else 'NA'}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved CSV: {args.output_csv}")
