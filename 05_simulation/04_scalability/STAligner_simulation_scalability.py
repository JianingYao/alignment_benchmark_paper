import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

os.environ["R_HOME"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R"
os.environ["R_INCLUDE_DIR"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/include"
os.environ["R_LIBS_USER"] = "/users/jmatthia/R/4.3"
os.environ["LD_LIBRARY_PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/bin:" + os.environ.get("PATH", "")

import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

import anndata as ad
import scanpy as sc
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix

import STAligner
import STAligner.mnn_utils
import STAligner.ST_utils
import STAligner.train_STAligner
import STAligner.STALIGNER

import rpy2.robjects as robjects
from rpy2.robjects import r, numpy2ri

used_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

from itertools import combinations
import glob
import matplotlib.pyplot as plt

from collections import defaultdict
import argparse
from typing import List, Dict, Any
from resource_monitor import scalability_call


def run_staligner_alignment(
    adata_concat= ad.AnnData,
    section_to_align= None,
    device= None,
    Batch_list= None,
    iter_comb= None):

        adata_concat = STAligner.train_STAligner_subgraph(adata_concat, verbose=True,
                                                        knn_neigh = 50, n_epochs = 600,
                                                        iter_comb = iter_comb,
                                                        Batch_list=Batch_list, device=device)

        sc.pp.neighbors(adata_concat, use_rep='STAligner', random_state=666)

        sc.tl.leiden(adata_concat, random_state=666, key_added="leiden", resolution=0.2)

        adata_concat.obs['louvain'] = adata_concat.obs['leiden']
        adata_concat.uns['louvain'] = adata_concat.uns['leiden']

        for adata_i in Batch_list:
            adata_i.obs["louvain"] = adata_concat.obs.loc[adata_i.obs_names, "louvain"].values

        all_domains = adata_concat.obs["leiden"].unique().tolist()
        landmark_domain = [str(d) for d in all_domains]

        for comb in iter_comb:

                        print(comb)
                        i, j = comb[0], comb[1]

                        adata_target = Batch_list[j]
                        adata_ref = Batch_list[i]

                        slice_target = section_to_align[j]
                        slice_ref = section_to_align[i]

                        aligned_coor = STAligner.ICP_align(adata_concat, adata_target, adata_ref, slice_target, slice_ref, landmark_domain)

                        aligned_coor = np.asarray(aligned_coor)
                        adata_target.obsm["spatial"] = aligned_coor

        return  Batch_list


def rad_cutoff_function(adata_section,rad_cutoff_variable=None):

     STAligner.Cal_Spatial_Net(adata_section, rad_cutoff=rad_cutoff_variable)

     return adata_section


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
        rad_cutoff = 20
    elif dataset.startswith("spots_"):
        rad_cutoff = 150
    elif dataset.startswith("cell_obs_sectioned_"):
        rad_cutoff = 60
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    adata=sc.read_h5ad(data_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on device:", device)

    slice_ids = sorted(adata.obs["slice_id"].unique().tolist())
    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_ids]
    n_total = len(slices)
    max_k = n_total

    print(f"Total slices: {n_total}")
    print(f"Slice IDs: {slice_ids}")

    rows: List[Dict[str, Any]] = []
    rad_cutoff_rows: List[Dict[str, Any]] = []

    for k in range(2, max_k + 1):

        slice_range = f"0-{k-1}"
        section_vals = slice_ids[:k]
        section_to_align = [str(x) for x in section_vals]

        print("----------------- CURRENT SECTIONS --------------", section_to_align, "--------- SLICE RANGE -------", slice_range)

        Batch_list = []
        adj_list = []

        for section_val, section_id in zip(section_vals, section_to_align):

            adata_section = adata[adata.obs["slice_id"]==section_val].copy()

            sc.pp.filter_cells(adata_section, min_genes=10)
            sc.pp.filter_genes(adata_section, min_cells=3)

            adata_section.X = csr_matrix(adata_section.X)
            adata_section.var_names_make_unique(join="++")

            sid = str(section_id)
            adata_section.obs_names = [f"{str(x)}_{sid}" for x in adata_section.obs_names]

            adata_section_rad_cutoff =adata_section.copy()

            res_rad_cutoff = scalability_call(
            rad_cutoff_function,
            adata_section_rad_cutoff,
            rad_cutoff,
            sample_interval_s=0.05,
            track_gpu=(device == "cuda"),
            cuda_sync=True)

            rad_cutoff_rows.append({
                "num_slices": k,
                "slice_range": slice_range,
                "section_id": section_id,
                "radcutoff_time_min": res_rad_cutoff.elapsed_min,
                "cpu_peak_mb": res_rad_cutoff.cpu_peak_mb,
                "gpu_peak_mb": (res_rad_cutoff.gpu_peak_mb if res_rad_cutoff.gpu_peak_mb is not None else np.nan)})

            STAligner.Cal_Spatial_Net(adata_section, rad_cutoff=rad_cutoff)

            sc.pp.normalize_total(adata_section, target_sum=1e4)
            sc.pp.log1p(adata_section)

            adj_list.append(adata_section.uns['adj'])
            Batch_list.append(adata_section)

        adata_concat = ad.concat(Batch_list, label="batch_name", keys=section_to_align)
        adata_concat.obs["batch_name"] = adata_concat.obs["batch_name"].astype(str)

        print('adata_concat.shape: ', adata_concat.shape)

        n = len(section_to_align)
        iter_comb = [(i, i+1) for i in range(n-1)]

        res = scalability_call(
            run_staligner_alignment,
            adata_concat,
            section_to_align,
            device,
            Batch_list,
            iter_comb,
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

    base, ext = os.path.splitext(args.output_csv)
    output_radcutoff_csv = f"{base}_radcutoff{ext}"
    output_align_csv     = f"{base}_alignment{ext}"
    output_combined_csv  = args.output_csv

    df_align = pd.DataFrame(rows)
    df_align.to_csv(output_align_csv, index=False)
    print(f"Saved alignment CSV : {output_align_csv}")

    df_rad = pd.DataFrame(rad_cutoff_rows)
    df_rad.to_csv(output_radcutoff_csv, index=False)
    print(f"Saved rad-cutoff CSV: {output_radcutoff_csv}")

    df_rad_summary = (
        df_rad.groupby(["num_slices", "slice_range"])
            .agg(
                radcutoff_total_time_min=("radcutoff_time_min", "sum"),
                radcutoff_cpu_peak_mb   =("cpu_peak_mb",        "max"),
                radcutoff_gpu_peak_mb   =("gpu_peak_mb",        "max"),
            )
            .reset_index()
    )

    df_combined = df_align.merge(df_rad_summary, on=["num_slices", "slice_range"])

    df_combined = pd.DataFrame({
    "num_slices":    df_combined["num_slices"],
    "slice_range":   df_combined["slice_range"],
    "align_time_min": df_combined["align_time_min"] + df_combined["radcutoff_total_time_min"],
    "cpu_peak_mb":   df_combined[["cpu_peak_mb", "radcutoff_cpu_peak_mb"]].max(axis=1),
    "gpu_peak_mb":   df_combined[["gpu_peak_mb", "radcutoff_gpu_peak_mb"]].max(axis=1),
    "device":        device})

    df_combined.to_csv(output_combined_csv, index=False)
