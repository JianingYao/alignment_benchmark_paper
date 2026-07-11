import sys
print(sys.executable)

from itertools import combinations
import glob
import os

import random
random.seed(42)

import numpy as np
np.random.seed(42)                 

import pandas as pd
import anndata as ad
import scanpy as sc
import matplotlib.pyplot as plt

#from STAIR.emb_alignment import Emb_Align
#from STAIR.utils import *

import sys

import STAIR
from STAIR.emb_alignment import Emb_Align
from STAIR.loc_alignment import Loc_Align
from STAIR.loc_prediction import sort_slices
from STAIR.loc_prediction import loc_predict_z
from STAIR.utils import *

from scipy.stats import spearmanr

#import rpy2.robjects as ro --> specify the path of the R enviroment, safer option 
import os
print("R in PATH:", os.popen("which R").read())

import rpy2.robjects as ro
from rpy2.robjects import r, numpy2ri
numpy2ri.activate()

# load mclust
r('.libPaths("/users/jmatthia/R/4.3")')
r('library(mclust)')

import rpy2
print(rpy2.__file__)
import rpy2
rpy2.__version__

# Check PyTorch and CUDA versions
import torch
torch.manual_seed(42)              # <-- added
torch.cuda.manual_seed_all(42)     # <-- added

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

# ---- Misc ----
from itertools import combinations
import glob
import matplotlib.pyplot as plt

from collections import defaultdict
import argparse
from typing import List, Dict, Any
from evaluation.scalability import scalability_call


def run_stair_alignment(
    adata= None, 
    key_use= None, 
    result_path=None,
    device_stair=None,
    n_neigh_hom=None,
    c_neigh_het=None):

    # results path --> if we omit it will be saved in the current directory, but better to specify a path

    # Construct the model
    # hvg --> use defult value here 
    emb_align = Emb_Align(adata, batch_key='slice_id', result_path=result_path, device=device_stair)
    emb_align.prepare()

    # Preprocessing
    emb_align.preprocess()
    emb_align.latent()

    # Construct the heterogeneous graph
    emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = key_use,
                        n_neigh_hom = n_neigh_hom,
                        c_neigh_het = c_neigh_het)

    # learning & integrating
    emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
    adata, atte = emb_align.predict_hgat()

    # clustering of spatial embedding
    adata = cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=6, key_add='STAIR')

    # Visualization
    #sc.pp.neighbors(adata, use_rep='STAIR')
    #sc.tl.umap(adata, min_dist=0.2)

    # 3D reconstruction using attention scores
    #dists = sort_slices(atte) # start='s1' could add this, but this let's STAIR choose by itself 
    #adata.obs['z_rec'] = adata.obs['slice_id'].map(dists)

    #keys_order = adata.obs[['slice_id', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['slice_id'].tolist()
    
    #-----------------------------------------------------------
    # here we are not inferring the 3D distance and using it to align, we are using the pre-defined slice order 
    loc_align = Loc_Align(adata, batch_key='slice_id', batch_order=key_use, result_path=result_path)

    loc_align.init_align(  emb_key = 'STAIR',
                            spatial_key = 'spatial',
                            num_mnn = 5)

    loc_align.detect_fine_points( domain_key = 'STAIR',
                                slice_boundary = True,
                                domain_boundary = False,
                                num_domains = 1,
                                alpha = 500,
                                return_result = False)

    adata = loc_align.fine_align()

    return  adata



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
        n_neigh_hom = 4
        c_neigh_het=0.97
        data_type="bins"
    elif dataset.startswith("spots_"):
        n_neigh_hom = 8
        c_neigh_het=0.9
        data_type="spots"
    elif dataset.startswith("cell_obs_sectioned_"):
        n_neigh_hom = 8
        c_neigh_het=0.9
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

        # inner-join on genes
        adata_merged = ad.concat(
            adatas,
            join="inner",          # keep only shared genes
            label="batch",         # adds .obs["batch"]
            keys=section_to_align,
            uns_merge="unique"
        )

        adata_merged.obs["slice_id"] = adata_merged.obs["batch"].astype(str)

        res = scalability_call(
                run_stair_alignment,
                adata_merged,
                key_use= section_to_align,
                result_path= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/compute/STAIR/embeddings",
                device_stair=device,
                n_neigh_hom=n_neigh_hom,
                c_neigh_het=c_neigh_het,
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
                f"gpu_peak={row['gpu_peak_mb'] if device=='cuda' else 'NA'}")

    # Save CSV
    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved CSV: {args.output_csv}")