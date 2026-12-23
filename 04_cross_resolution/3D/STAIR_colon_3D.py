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

import sys

import STAIR
from STAIR.emb_alignment import Emb_Align
from STAIR.loc_alignment import Loc_Align
from STAIR.loc_prediction import sort_slices
from STAIR.loc_prediction import loc_predict_z
from STAIR.utils import *

from scipy.stats import spearmanr

import os
print("R in PATH:", os.popen("which R").read())

import rpy2.robjects as ro
from rpy2.robjects import r, numpy2ri
numpy2ri.activate()

r('.libPaths("/users/jmatthia/R/4.3")')
r('library(mclust)')

import rpy2
print(rpy2.__file__)
import rpy2
rpy2.__version__

import torch
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
]

order_tech = ["Visium_HD", "Visium", "Xenium"]

adatas_not_merged = []
for p, tech in zip(paths, order_tech):
    a = sc.read_h5ad(p)
    a.obs["batch"] = tech
    a.obs["batch"] = a.obs["batch"].astype("category")
    a.obs_names = a.obs_names.astype(str) + f"__{tech}"
    adatas_not_merged.append(a)

adata = ad.concat(
    {tech: a for tech, a in zip(order_tech, adatas_not_merged)},
    label="batch")

key_use = order_tech

result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAIR"

emb_align = Emb_Align(adata, batch_key='batch', result_path=result_path, device=used_device)
emb_align.prepare()

emb_align.preprocess()
emb_align.latent()

emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = key_use)

emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
adata, atte = emb_align.predict_hgat()
atte.to_csv(f'{result_path}/attention.csv')

adata = cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=13, key_add='STAIR')

sc.pp.neighbors(adata, use_rep='STAIR')
sc.tl.umap(adata, min_dist=0.2)

keys_order = ["Visium_HD", "Visium", "Xenium"]
pts = adata.obsm["spatial"]

if hasattr(pts, "to_numpy"):
    pts = pts.to_numpy()

pts = np.asarray(pts)

if pts.ndim != 2:
    raise ValueError(f"adata.obsm['spatial'] must be 2D, got shape {pts.shape}")

if pts.shape[1] > 2:
    pts = pts[:, :2]

adata.obsm["spatial"] = pts

loc_align = Loc_Align(adata, batch_key='batch', batch_order=keys_order, result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAIR")

loc_align.init_align(  emb_key = 'STAIR',
                        spatial_key = 'spatial',
                        num_mnn = 5)

loc_align.detect_fine_points( domain_key = 'STAIR',
                               slice_boundary = True,
                               domain_boundary = False,
                               num_domains = 1,
                               alpha = 500,
                               return_result = False)

loc_align.plot_edge(spatial_key = 'transform_init',
                    figsize = (6,6),
                    s=2)

adata = loc_align.fine_align()

adata.write_h5ad(f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAIR/colon_3d_aligned_STAIR.h5ad")
