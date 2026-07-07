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
    a.obs_names = a.obs_names.astype(str) + f"__{tech}"  # prevent collisions
    adatas_not_merged.append(a)
    
adata = ad.concat(
    {tech: a for tech, a in zip(order_tech, adatas_not_merged)},
    label="batch")

# for HGAT slice_order: EXACT order you want (not unique() randomness)
key_use = order_tech

result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAIR"

# Construct the model
emb_align = Emb_Align(adata, batch_key='batch', result_path=result_path, device=used_device)
emb_align.prepare()

# Preprocessing
emb_align.preprocess()
emb_align.latent()

# Construct the heterogeneous graph
emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = key_use)

# learning & integrating
emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
adata, atte = emb_align.predict_hgat()
atte.to_csv(f'{result_path}/attention.csv')

# clustering of spatial embedding
adata = cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=13, key_add='STAIR')

# Visualization
sc.pp.neighbors(adata, use_rep='STAIR')
sc.tl.umap(adata, min_dist=0.2)

# 3D reconstruction using attention scores
#dists = sort_slices(atte) # start='s1' could add this, but this let's STAIR choose by itself 
#adata.obs['z_rec'] = adata.obs['technology'].map(dists)

#keys_order = adata.obs[['technology', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['technology'].tolist()
keys_order = ["Visium_HD", "Visium", "Xenium"]
#-----------------------------------------------------------
# ---- HARD ENFORCE spatial coordinates to be numpy N×2 ----
pts = adata.obsm["spatial"]

# convert DataFrame → numpy if needed
if hasattr(pts, "to_numpy"):
    pts = pts.to_numpy()

pts = np.asarray(pts)

# sanity checks
if pts.ndim != 2:
    raise ValueError(f"adata.obsm['spatial'] must be 2D, got shape {pts.shape}")

# STAIR geometry code assumes XY only
if pts.shape[1] > 2:
    pts = pts[:, :2]

# overwrite safely
adata.obsm["spatial"] = pts

#-----------------------------------------------------------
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

# output file 
adata.write_h5ad(f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAIR/colon_3d_aligned_STAIR.h5ad")

