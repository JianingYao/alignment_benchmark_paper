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

# load data
adata=sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/SPACEL_data/data/merfish_mouse_brain/merfish_mouse_brain.h5ad")

# construct key list of section ids
key_use=adata.obs["slice_id"].unique().to_list()
print(key_use, "---------- slice order ---------")

key_use=['mouse1_slice1', 'mouse1_slice10', 'mouse1_slice21', 'mouse1_slice31', 'mouse1_slice40', 'mouse1_slice50', 'mouse1_slice62',
 'mouse1_slice71', 'mouse1_slice81', 'mouse1_slice91', 'mouse1_slice102', 'mouse1_slice112', 'mouse1_slice122', 'mouse1_slice131', 'mouse1_slice153',
 'mouse1_slice162', 'mouse1_slice170', 'mouse1_slice180', 'mouse1_slice190', 'mouse1_slice200', 'mouse1_slice201', 'mouse1_slice212',
 'mouse1_slice221', 'mouse1_slice232', 'mouse1_slice241', 'mouse1_slice251', 'mouse1_slice260', 'mouse1_slice271', 'mouse1_slice283',
 'mouse1_slice291', 'mouse1_slice301', 'mouse1_slice313', 'mouse1_slice326']

print(key_use, "------- inforced order ------")

result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/STAIR"

# Construct the model
emb_align = Emb_Align(adata, batch_key='slice_id', result_path=result_path, device=used_device)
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
#adata.obs['z_rec'] = adata.obs['slice_id'].map(dists)
#keys_order = adata.obs[['slice_id', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['slice_id'].tolist()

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
loc_align = Loc_Align(adata, batch_key='slice_id', batch_order=key_use, result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/STAIR/")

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
adata.write_h5ad(f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/STAIR/mouse_motor_cortex_STAIR_aligned.h5ad")