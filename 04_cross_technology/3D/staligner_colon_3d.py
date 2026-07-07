import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

# ---- R environment (must come before rpy2) ----
os.environ["R_HOME"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R"
os.environ["R_INCLUDE_DIR"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/include"
os.environ["R_LIBS_USER"] = "/users/jmatthia/R/4.3"
os.environ["LD_LIBRARY_PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/bin:" + os.environ.get("PATH", "")

# ---- RNGs ----
import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ---- Core libs ----
import anndata as ad
import scanpy as sc
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix

# ---- STAligner ----
import STAligner
import STAligner.mnn_utils
import STAligner.ST_utils
import STAligner.train_STAligner
import STAligner.STALIGNER

# ---- rpy2 ----
import rpy2.robjects as robjects
from rpy2.robjects import r, numpy2ri

# ---- Device info (optional diagnostics) ----
used_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# ---- Misc ----
from itertools import combinations
import glob
import matplotlib.pyplot as plt
from collections import defaultdict


Batch_list = []
adj_list = []
section_ids = ["Visium_HD", "Visium", "Xenium"]
 
paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
] 
print(section_ids)

for path_number, section_id in enumerate(section_ids):

    file_path = paths[path_number]
    print(section_id)
    adata = sc.read_h5ad(file_path)

    adata.X = csr_matrix(adata.X)
    adata.var_names_make_unique(join="++")

    adata.obs_names = [x+'_'+section_id for x in adata.obs_names]    
    
    # Constructing the spatial network
    if "Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad" in file_path:
            print("------- Visium tech ---------", file_path)
            STAligner.Cal_Spatial_Net(adata, rad_cutoff=700)
    elif "Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad" in file_path:
            print("------- Visium HD tech ---------", file_path)
            STAligner.Cal_Spatial_Net(adata, rad_cutoff=130)
    else:
            print("------- Xenium tech ---------", file_path)
            STAligner.Cal_Spatial_Net(adata, rad_cutoff=50)
            #STAligner.Stats_Spatial_Net(adata) # plot the number of spatial neighbors
    
    if "Xenium" in section_id:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    else: 
        # data is already normalised
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=10000)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    adj_list.append(adata.uns['adj'])
    Batch_list.append(adata)

adata_concat = ad.concat(Batch_list, label="slice_id", keys=section_ids)
adata_concat.obs["batch_name"] = adata_concat.obs["slice_id"].astype('category')
print('adata_concat.shape: ', adata_concat.shape)

# iter_comb is used to specify the order of integration. For example, (0, 1) means slice 0 will be algined with slice 1 as reference.

iter_comb = [(0, 1), (1, 2)]
adata_concat = STAligner.train_STAligner_subgraph(adata_concat, verbose=True, knn_neigh = 50, n_epochs = 600, iter_comb = iter_comb, 
                                                                    Batch_list=Batch_list, device=used_device)

# --- 2. BUILD NEIGHBOR graph on STAligner embedding ---

# The clusters are built off the STAligner embeddings --> setting it here 
sc.pp.neighbors(adata_concat, use_rep='STAligner', random_state=666)
            
# clustering with louvain, used to do the actual alignemnt step
sc.tl.leiden(adata_concat, random_state=666, key_added="leiden", resolution=0.2)
            
adata_concat.obs['louvain'] = adata_concat.obs['leiden']
adata_concat.uns['louvain'] = adata_concat.uns['leiden']

# Propagate Louvain cluster labels to all batch-level AnnData objects
for idx, adata_i in enumerate(Batch_list):
                adata_i.obs['louvain'] = adata_concat.obs.loc[adata_i.obs_names, 'louvain']

# --- add slice ID before alignment so output contains it ---
for idx, adata_i in enumerate(Batch_list):
                adata_i.obs["batch"] = section_ids[idx]
            
# store original coordinates for all slices
for k in range(len(Batch_list)):
                #Batch_list[k].obsm["spatial_orig"] = Batch_list[k].obsm["spatial"].copy()

                sp = Batch_list[k].obsm["spatial"]
                # force numpy array regardless of original type
                if isinstance(sp, pd.DataFrame):
                    sp = sp.to_numpy()
                else:
                    sp = np.asarray(sp)

                Batch_list[k].obsm["spatial_orig"] = sp.copy()


all_domains = adata_concat.obs["leiden"].unique().tolist()
landmark_domain = [str(d) for d in all_domains]

for comb in iter_comb:
                print(comb)
                i, j = comb[0], comb[1]
                
                # SWITECHED THE ORDER HERE !!!! for adata and slice
                
                # target slice to be aligned
                adata_target = Batch_list[j]
                # reference slice to which we align 
                adata_ref = Batch_list[i]

                # name of the slices 
                slice_target = section_ids[j]
                slice_ref = section_ids[i]
                
                aligned_coor = STAligner.ICP_align(adata_concat, adata_target, adata_ref, slice_target, slice_ref, landmark_domain)

                # ensure consistent type
                aligned_coor = np.asarray(aligned_coor)
                adata_target.obsm["spatial"] = aligned_coor

# convert spatial coordinates to numpy arrays for all slices (some are pandas DataFrames, which causes issues with downstream code that expects numpy arrays)
for k in range(len(Batch_list)):
    x = Batch_list[k].obsm["spatial"]
    Batch_list[k].obsm["spatial"] = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)


def inspect_obsm(Batch_list):
    for i, ad in enumerate(Batch_list):
        print(f"\n--- Slice {i} ---")
        for k, v in ad.obsm.items():
            print(f"{k:20s}  type={type(v)}  shape={np.shape(v)}")

inspect_obsm(Batch_list)

aligned_all = ad.concat(Batch_list, label="slice_id", keys=section_ids)
aligned_all.write_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAligner/staligner_3d_colon_results.h5ad")
