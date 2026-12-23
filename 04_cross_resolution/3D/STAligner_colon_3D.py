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

    if "Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad" in file_path:
            print("------- Visium tech ---------", file_path)
            STAligner.Cal_Spatial_Net(adata, rad_cutoff=700)
    elif "Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad" in file_path:
            print("------- Visium HD tech ---------", file_path)
            STAligner.Cal_Spatial_Net(adata, rad_cutoff=130)
    else:
            print("------- Xenium tech ---------", file_path)
            STAligner.Cal_Spatial_Net(adata, rad_cutoff=50)

    if "Xenium" in section_id:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    else:
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=10000)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    adj_list.append(adata.uns['adj'])
    Batch_list.append(adata)

adata_concat = ad.concat(Batch_list, label="slice_id", keys=section_ids)
adata_concat.obs["batch_name"] = adata_concat.obs["slice_id"].astype('category')
print('adata_concat.shape: ', adata_concat.shape)

iter_comb = [(0, 1), (1, 2)]
adata_concat = STAligner.train_STAligner_subgraph(adata_concat, verbose=True, knn_neigh = 50, n_epochs = 600, iter_comb = iter_comb,
                                                                    Batch_list=Batch_list, device=used_device)

sc.pp.neighbors(adata_concat, use_rep='STAligner', random_state=666)

sc.tl.leiden(adata_concat, random_state=666, key_added="leiden", resolution=0.2)

adata_concat.obs['louvain'] = adata_concat.obs['leiden']
adata_concat.uns['louvain'] = adata_concat.uns['leiden']

for idx, adata_i in enumerate(Batch_list):
                adata_i.obs['louvain'] = adata_concat.obs.loc[adata_i.obs_names, 'louvain']

for idx, adata_i in enumerate(Batch_list):
                adata_i.obs["batch"] = section_ids[idx]

for k in range(len(Batch_list)):

                sp = Batch_list[k].obsm["spatial"]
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

                adata_target = Batch_list[j]
                adata_ref = Batch_list[i]

                slice_target = section_ids[j]
                slice_ref = section_ids[i]

                aligned_coor = STAligner.ICP_align(adata_concat, adata_target, adata_ref, slice_target, slice_ref, landmark_domain)

                aligned_coor = np.asarray(aligned_coor)
                adata_target.obsm["spatial"] = aligned_coor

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
