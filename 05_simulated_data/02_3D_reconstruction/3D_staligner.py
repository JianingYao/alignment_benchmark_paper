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
import argparse
from collections import defaultdict

def run_3d_reconstruction(adata= None, radcutoff=None, out_file=None, dataset=None):

    Batch_list = []
    adj_list = []

    adata.obs["slice_id"] = adata.obs["slice_id"].astype(str)
    section_ids = adata.obs["slice_id"].unique()
    print(section_ids)

    #section_ids = [0,1,2,3,4,5,6,7,8,9]
    section_ids = [str(i) for i in range(10)]
    print(section_ids)

    for section_id in section_ids:

        print(section_id)
        adata_section = adata[adata.obs["slice_id"] == section_id].copy()

        print(adata_section.shape)

        # preprocessing needed for STAligner
        sc.pp.filter_cells(adata_section, min_genes=10)
        sc.pp.filter_genes(adata_section, min_cells=3)

        adata_section.X = csr_matrix(adata_section.X)
        adata_section.var_names_make_unique(join="++")

        # make spot name unique
        adata_section.obs_names = [x+'_'+ str(section_id) for x in adata_section.obs_names]

        # Constructing the spatial network
        STAligner.Cal_Spatial_Net(adata_section, rad_cutoff=radcutoff) # the spatial network are saved in adata.uns[‘adj’]
        #ST_utils.Stats_Spatial_Net(adata) # plot the number of spatial neighbors

        # Normalization
        #sc.pp.highly_variable_genes(adata_section, flavor="seurat_v3", n_top_genes=10000)
        sc.pp.normalize_total(adata_section, target_sum=1e4)
        sc.pp.log1p(adata_section)

        #adata_section = adata_section[:, adata_section.var['highly_variable']] #--> we don't select any as this is a merfish dataset (few genes)
        adj_list.append(adata_section.uns['adj'])
        Batch_list.append(adata_section)

    adata_concat = sc.concat(Batch_list, label="batch_name", keys=section_ids)
    adata_concat.obs["batch_name"] = adata_concat.obs["batch_name"].astype("category")

    # make sure slice_id is string
    adata_concat.obs["slice_id"] = adata_concat.obs["slice_id"].astype(str)
        
    print('adata_concat.shape: ', adata_concat.shape)

    n = 10
    iter_comb = [(i, i+1) for i in range(n-1)]

    adata_concat = STAligner.train_STAligner_subgraph(adata_concat, verbose=True, 
                                                    knn_neigh = 50, n_epochs = 600, 
                                                    iter_comb = iter_comb, 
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
                    adata_i.obs["domain"] = adata_i.obs["louvain"].astype(str)
                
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
                    
                    # SWITCHED THE ORDER HERE !!!! for adata and slice
                    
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


    def inspect_obsm(Batch_list):
        for i, ad in enumerate(Batch_list):
            print(f"\n--- Slice {i} ---")
            for k, v in ad.obsm.items():
                print(f"{k:20s}  type={type(v)}  shape={np.shape(v)}")

    inspect_obsm(Batch_list)

    aligned_all = ad.concat(Batch_list, label="slice_id", keys=section_ids)
    out_h5ad = os.path.join(output_adata, f"Sim_3D_STAligner_dataset_{dataset}.h5ad")
    aligned_all.write(out_h5ad)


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

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/3D/STAligner"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    
    # ---- choose rad_cutoff based on dataset type ----
    if dataset.startswith("bins_"):
        rad_cutoff = 20
    elif dataset.startswith("spots_"):
        rad_cutoff = 150
    elif dataset.startswith("cell_obs_sectioned_"):
        rad_cutoff = 60
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")
    output_images = os.path.join(outdir, "images")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_3d_reconstruction(
        adata= adata, radcutoff=rad_cutoff, out_file=base_outdir, dataset=dataset)