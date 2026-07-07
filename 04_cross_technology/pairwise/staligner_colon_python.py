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

def plot_staligner_alignment(adata_target, adata_ref, save_path=None, title="STAligner Alignment"):
    """
    pairs: list or array of (i,j) index pairs after MNN/ICP alignment
           where i indexes adata_target spots
                 j indexes adata_ref spots
    """

    import matplotlib.pyplot as plt
    import numpy as np

    X1 = adata_target.obsm['spatial']
    X2 = adata_ref.obsm['spatial']

    x1, y1 = X1[:,0], X1[:,1]
    x2, y2 = X2[:,0], X2[:,1]

    # ---- PLOT ----
    plt.figure(figsize=(6,6))

    # points – same style as your original function
    plt.scatter(x1, y1, s=5, c='blue', alpha=0.6, label='slice 1')
    plt.scatter(x2, y2, s=5, c='red',  alpha=0.6, label='slice 2')

    plt.legend()
    plt.title(title)
    plt.gca().set_aspect('equal', 'box')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
def run_pairwise(subjects= None, outdir= None, out_image=None, output_adata=None):
    
    for subj, files in subjects.items():
        
        print(f"\n=== Subject {subj} ===")

        # load all slices
        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}
        
        print(slices)

        # iterate through all pairwise comparisons
        for f1, f2 in combinations(files, 2):

            print(f"Aligning:\n  {os.path.basename(f1)}\n  {os.path.basename(f2)}")

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            Batch_list = []
            adj_list = []

            tech_1 = os.path.basename(f1).replace(".h5ad", "").split("_Human")[0]
            tech_2 = os.path.basename(f2).replace(".h5ad", "").split("_Human")[0]

            section_ids = [tech_1, tech_2]

            #------- loop to Cal_spatial_net, normalize, and get HVG for each slice ----- (STAligner standard pre-processing)
            for key, colon_slice_data, fpath in zip(section_ids,[slice_1, slice_2],[f1, f2]):
                print(key,colon_slice_data,fpath  )

                colon_slice_data.X = csr_matrix(colon_slice_data.X)
                colon_slice_data.var_names_make_unique(join="++")

                # make spot name unique
                colon_slice_data.obs_names = [x+'_'+ key for x in colon_slice_data.obs_names]

                # Constructing the spatial network
                if "Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad" in fpath:
                    print("------- Visium tech ---------", fpath)
                    STAligner.Cal_Spatial_Net(colon_slice_data, rad_cutoff=700)
                elif "Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad" in fpath:
                    print("------- Visium HD tech ---------", fpath)
                    STAligner.Cal_Spatial_Net(colon_slice_data, rad_cutoff=130)
                else:
                    print("------- Xenium tech ---------", fpath)
                    STAligner.Cal_Spatial_Net(colon_slice_data, rad_cutoff=50)
                # STAligner.Stats_Spatial_Net(adata) # plot the number of spatial neighbors
                
                if "Xenium" in fpath:
                    # for Xenium, we skip HVG selection and use all genes, since it has fewer genes
                    sc.pp.normalize_total(colon_slice_data, target_sum=1e4)
                    sc.pp.log1p(colon_slice_data)

                else: 
                    # data is already normalised
                    sc.pp.highly_variable_genes(colon_slice_data, flavor="seurat_v3", n_top_genes=10000)
                    sc.pp.normalize_total(colon_slice_data, target_sum=1e4)
                    sc.pp.log1p(colon_slice_data)

                    colon_slice_data = colon_slice_data[:, colon_slice_data.var['highly_variable']]

                adj_list.append(colon_slice_data.uns['adj'])
                Batch_list.append(colon_slice_data)
            
            # concatenating the datasets together 
            adata_concat = ad.concat(Batch_list, label="slice_name", keys=section_ids)
            # don't filter for cells which might be empty, tutorial doesn't do this
            adata_concat.obs["batch_name"] = adata_concat.obs["slice_name"].astype('category')

            # ------- 1. TRAIN STAligner MODEL to get the joint embedding -----
            print("Training STAligner model...")
            # Here, to reduce GPU memory usage, each slice is considered as a subgraph for training.
            # here we are generating the embeddings and they are stored into the adata_concat file 
            # embeddings are in adata_concat.obs["STAligner"]
            iter_comb = [(0, 1)]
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
            
            #-------- 3 ALIGN EACH SLICE TO THE REFERENCE slice based on ICP algorithm

            # this is done with ICP, and we define a landmark region and align to there
            # this is a rigid alignment and used MNN info from the embeddings 

            # --- add slice ID before alignment so output contains it ---
            for idx, adata_i in enumerate(Batch_list):
                adata_i.obs["batch"] = section_ids[idx]
            
            # store original coordinates for all slices
            for k in range(len(Batch_list)):
                Batch_list[k].obsm["spatial_orig"] = Batch_list[k].obsm["spatial"].copy()
            
            # iter_comb is used to specify the order of integration. For example, (0, 1) means slice 0 will be algined with slice 1 as reference.
            iter_comb = [(0, 1)]

            all_domains = adata_concat.obs["leiden"].unique().tolist()
            landmark_domain = [str(d) for d in all_domains]

            for comb in iter_comb:
                print(comb)
                i, j = comb[0], comb[1]
                
                # target slice to be aligned
                adata_target = Batch_list[i]
                # reference slice to which we align 
                adata_ref = Batch_list[j]

                # name of the slices 
                slice_target = section_ids[i]
                slice_ref = section_ids[j]
                
                aligned_coor = STAligner.ICP_align(adata_concat, adata_target, adata_ref, slice_target, slice_ref, landmark_domain)

                adata_target.obsm["spatial"] = aligned_coor

            aligned_pair = ad.concat([adata_target, adata_ref])

            # ----------------- error in data type for saving 
            # ---- fix obs dtypes so .write_h5ad doesn't choke on object columns ----

            # 1) in_tissue (this is the one crashing)
            if "in_tissue" in aligned_pair.obs.columns:
                x = aligned_pair.obs["in_tissue"]

                # unwrap [1] / array([1]) / (1,)
                if x.dtype == "object":
                    x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)

                # coerce -> numeric -> bool
                x = pd.to_numeric(x, errors="coerce").fillna(0)
                aligned_pair.obs["in_tissue"] = (x != 0)

            # 2) common integer coord columns that sometimes become object
            for col in ["array_row", "array_col"]:
                if col in aligned_pair.obs.columns:
                    x = aligned_pair.obs[col]
                    if x.dtype == "object":
                        x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)
                    aligned_pair.obs[col] = pd.to_numeric(x, errors="coerce").round().astype("Int64")

            # 3) last-resort: any remaining object columns -> string (prevents h5py string conversion error)
            obj_cols = aligned_pair.obs.columns[aligned_pair.obs.dtypes == "object"]
            if len(obj_cols) > 0:
                for c in obj_cols:
                    aligned_pair.obs[c] = aligned_pair.obs[c].astype(str)

            # check that slices are aligned and moved
            aligned_pair.write(output_adata + f"/Colon_Alignment{s1}_vs_{s2}_STAligner.h5ad")
            print(f"Colon Alignment{s1} vs {s2} - STAligner")

            path_name_image= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/STAligner/images" + f"/Visium_Alignment{s1} vs {s2} - STAligner.png"

            title_plot=f"/Colon Alignment{s1} vs {s2}"
            plot_staligner_alignment(adata_target, adata_ref, save_path=path_name_image, title="STAligner Alignment")
                        

outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/STAligner"
output_adata= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/STAligner/adata_results"

paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
] 
by_technology = {"P2_cross_tech": paths}

run_pairwise(by_technology, outdir, output_adata=output_adata)
