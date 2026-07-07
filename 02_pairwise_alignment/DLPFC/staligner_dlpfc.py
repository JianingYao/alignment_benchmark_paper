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
            section_ids  = ["slice_1", "slice_2"]

            #------- loop to Cal_spatial_net, normalize, and get HVG for each slice ----- (STAligner standard pre-processing)
            for key, mouse_slice_data in zip(section_ids, [slice_1, slice_2]):

                # Make var_names unique (tutorial fix)
                mouse_slice_data.var_names_make_unique(join="++")

                # CRITICAL: make obs_names slice-unique
                mouse_slice_data.obs_names = [x + '_' + key for x in mouse_slice_data.obs_names]

                # Constructing the spatial network
                STAligner.Cal_Spatial_Net(mouse_slice_data, rad_cutoff=150) # the spatial network are saved in adata.uns[‘adj’]
                # STAligner.Stats_Spatial_Net(adata) # plot the number of spatial neighbors
                
                #using seurat, we just set the log1p base to None to indicate that data is already log1p transformed
                if "log1p" not in mouse_slice_data.uns:
                    mouse_slice_data.uns["log1p"] = {}

                mouse_slice_data.uns["log1p"].setdefault("base", None)
             
                # data is already normalised
                sc.pp.highly_variable_genes(mouse_slice_data, flavor="seurat", n_top_genes=10000)

                """
                sc.pp.normalize_total(mouse_slice_data, target_sum=1e4)
                sc.pp.log1p(mouse_slice_data)
                #print(mouse_slice_data.obs.shape, mouse_slice_data.var.shape)
                 """
                # subsets it to only genes that are HGV
                mouse_slice_data = mouse_slice_data[:, mouse_slice_data.var['highly_variable']]
                #print(mouse_slice_data.obs.shape, mouse_slice_data.var.shape) --> does not remove any genes here, as we only have approx. 150 with merfish

                adj_list.append(mouse_slice_data.uns['adj'])
                Batch_list.append(mouse_slice_data)
            
            # concatenating the datasets together 
            adata_concat = ad.concat(Batch_list, label="slice_name", keys=section_ids)
            adata_concat.obs["batch_name"] = adata_concat.obs["slice_name"].astype('category')

            # ------- 1. TRAIN STAligner MODEL to get the joint embedding -----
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

            # check that slices are aligned and moved

            # 1. Reference slice should NOT change
            ref_unchanged = np.allclose(
                adata_ref.obsm["spatial"],
                adata_ref.obsm["spatial_orig"]
            )
            print("Reference unchanged? -->", ref_unchanged)

            # 2. Target slice SHOULD change
            target_changed = not np.allclose(
                adata_target.obsm["spatial"],
                adata_target.obsm["spatial_orig"]
            )
            print("Target changed? -->", target_changed)

            # 3. Spot count sanity check
            print("Ref spots:", adata_ref.n_obs, " | Orig:", adata_ref.obsm["spatial_orig"].shape[0])
            print("Tgt spots:", adata_target.n_obs, " | Orig:", adata_target.obsm["spatial_orig"].shape[0])

            aligned_pair.write(output_adata + f"/DLPFC_Alignment{s1}_{subj}_vs_{s2}_{subj}_STAligner.h5ad")
            
            print(f"Merfish Alignment{s1} vs {s2} - STAligner")

            path_name_image= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAligner/images" + f"/Visium_Alignment{s1} vs {s2} - STAligner.png"

            title_plot=f"/Merfish Alignment{s1} vs {s2}"

            plot_staligner_alignment(adata_target, adata_ref, save_path=path_name_image, title="STAligner Alignment")
                        

# loading all mice into the dataset
base = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/Final_processed_data"

subject_map = {
    "151507": "Br5292",
    "151508": "Br5292",
    "151509": "Br5292",
    "151510": "Br5292",
    "151669": "Br5595",
    "151670": "Br5595",
    "151671": "Br5595",
    "151672": "Br5595",
    "151673": "Br8100",
    "151674": "Br8100",
    "151675": "Br8100",
    "151676": "Br8100",
}

subjects={}

for f in sorted(glob.glob(f"{base}/*_preprocessed.h5ad")):

    fname = os.path.basename(f)

    sample_id = fname.split("_")[0]   # "151507"
    subj = subject_map.get(sample_id)

    subjects.setdefault(subj, []).append(f)

outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAligner"
output_adata= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAligner/adata_results"

run_pairwise(subjects, outdir, output_adata=output_adata)
