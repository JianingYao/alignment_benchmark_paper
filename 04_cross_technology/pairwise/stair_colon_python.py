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
sys.path.append("/dcs04/hicks/data/multi-sample-alignment-benchmark/envs/STAIR/lib/python3.9/site-packages")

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


def plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=None,
                  elev=20,
                  azim=180,
                  s=2):
    
    adata.obs["z_rec"] = adata.obs["batch"].map({ "slice_1": 0.0, "slice_2": 1.0}).astype(float)
    # --- extract coordinates ---
    xy = adata.obsm["transform_fine"]          # aligned 2D coordinates
    z  = adata.obs["z_rec"].astype(float).values

    # --- extract clusters ---
    clusters = adata.obs[cluster_key].astype(str).values
    unique_clusters = np.unique(clusters)

    # --- assign colors ---
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))
    cmap = {c: colors[i] for i, c in enumerate(unique_clusters)}
    C = np.array([cmap[c] for c in clusters])

    # --- unpack coordinates ---
    X = xy[:, 0]
    Y = xy[:, 1]
    Z = z

    # --- plot ---
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(X, Y, Z, c=C, s=s, alpha=0.7)
    ax.view_init(elev=elev, azim=azim)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    plt.close(fig)

def plot_two_slices_3d(adata,
                       slice_key="batch",
                       save_path=None,
                       elev=20,
                       azim=180,
                       s=3):
    """
    Plot two unaligned slices in 3D:
    - X,Y from adata.obsm["spatial"]
    - Z = slice index (0,1,...)
    - Colors = slice identity (no clusters needed)
    """

    # --- coordinates ---
    xy = adata.obsm["spatial"]
    X = xy[:, 0]
    Y = xy[:, 1]

    # --- assign Z axis based on slice identity ---
    slices = adata.obs[slice_key].astype(str)
    unique = {s:i for i, s in enumerate(sorted(slices.unique()))}
    Z = slices.map(unique).astype(float).values

    # --- colors: one per slice ---
    slice_list = list(unique.keys())
    colors = plt.cm.Set1(np.linspace(0, 1, len(slice_list)))
    cmap = {sl: colors[i] for i, sl in enumerate(slice_list)}
    C = np.array([cmap[sl] for sl in slices])

    # --- plot ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(X, Y, Z, c=C, s=s, alpha=0.85)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Slice-index Z")

    ax.view_init(elev=elev, azim=azim)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)

def run_pairwise(samples= None, outdir= None,  result_path_embeddings= None, result_path_attention= None, result_path_misc=None):
    
    used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(used_device)
    
    for subj, files in samples.items():
        
        print(f"\n=== Sample {subj} ===")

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

            tech_1 = os.path.basename(f1).replace(".h5ad", "").split("_Human")[0]
            tech_2 = os.path.basename(f2).replace(".h5ad", "").split("_Human")[0]

            keys_use = [tech_1, tech_2]
            
            # need to make unique here, or error messages downstream
            for key, slice_data in zip(keys_use, [slice_1, slice_2]):

                slice_data.var_names_make_unique(join="++")
                slice_data.obs_names = slice_data.obs_names.astype(str) + f"_{key}"
            
            """
            adata = ad.concat([slice_1, slice_2],
                                join='inner',            # only keep genes shared by all
                                label='batch',           # new column in .obs
                                keys=keys_use,
                                uns_merge='unique',      # prevent overwriting
                                merge='same',            # ensures consistent .obsm merging
                            )
            """
            adata = ad.concat({f"{tech_1}":slice_1, f"{tech_2}":slice_2}, label='batch')

            image_path_not_aligned= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/images_not_aligned" + f"/STAIR_Alignment{s1}_{subj}_vs_{s2}_{subj}_STAIR.png"
            
            plot_two_slices_3d(adata,
                       slice_key="batch",
                       save_path=image_path_not_aligned,
                       elev=20,
                       azim=180,
                       s=3)
            
            # ------- 1 Running Embeddings with STAIR ------

            # embeddings from STAIR
            # can add HVG genes here if needs 
            # batch refers to the two slices (slice_1 and slice_2)

            # --- decide if this pair includes Xenium ---

            #is_xenium = any("Xenium_V1_Human_Colon_Cancer_P2" in os.path.basename(p) for p in (f1, f2))

            # --- choose hvg to match the actual gene dimension after concat ---
            #with join="inner", adata.n_vars is the intersection gene count (e.g. 410)
            
            #hvg_use = adata.n_vars if is_xenium else min(3000, adata.n_vars)

            # it does this automatically 
            emb_align = Emb_Align(
                adata,
                batch_key="batch",
                result_path=result_path_embeddings,
                #hvg=hvg_use,
                device=used_device,
            )
            emb_align.prepare()

            #preprocessing
            emb_align.preprocess()
            emb_align.latent()
            
            #constructing the heterogeneous graph and training HGAT
            emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = keys_use,
                        n_neigh_hom = 8,
                        c_neigh_het = 0.9)
            
            # learning and integration
            emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
            adata, atte = emb_align.predict_hgat()

            path_attention= f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/attention/{s1}_vs_{s2}_attention.csv"

            # save attention weights
            atte.to_csv(path_attention)

            # clustering of spatial embedding
            adata= cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=14, key_add='STAIR')

            # clusters of the spatial embeddings (x visualisation downstream)
            sc.pp.neighbors(adata, use_rep='STAIR')
            sc.tl.umap(adata, min_dist=0.2)

            # -------- Re-construct the z-axis based on the attention scores 
            dists = sort_slices(atte) # start='s1' could add this, but this let's STAIR choose by itself 
            adata.obs['z_rec'] = adata.obs['batch'].map(dists)

            print(dists, "attention that is transformed into z-axis coordinates ")

            # ------- SPATIAL LOCATION ALIGNMENT in x-axis and y-axis -------

            keys_order = adata.obs[['batch', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['batch'].tolist()
            
            loc_align = Loc_Align(adata, batch_key='batch', batch_order=keys_order, result_path=result_path_misc)

            # slice-aligned embeddings + 2D spatial coordinates --> rotation, scaling and translation X each slice 
            loc_align.init_align( emb_key = 'STAIR',
                                            spatial_key = 'spatial',
                                            num_mnn = 1,
                                            return_result = True)
            
            # detects slice boundries and domain boundries
            loc_align.detect_fine_points(domain_key = 'STAIR', # utilizing the stair domains 
                                        slice_boundary = True,
                                        domain_boundary = True, 
                                        num_domains = 1,
                                        alpha = 500,
                                        return_result = False)
            
            # visualise the initial coarse edges 
            loc_align.plot_edge(spatial_key = 'transform_init',
                                figsize = (6,6),
                                s=2)

            # perform fine alignment (ICP)
            adata = loc_align.fine_align()
            adata.obsm['rec_3d'] = np.column_stack([adata.obsm['transform_fine'], adata.obs['z_rec']])

            # ----------------- error in data type for saving 
            # ---- fix obs dtypes so .write_h5ad doesn't choke on object columns ----

            # 1) in_tissue (this is the one crashing)
            if "in_tissue" in adata.obs.columns:
                x = adata.obs["in_tissue"]

                # unwrap [1] / array([1]) / (1,)
                if x.dtype == "object":
                    x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)

                # coerce -> numeric -> bool
                x = pd.to_numeric(x, errors="coerce").fillna(0)
                adata.obs["in_tissue"] = (x != 0)

            # 2) common integer coord columns that sometimes become object
            for col in ["array_row", "array_col"]:
                if col in adata.obs.columns:
                    x = adata.obs[col]
                    if x.dtype == "object":
                        x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)
                    adata.obs[col] = pd.to_numeric(x, errors="coerce").round().astype("Int64")

            # 3) last-resort: any remaining object columns -> string (prevents h5py string conversion error)
            obj_cols = adata.obs.columns[adata.obs.dtypes == "object"]
            if len(obj_cols) > 0:
                for c in obj_cols:
                    adata.obs[c] = adata.obs[c].astype(str)
        
            image_path= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/images" + f"/Colon_Alignment_{s1}_vs_{s2}__STAIR.png"

            plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=image_path,
                  elev=20,
                  azim=180,
                  s=2)

            adata.write(f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/adata_results/Colon_Alignment_{s1}_vs_{s2}_STAIR.h5ad")
        


outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair"
embeddings="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/embeddings"
result_path_misc="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/misc/"

paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
] 
by_technology = {"P2_cross_tech": paths}

run_pairwise(samples= by_technology, outdir= outdir,  result_path_embeddings= embeddings, result_path_misc=result_path_misc)