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

def plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=None,
                  elev=20,
                  azim=180,
                  s=2):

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
    #plt.show()

    plt.close(fig)

import numpy as np
from scipy.spatial.distance import pdist

def check_stair_movement(adata, keys_use, slice_key="batch", eps=1e-5, verbose_obsm=False):
    """
    Check how much the 'moving' slice actually moved between
    adata.obsm['spatial'] and adata.obsm['transform_fine'].

    Parameters
    ----------
    adata : AnnData
        STAIR output with 'spatial' and 'transform_fine' in .obsm
    keys_use : list/tuple of length 2
        [ref_id, moving_id] values used in ad.concat(..., label=slice_key, keys=keys_use)
    slice_key : str
        obs column that stores slice IDs (e.g. "batch")
    eps : float
        Threshold to decide if movement is non-trivial
    verbose_obsm : bool
        If True, print which 2D .obsm entries stayed identical to original coords
    """

    ref_id, moving_id = keys_use

    is_ref    = adata.obs[slice_key] == ref_id
    is_moving = adata.obs[slice_key] == moving_id

    # Original and aligned 2D coordinates
    if "spatial" not in adata.obsm or "transform_fine" not in adata.obsm:
        raise KeyError("Need adata.obsm['spatial'] and adata.obsm['transform_fine'] for movement check.")

    orig = adata.obsm["spatial"]
    fine = adata.obsm["transform_fine"]

    # Just to be safe
    if orig.shape != fine.shape:
        raise ValueError(f"'spatial' and 'transform_fine' shapes differ: {orig.shape} vs {fine.shape}")

    orig_ref    = orig[is_ref]
    orig_moving = orig[is_moving]
    fine_ref    = fine[is_ref]
    fine_moving = fine[is_moving]

    # --- basic displacement stats for moving slice ---
    disp   = fine_moving - orig_moving
    norms  = np.linalg.norm(disp, axis=1)

    mean_disp = float(np.mean(norms))
    max_disp  = float(np.max(norms))

    # centroid shift of moving slice
    centroid_orig = orig_moving.mean(axis=0)
    centroid_fine = fine_moving.mean(axis=0)
    centroid_shift = float(np.linalg.norm(centroid_fine - centroid_orig))

    # pairwise distance correlation: 1 ≈ pure rigid transform (no distortion)
    d_orig = pdist(orig_moving)
    d_fine = pdist(fine_moving)
    if np.allclose(d_orig, 0) or np.allclose(d_fine, 0):
        dist_corr = 1.0
    else:
        dist_corr = float(np.corrcoef(d_orig, d_fine)[0, 1])

    moved = (mean_disp > eps) or (centroid_shift > eps)

    print("\n=== STAIR MOVEMENT CHECK ===")
    print(f"Mean displacement:      {mean_disp:.6f}")
    print(f"Max displacement:       {max_disp:.6f}")
    print(f"Centroid shift:         {centroid_shift:.6f}")
    print(f"Distance correlation:   {dist_corr:.6f}")
    print(f"Moved?                  --> {moved}")
    print("====================================\n")

    # Optional: see which 2D obsm entries match original spatial coords
    if verbose_obsm:
        print("Per-.obsm comparison (only 2D coord-like matrices):")
        for key, arr in adata.obsm.items():
            # only compare arrays with same shape as 'spatial'
            if arr.shape == orig.shape:
                same = np.allclose(arr[is_moving], orig_moving, atol=eps, rtol=eps)
                print(f"  {key:<20} unchanged? {same}")

    return {
        "mean_disp": mean_disp,
        "max_disp": max_disp,
        "centroid_shift": centroid_shift,
        "dist_corr": dist_corr,
        "moved": moved,
    }


import STAIR.emb_alignment as emb_alignment
from torch.utils.data import DataLoader
# --- Monkeypatch: force drop_last=True in Emb_Align.preprocess() ---
_original_preprocess = emb_alignment.Emb_Align.preprocess

def _patched_preprocess(self, lr=1e-3, weight_decay=0.0, epoch_ae=100, batch_size=128, plot=False):
    """Wrapper that forces DataLoader(drop_last=True) inside preprocess."""
    # Temporarily replace DataLoader with version that forces drop_last=True
    original_dataloader = emb_alignment.DataLoader if hasattr(emb_alignment, 'DataLoader') else DataLoader

    def _forced_loader(*args, **kwargs):
        kwargs["drop_last"] = True
        return original_dataloader(*args, **kwargs)

    # Inject patched loader
    emb_alignment.DataLoader = _forced_loader

    # Run original preprocess()
    out = _original_preprocess(self, lr, weight_decay, epoch_ae, batch_size, plot)

    # Restore DataLoader
    emb_alignment.DataLoader = original_dataloader

    return out

# 
emb_alignment.Emb_Align.preprocess = _patched_preprocess

def run_pairwise(mice= None, outdir= None,  result_path_embeddings= None, result_path_attention= None, result_path_misc=None):

    used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(used_device)

    for mouse, files in mice.items():

        print(f"\n=== Mouse {mouse} ===")

        # load all slices
        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}

        # iterate through all pairwise comparisons
        for f1, f2 in combinations(files, 2):

            print(f1,f2)
            
            # ----- Data import ------

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            keys_use = ['slice_1', 'slice_2']
            
            # are in different names due to merfish preprocessing
            slice_1.obsm["spatial"] = slice_1.obs[["coord_x", "coord_y"]].to_numpy()
            slice_2.obsm["spatial"] = slice_2.obs[["coord_x", "coord_y"]].to_numpy()
            
            adata = ad.concat([slice_1, slice_2],
                                join='inner',            # only keep genes shared by all
                                label='batch',           # new column in .obs
                                keys=keys_use,
                                uns_merge='unique',      # prevent overwriting
                                merge='same',            # ensures consistent .obsm merging
                            )
            
            # ------- 1 Running Embeddings with STAIR ------

            # embeddings from STAIR
            # can add HVG genes here if needs (not our case for merfish)
            # batch refers to the two slices (slice_1 and slice_2)
            emb_align = Emb_Align(adata, batch_key='batch', result_path=result_path_embeddings, device = used_device) # hvg=400,
            emb_align.prepare()

            #preprocessing
            print("N =", adata.n_obs, "  128 | N ?", adata.n_obs % 128)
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

            path_attention= f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAIR/attention/{s1}_vs_{s2}_attention.csv"

            # save attention weights
            atte.to_csv(path_attention)


            # clustering of spatial embedding
            adata= cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=10, key_add='STAIR')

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
            loc_align.detect_fine_points(domain_key = 'STAIR',
                                        slice_boundary = True,
                                        domain_boundary = True, #used cluster from STAIR emb.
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
            
            # checks for me :
            movement_info = check_stair_movement(adata, keys_use)

            image_path= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAIR/images/" + f"/Merfish Alignment{s1} vs {s2} - STAIR.png"

            plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=image_path,
                  elev=20,
                  azim=180,
                  s=2)

            adata.write(f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAIR/adata_results/Merfish_Alignment_{s1}_{mouse}_vs_{s2}_{mouse}_STAIR.h5ad")

# loading all mice into the dataset
base = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/mouse_hypothalamic_preoptic_merfish/non_normalised"

mice = {}
for f in sorted(glob.glob(f"{base}/mouse_*_qc_filtered.h5ad")):
    fname = os.path.basename(f)
    mouse = fname.split("_")[1]     
    mice.setdefault(mouse, []).append(f)

embeddings="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAIR/embdeddings/"
result_path_misc="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAIR/misc/"

run_pairwise(mice= mice, outdir= None,  result_path_embeddings= embeddings, result_path_misc=result_path_misc)