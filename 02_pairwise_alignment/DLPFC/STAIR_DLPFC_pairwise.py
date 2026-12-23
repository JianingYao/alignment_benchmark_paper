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


def plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=None,
                  elev=20,
                  azim=180,
                  s=2):

    adata.obs["z_rec"] = adata.obs["batch"].map({ "slice_1": 0.0, "slice_2": 1.0}).astype(float)
    xy = adata.obsm["transform_fine"]
    z  = adata.obs["z_rec"].astype(float).values

    clusters = adata.obs[cluster_key].astype(str).values
    unique_clusters = np.unique(clusters)

    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))
    cmap = {c: colors[i] for i, c in enumerate(unique_clusters)}
    C = np.array([cmap[c] for c in clusters])

    X = xy[:, 0]
    Y = xy[:, 1]
    Z = z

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

    xy = adata.obsm["spatial"]
    X = xy[:, 0]
    Y = xy[:, 1]

    slices = adata.obs[slice_key].astype(str)
    unique = {s:i for i, s in enumerate(sorted(slices.unique()))}
    Z = slices.map(unique).astype(float).values

    slice_list = list(unique.keys())
    colors = plt.cm.Set1(np.linspace(0, 1, len(slice_list)))
    cmap = {sl: colors[i] for i, sl in enumerate(slice_list)}
    C = np.array([cmap[sl] for sl in slices])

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

import numpy as np
from scipy.spatial.distance import pdist


def check_stair_movement(adata, keys_use, slice_key="batch", eps=1e-5, verbose_obsm=False):

    ref_id, moving_id = keys_use

    is_ref    = adata.obs[slice_key] == ref_id
    is_moving = adata.obs[slice_key] == moving_id

    if "spatial" not in adata.obsm or "transform_fine" not in adata.obsm:
        raise KeyError("Need adata.obsm['spatial'] and adata.obsm['transform_fine'] for movement check.")

    orig = adata.obsm["spatial"]
    fine = adata.obsm["transform_fine"]

    if orig.shape != fine.shape:
        raise ValueError(f"'spatial' and 'transform_fine' shapes differ: {orig.shape} vs {fine.shape}")

    orig_ref    = orig[is_ref]
    orig_moving = orig[is_moving]
    fine_ref    = fine[is_ref]
    fine_moving = fine[is_moving]

    disp   = fine_moving - orig_moving
    norms  = np.linalg.norm(disp, axis=1)

    mean_disp = float(np.mean(norms))
    max_disp  = float(np.max(norms))

    centroid_orig = orig_moving.mean(axis=0)
    centroid_fine = fine_moving.mean(axis=0)
    centroid_shift = float(np.linalg.norm(centroid_fine - centroid_orig))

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

    if verbose_obsm:
        print("Per-.obsm comparison (only 2D coord-like matrices):")
        for key, arr in adata.obsm.items():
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


def run_pairwise(subjects= None, outdir= None,  result_path_embeddings= None, result_path_attention= None, result_path_misc=None):

    used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(used_device)

    for subj, files in subjects.items():

        print(f"\n=== Subject {subj} ===")

        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}

        print(slices)

        for f1, f2 in combinations(files, 2):

            print(f"Aligning:\n  {os.path.basename(f1)}\n  {os.path.basename(f2)}")

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            keys_use = ['slice_1', 'slice_2']

            for key, slice_data in zip(keys_use, [slice_1, slice_2]):

                slice_data.var_names_make_unique(join="++")
                slice_data.obs_names = slice_data.obs_names.astype(str) + f"_{key}"

            adata = ad.concat([slice_1, slice_2],
                                join='inner',
                                label='batch',
                                keys=keys_use,
                                uns_merge='unique',
                                merge='same',
                            )
            image_path_not_aligned= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/images_not_aligned/" + f"/STAIR_Alignment{s1}_{subj}_vs_{s2}_{subj}_STAIR.png"
            plot_two_slices_3d(adata,
                       slice_key="batch",
                       save_path=image_path_not_aligned,
                       elev=20,
                       azim=180,
                       s=3)

            emb_align = Emb_Align(adata, batch_key='batch', result_path=result_path_embeddings, hvg=3000, device = used_device)
            emb_align.prepare()

            emb_align.preprocess()
            emb_align.latent()

            emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = keys_use,
                        n_neigh_hom = 8,
                        c_neigh_het = 0.9)

            emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
            adata, atte = emb_align.predict_hgat()

            path_attention= f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/attention/{s1}_vs_{s2}_attention.csv"

            atte.to_csv(path_attention)

            adata= cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=14, key_add='STAIR')

            sc.pp.neighbors(adata, use_rep='STAIR')
            sc.tl.umap(adata, min_dist=0.2)

            dists = sort_slices(atte)
            adata.obs['z_rec'] = adata.obs['batch'].map(dists)

            print(dists, "attention that is transformed into z-axis coordinates ")

            keys_order = adata.obs[['batch', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['batch'].tolist()

            loc_align = Loc_Align(adata, batch_key='batch', batch_order=keys_order, result_path=result_path_misc)

            loc_align.init_align( emb_key = 'STAIR',
                                            spatial_key = 'spatial',
                                            num_mnn = 1,
                                            return_result = True)

            loc_align.detect_fine_points(domain_key = 'STAIR',
                                        slice_boundary = True,
                                        domain_boundary = True,
                                        num_domains = 1,
                                        alpha = 500,
                                        return_result = False)

            loc_align.plot_edge(spatial_key = 'transform_init',
                                figsize = (6,6),
                                s=2)

            adata = loc_align.fine_align()

            adata.obsm['rec_3d'] = np.column_stack([adata.obsm['transform_fine'], adata.obs['z_rec']])

            movement_info = check_stair_movement(adata, keys_use)

            image_path= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/images/" + f"/DLPFC_Alignment{s1}_{subj}_vs_{s2}_{subj}_STAIR.png"

            plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=image_path,
                  elev=20,
                  azim=180,
                  s=2)

            adata.write(f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/adata_results/DLPFC_Alignment{s1}_{subj}_vs_{s2}_{subj}_STAIR.h5ad")

from itertools import combinations
import glob
import os

base = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/Final_processed_non_normalised"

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

    sample_id = fname.split("_")[0]
    subj = subject_map.get(sample_id)

    subjects.setdefault(subj, []).append(f)

outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/"
embeddings="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/embeddings/"
result_path_misc="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STAIR/misc/"

data_aligned= run_pairwise(subjects= subjects, outdir= outdir,  result_path_embeddings= embeddings, result_path_misc=result_path_misc)
