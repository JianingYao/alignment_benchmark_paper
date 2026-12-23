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
sys.path.append("/dcs04/hicks/data/multi-sample-alignment-benchmark/envs/STAIR/lib/python3.9/site-packages")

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


def run_pairwise(samples= None, outdir= None,  result_path_embeddings= None, result_path_attention= None, result_path_misc=None):

    used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(used_device)

    for subj, files in samples.items():

        print(f"\n=== Sample {subj} ===")

        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}

        print(slices)

        for f1, f2 in combinations(files, 2):

            print(f"Aligning:\n  {os.path.basename(f1)}\n  {os.path.basename(f2)}")

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            tech_1 = os.path.basename(f1).replace(".h5ad", "").split("_Human")[0]
            tech_2 = os.path.basename(f2).replace(".h5ad", "").split("_Human")[0]

            keys_use = [tech_1, tech_2]

            for key, slice_data in zip(keys_use, [slice_1, slice_2]):

                slice_data.var_names_make_unique(join="++")
                slice_data.obs_names = slice_data.obs_names.astype(str) + f"_{key}"

            adata = ad.concat({f"{tech_1}":slice_1, f"{tech_2}":slice_2}, label='batch')

            image_path_not_aligned= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/images_not_aligned" + f"/STAIR_Alignment{s1}_{subj}_vs_{s2}_{subj}_STAIR.png"

            plot_two_slices_3d(adata,
                       slice_key="batch",
                       save_path=image_path_not_aligned,
                       elev=20,
                       azim=180,
                       s=3)

            emb_align = Emb_Align(
                adata,
                batch_key="batch",
                result_path=result_path_embeddings,
                device=used_device,
            )
            emb_align.prepare()

            emb_align.preprocess()
            emb_align.latent()

            emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = keys_use,
                        n_neigh_hom = 8,
                        c_neigh_het = 0.9)

            emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
            adata, atte = emb_align.predict_hgat()

            path_attention= f"/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stair/attention/{s1}_vs_{s2}_attention.csv"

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

            if "in_tissue" in adata.obs.columns:
                x = adata.obs["in_tissue"]

                if x.dtype == "object":
                    x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)

                x = pd.to_numeric(x, errors="coerce").fillna(0)
                adata.obs["in_tissue"] = (x != 0)

            for col in ["array_row", "array_col"]:
                if col in adata.obs.columns:
                    x = adata.obs[col]
                    if x.dtype == "object":
                        x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)
                    adata.obs[col] = pd.to_numeric(x, errors="coerce").round().astype("Int64")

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
