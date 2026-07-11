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
import argparse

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
    # Map the two slice IDs to z=0 and z=1
    slice_ids = adata.obs["slice_id"].unique()
    slice_map = {slice_ids[0]: 0, slice_ids[1]: 1}
    z = adata.obs["slice_id"].map(slice_map).astype(float).values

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
    Z = 0.70 # scale z for better visualization (adjust as needed)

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

emb_alignment.Emb_Align.preprocess = _patched_preprocess


def run_pairwise(data= None, outdir_data= None,  result_path_embeddings= None, 
                 result_path_attention= None, image_path= None,
                 result_path_misc=None, n_neigh_hom=None,
                 c_neigh_het=None, data_type=None):

    used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(used_device)

    slice_id_key="slice_id"
    
    # ---- split into per-slice objects ----
    slice_ids = sorted(data.obs[slice_id_key].unique().tolist())

    slices = {}
    for sid in slice_ids:
        ad_i = data[data.obs[slice_id_key] == sid].copy()
   
        slices[sid] = ad_i

    print(f"Found {len(slice_ids)} slices: {slice_ids}")
 
    # ---- all pairwise alignments ----
    for sid1, sid2 in combinations(slice_ids, 2):
            print(f"\n=== Pair: {sid1} vs {sid2} ===")

            slice_1 = slices[sid1].copy()
            slice_2 = slices[sid2].copy()

            sc.pp.filter_cells(slice_1, min_genes=10)
            sc.pp.filter_genes(slice_1, min_cells=3)

            sc.pp.filter_cells(slice_2, min_genes=10)
            sc.pp.filter_genes(slice_2, min_cells=3)

            slice_1.var_names_make_unique()
            slice_2.var_names_make_unique()

            keys_use = [f"slice_{sid1}", f"slice_{sid2}"]
            keys_order = [f"slice_{sid1}", f"slice_{sid2}"]

            adata = ad.concat([slice_1, slice_2],
                                join='inner',            # only keep genes shared by all
                                label='batch',           # new column in .obs
                                keys=keys_use,
                                uns_merge='unique'      # prevent overwriting
                            )
            
            # ------- 1 Running Embeddings with STAIR ------

            # embeddings from STAIR
            #hvg_use = adata.n_vars  # 556 here --> under 3000 Stair uses all genes

            emb_align = Emb_Align(
                adata,
                batch_key='batch',
                result_path=result_path_embeddings,
                device=used_device
            )
            emb_align.prepare()

            #preprocessing
            print("N =", adata.n_obs, "  128 | N ?", adata.n_obs % 128)
            emb_align.preprocess()
            emb_align.latent()
            
            #constructing the heterogeneous graph and training HGAT
            emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = keys_use,
                        n_neigh_hom = n_neigh_hom,
                        c_neigh_het = c_neigh_het)
            
            # learning and integration
            emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
            adata, atte = emb_align.predict_hgat()

            path_attention = os.path.join(result_path_attention, f"{sid1}_vs_{sid2}_attention.csv")
            atte.to_csv(path_attention)

            # clustering of spatial embedding
            adata= cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=6, key_add='STAIR')

            # clusters of the spatial embeddings (x visualisation downstream)
            sc.pp.neighbors(adata, use_rep='STAIR')
            sc.tl.umap(adata, min_dist=0.2)
            """
            # -------- Re-construct the z-axis based on the attention scores 
            dists = sort_slices(atte) # start='s1' could add this, but this let's STAIR choose by itself 
            adata.obs['z_rec'] = adata.obs['batch'].map(dists)

            print(dists, "attention that is transformed into z-axis coordinates ")

            # ------- SPATIAL LOCATION ALIGNMENT in x-axis and y-axis -------

            keys_order = adata.obs[['batch', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['batch'].tolist()
            """
            loc_align = Loc_Align(adata, batch_key='batch', batch_order=keys_order, result_path=result_path_misc)

            # slice-aligned embeddings + 2D spatial coordinates --> rotation, scaling and translation X each slice 
            loc_align.init_align( emb_key = 'STAIR',
                                            spatial_key = 'spatial',
                                            num_mnn = 5)

            loc_align.detect_fine_points(domain_key = 'STAIR',
                               slice_boundary = True,
                               domain_boundary = False,
                               num_domains = 1,
                               alpha = 500,
                               return_result = False)
            
            # perform fine alignment (ICP)
            adata = loc_align.fine_align()
            #adata.obsm['rec_3d'] = np.column_stack([adata.obsm['transform_fine'], adata.obs['z_rec']])

            image_path_file = os.path.join(image_path, f"Alignment_{sid1}_vs_{sid2}_STAIR.png")

            plot_stair_3d(adata,
                  cluster_key="STAIR",
                  save_path=image_path_file,
                  elev=20,
                  azim=180,
                  s=2)

            out_h5ad = os.path.join(outdir_data, f"Alignment_{sid1}_vs_{sid2}_STAIR.h5ad")
            adata.write(out_h5ad)
            
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        help="Dataset name without extension (e.g. bins_X, bins_Y, spots_Z)",
    )
    return ap.parse_args()


if __name__ == "__main__":
    import os
    import scanpy as sc

    args = parse_args()

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/pairwise/STAIR"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    
    # ---- choose rad_cutoff based on dataset type ----
    if dataset.startswith("bins_"):
        n_neigh_hom = 4
        c_neigh_het=0.97
        data_type="bins"
    elif dataset.startswith("spots_"):
        n_neigh_hom = 8
        c_neigh_het=0.9
        data_type="spots"
    elif dataset.startswith("cell_obs_sectioned_"):
        n_neigh_hom = 8
        c_neigh_het=0.9
        data_type="cell_obs_sectioned"
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")
    
    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")
    output_embeddings = os.path.join(outdir, "embeddings")
    output_images = os.path.join(outdir, "images")
    output_attention = os.path.join(outdir, "attention")
    output_misc = os.path.join(outdir, "misc")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)
    os.makedirs(output_embeddings, exist_ok=True)
    os.makedirs(output_images, exist_ok=True)
    os.makedirs(output_attention, exist_ok=True)
    os.makedirs(output_misc, exist_ok=True)

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_pairwise(data=adata, 
                 outdir_data= output_adata,  
                 result_path_embeddings= output_embeddings, 
                 result_path_attention= output_attention, 
                 image_path= output_images,
                 result_path_misc=output_misc, 
                 n_neigh_hom=n_neigh_hom,
                 c_neigh_het=c_neigh_het, 
                 data_type=data_type)