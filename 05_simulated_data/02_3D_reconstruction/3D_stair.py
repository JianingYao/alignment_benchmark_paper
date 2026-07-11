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
torch.manual_seed(42)              
torch.cuda.manual_seed_all(42)     

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
import argparse

def run_3d_reconstruction(adata= None,
                        output_adata=None, 
                          out_model=None, 
                          out_embeddings=None, 
                          output_align=None,  
                          dataset=None,
                          n_neigh_hom=None,
                        c_neigh_het=None, 
                        used_device=None):
        # force slice_id to string so subsetting matches key_use
        adata.obs["slice_id"] = adata.obs["slice_id"].astype(str)
 
        # for HGAT slice_order: EXACT order you want (not unique() randomness)
        key_use = sorted(adata.obs["slice_id"].unique(), key=lambda x: float(x))
        key_use = [str(x) for x in key_use]
        
        print("-----------------------", key_use, "-----------------------")
        
        # split into per-slice objects
        slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in key_use]

        # removing empty spots 
        for i, sl in enumerate(slices):
            sl.var_names_make_unique()
            sl.obs_names = sl.obs_names.astype(str) + f"_slice{i}"
            sc.pp.filter_cells(sl, min_genes=10)
            sc.pp.filter_genes(sl, min_cells=3)
            print(f"Slice {key_use[i]} after filtering: {sl.shape}")
 
        adata = ad.concat(slices, join="inner", label="batch", keys=key_use, uns_merge="unique")
        adata.obs["slice_id"] = adata.obs["batch"].astype(str)
 
        print(f"POST-CONCAT shape: {adata.shape}")
        
        # Construct the model
        # could add hvg, but we can just use all of them here --> 3000 is default
        emb_align = Emb_Align(adata, batch_key='slice_id', result_path=out_embeddings, device=used_device)
        emb_align.prepare()

        # Preprocessing
        emb_align.preprocess()
        emb_align.latent()

        # Construct the heterogeneous graph
        emb_align.prepare_hgat( spatial_key = 'spatial',
                        slice_order = key_use,
                        n_neigh_hom = n_neigh_hom,
                        c_neigh_het = c_neigh_het)

        # learning & integrating
        emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
        adata, atte = emb_align.predict_hgat()
        atte.to_csv(os.path.join(out_embeddings, f"attention_{dataset}.csv"))

        # clustering of spatial embedding
        adata = cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=6, key_add='STAIR')

        # Visualization
        #sc.pp.neighbors(adata, use_rep='STAIR')
        #sc.tl.umap(adata, min_dist=0.2)

        # 3D reconstruction using attention scores --> we are not using this here, using our-pre-defined order 
        #dists = sort_slices(atte) # start='s1' could add this, but this let's STAIR choose by itself 
        #adata.obs['z_rec'] = adata.obs['technology'].map(dists)
        #keys_order = adata.obs[['technology', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['technology'].tolist()

        loc_align = Loc_Align(adata, batch_key='slice_id', batch_order=key_use, result_path=output_align)

        loc_align.init_align(  emb_key = 'STAIR',
                                spatial_key = 'spatial',
                                num_mnn = 5)

        loc_align.detect_fine_points( domain_key = 'STAIR',
                                    slice_boundary = True,
                                    domain_boundary = False,
                                    num_domains = 1,
                                    alpha = 500,
                                    return_result = False)

        adata = loc_align.fine_align()

        # output file 
        out_h5ad = os.path.join(output_adata, f"Sim_3D_STAIR_dataset_{dataset}.h5ad")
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

    args = parse_args()

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/3D/STAIR"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)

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
    output_model = os.path.join(outdir, "model_output")
    output_embeddings = os.path.join(outdir, "embeddings")
    output_align= os.path.join(outdir, "align")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)
    os.makedirs(output_model, exist_ok=True)
    os.makedirs(output_embeddings, exist_ok=True)
    os.makedirs(output_align, exist_ok=True)  

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(used_device)

    run_3d_reconstruction(adata= adata, 
                          output_adata=output_adata,
                          out_model=output_model, 
                          out_embeddings=output_embeddings, 
                          output_align= output_align, 
                          dataset=dataset,
                          n_neigh_hom=n_neigh_hom,
                          c_neigh_het=c_neigh_het,
                          used_device= used_device)
