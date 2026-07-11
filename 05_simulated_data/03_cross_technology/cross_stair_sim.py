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
import argparse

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
used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run_pairwise(adata=None,
                 output_adata=None,
                output_model=None,
                key_order=None,
                slice_number=None):

    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in key_order]

    for i, sl in enumerate(slices):
            sl.var_names_make_unique()
            sl.obs_names = sl.obs_names.astype(str) + f"_slice{i}"
            sc.pp.filter_cells(sl, min_genes=10)
            sc.pp.filter_genes(sl, min_cells=3)

    adata = ad.concat(slices, join="inner", label="batch", keys=key_order, uns_merge="unique")
    adata.obs["slice_id"] = adata.obs["batch"].astype(str)

    # for HGAT slice_order: EXACT order you want (not unique() randomness)
    print("----------------------- ORDER", key_order, "-----------------------")
    print("----------------------- ORDER", adata.obs["slice_id"].unique(), "-----------------------")

    # Construct the model
    emb_align = Emb_Align(adata, batch_key='batch', result_path=output_model, device=used_device)
    emb_align.prepare()

    # Preprocessing
    emb_align.preprocess()
    emb_align.latent()

    # Construct the heterogeneous graph
    emb_align.prepare_hgat( spatial_key = 'spatial',
                            slice_order = key_order)

    # learning & integrating
    emb_align.train_hgat(gamma = 0.8, epoch_hgat = 150)
    adata, atte = emb_align.predict_hgat()
    atte.to_csv(f'{output_model}/attention.csv')

    # clustering of spatial embedding
    adata = cluster_func(adata, clustering='mclust', use_rep='STAIR', cluster_num=6, key_add='STAIR')

    # Visualization
    sc.pp.neighbors(adata, use_rep='STAIR')
    sc.tl.umap(adata, min_dist=0.2)

    # 3D reconstruction using attention scores
    #dists = sort_slices(atte) # start='s1' could add this, but this let's STAIR choose by itself 
    #adata.obs['z_rec'] = adata.obs['technology'].map(dists)

    #keys_order = adata.obs[['technology', 'z_rec']].drop_duplicates().sort_values('z_rec', ascending=False)['technology'].tolist()

    loc_align = Loc_Align(adata, batch_key='batch', batch_order=key_order, result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/3D/STAIR")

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

    out_h5ad = os.path.join(output_adata, f"Sim_Alignment_stair_cross_tech_slice_{slice_number}.h5ad")
    print(out_h5ad)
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
    suffix = args.dataset  # "X", "Y", or "Z"
 
    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/cross_tech/stair"
 
    tech_configs = [
        ("bins",               f"bins_{suffix}",               20),
        ("cell_obs_sectioned", f"cell_obs_sectioned_{suffix}",  60),
        ("spots",              f"spots_{suffix}",              150),
    ]
 
    # load all three techs
    tech_adatas = {}
    for tech_label, dset_name, _ in tech_configs:
        path = os.path.join(input_dir, f"{dset_name}.h5ad")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        tech_adatas[tech_label] = sc.read_h5ad(path)
 
 
    # get slice IDs (assumed shared across techs)
    first_tech = tech_configs[0][0]
    slice_ids = sorted(tech_adatas[first_tech].obs["slice_id"].unique().tolist())
 
    for sid in slice_ids:
        print(f"\n{'='*60}")
        print(f"Cross-tech alignment for slice {sid}, dataset {suffix}")
        print(f"{'='*60}")
 
        parts = []
        for tech_label, _, _ in tech_configs:
            ad_i = tech_adatas[tech_label][tech_adatas[tech_label].obs["slice_id"] == sid].copy()
            ad_i.obs["slice_id_number"]=ad_i.obs["slice_id"]
            ad_i.obs["slice_id"] = tech_label  # overwrite: slice_id = tech name
            parts.append(ad_i)
 
        adata_combined = ad.concat(parts)

        output_adata = os.path.join(base_outdir, f"adata_results_{suffix}")
        output_model = os.path.join(output_adata, f"model_outputs_{suffix}")
        os.makedirs(output_adata, exist_ok=True)
        os.makedirs(output_model, exist_ok=True)

        run_pairwise(adata= adata_combined,
                    output_adata=output_adata,
                    output_model=output_model,
                    key_order= [tech_label for tech_label, _, _ in tech_configs],
                    slice_number=sid)
        