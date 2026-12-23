import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

os.environ["R_HOME"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R"
os.environ["PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/lib:" + os.environ.get("LD_LIBRARY_PATH", "")

import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

from SPACEL.setting import set_environ_seed
set_environ_seed(SEED)

import scanpy as sc
from SPACEL import Spoint, Splane, Scube

import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
import glob
import anndata as ad

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version (PyTorch):", torch.version.cuda)
import argparse


def run_3d_reconstruction(adata_merged= None, out_file=None, dataset=None):

    slice_ids = sorted(adata_merged.obs["slice_id"].unique().tolist())

    filtered = []
    for sid, sub in adata_merged.obs.groupby("slice_id"):
        a = adata_merged[sub.index].copy()
        sc.pp.filter_cells(a, min_genes=10)
        sc.pp.filter_genes(a, min_cells=3)
        filtered.append(a)

    adata_merged = sc.concat(
            filtered,
            join="inner",
            label="batch",
            keys=slice_ids,
            uns_merge="unique"
        )

    print("Using leiden clustering to generate cell type annotation for SPACEL input --------")
    adata_for_clusters= adata_merged.copy()
    sc.pp.normalize_total(adata_for_clusters, target_sum=1e4)
    sc.pp.log1p(adata_for_clusters)

    sc.pp.scale(adata_for_clusters, max_value=10)
    sc.tl.pca(adata_for_clusters, n_comps=30)

    sc.pp.neighbors(adata_for_clusters, n_neighbors=20, n_pcs=30)
    sc.tl.leiden(adata_for_clusters, resolution=0.6)
    sc.tl.umap(adata_for_clusters)

    adata_merged.obs["leiden"] = adata_for_clusters.obs["leiden"].copy()

    Splane.utils.add_cell_type_composition(adata_merged, celltype_anno=adata_merged.obs['leiden'])

    adata_list = Splane.utils.split_ad(adata_merged,'slice_id')

    splane_model = Splane.init_model(adata_list, n_clusters=6,use_gpu=True,n_neighbors=25, gnn_dropout=0.5)
    splane_model.train(d_l=0.2)
    splane_model.identify_spatial_domain()

    Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

    Scube.align(adata_list,
                    cluster_key='spatial_domain',
                    n_neighbors = 15,
                    n_threads=10,
                    p=2,
                    write_loc_path=f'/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/3D/SPACEL/sim_aligned_clusters_data_{dataset}.csv'
                    )

    coo = pd.DataFrame()
    for i in range(len(adata_list)):
                    loc = adata_list[i].obsm['spatial_aligned'].copy()
                    loc['Z'] = i
                    loc['celltype_colors'] = adata_list[i].obs['spatial_domain'].replace(dict(zip([4,1,6,2,3,5,0],['#aad466', '#f4ed27','#f9973f','#e76f5a','#40ecd4', '#a62098', '#a4bcda'])))
                    coo = pd.concat([coo,loc],axis=0)

    aligned = []
    for i in range(len(adata_list)):
                    ad = adata_list[i]
                    Z = np.full((ad.obsm["spatial_aligned"].shape[0], 1), i)
                    ad.obsm["spatial_3d"] = np.hstack([
                        ad.obsm["spatial_aligned"],
                        Z])
                    aligned.append(ad)

    adata_merged = sc.concat(aligned,join="outer")

    out_h5ad = os.path.join(out_file, f"Sim_3D_SPACEL_dataset_{dataset}.h5ad")
    adata_merged.write(out_h5ad)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        help="Dataset name without extension (e.g. bins_X, bins_Y, spots_Z)")

    return ap.parse_args()

if __name__ == "__main__":

    args = parse_args()

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/3D/SPACEL"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)

    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)

    adata_main = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_3d_reconstruction(adata_merged= adata_main, out_file=output_adata, dataset=dataset)
