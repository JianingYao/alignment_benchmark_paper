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


def run_reconstruction(adata_merged= None,
                        out_file=None,
                        key_order=None,
                        slice_number=None):

    slices = [adata_merged[adata_merged.obs["slice_id"] == sid].copy() for sid in key_order]

    for i, sl in enumerate(slices):
            sl.var_names_make_unique()
            sl.obs_names = sl.obs_names.astype(str) + f"_slice{i}"
            sc.pp.filter_cells(sl, min_genes=10)
            sc.pp.filter_genes(sl, min_cells=3)

    adata_merged = sc.concat(
            slices,
            join="inner",
            label="batch",
            keys=key_order,
            uns_merge="unique"
        )

    adata_merged.obs["slice_id"] = adata_merged.obs["batch"]

    print("----------------------- ORDER", key_order, "-----------------------")
    print("----------------------- ORDER", adata_merged.obs["slice_id"].unique(), "-----------------------")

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
                    write_loc_path= out_file + f"Alignment_cross_tech_{slice_number}_coordinates_spacel.csv"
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

    out_h5ad = os.path.join(out_file, f"Sim_SPACEL_cross_tech_slice_{slice_number}.h5ad")
    adata_merged.write(out_h5ad)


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
    suffix = args.dataset

    input_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/cross_tech/spacel"

    tech_configs = [
        ("bins",               f"bins_{suffix}",               20),
        ("cell_obs_sectioned", f"cell_obs_sectioned_{suffix}",  60),
        ("spots",              f"spots_{suffix}",              150),
    ]

    tech_adatas = {}
    for tech_label, dset_name, _ in tech_configs:
        path = os.path.join(input_dir, f"{dset_name}.h5ad")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        tech_adatas[tech_label] = sc.read_h5ad(path)

    rad_cutoff_dict = {tech_label: rc for tech_label, _, rc in tech_configs}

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
            ad_i.obs["slice_id"] = tech_label
            parts.append(ad_i)

        adata_combined = ad.concat(parts)

        output_adata = os.path.join(base_outdir, f"adata_results_{suffix}")
        os.makedirs(output_adata, exist_ok=True)

        run_reconstruction(adata_merged= adata_combined,
                        out_file=output_adata,
                        key_order= [tech_label for tech_label, _, _ in tech_configs],
                        slice_number=sid)
