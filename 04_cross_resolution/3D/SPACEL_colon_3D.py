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

paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
]
order_tech = ["Visium_HD", "Visium", "Xenium"]
adatas = [sc.read_h5ad(p) for p in paths]

for i, adata in enumerate(adatas):
    adata.var_names_make_unique()
    adata.obs_names = adata.obs_names.astype(str) + f"_slice{i}"

adata_merged = ad.concat(
    adatas,
    join="inner",
    label="batch",
    keys=order_tech,
    uns_merge="unique"
)

adata_merged.obs["slice_id"] = adata_merged.obs["batch"]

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
assert set(adata_merged.obs["slice_id"].unique()) == set(order_tech), "slice_id values do not match order_tech"
adata_list = [
    adata_merged[adata_merged.obs["slice_id"] == tech].copy()
    for tech in order_tech
]

for tech, slice_adata in zip(order_tech, adata_list):
    assert slice_adata.n_obs > 0, f"No observations found for {tech}"

print("Slice order:", [a.obs["slice_id"].iloc[0] for a in adata_list])

splane_model = Splane.init_model(adata_list, n_clusters=7,use_gpu=True,n_neighbors=25, gnn_dropout=0.5)
splane_model.train(d_l=0.2)
splane_model.identify_spatial_domain()

Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

Scube.align(adata_list,
                cluster_key='spatial_domain',
                n_neighbors = 15,
                n_threads=10,
                p=2,
                write_loc_path=f'/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon/3D/SPACEL/colon_aligned_clusters_spacel.csv'
                )

Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

coo = pd.DataFrame()
for i in range(len(adata_list)):
                loc = adata_list[i].obsm['spatial_aligned'].copy()
                loc['Z'] = i
                loc['celltype_colors'] = adata_list[i].obs['spatial_domain'].replace(dict(zip([4,1,6,2,3,5,0],['#aad466', '#f4ed27','#f9973f','#e76f5a','#40ecd4', '#a62098', '#a4bcda'])))
                coo = pd.concat([coo,loc],axis=0)

Scube.plot_3d(coo.values[:, :3],
                val=None,
                color=coo["celltype_colors"],
                show=True,
                elev=20,
                azim=180,
                s=2 )

aligned = []
for i in range(len(adata_list)):
                ad = adata_list[i]
                Z = np.full((ad.obsm["spatial_aligned"].shape[0], 1), i)
                ad.obsm["spatial_3d"] = np.hstack([
                    ad.obsm["spatial_aligned"],
                    Z])
                aligned.append(ad)

adata_merged = sc.concat(aligned,join="outer")

adata_merged.write_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon/3D/SPACEL/colon_aligned_3d_clusters.h5ad")
