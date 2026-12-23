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

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version (PyTorch):", torch.version.cuda)

adata=sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/SPACEL_data/data/merfish_mouse_brain/merfish_mouse_brain.h5ad")

sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=30)

sc.pp.neighbors(adata, n_neighbors=20, n_pcs=30)
sc.tl.leiden(adata, resolution=0.6)
sc.tl.umap(adata)

Splane.utils.add_cell_type_composition(adata, celltype_anno=adata.obs['leiden'])
adata_list = Splane.utils.split_ad(adata,'slice_id')

splane_model = Splane.init_model(adata_list, n_clusters=7,use_gpu=True,n_neighbors=25, gnn_dropout=0.5)
splane_model.train(d_l=0.2)
splane_model.identify_spatial_domain()

sc.concat(adata_list).write(f'/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/SPACEL/merfish_mouse_brain_splane_clusters.h5ad')
adata = sc.read('/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/SPACEL/merfish_mouse_brain_splane_clusters.h5ad')

slices = ['mouse1_slice1', 'mouse1_slice10', 'mouse1_slice21', 'mouse1_slice31', 'mouse1_slice40', 'mouse1_slice50', 'mouse1_slice62',
 'mouse1_slice71', 'mouse1_slice81', 'mouse1_slice91', 'mouse1_slice102', 'mouse1_slice112', 'mouse1_slice122', 'mouse1_slice131', 'mouse1_slice153',
 'mouse1_slice162', 'mouse1_slice170', 'mouse1_slice180', 'mouse1_slice190', 'mouse1_slice200', 'mouse1_slice201', 'mouse1_slice212',
 'mouse1_slice221', 'mouse1_slice232', 'mouse1_slice241', 'mouse1_slice251', 'mouse1_slice260', 'mouse1_slice271', 'mouse1_slice283',
 'mouse1_slice291', 'mouse1_slice301', 'mouse1_slice313', 'mouse1_slice326']
adata_list=[]

for i in range(33):
    adata_list.append(adata[adata.obs['slice_id'] == slices[i]])
    adata_list[i].uns['spatial_domain_colors'] = pd.Series(np.unique(adata_list[i].obs.spatial_domain)).replace(dict(zip([4,1,6,2,3,5,0],['#aad466', '#f4ed27','#f9973f','#e76f5a','#40ecd4', '#a62098', '#a4bcda']))).values.flatten()
    adata_list[i].obs.spatial_domain = adata_list[i].obs.spatial_domain.astype('category')
Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

Scube.align(adata_list,
                cluster_key='spatial_domain',
                n_neighbors = 15,
                n_threads=10,
                p=2,
                write_loc_path=f'/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/SPACEL/mouse_motor_aligned_clusters.csv'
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

adata_merged = sc.concat(aligned,join="outer",label="slice_id",keys=slices)

adata_merged.write_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/SPACEL/mouse_motor_aligned_3d_with_clusters_final.h5ad")
