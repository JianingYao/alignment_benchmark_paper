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


def plot_spacel_3d(coo, save_path=None, elev=20, azim=180, s=2):

    coo = coo.rename(columns={"celltype_colors": "color"})
    coo["X"] = coo["X"].astype(float)
    coo["Y"] = coo["Y"].astype(float)
    coo["Z"] = coo["Z"].astype(float)

    X = coo["X"].values
    Y = coo["Y"].values
    Z = coo["Z"].values
    C = coo["color"].values

    fig = plt.figure(figsize=(12,10))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(X, Y, Z, c=C, s=s, alpha=0.7)
    ax.view_init(elev=elev, azim=azim)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close(fig)


def run_pairwise(mice= None, outdir= None, output_adata=None):

    for mouse, files in mice.items():

        print(f"\n=== Mouse {mouse} ===")

        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}

        for f1, f2 in combinations(files, 2):

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            section_ids = ['slice_1', "slice_2"]

            slice_1.obsm["spatial"] = slice_1.obs[["coord_x", "coord_y"]].to_numpy()
            slice_2.obsm["spatial"] = slice_2.obs[["coord_x", "coord_y"]].to_numpy()

            st_merfish_all = sc.concat([slice_1, slice_2], join="inner", label="slice_id", keys=section_ids)

            adata_cluster = st_merfish_all.copy()

            sc.pp.log1p(adata_cluster)

            sc.pp.scale(adata_cluster, max_value=10)
            sc.tl.pca(adata_cluster, n_comps=30)

            sc.pp.neighbors(adata_cluster, n_neighbors=20, n_pcs=30)
            sc.tl.leiden(adata_cluster, resolution=0.6)
            sc.tl.umap(adata_cluster)

            st_merfish_all.obs["leiden"] = adata_cluster.obs["leiden"].copy()

            adata=st_merfish_all.copy()

            Splane.utils.add_cell_type_composition(adata, celltype_anno=adata.obs['Cell_class'])

            adata_list = Splane.utils.split_ad(adata,'slice_id')

            splane_model = Splane.init_model(adata_list, n_clusters=7,use_gpu=True,n_neighbors=25, gnn_dropout=0.5)
            splane_model.train(d_l=0.2)
            splane_model.identify_spatial_domain()

            Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

            Scube.align(adata_list,
                cluster_key='spatial_domain',
                n_neighbors = 15,
                n_threads=10,
                p=2,
                mirror_check=True,
                normalize_axis=True,
                write_loc_path=f'/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/SPACEL/alignment_output_from_function/Merfish Alignment{s1}_{s2}_aligned_coordinates.csv'
                )

            coo = pd.DataFrame()
            for i in range(len(adata_list)):
                loc = adata_list[i].obsm['spatial_aligned'].copy()
                loc['Z'] = i
                loc['celltype_colors'] = adata_list[i].obs['spatial_domain'].replace(dict(zip([4,1,6,2,3,5,0],['#aad466', '#f4ed27','#f9973f','#e76f5a','#40ecd4', '#a62098', '#a4bcda'])))
                coo = pd.concat([coo,loc],axis=0)

            Scube.plot_3d(
                coo.values[:, :3],
                val=None,
                color=coo["celltype_colors"],
                show=True,
                elev=20,
                azim=180,
                s=2
            )

            aligned = []
            for i in range(len(adata_list)):
                ad = adata_list[i]
                Z = np.full((ad.obsm["spatial_aligned"].shape[0], 1), i)
                ad.obsm["spatial_3d"] = np.hstack([
                    ad.obsm["spatial_aligned"],
                    Z])
                aligned.append(ad)

            adata_merged = sc.concat(aligned,join="outer",label="slice_id",keys=section_ids)
            out_file = (output_adata + f"/Merfish_Alignment_{s1}_{mouse}_vs_{s2}_{mouse}_SPACEL.h5ad")
            adata_merged.write_h5ad(out_file)

            path_name_image= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/SPACEL/images" + f"/Merfish Alignment{s1} vs {s2} - SPACEL.png"
            plot_spacel_3d(coo, save_path=path_name_image, elev=20, azim=180, s=2)

base = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/mouse_hypothalamic_preoptic_merfish/non_normalised"

mice = {}
for f in sorted(glob.glob(f"{base}/mouse_*_qc_filtered.h5ad")):
    fname = os.path.basename(f)
    mouse = fname.split("_")[1]
    mice.setdefault(mouse, []).append(f)

outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/SPACEL"
output_adata="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/SPACEL/adata_results"

data_aligned= run_pairwise(mice, outdir, output_adata)
