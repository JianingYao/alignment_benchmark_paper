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


def run_pairwise(samples= None, outdir= None, output_adata=None):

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

            section_ids = [tech_1, tech_2]

            st_data_all = sc.concat([slice_1, slice_2], join="inner", label="slice_id", keys=section_ids)

            adata_cluster = st_data_all.copy()

            sc.pp.normalize_total(adata_cluster, target_sum=1e4)
            sc.pp.log1p(adata_cluster)

            sc.pp.scale(adata_cluster, max_value=10)
            sc.tl.pca(adata_cluster, n_comps=30)

            sc.pp.neighbors(adata_cluster, n_neighbors=20, n_pcs=30)
            sc.tl.leiden(adata_cluster, resolution=0.6)
            sc.tl.umap(adata_cluster)

            st_data_all.obs["leiden"] = adata_cluster.obs["leiden"].copy()

            adata=st_data_all.copy()

            Splane.utils.add_cell_type_composition(adata, celltype_anno=adata.obs['leiden'])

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
                write_loc_path= outdir + f'/Alignment{s1}_{s2}_aligned_coordinates.csv'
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

            if "in_tissue" in adata_merged.obs.columns:
                x = adata_merged.obs["in_tissue"]

                if x.dtype == "object":
                    x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)

                x = pd.to_numeric(x, errors="coerce").fillna(0)
                adata_merged.obs["in_tissue"] = (x != 0)

            for col in ["array_row", "array_col"]:
                if col in adata_merged.obs.columns:
                    x = adata_merged.obs[col]
                    if x.dtype == "object":
                        x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)
                    adata_merged.obs[col] = pd.to_numeric(x, errors="coerce").round().astype("Int64")

            obj_cols = adata_merged.obs.columns[adata_merged.obs.dtypes == "object"]
            if len(obj_cols) > 0:
                for c in obj_cols:
                    adata_merged.obs[c] = adata_merged.obs[c].astype(str)

            out_file = (output_adata + f"/Alignment_{s1}_vs_{s2}_SPACEL.h5ad")
            adata_merged.write_h5ad(out_file)

            path_name_image= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SPACEL/" + f"images/Alignment{s1}_vs_{s2}_SPACEL.png"
            plot_spacel_3d(coo, save_path=path_name_image, elev=20, azim=180, s=2)

outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SPACEL/alignment_output_from_function"
output_adata="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SPACEL/adata_results"

paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
]
by_technology = {"P2_cross_tech": paths}

data_aligned= run_pairwise(by_technology, outdir, output_adata)
