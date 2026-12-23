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


def run_pairwise(subjects= None, outdir= None, out_image=None, sc_rna= None, output_adata= None):

    for subj, files in subjects.items():

        print(f"\n=== Subject {subj} ===")

        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}

        print(slices)

        for f1, f2 in combinations(files, 2):

            print(f"Aligning:\n  {os.path.basename(f1)}\n  {os.path.basename(f2)}")

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            section_ids = ['slice_1', "slice_2"]

            st_merfish_all = sc.concat([slice_1, slice_2], join="inner", label="slice_id", keys=section_ids)

            adata = st_merfish_all.copy()

            spoint_model = Spoint.init_model(sc_rna,adata,celltype_key='cluster_label',deg_method='t-test',sm_size=100000,use_gpu=True,n_threads=1)
            spoint_model.train(max_steps=5000, batch_size=1024)

            pre = spoint_model.deconv_spatial()
            adata = spoint_model.st_ad

            adata_list = Splane.utils.split_ad(adata, 'slice_id')

            slice_ids_order = [ad.obs["slice_id"].unique()[0] for ad in adata_list]
            print("adata_list order:", slice_ids_order)
            print("section_ids:", section_ids)

            splane_model = Splane.init_model(adata_list, n_clusters=7,use_gpu=True,n_neighbors=25, gnn_dropout=0.5)
            splane_model.train(d_l=0.5)
            splane_model.identify_spatial_domain()

            Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

            Scube.align(adata_list,
                cluster_key='spatial_domain',
                n_neighbors = 15,
                n_threads=10,
                p=2,
                mirror_check=True,
                normalize_axis=True,
                write_loc_path=f'/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/SPACEL/alignment_output_from_function/DLPFC_Alignment{s1}_{s2}_aligned_coordinates.csv'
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

            id1, id2 = section_ids

            orig1 = slice_1.obsm["spatial"]
            orig2 = slice_2.obsm["spatial"]

            aligned1 = adata_merged[adata_merged.obs["slice_id"] == id1].obsm["spatial_aligned"]
            aligned2 = adata_merged[adata_merged.obs["slice_id"] == id2].obsm["spatial_aligned"]

            orig1_n = orig1.shape[0]
            orig2_n = orig2.shape[0]

            if orig1_n != aligned1.shape[0]:
                raise ValueError(f"{id1}: spot count changed ({orig1_n} → {aligned1.shape[0]})")

            if orig2_n != aligned2.shape[0]:
                raise ValueError(f"{id2}: spot count changed ({orig2_n} → {aligned2.shape[0]})")

            moved1 = not np.allclose(orig1, aligned1)
            moved2 = not np.allclose(orig2, aligned2)

            if not (moved1 or moved2):
                raise RuntimeError("SPACEL alignment failed: neither slice moved.")

            if not moved2:
                raise RuntimeError(f"{id2} (second slice) did not move — alignment failed.")

            print("SPACEL alignment checks passed.")

            out_file = (output_adata + f"/DLPFC_Alignment{s1}_{subj}_vs_{s2}_{subj}_SPACEL.h5ad")
            adata_merged.write_h5ad(out_file)

            path_name_image= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/SPACEL/images" + f"/DLPFC_Alignment{s1} vs {s2} - SPACEL.png"
            plot_spacel_3d(coo, save_path=path_name_image, elev=20, azim=180, s=2)

base = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/Final_processed_non_normalised"

subject_map = {
    "151507": "Br5292",
    "151508": "Br5292",
    "151509": "Br5292",
    "151510": "Br5292",
    "151669": "Br5595",
    "151670": "Br5595",
    "151671": "Br5595",
    "151672": "Br5595",
    "151673": "Br8100",
    "151674": "Br8100",
    "151675": "Br8100",
    "151676": "Br8100",
}

subjects={}

for f in sorted(glob.glob(f"{base}/*_preprocessed.h5ad")):

    fname = os.path.basename(f)

    sample_id = fname.split("_")[0]
    subj = subject_map.get(sample_id)

    subjects.setdefault(subj, []).append(f)

output_adata= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/SPACEL/adata_results"
sc_rna_dlpfc="/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/DLPC_scRNA.h5ad"

sc_rna = sc.read_h5ad(sc_rna_dlpfc)
sc_rna.X = sc_rna.X.astype(float)
sc.pp.pca(sc_rna)
sc.pp.neighbors(sc_rna, n_neighbors=15, n_pcs=30)
sc.tl.leiden(sc_rna, resolution=1.0)

sc_rna.obs['cluster_label'] = sc_rna.obs['leiden']

run_pairwise(subjects= subjects, sc_rna=sc_rna, output_adata= output_adata)
