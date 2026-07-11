import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

# R env (keep as-is)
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
import argparse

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


def run_pairwise(data= None,
                 output_adata=None,
                 image_path=None,
                 output_functions=None, 
                 dataset_type=None):


        slice_id_key="slice_id"
        # ---- split into per-slice objects ----
        slice_ids = sorted(data.obs[slice_id_key].unique().tolist())

        slices = {}
        for sid in slice_ids:
            ad_i = data[data.obs[slice_id_key] == sid].copy()
    
            slices[sid] = ad_i

        print(f"Found {len(slice_ids)} slices: {slice_ids}")

        # iterate through all pairwise comparisons
        for sid1, sid2 in combinations(slice_ids, 2):
            print(f"\n=== Pair: {sid1} vs {sid2} ===")

            slice_1 = slices[sid1].copy()
            slice_2 = slices[sid2].copy()

            sc.pp.filter_cells(slice_1, min_genes=10)
            sc.pp.filter_genes(slice_1, min_cells=3)

            sc.pp.filter_cells(slice_2, min_genes=10)
            sc.pp.filter_genes(slice_2, min_cells=3)

            section_ids = [f"slice_{sid1}", f"slice_{sid2}"]
            
            # Inner join the slices to have one dataset 
            st_sim_all = sc.concat([slice_1, slice_2], join="inner", label="batch", keys=section_ids)
            """
            if dataset_type.startswith("cell_obs_sectioned"):
                print("----------------------------------------------------------------------------------------------")
                print("----------- Running SPACEL with cell type annotation as input (no clustering needed) ---------")
                print(st_sim_all.obs['cell_type_true'].value_counts())
                
                Splane.utils.add_cell_type_composition(st_sim_all, celltype_anno=st_sim_all.obs['cell_type_true'])
                adata = st_sim_all.copy() 

            else: 
            """
            # 1 --------- NEED TO CLUSTER THE DATA FIRST, AND CREATE LABEL TO BE ABLE TO RUN SPACEL --------

            print("----------------------------------------------------------------------------------------------")
            print("----------- Running SPACEL with clustering as input (no cell type annotation available)")
            adata_cluster = st_sim_all.copy()

            # Preprocessing
            sc.pp.normalize_total(adata_cluster, target_sum=1e4) 
            sc.pp.log1p(adata_cluster)
                
            # Directly scale & PCA for clustering
            sc.pp.scale(adata_cluster, max_value=10)
            sc.tl.pca(adata_cluster, n_comps=30)

            # Cluster
            sc.pp.neighbors(adata_cluster, n_neighbors=20, n_pcs=30)
            sc.tl.leiden(adata_cluster, resolution=0.6)
            sc.tl.umap(adata_cluster)

            # add leiden clusters to the original data
            st_sim_all.obs["leiden"] = adata_cluster.obs["leiden"].copy()
                
            adata=st_sim_all.copy()

            # 2 -------- RUNNING of SPLANE, second module in the SPACEL pipeline --------
            Splane.utils.add_cell_type_composition(adata, celltype_anno=adata.obs['leiden']) # add cell type composition based on leiden clusters

            # 2 -------- RUNNING of SPLANE, second module in the SPACEL pipeline --------
            adata_list = Splane.utils.split_ad(adata,'batch')

            splane_model = Splane.init_model(adata_list, n_clusters=6,use_gpu=True,n_neighbors=25, gnn_dropout=0.5) # these are clusters generated by SPACEL 
            splane_model.train(d_l=0.2)
            splane_model.identify_spatial_domain()

            # TBD if we want to do this part here or later
            #sc.concat(adata_list).write()

            # 3 --------- ALIGNMENT ---------
            # plot slices with clusers (no alignemnt yet)
            Scube.plot_stacked_slices(adata_list,spatial_key='spatial',cluster_key='spatial_domain')

            # pairwise alignment 
            Scube.align(adata_list,
                cluster_key='spatial_domain', 
                n_neighbors = 15, 
                n_threads=10,
                p=2,
                mirror_check=True,      # sometimes available in newer builds
                normalize_axis=True,
                write_loc_path= output_functions + f"Alignment_{sid1}_vs_{sid2}_aligned_coordinates_spacel.csv"
                )
            
            # plot aligned slices 
            coo = pd.DataFrame()
            for i in range(len(adata_list)):
                loc = adata_list[i].obsm['spatial_aligned'].copy()
                # create z-axis 
                loc['Z'] = i
                loc['celltype_colors'] = adata_list[i].obs['spatial_domain'].replace(dict(zip([4,1,6,2,3,5,0],['#aad466', '#f4ed27','#f9973f','#e76f5a','#40ecd4', '#a62098', '#a4bcda'])))
                coo = pd.concat([coo,loc],axis=0)
            
            # adding the z score to the adata file to export for evaluation 
            aligned = []
            for i in range(len(adata_list)):
                ad = adata_list[i]
                # build Z coordinate (slice index)
                Z = np.full((ad.obsm["spatial_aligned"].shape[0], 1), i)
                # create full 3D coordinate matrix
                ad.obsm["spatial_3d"] = np.hstack([
                    ad.obsm["spatial_aligned"],
                    Z])
                aligned.append(ad)

            # Merge them into one AnnData *while keeping ALL data*
            adata_merged = sc.concat(aligned,join="outer",label="batch",keys=section_ids)
            # Output file
            out_file = (output_adata + f"/Sim_Alignment_{sid1}_vs_{sid2}_SPACEL.h5ad")
            adata_merged.write_h5ad(out_file)

            # plotting the image
            path_name_image= image_path + f"/Sim_Alignment_{sid1}_vs_{sid2}_SPACEL.png"
            plot_spacel_3d(coo, save_path=path_name_image, elev=20, azim=180, s=2)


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
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/pairwise/SPACEL"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    
    """
    # ---- choose rad_cutoff based on dataset type ----
    if dataset.startswith("bins_"):
        n_neigh_hom = 4
        c_neigh_het=0.97
    elif dataset.startswith("spots_"):
        n_neigh_hom = 8
        c_neigh_het=0.9
    elif dataset.startswith("cell_obs_sectioned_"):
        n_neigh_hom = 8
        c_neigh_het=0.9
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")
    """

    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")
    output_images = os.path.join(outdir, "images")
    output_functions = os.path.join(outdir, "alignment_output_from_function")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)
    os.makedirs(output_images, exist_ok=True)
    os.makedirs(output_functions, exist_ok=True)

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_pairwise(data= adata,
                 output_adata=output_adata,
                 image_path=output_images,
                 output_functions=output_functions, 
                 dataset_type=dataset)
