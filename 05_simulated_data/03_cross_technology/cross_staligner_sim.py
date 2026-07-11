import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

# ---- R environment (must come before rpy2) ----
os.environ["R_HOME"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R"
os.environ["R_INCLUDE_DIR"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/include"
os.environ["R_LIBS_USER"] = "/users/jmatthia/R/4.3"
os.environ["LD_LIBRARY_PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/bin:" + os.environ.get("PATH", "")

# ---- RNGs ----
import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ---- Core libs ----
import anndata as ad
import scanpy as sc
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import argparse

# ---- STAligner ----
import STAligner
import STAligner.mnn_utils
import STAligner.ST_utils
import STAligner.train_STAligner
import STAligner.STALIGNER

# ---- rpy2 ----
import rpy2.robjects as robjects
from rpy2.robjects import r, numpy2ri

# ---- Device info (optional diagnostics) ----
used_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# ---- Misc ----
from itertools import combinations
import glob
import matplotlib.pyplot as plt


def run_pairwise(adata,output_adata,
                 tech_configs=None, rad_cutoff_dict=None, slice=None):

    slice_id_key="slice_id"
    
    used_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(used_device)

    slice_ids = sorted(adata.obs["slice_id"].unique().tolist())
    print(f"Found {len(slice_ids)} slices: {slice_ids}")

    Batch_list = []
    section_ids = []

    for sid in slice_ids:
        ad_i = adata[adata.obs["slice_id"] == sid].copy()

        sc.pp.filter_cells(ad_i, min_genes=10)
        sc.pp.filter_genes(ad_i, min_cells=3)

        if ad_i.n_obs == 0:
            print(f"  WARNING: slice {sid} has 0 cells after filtering, skipping")
            continue

        ad_i.X = csr_matrix(ad_i.X)
        ad_i.var_names_make_unique(join="++")

        section_id = f"slice_{sid}"
        ad_i.obs_names = [x + '_' + section_id for x in ad_i.obs_names]

        rc = rad_cutoff_dict[sid]
        STAligner.Cal_Spatial_Net(ad_i, rad_cutoff=rc)

        sc.pp.normalize_total(ad_i, target_sum=1e4)
        sc.pp.log1p(ad_i)

        Batch_list.append(ad_i)
        section_ids.append(section_id)

    # ---- concat + train ----
    adata_concat = ad.concat(Batch_list, label="slice_name", keys=section_ids)
    adata_concat.obs["batch_name"] = adata_concat.obs["slice_name"].astype("category")

    iter_comb = [(0, 1), (1, 2)]
    adata_concat = STAligner.train_STAligner_subgraph(
            adata_concat,
            verbose=True,
            knn_neigh=50,
            n_epochs=600,
            iter_comb=iter_comb,
            Batch_list=Batch_list,
            device=used_device
        )

    # ---- clustering on embedding ----
    sc.pp.neighbors(adata_concat, use_rep="STAligner", random_state=666)
    sc.tl.leiden(adata_concat, random_state=666, key_added="leiden", resolution=0.2)

    adata_concat.obs["louvain"] = adata_concat.obs["leiden"]
    adata_concat.uns["louvain"] = adata_concat.uns["leiden"]

    for adata_i in Batch_list:
            adata_i.obs["louvain"] = adata_concat.obs.loc[adata_i.obs_names, "louvain"].values

    # ---- ICP align target -> reference ----
    all_domains = adata_concat.obs["leiden"].unique().tolist()
    landmark_domain = [str(d) for d in all_domains]

    # --- add slice ID before alignment so output contains it ---
    for idx, adata_i in enumerate(Batch_list):
            adata_i.obs["batch"] = section_ids[idx]

    for comb in iter_comb:
            print(comb)
            i, j = comb[0], comb[1]
                
            # target slice to be aligned
            adata_target = Batch_list[i]
            # reference slice to which we align 
            adata_ref = Batch_list[j]

            # name of the slices 
            slice_target = section_ids[i]
            slice_ref = section_ids[j]
                
            aligned_coor = STAligner.ICP_align(adata_concat, adata_target, adata_ref, slice_target, slice_ref, landmark_domain)
            adata_target.obsm["spatial"] = aligned_coor

    # ---- save ----
    aligned_all = ad.concat(Batch_list, label="slice_id", keys=section_ids)

    out_h5ad = os.path.join(output_adata, f"Sim_Alignment_staligner_cross_tech_slice_{slice}.h5ad")
    aligned_all.write(out_h5ad)

    print(f"Saved: {out_h5ad}")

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
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/cross_tech/staligner"
 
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
 
    # rad_cutoff dict keyed by tech label
    rad_cutoff_dict = {tech_label: rc for tech_label, _, rc in tech_configs}
 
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
        os.makedirs(output_adata, exist_ok=True)

        run_pairwise(
            adata_combined,
            output_adata=output_adata,
            tech_configs=tech_configs,
            rad_cutoff_dict=rad_cutoff_dict, slice=sid
        )