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

"""
def plot_staligner_alignment(adata_target, adata_ref, save_path=None, title="STAligner Alignment"):
   
    pairs: list or array of (i,j) index pairs after MNN/ICP alignment
           where i indexes adata_target spots
                 j indexes adata_ref spots


    import matplotlib.pyplot as plt
    import numpy as np

    X1 = adata_target.obsm['spatial']
    X2 = adata_ref.obsm['spatial']

    x1, y1 = X1[:,0], X1[:,1]
    x2, y2 = X2[:,0], X2[:,1]

    # ---- PLOT ----
    plt.figure(figsize=(6,6))

    # points – same style as your original function
    plt.scatter(x1, y1, s=5, c='blue', alpha=0.6, label='slice 1')
    plt.scatter(x2, y2, s=5, c='red',  alpha=0.6, label='slice 2')

    plt.legend()
    plt.title(title)
    plt.gca().set_aspect('equal', 'box')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
"""

def plot_staligner_alignment_3d(adata_target, adata_ref, save_path=None, title="STAligner Alignment (3D)"):
    import numpy as np
    import matplotlib.pyplot as plt

    X1 = adata_target.obsm["spatial"]
    X2 = adata_ref.obsm["spatial"]

    z1 = np.zeros(X1.shape[0])
    z2 = np.ones(X2.shape[0])

    d1 = adata_target.obs["domain_true"].astype("category")
    d2 = adata_ref.obs["domain_true"].astype("category")

    cats = np.union1d(d1.cat.categories.to_numpy(), d2.cat.categories.to_numpy())
    cmap = plt.cm.get_cmap("tab20", len(cats))
    c1 = [cmap(np.where(cats == v)[0][0]) for v in d1.to_numpy()]
    c2 = [cmap(np.where(cats == v)[0][0]) for v in d2.to_numpy()]

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(X1[:, 0], X1[:, 1], z1, s=6, c=c1, alpha=0.8, depthshade=False, label="slice 1")
    ax.scatter(X2[:, 0], X2[:, 1], z2, s=6, c=c2, alpha=0.8, depthshade=False, label="slice 2")

    ax.set_title(title)
    ax.set_box_aspect((1, 1, 0.25))
    ax.legend(loc="upper left", frameon=False)

    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=6, color=cmap(i), label=str(c))
               for i, c in enumerate(cats)]
    ax.legend(handles=handles, title="domain_true", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def run_pairwise(adata, outdir, output_adata,img_dir,
                 slice_id_key="slice_id",
                 rad_cutoff=None,
                 knn_neigh=50,
                 n_epochs=600,
                 resolution=0.2):

    assert outdir is not None
    assert output_adata is not None

    os.makedirs(output_adata, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    # ---- split into per-slice objects ----
    slice_ids = sorted(adata.obs[slice_id_key].unique().tolist())

    slices = {}
    for sid in slice_ids:
        ad_i = adata[adata.obs[slice_id_key] == sid].copy()
        #ad_i.obsm["spatial"] = ad_i.obs.loc[:, list(coord_cols)].to_numpy()
        slices[sid] = ad_i

    print(f"Found {len(slice_ids)} slices: {slice_ids}")

    # ---- all pairwise alignments ----
    for sid1, sid2 in combinations(slice_ids, 2):
        print(f"\n=== Pair: {sid1} vs {sid2} ===")

        slice_1 = slices[sid1].copy()
        slice_2 = slices[sid2].copy()

        Batch_list = []
        section_ids = [f"slice_{sid1}", f"slice_{sid2}"]

        # ---- per-slice spatial net ----
        for sl, section_id in zip([slice_1, slice_2], section_ids):
            
            # preprocessing needed for STAligner
            sc.pp.filter_cells(sl, min_genes=10)
            sc.pp.filter_genes(sl, min_cells=3)

            sl.X = csr_matrix(sl.X)
            sl.var_names_make_unique(join="++")

            # make spot name unique
            sl.obs_names = [x+'_'+ section_id for x in sl.obs_names]

            # Constructing the spatial network
            STAligner.Cal_Spatial_Net(sl, rad_cutoff=rad_cutoff)

            # Normalization
            sc.pp.highly_variable_genes(sl, flavor="seurat_v3", n_top_genes=10000)
            sc.pp.normalize_total(sl, target_sum=1e4)
            sc.pp.log1p(sl)
        
            sl = sl[:, sl.var['highly_variable']].copy()
            
            Batch_list.append(sl)

        # ---- concat + train ----
        adata_concat = ad.concat(Batch_list, label="slice_name", keys=section_ids)
        adata_concat.obs["batch_name"] = adata_concat.obs["slice_name"].astype("category")

        iter_comb = [(0, 1)]
        adata_concat = STAligner.train_STAligner_subgraph(
            adata_concat,
            verbose=True,
            knn_neigh=knn_neigh,
            n_epochs=n_epochs,
            iter_comb=iter_comb,
            Batch_list=Batch_list,
            device=used_device
        )

        # ---- clustering on embedding ----
        sc.pp.neighbors(adata_concat, use_rep="STAligner", random_state=666)
        sc.tl.leiden(adata_concat, random_state=666, key_added="leiden", resolution=resolution)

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
        aligned_pair = ad.concat([adata_target, adata_ref])
        out_h5ad = os.path.join(output_adata, f"Sim_Alignment_slice{sid1}_vs_slice{sid2}_STAligner.h5ad")
        aligned_pair.write(out_h5ad)

        img_path = os.path.join(img_dir, f"STAligner_slice{sid1}_vs_slice{sid2}.png")
        plot_staligner_alignment_3d(adata_target, adata_ref, save_path=img_path, title="STAligner Alignment")

        print(f"Saved: {out_h5ad}")
        print(f"Plot:  {img_path}")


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
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/pairwise/STAligner"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    
    # ---- choose rad_cutoff based on dataset type ----
    if dataset.startswith("bins_"):
        rad_cutoff = 20
    elif dataset.startswith("spots_"):
        rad_cutoff = 150
    elif dataset.startswith("cell_obs_sectioned_"):
        rad_cutoff = 60
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")
    output_images = os.path.join(outdir, "images")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_pairwise(
        adata,
        outdir=outdir,
        output_adata=output_adata,
        img_dir=output_images,
        rad_cutoff=rad_cutoff,
    )