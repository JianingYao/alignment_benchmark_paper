import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

os.environ["R_HOME"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R"
os.environ["R_INCLUDE_DIR"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/include"
os.environ["R_LIBS_USER"] = "/users/jmatthia/R/4.3"
os.environ["LD_LIBRARY_PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/lib64/R/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["PATH"] = "/jhpce/shared/community/core/conda_R/4.3/R/bin:" + os.environ.get("PATH", "")

import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

import anndata as ad
import scanpy as sc
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix

import STAligner
import STAligner.mnn_utils
import STAligner.ST_utils
import STAligner.train_STAligner
import STAligner.STALIGNER

import rpy2.robjects as robjects
from rpy2.robjects import r, numpy2ri

used_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

from itertools import combinations
import glob
import matplotlib.pyplot as plt


def plot_staligner_alignment(adata_target, adata_ref, save_path=None, title="STAligner Alignment"):
    """
    pairs: list or array of (i,j) index pairs after MNN/ICP alignment
           where i indexes adata_target spots
                 j indexes adata_ref spots
    """

    import matplotlib.pyplot as plt
    import numpy as np

    X1 = adata_target.obsm['spatial']
    X2 = adata_ref.obsm['spatial']

    x1, y1 = X1[:,0], X1[:,1]
    x2, y2 = X2[:,0], X2[:,1]

    plt.figure(figsize=(6,6))

    plt.scatter(x1, y1, s=5, c='blue', alpha=0.6, label='slice 1')
    plt.scatter(x2, y2, s=5, c='red',  alpha=0.6, label='slice 2')

    plt.legend()
    plt.title(title)
    plt.gca().set_aspect('equal', 'box')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def run_pairwise(mice= None, outdir= None, output_adata=None):

    for mouse, files in mice.items():

        print(f"\n=== Mouse {mouse} ===")

        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}

        for f1, f2 in combinations(files, 2):

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            Batch_list = []
            adj_list = []
            section_ids  = ["slice_1", "slice_2"]

            for key, mouse_slice_data in zip(section_ids,[slice_1, slice_2]):

                mouse_slice_data.X = csr_matrix(mouse_slice_data.X)
                mouse_slice_data.var_names_make_unique(join="++")

                mouse_slice_data.obs_names = [x + '_' + key for x in mouse_slice_data.obs_names]

                mouse_slice_data.obsm["spatial"] = mouse_slice_data.obs[["coord_x", "coord_y"]].to_numpy()

                STAligner.Cal_Spatial_Net(mouse_slice_data, rad_cutoff=50)

                adj_list.append(mouse_slice_data.uns['adj'])
                Batch_list.append(mouse_slice_data)

            adata_concat = ad.concat(Batch_list, label="slice_name", keys=section_ids)
            adata_concat.obs["batch_name"] = adata_concat.obs["slice_name"].astype('category')

            iter_comb = [(0, 1)]

            adata_concat = STAligner.train_STAligner_subgraph(adata_concat, verbose=True, knn_neigh = 100, n_epochs = 600, iter_comb = iter_comb,
                                                                    Batch_list=Batch_list, device=used_device)

            sc.pp.neighbors(adata_concat, use_rep='STAligner', random_state=666)

            sc.tl.leiden(adata_concat, random_state=666, key_added="leiden", resolution=0.2)

            adata_concat.obs['louvain'] = adata_concat.obs['leiden']
            adata_concat.uns['louvain'] = adata_concat.uns['leiden']

            for idx, adata_i in enumerate(Batch_list):
                adata_i.obs['louvain'] = adata_concat.obs.loc[adata_i.obs_names, 'louvain']

            # ICP uses the selected landmark region.

            iter_comb = [(0, 1)]

            all_domains = adata_concat.obs["leiden"].unique().tolist()
            landmark_domain = [str(d) for d in all_domains]

            for idx, adata_i in enumerate(Batch_list):
                adata_i.obs["batch"] = section_ids[idx]

            for comb in iter_comb:
                print(comb)
                i, j = comb[0], comb[1]

                adata_target = Batch_list[i]
                adata_ref = Batch_list[j]

                slice_target = section_ids[i]
                slice_ref = section_ids[j]

                aligned_coor = STAligner.ICP_align(adata_concat, adata_target, adata_ref, slice_target, slice_ref, landmark_domain)

                adata_target.obsm["spatial"] = aligned_coor

            aligned_pair = ad.concat([adata_target, adata_ref])
            aligned_pair.write(output_adata + f"/Merfish_Alignment_{s1}_{mouse}_vs_{s2}_{mouse}_STAligner.h5ad")

            print(f"Merfish Alignment{s1} vs {s2} - STAligner")

            path_name_image= "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAligner/images" + f"/Merfish Alignment{s1} vs {s2} - STAligner.png"

            title_plot=f"/Merfish Alignment{s1} vs {s2}"

            plot_staligner_alignment(adata_target, adata_ref, save_path=path_name_image, title="STAligner Alignment")

base = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/mouse_hypothalamic_preoptic_merfish/only_log_transformed"

mice = {}
for f in sorted(glob.glob(f"{base}/mouse_*_qc_filtered.h5ad")):
    fname = os.path.basename(f)
    mouse = fname.split("_")[1]
    mice.setdefault(mouse, []).append(f)

outdir = "jhpce01 /dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAligner"
output_adata="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/STAligner/adata_results"

run_pairwise(mice, outdir, output_adata)
