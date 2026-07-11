import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

# ---- RNGs ----
import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ---- Core libs ----
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# ---- scSLAT ----
import scSLAT
from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match
from scSLAT.model.prematch import icp, alpha_shape, rotate_via_numpy
from scSLAT.viz import match_3D_multi, hist, Sankey

import cv2

# ---- Diagnostics (optional) ----
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version (PyTorch):", torch.version.cuda)

# ---- Misc ----
from itertools import combinations
import glob
from scipy.spatial import Delaunay
import argparse

# Compatibility patch
if not hasattr(Delaunay, "vertices"):
    Delaunay.vertices = property(lambda self: self.simplices)

from mpl_toolkits.mplot3d import Axes3D


def plot_3D_alignment_custom(multi_align, matching, s1, s2, save_path):
    import numpy as np
    import matplotlib.pyplot as plt

    # Extract coordinates
    df0 = multi_align.dataset_A
    df1 = multi_align.dataset_B

    pos0 = df0[['x','y']].values
    pos1 = df1[['x','y']].values

    # artificial z positioning
    pos0 = np.hstack([pos0, np.zeros((pos0.shape[0], 1))])
    pos1 = np.hstack([pos1, np.ones((pos1.shape[0], 1))])

    subset = multi_align.subset

    # ---- CASE 1: SLAT DID NOT SUBSAMPLE ----
    if subset is None:
        # direct matching — indices align with dataset_A/B
        pairs = matching.T

        # Filter invalid ones just in case
        n0, n1 = pos0.shape[0], pos1.shape[0]
        pairs = [(a,b) for a,b in pairs if a < n0 and b < n1]

    # ---- CASE 2: SLAT SUBSAMPLED ----
    else:
        idx_A = subset[0]
        idx_B = subset[1]

        # reverse maps: original index -> subsampled index
        map_A = {orig:i for i,orig in enumerate(idx_A)}
        map_B = {orig:i for i,orig in enumerate(idx_B)}

        # remap matching to subsampled coordinate arrays
        remapped = []
        for a,b in matching.T:
            if a in map_A and b in map_B:
                remapped.append((map_A[a], map_B[b]))

        pairs = remapped

    # ---- PLOT ----
    fig = plt.figure(figsize=(7,8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(pos0[:,0], pos0[:,1], pos0[:,2], s=3, c='blue', alpha=0.6)
    ax.scatter(pos1[:,0], pos1[:,1], pos1[:,2], s=3, c='red', alpha=0.6)

    for a,b in pairs:
        ax.plot(
            [pos0[a,0], pos1[b,0]],
            [pos0[a,1], pos1[b,1]],
            [pos0[a,2], pos1[b,2]],
            color='gray',
            alpha=0.05,
            linewidth=0.5
        )

    ax.set_axis_off()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def run_pairwise(adata=None, 
                outdir=None,
                output_adata=None,
                img_dir=None,
                 slice_id_key="slice_id",
                 alpha=None):
    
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

            # preprocessing needed for SLAT
            sc.pp.filter_cells(slice_1, min_genes=10)
            sc.pp.filter_genes(slice_1, min_cells=3)

            sc.pp.filter_cells(slice_2, min_genes=10)
            sc.pp.filter_genes(slice_2, min_cells=3)

            n1 = slice_1.shape[0]
            n2 = slice_2.shape[0]

            # ---------- PRE-ALIGNMENT WITH ICP -----------
            spatial_info1 = slice_1.obsm['spatial']
            spatial_info2 = slice_2.obsm['spatial']

            boundary_1, edges_1, _ = alpha_shape(spatial_info1, alpha=alpha, only_outer=True)
            boundary_2, edges_2, _ = alpha_shape(spatial_info2, alpha=alpha, only_outer=True)

            plt.scatter(spatial_info1[:, 0], spatial_info1[:, 1], s = 0.5)
            for i, j in edges_1:
                plt.plot(spatial_info1[[i, j], 0], spatial_info1[[i, j], 1])

            plt.text(270.5,459, f"alpha={alpha}", size=18)
            plt.show()

            plt.scatter(spatial_info2[:, 0], spatial_info2[:, 1], s = 0.5)
            for i, j in edges_2:
                    plt.plot(spatial_info2[[i, j], 0], spatial_info2[[i, j], 1])

            T, error = icp(spatial_info2[boundary_2,:].T,spatial_info1[boundary_1,:].T)
            dx = T[0,2]
            dy = T[1,2]
            rotation = np.arcsin(T[0,1]) * 360 / 2 / np.pi

            print("T",T)
            print("error",error)
            print("rotation°",rotation)

            trans = np.squeeze(cv2.transform(np.array([spatial_info2], copy=True).astype(np.float32), T))[:,:2]
            slice_2.obsm['spatial'] = trans

            # slat needs to build neighbor graphs based on cell-cell distance of every dataset respectively 
            Cal_Spatial_Net(slice_1, k_cutoff=10, model='KNN')
            Cal_Spatial_Net(slice_2, k_cutoff=10, model='KNN')

            # ---------- EMBEDDING EXTRACTION WITH SLAT -----------

            # SLAT extracts cell gene expression features in a SVD-Based method called DPCA
            # here we use 30 components for DPCA, you can change it to other numbers
            # low dimensional embeddings for each slice 
            edges, features = load_anndatas([slice_1, slice_2], feature='DPCA',check_order=False)

            # SVD + KNN are used in slat to align the multiple slices 
            embd0, embd1, time = run_SLAT(features, edges)

            # ---------- BUILD SPOT CORRESPONDENCE ----------
            #
            # Forward: slice_2 → slice_1 (direct from best, every s2 cell has a match)
            #   best[s2_idx] = s1_idx
            #
            # Reverse: slice_1 → slice_2 (many-to-one inversion, keep highest similarity)
            #   similarity[:, 0] is cosine sim of the best match for each s2 cell
            #   Higher similarity = better match

            best, index, similarity = spatial_match(
                [embd0, embd1], adatas=[slice_1, slice_2], reorder=False
            )
 
            # -- Forward match arrays (one per slice_2 cell) --
            fwd_partner_idx = best                        # length n2, indexes into slice_1
            fwd_cosine_sim = similarity[:, 0]             # length n2
 
            # -- Reverse match arrays (one per slice_1 cell) --
            rev_partner_idx = np.full(n1, -1, dtype=int)
            rev_cosine_sim = np.full(n1, -np.inf)
 
            for s2_idx, s1_idx in enumerate(best):
                sim = similarity[s2_idx, 0]
                if sim > rev_cosine_sim[s1_idx]:          # higher cosine sim = better
                    rev_partner_idx[s1_idx] = s2_idx
                    rev_cosine_sim[s1_idx] = sim
 
            has_rev_match = rev_partner_idx >= 0
 
            # -- Partner spatial coordinates --
            # For slice_2 cells: coords of their matched slice_1 cell (post-ICP coords)
            partner_coords_s2 = slice_1.obsm['spatial'][best]  # (n2, 2), all have a match
 
            # For slice_1 cells: coords of their matched slice_2 cell (post-ICP coords)
            partner_coords_s1 = np.full((n1, 2), np.nan)
            partner_coords_s1[has_rev_match] = slice_2.obsm['spatial'][
                rev_partner_idx[has_rev_match]
            ]

            # ------- ALIGN and VISUALISATION ------- 
            # the data sets need to be in the same order as the input of load_anndatas function
            slice_1_df = pd.DataFrame({'index': range(embd0.shape[0]),
                                    'x': slice_1.obsm['spatial'][:,0],
                                    'y': slice_1.obsm['spatial'][:,1]}) #'celltype': st_visium.obs['annotation']
            slice_2_df = pd.DataFrame({'index': range(embd1.shape[0]),
                                    'x': slice_2.obsm['spatial'][:,0],
                                    'y': slice_2.obsm['spatial'][:,1]}) #'celltype': st_visium.obs['annotation']

            # creating the matrix for 3D matching
            matching = np.array([range(index.shape[0]), best])
            #best_match = distance[:,0]

            # plot 3D alignment in export directory
            multi_align = match_3D_multi(slice_1_df, slice_2_df, matching,meta=None,
                                scale_coordinate=False, subsample_size= 150)

            # ---------- CONCATENATE ----------
            section_ids = ["slice_1", "slice_2"]
            adata_concat = slice_1.concatenate(
                slice_2,
                batch_key="slice_id",
                batch_categories=section_ids,
                index_unique=None,
            )
 
            # -- spatial_aligned from match_3D_multi (display coordinates) --
            dfA = multi_align.dataset_A[["x", "y"]]
            dfB = multi_align.dataset_B[["x", "y"]]
            aligned_df = pd.concat([dfA, dfB], axis=0, ignore_index=True)
            adata_concat.obsm["spatial_aligned"] = aligned_df.to_numpy()
 
            # -- matched partner coordinates (post-ICP coords of matched cell in other slice) --
            adata_concat.obsm["spatial_match_partner"] = np.vstack([
                partner_coords_s1,   # for slice_1 cells: their partner in slice_2
                partner_coords_s2,   # for slice_2 cells: their partner in slice_1
            ])
 
            # -- match partner index (index into the OTHER slice, -1 = unmatched) --
            adata_concat.obs["match_partner_idx"] = np.concatenate([
                rev_partner_idx,     # slice_1 cells → index in slice_2
                fwd_partner_idx,     # slice_2 cells → index in slice_1
            ]).astype(int)

            # -- which slice the partner lives in --
            adata_concat.obs["match_partner_slice"] = (
                ["slice_2"] * n1 + ["slice_1"] * n2
            )
 
            # -- cosine similarity of the match --
            cos_sim_s1 = np.full(n1, np.nan)
            cos_sim_s1[has_rev_match] = rev_cosine_sim[has_rev_match]
            adata_concat.obs["match_cosine_sim"] = np.concatenate([
                cos_sim_s1,          # slice_1 cells
                fwd_cosine_sim,      # slice_2 cells
            ])

            # SLAT alignment file 
            out_h5ad = os.path.join(output_adata, f"Sim_Alignment_slice{sid1}_vs_slice{sid2}_SLAT.h5ad")
            adata_concat.write(out_h5ad)
            
            try:
                # plotting the alignment for initial analyis 
                img_path = os.path.join(img_dir, f"SLAT_slice{sid1}_vs_slice{sid2}.png")
                plot_3D_alignment_custom(multi_align, matching, sid1, sid2, img_path)
    
            except UnboundLocalError:
                print("Ignoring SC-SLAT c_map bug; skipping line coloring.")

# loading all mice into the dataset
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
    base_outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/sim_data/pairwise/SLAT"

    dataset = args.dataset
    data_path = os.path.join(input_dir, f"{dataset}.h5ad")

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    
    # ---- choose alpha based on dataset type ----
    if dataset.startswith("bins_"):
        alpha = 90
    elif dataset.startswith("spots_"):
        alpha = 160
    elif dataset.startswith("cell_obs_sectioned_"):
        alpha = 200
    else:
        raise ValueError(f"Unknown dataset type for: {dataset}")

    outdir = os.path.join(base_outdir, dataset)
    output_adata = os.path.join(outdir, "adata_results")
    output_images = os.path.join(outdir, "images")

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(output_adata, exist_ok=True)
    os.makedirs(output_images, exist_ok=True)

    adata = sc.read_h5ad(data_path)

    print(f"Running dataset: {dataset}")
    print(f"Output dir: {outdir}")

    run_pairwise(adata=adata, 
                outdir=outdir,
                output_adata=output_adata,
                img_dir=output_images,
                 slice_id_key="slice_id",
                 alpha=alpha)
