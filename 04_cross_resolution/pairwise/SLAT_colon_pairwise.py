import os

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

import random
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

import scSLAT
from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match
from scSLAT.model.prematch import icp, alpha_shape, rotate_via_numpy
from scSLAT.viz import match_3D_multi, hist, Sankey

import cv2

print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version (PyTorch):", torch.version.cuda)

from itertools import combinations
import glob
from scipy.spatial import Delaunay
import argparse

if not hasattr(Delaunay, "vertices"):
    Delaunay.vertices = property(lambda self: self.simplices)

from mpl_toolkits.mplot3d import Axes3D


def plot_3D_alignment_custom(multi_align, matching, s1, s2, save_path):
    import numpy as np
    import matplotlib.pyplot as plt

    df0 = multi_align.dataset_A
    df1 = multi_align.dataset_B

    pos0 = df0[['x','y']].values
    pos1 = df1[['x','y']].values

    pos0 = np.hstack([pos0, np.zeros((pos0.shape[0], 1))])
    pos1 = np.hstack([pos1, np.ones((pos1.shape[0], 1))])

    subset = multi_align.subset

    if subset is None:
        pairs = matching.T

        n0, n1 = pos0.shape[0], pos1.shape[0]
        pairs = [(a,b) for a,b in pairs if a < n0 and b < n1]

    else:
        idx_A = subset[0]
        idx_B = subset[1]

        map_A = {orig:i for i,orig in enumerate(idx_A)}
        map_B = {orig:i for i,orig in enumerate(idx_B)}

        remapped = []
        for a,b in matching.T:
            if a in map_A and b in map_B:
                remapped.append((map_A[a], map_B[b]))

        pairs = remapped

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

            n1 = slice_1.shape[0]
            n2 = slice_2.shape[0]

            spatial_info1 = slice_1.obsm['spatial']
            spatial_info2 = slice_2.obsm['spatial']

            alpha = 300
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

            for f, sl in [(f1, slice_1), (f2, slice_2)]:
                if "Visium_HD_Human_Colon_Cancer_P2_filtered_scaled_16_um.h5ad" in f:
                    print("------- Visium HD tech ---------", f)
                    Cal_Spatial_Net(sl, k_cutoff=10, model='KNN')
                elif "Visium_V2_Human_Colon_Cancer_P2_filtered_scaled.h5ad" in f:
                    print("------- Visium tech ---------", f)
                    Cal_Spatial_Net(sl, k_cutoff=10, model='KNN')
                else:
                    Cal_Spatial_Net(sl, k_cutoff=10, model='KNN')

            edges, features = load_anndatas([slice_1, slice_2], feature='DPCA',check_order=False)

            embd0, embd1, time = run_SLAT(features, edges)

            # Reverse: slice_1 → slice_2 (many-to-one inversion, keep highest similarity)

            best, index, similarity = spatial_match(
                [embd0, embd1], adatas=[slice_1, slice_2], reorder=False
            )

            fwd_partner_idx = best
            fwd_cosine_sim = similarity[:, 0]

            rev_partner_idx = np.full(n1, -1, dtype=int)
            rev_cosine_sim = np.full(n1, -np.inf)

            for s2_idx, s1_idx in enumerate(best):
                sim = similarity[s2_idx, 0]
                if sim > rev_cosine_sim[s1_idx]:
                    rev_partner_idx[s1_idx] = s2_idx
                    rev_cosine_sim[s1_idx] = sim

            has_rev_match = rev_partner_idx >= 0

            partner_coords_s2 = slice_1.obsm['spatial'][best]

            partner_coords_s1 = np.full((n1, 2), np.nan)
            partner_coords_s1[has_rev_match] = slice_2.obsm['spatial'][
                rev_partner_idx[has_rev_match]
            ]

            slice_1_df = pd.DataFrame({'index': range(embd0.shape[0]),
                                    'x': slice_1.obsm['spatial'][:,0],
                                    'y': slice_1.obsm['spatial'][:,1]})
            slice_2_df = pd.DataFrame({'index': range(embd1.shape[0]),
                                    'x': slice_2.obsm['spatial'][:,0],
                                    'y': slice_2.obsm['spatial'][:,1]})

            matching = np.array([range(index.shape[0]), best])

            multi_align = match_3D_multi(slice_1_df, slice_2_df, matching,meta=None,
                                scale_coordinate=False, subsample_size= 150)

            section_ids = ["slice_1", "slice_2"]
            adata_concat = slice_1.concatenate(
                slice_2,
                batch_key="slice_id",
                batch_categories=section_ids,
                index_unique=None,
            )

            dfA = multi_align.dataset_A[["x", "y"]]
            dfB = multi_align.dataset_B[["x", "y"]]
            aligned_df = pd.concat([dfA, dfB], axis=0, ignore_index=True)
            adata_concat.obsm["spatial_aligned"] = aligned_df.to_numpy()

            adata_concat.obsm["spatial_match_partner"] = np.vstack([
                partner_coords_s1,
                partner_coords_s2,
            ])

            adata_concat.obs["match_partner_idx"] = np.concatenate([
                rev_partner_idx,
                fwd_partner_idx,
            ]).astype(int)

            adata_concat.obs["match_partner_slice"] = (
                ["slice_2"] * n1 + ["slice_1"] * n2
            )

            cos_sim_s1 = np.full(n1, np.nan)
            cos_sim_s1[has_rev_match] = rev_cosine_sim[has_rev_match]
            adata_concat.obs["match_cosine_sim"] = np.concatenate([
                cos_sim_s1,
                fwd_cosine_sim,
            ])

            if "in_tissue" in adata_concat.obs.columns:
                x = adata_concat.obs["in_tissue"]

                if x.dtype == "object":
                    x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)

                x = pd.to_numeric(x, errors="coerce").fillna(0)
                adata_concat.obs["in_tissue"] = (x != 0)

            for col in ["array_row", "array_col"]:
                if col in adata_concat.obs.columns:
                    x = adata_concat.obs[col]
                    if x.dtype == "object":
                        x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)
                    adata_concat.obs[col] = pd.to_numeric(x, errors="coerce").round().astype("Int64")

            obj_cols = adata_concat.obs.columns[adata_concat.obs.dtypes == "object"]
            if len(obj_cols) > 0:
                for c in obj_cols:
                    adata_concat.obs[c] = adata_concat.obs[c].astype(str)

            out_h5ad = os.path.join(output_adata, f"Colon_Alignment_slice{s1}_vs_slice{s2}_SLAT.h5ad")
            adata_concat.write(out_h5ad)

            img_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SLAT/images"
            img_path = os.path.join(img_dir, f"Alignment_colon_{s1}_vs_{s2}_SLAT.png")
            try:
                plot_3D_alignment_custom(multi_align, matching, s1, s2, img_path)
            except UnboundLocalError:
                print("Ignoring SC-SLAT c_map bug; skipping line coloring.")

outdir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SLAT"
output_adata="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SLAT/adata_results"

paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
]
by_technology = {"P2_cross_tech": paths}

data_aligned= run_pairwise(by_technology, outdir, output_adata)
