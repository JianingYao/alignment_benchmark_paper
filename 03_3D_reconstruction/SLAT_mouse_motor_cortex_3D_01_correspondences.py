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
from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match, run_SLAT_multi
from scSLAT.model.prematch import icp, alpha_shape, rotate_via_numpy
from scSLAT.viz import match_3D_multi, hist, Sankey, build_3D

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

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
used_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

result_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D/SLAT"
OUT_FILE = os.path.join(result_path, "SLAT_mouse_motor_cortex.h5ad")
K_CUTOFF = 10

adata_full=sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/SPACEL_data/data/merfish_mouse_brain/merfish_mouse_brain.h5ad")

key_use=adata_full.obs["slice_id"].unique().to_list()
print(key_use, "---------- slice order ---------")

key_use=['mouse1_slice1', 'mouse1_slice10', 'mouse1_slice21', 'mouse1_slice31', 'mouse1_slice40', 'mouse1_slice50', 'mouse1_slice62',
 'mouse1_slice71', 'mouse1_slice81', 'mouse1_slice91', 'mouse1_slice102', 'mouse1_slice112', 'mouse1_slice122', 'mouse1_slice131', 'mouse1_slice153',
 'mouse1_slice162', 'mouse1_slice170', 'mouse1_slice180', 'mouse1_slice190', 'mouse1_slice200', 'mouse1_slice201', 'mouse1_slice212',
 'mouse1_slice221', 'mouse1_slice232', 'mouse1_slice241', 'mouse1_slice251', 'mouse1_slice260', 'mouse1_slice271', 'mouse1_slice283',
 'mouse1_slice291', 'mouse1_slice301', 'mouse1_slice313', 'mouse1_slice326']

print(key_use, "------- inforced order ------")

adatas = []
for key in key_use:
    mask = adata_full.obs["slice_id"] == key
    n = mask.sum()
    if n == 0:
        print(f"WARNING: '{key}' has 0 cells, skipping.")
        continue
    adatas.append(adata_full[mask].copy())
    print(f"  {key}: {n} cells")

print(f"\n{len(adatas)} slices ready.")

for ad in adatas:
    if isinstance(ad.obsm["spatial"], pd.DataFrame):
        ad.obsm["spatial"] = ad.obsm["spatial"].to_numpy()

matching_list, zip_res = run_SLAT_multi(adatas, k_cutoff=K_CUTOFF)

for k, m in enumerate(matching_list):
    print(f"pair {k}: type={type(m)}, shape={np.array(m).shape}, "
          f"slice_a={adatas[k].n_obs}, slice_b={adatas[k+1].n_obs}")
    if hasattr(m, 'max'):
        print(f"  max value={m.max()}, min value={m.min()}")

print("\nAssembling output...")

n_slices = len(adatas)

for k, ad in enumerate(adatas):
    n = ad.shape[0]
    sid = key_use[k]

    ad.obs["match_prev_slice"] = "none"
    ad.obs["match_prev_idx"] = -1
    ad.obs["match_prev_cosine"] = np.nan
    ad.obsm["spatial_match_prev"] = np.full((n, 2), np.nan)

    ad.obs["match_next_slice"] = "none"
    ad.obs["match_next_idx"] = -1
    ad.obs["match_next_cosine"] = np.nan
    ad.obsm["spatial_match_next"] = np.full((n, 2), np.nan)

for i, (best, index, similarity) in enumerate(zip_res):
    a1 = adatas[i]
    a2 = adatas[i + 1]
    n1 = a1.shape[0]
    n2 = a2.shape[0]

    a2.obs["match_prev_slice"] = key_use[i]
    a2.obs["match_prev_idx"] = best.astype(int)
    a2.obs["match_prev_cosine"] = similarity[:, 0]
    a2.obsm["spatial_match_prev"] = a1.obsm["spatial"][best]

    rev_idx = np.full(n1, -1, dtype=int)
    rev_sim = np.full(n1, -np.inf)
    for s2_idx, s1_idx in enumerate(best):
        sim = similarity[s2_idx, 0]
        if sim > rev_sim[s1_idx]:
            rev_idx[s1_idx] = s2_idx
            rev_sim[s1_idx] = sim

    has_match = rev_idx >= 0
    a1.obs["match_next_slice"] = key_use[i + 1]
    a1.obs["match_next_idx"] = rev_idx
    rev_cos = np.full(n1, np.nan)
    rev_cos[has_match] = rev_sim[has_match]
    a1.obs["match_next_cosine"] = rev_cos
    coords = np.full((n1, 2), np.nan)
    coords[has_match] = a2.obsm["spatial"][rev_idx[has_match]]
    a1.obsm["spatial_match_next"] = coords

adata_all = adatas[0].concatenate(
    adatas[1:],
    batch_key="slice_id",
    batch_categories=key_use,
    index_unique=None,
)

os.makedirs(result_path, exist_ok=True)
print(f"Writing {OUT_FILE} ...")
adata_all.write(OUT_FILE)
print("Done.")
