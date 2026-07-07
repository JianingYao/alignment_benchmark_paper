"""
stair_ccf_align.py

Leave-one-out CCF alignment benchmark using STAIR on Zhuang-ABCA-1.

Procedure:
  1. Load raw/adata_1.h5ad (129 slices)
  2. Pick a random held-out slice as the query
  3. Build reference atlas from remaining 128 slices
  4. Concatenate reference + query, run STAIR
  5. Predict CCF coordinates for query slice
  6. Compare predicted vs ground truth CCF coordinates

Usage:
    conda activate STAIR
    python stair_ccf_align.py --query_slice Zhuang-ABCA-1.064 --result_dir results/run_001

    # or let the script pick a random slice:
    python stair_ccf_align.py --result_dir results/run_001
"""

import os
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import matplotlib.pyplot as plt

def report(adata, name):
    print(f"\n{name}")
    print("-" * 60)
    print(f"Cells : {adata.n_obs:,}")
    print(f"Genes : {adata.n_vars:,}")
    print("Cells per slice:")
    print(adata.obs["section_index"].value_counts().sort_index())

# ── args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--query_slice", type=str, default=None,
                    help="Section label to hold out as query (e.g. 'Zhuang-ABCA-1.064'). "
                         "If not provided, a random middle slice is chosen.")
parser.add_argument("--result_dir", type=str,
                    default="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/ccf/stair/run_001")
parser.add_argument("--fig_dir", type=str,
                    default="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/ccf/stair/figures",
                    help="Directory for output figures")
parser.add_argument("--hvg", type=int, default=3000,
                    help="Number of highly variable genes for STAIR embedding")
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()


# -- reference slice selection ─────────────────────────────────────────────────────────
def select_reference_slices(slices_ordered, query_label, n_ref=15):
    idx = slices_ordered.index(query_label)
    n = len(slices_ordered)
    half = n_ref // 2  # floor

    before_idx = list(range(0, idx))
    after_idx  = list(range(idx + 1, n))

    take_before = min(half, len(before_idx))
    take_after  = min(n_ref - take_before, len(after_idx))
    
    # if after is short, compensate by taking more before
    if take_after < n_ref - take_before:
        take_before = min(n_ref - take_after, len(before_idx))

    selected = before_idx[-take_before:] + after_idx[:take_after]
    assert len(selected) == min(n_ref, len(before_idx) + len(after_idx))
    return [slices_ordered[i] for i in selected]

# ── paths ─────────────────────────────────────────────────────────────────────

DATA_PATH  = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/ccf/raw/adata_1.h5ad"
RESULT_DIR = args.result_dir
FIG_DIR    = args.fig_dir

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(f"{RESULT_DIR}/embedding", exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ── inspect STAIR count_key behavior ─────────────────────────────────────────

import STAIR
import inspect
from STAIR.emb_alignment import Emb_Align
src = inspect.getsource(Emb_Align.prepare)
print("=== Emb_Align.prepare source ===")
print(src[:2000])
print("================================\n")

# ── load data ─────────────────────────────────────────────────────────────────

print("Loading ABCA-1 atlas...")
adata_full = ad.read_h5ad(DATA_PATH)
adata_full.obs_names_make_unique()
adata_full.var_names_make_unique()
print(f"  Loaded: {adata_full.n_obs:,} cells, {adata_full.obs['section_index'].nunique()} slices")

# ── pick query slice ──────────────────────────────────────────────────────────
# get slices ordered by AP — one entry per slice, not per cell
slices_ordered = (
    adata_full.obs[["section_index", "stereo_AP"]]
    .drop_duplicates(subset="section_index")
    .sort_values("stereo_AP")["section_index"]
    .astype(str)
    .tolist()
)

if args.query_slice is not None:
    query_label = args.query_slice
    assert query_label in slices_ordered, f"Query slice '{query_label}' not found in dataset"
else:
    # pick a random middle slice (avoid extremes — boundary slices are harder)
    np.random.seed(42)
    mid_slices = slices_ordered[10:-10]
    query_label = np.random.choice(mid_slices)

# ── sanitize slice names for PyTorch (dots forbidden in parameter names) ──────
# Do this after query_label is resolved but before any lookup into adata_full.obs

slice_name_map     = {s: s.replace(".", "_") for s in slices_ordered}
query_label_safe   = slice_name_map[query_label]
slices_ordered_safe = [slice_name_map[s] for s in slices_ordered]

adata_full.obs["section_index"] = (
    adata_full.obs["section_index"].astype(str).map(slice_name_map)
)

# ── print / save query info ───────────────────────────────────────────────────

print(f"\nQuery slice: {query_label}")
query_ap = adata_full.obs.loc[
    adata_full.obs["section_index"] == query_label_safe, "stereo_AP"
].mean()
print(f"  Ground truth AP, mean of the Stereo_AP axis: {query_ap:.4f} mm")
print(f"  AP rank: {slices_ordered.index(query_label) + 1} / {len(slices_ordered)}")

with open(f"{RESULT_DIR}/query_info.txt", "w") as f:
    f.write(f"query_slice: {query_label}\n")
    f.write(f"ground_truth_AP: {query_ap:.6f}\n")
    f.write(f"ap_rank: {slices_ordered.index(query_label) + 1}\n")
    f.write(f"total_slices: {len(slices_ordered)}\n")

# ── split reference and query ─────────────────────────────────────────────────
QUERY_KEY        = "query"
ref_slice_labels = select_reference_slices(slices_ordered, query_label, n_ref=15) # get 15 reference slices in AP order, excluding the query slice
ref_slice_labels_safe = [slice_name_map[s] for s in ref_slice_labels] # sanitize reference slice names for PyTorch (dots forbidden in parameter names)

adata_ref   = adata_full[adata_full.obs["section_index"].isin(ref_slice_labels_safe)].copy() # reference adata with only the selected reference slices
adata_query = adata_full[adata_full.obs["section_index"] == query_label_safe].copy() # query adata with only the selected query slice

print(f"\nReference: {adata_ref.n_obs:,} cells, {adata_ref.obs['section_index'].nunique()} slices")
print(f"Query:     {adata_query.n_obs:,} cells")

# ── label the query slice ─────────────────────────────────────────────────────

adata_query.obs["section_index"] = QUERY_KEY
adata_query.obs["section_index"] = adata_query.obs["section_index"].astype("category")

# save ground truth CCF coordinates before zeroing
gt_AP = adata_query.obs["stereo_AP"].values.copy()
gt_DV = adata_query.obs["stereo_DV"].values.copy()
gt_ML = adata_query.obs["stereo_ML"].values.copy()

# zero out CCF coordinates in query — these are what we're predicting
adata_query.obs["stereo_AP"] = np.nan
adata_query.obs["stereo_DV"] = np.nan
adata_query.obs["stereo_ML"] = np.nan
adata_query.obsm["spatial_ccf_2d"] = np.zeros((adata_query.n_obs, 2), dtype=np.float32)
adata_query.obsm["spatial_ccf_3d"] = np.zeros((adata_query.n_obs, 3), dtype=np.float32)

# ── concatenate reference + query ─────────────────────────────────────────────

report(adata_ref, "Reference")
report(adata_query, "Query")

adata = ad.concat(
    [adata_ref, adata_query],
    join="inner",
)
adata.obs_names_make_unique()

report(adata, "After concat")

print(f"Expected cells: {adata_ref.n_obs + adata_query.n_obs}")

print(f"Actual cells:   {adata.n_obs}")

adata.obs["section_index"] = adata.obs["section_index"].astype(str).astype("category")

# rebuild obsm (dropped by concat)
adata.obsm["spatial"]        = adata.obs[["merfish_x", "merfish_y"]].values.astype(np.float32)
adata.obsm["spatial_ccf_2d"] = adata.obs[["stereo_ML", "stereo_DV"]].fillna(0).values.astype(np.float32) 
# use ML/DV for 2D spatial — AP is the axis we're holding out and predicting, so exclude it from the 2D spatial
adata.obsm["spatial_ccf_3d"] = adata.obs[["stereo_ML", "stereo_DV", "stereo_AP"]].fillna(0).values.astype(np.float32)

print(f"\nCombined: {adata.n_obs:,} cells, {adata.obs['section_index'].nunique()} slices")

# ── slice order for HGAT (reference in AP order, query last) ─────────────────

ref_slices_ordered_safe = [s for s in slices_ordered_safe if s in ref_slice_labels_safe]
keys_use = ref_slices_ordered_safe + [QUERY_KEY]
print(f"Slice order: {len(ref_slices_ordered_safe)} reference slices + query")

# ── STAIR embedding alignment ─────────────────────────────────────────────────

from STAIR.utils import construct_folder

print("\n--- STAIR-Emb: autoencoder pretraining ---")
hvg_use = args.hvg if args.hvg < adata.n_vars else None
if hvg_use is None:
    print(f"  hvg={args.hvg} exceeds n_vars={adata.n_vars} — using all genes (hvg=None)")

emb_align = Emb_Align(
    adata,
    batch_key="section_index",
    hvg=hvg_use,
    result_path=RESULT_DIR,
    device=args.device,
)

emb_align.prepare(count_key=None)
emb_align.preprocess()
emb_align.latent()

# free AE from GPU before HGAT
if hasattr(emb_align, 'model_ae'):
    emb_align.model_ae.to("cpu")
import torch
torch.cuda.empty_cache()

print(f"GPU free after AE: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB")

print("\n--- STAIR-Emb: heterogeneous graph attention ---")
emb_align.prepare_hgat(
    slice_order=keys_use,
    n_neigh_hom=4,
    c_neigh_het=0.5,
)
emb_align.train_hgat(gamma=0.8)

adata, atte = emb_align.predict_hgat()
atte.to_csv(f"{RESULT_DIR}/embedding/attention.csv")
print(f"  Attention matrix saved: {RESULT_DIR}/embedding/attention.csv")

# ── CCF coordinate prediction ─────────────────────────────────────────────────
print("\n--- STAIR-Loc: CCF coordinate prediction ---")
from STAIR.loc_prediction import Loc_Pred

ref_mask = adata.obs["section_index"] != QUERY_KEY

# reference stereo_AP must survive STAIR untouched — fail loudly if it didn't
assert adata.obs.loc[ref_mask, "stereo_AP"].notna().all(), "reference stereo_AP missing — STAIR dropped obs"

# pred_z's drop_duplicates needs one constant AP per slice; query -> 0 (unused placeholder)
slice_ap_mean = adata.obs.loc[ref_mask].groupby("section_index")["stereo_AP"].mean()
adata.obs["stereo_AP_slice"] = adata.obs["section_index"].map(slice_ap_mean).fillna(0)

loc_pred = Loc_Pred(adata, atte, batch_key="section_index", querys=[QUERY_KEY], result_path=RESULT_DIR)

# Check what pred_z actually sees
ref_mask = adata.obs["section_index"] != QUERY_KEY
print(adata.obs.loc[ref_mask, "stereo_AP"].describe())
print(adata.obs.loc[ref_mask, ["section_index", "stereo_AP"]].groupby("section_index").mean())

preds_AP, nearest_slices = loc_pred.pred_z(loc_key="stereo_AP_slice", num_mnn=20)
predicted_AP  = preds_AP[0]
nearest_slice = nearest_slices[0]

print(f"\n  Ground truth AP:  {query_ap:.4f} mm")
print(f"  Predicted AP:     {predicted_AP:.4f} mm")
print(f"  AP error:         {abs(predicted_AP - query_ap):.4f} mm")
print(f"  Nearest ref slice: {nearest_slice}")

adata_aligned_query = loc_pred.pred_xy(
    spatial_key_query="spatial", # cooridnates of the query slice in the original spatial space (e.g. MERFISH x/y)
    spatial_key_ref="spatial_ccf_2d",
    spatial_key_3d="spatial_ccf_3d",
    emb_key="STAIR",
    alpha_query=2,
    alpha_ref=1,
)

adata_aligned_query.obs["pred_AP"] = adata_aligned_query.obsm["spatial_ccf_3d"][:, 2]
adata_aligned_query.obs["pred_DV"] = adata_aligned_query.obsm["spatial_ccf_3d"][:, 1]
adata_aligned_query.obs["pred_ML"] = adata_aligned_query.obsm["spatial_ccf_3d"][:, 0]

# ── evaluate ──────────────────────────────────────────────────────────────────

print("\n--- Evaluation ---")

pred_AP = adata_aligned_query.obs["pred_AP"].values
pred_DV = adata_aligned_query.obs["pred_DV"].values
pred_ML = adata_aligned_query.obs["pred_ML"].values

err_AP = np.abs(pred_AP - gt_AP)
err_DV = np.abs(pred_DV - gt_DV)
err_ML = np.abs(pred_ML - gt_ML)
err_3d = np.sqrt((pred_AP - gt_AP)**2 + (pred_DV - gt_DV)**2 + (pred_ML - gt_ML)**2)

from numpy import corrcoef
corr_AP = corrcoef(pred_AP, gt_AP)[0, 1]
corr_DV = corrcoef(pred_DV, gt_DV)[0, 1]
corr_ML = corrcoef(pred_ML, gt_ML)[0, 1]

print(f"  AP  — MAE: {err_AP.mean():.4f} mm | PCC: {corr_AP:.4f}")
print(f"  DV  — MAE: {err_DV.mean():.4f} mm | PCC: {corr_DV:.4f}")
print(f"  ML  — MAE: {err_ML.mean():.4f} mm | PCC: {corr_ML:.4f}")
print(f"  3D  — MAE: {err_3d.mean():.4f} mm")

results = {
    "query_slice":      query_label,
    "ground_truth_AP":  query_ap,
    "predicted_AP":     predicted_AP,
    "AP_error_mm":      abs(predicted_AP - query_ap),
    "nearest_ref_slice": nearest_slice,
    "cell_AP_MAE":      err_AP.mean(),
    "cell_DV_MAE":      err_DV.mean(),
    "cell_ML_MAE":      err_ML.mean(),
    "cell_3D_MAE":      err_3d.mean(),
    "cell_AP_PCC":      corr_AP,
    "cell_DV_PCC":      corr_DV,
    "cell_ML_PCC":      corr_ML,
}
pd.Series(results).to_csv(f"{RESULT_DIR}/evaluation_results.csv")
print(f"\n  Results saved: {RESULT_DIR}/evaluation_results.csv")

# ── plots ─────────────────────────────────────────────────────────────────────

print("\n--- Saving plots ---")

import seaborn as sns
vmax = atte[atte != 1].max().max()
vmin = atte[atte != 1].min().min()
plt.figure(figsize=(10, 8))
sns.heatmap(atte, vmax=vmax, vmin=vmin, cmap="viridis")
plt.title(f"Slice-level attention — query: {query_label}")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/attention_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle(f"Predicted vs Ground Truth CCF — query: {query_label}", fontsize=11)
for ax, (axis_name, pred, gt, corr) in zip(axes, [
    ("AP", pred_AP, gt_AP, corr_AP),
    ("DV", pred_DV, gt_DV, corr_DV),
    ("ML", pred_ML, gt_ML, corr_ML),
]):
    ax.scatter(gt, pred, s=0.5, alpha=0.3, rasterized=True)
    lims = [min(gt.min(), pred.min()), max(gt.max(), pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1, label="y=x")
    ax.set_xlabel(f"Ground truth {axis_name} (mm)")
    ax.set_ylabel(f"Predicted {axis_name} (mm)")
    ax.set_title(f"{axis_name} | PCC={corr:.3f}")
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/pred_vs_gt_scatter.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
fig.suptitle(f"CCF spatial overlay — query: {query_label}", fontsize=11)
axes[0].scatter(gt_ML, gt_DV, s=0.5, alpha=0.4, c="steelblue", rasterized=True)
axes[0].set_title("Ground truth CCF (ML vs DV)")
axes[0].set_xlabel("ML (mm)"); axes[0].set_ylabel("DV (mm)")
axes[0].set_aspect("equal")
axes[1].scatter(pred_ML, pred_DV, s=0.5, alpha=0.4, c="tomato", rasterized=True)
axes[1].set_title("Predicted CCF (ML vs DV)")
axes[1].set_xlabel("ML (mm)"); axes[1].set_ylabel("DV (mm)")
axes[1].set_aspect("equal")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/spatial_overlay.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"  Plots saved to {FIG_DIR}/")

# ── save aligned query adata ──────────────────────────────────────────────────

out_h5ad = f"{RESULT_DIR}/adata_aligned_query.h5ad"
adata_aligned_query.write_h5ad(out_h5ad)
print(f"\n  Aligned query adata saved: {out_h5ad}")

print("\nDone.")