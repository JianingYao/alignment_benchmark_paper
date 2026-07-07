"""
stair_ccf_align.py

Cross-brain CCF alignment benchmark using STAIR.

Injects a single ABCA-2 slice (query) into an ABCA-1 reference window and asks
STAIR to localize it in the ABCA-1 CCF frame. Run once per query slice.

Procedure:
  1. Load adata_1.h5ad (ABCA-1, reference source) and adata_2.h5ad (ABCA-2, query source)
  2. Anchor a 15-slice reference window on the ABCA-1 match slice (--gt_slice),
     INCLUDING the match slice (it is a reference, not held out)
  3. Extract the ABCA-2 query slice (--query_slice) from adata_2
  4. Concatenate reference + query (join="inner"), run STAIR
  5. Predict CCF coordinates for the query slice
  6. Evaluate:
       - AP : slice-level scalar vs the ABCA-1 match slice mean AP (053/098)
       - DV/ML : per-cell vs the query's OWN native CCF coords (same CCFv3 frame),
                 PCC + raw MAE + translation-corrected MAE (+ measured offset)

Two output figures:
  plot1_vs_match.png   — query landing vs the match slice (053/098): ML/DV spatial
                         overlay (different cells -> overlay, not per-cell) + AP scalar bar
  plot2_vs_native.png  — per-cell scatter vs the query's own native CCF for ML/DV,
                         AP panel referenced to ABCA-1 (053/098)

Usage:
    conda activate STAIR
    python stair_ccf_align.py \
        --query_slice Zhuang-ABCA-2.025 \
        --gt_slice    Zhuang-ABCA-1.053 \
        --result_dir results/abca2_025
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

# ── args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--query_slice", type=str, required=True,
                    help="ABCA-2 section label to inject as query (e.g. 'Zhuang-ABCA-2.025').")
parser.add_argument("--gt_slice", type=str, required=True,
                    help="ABCA-1 match slice the query is most similar to (e.g. 'Zhuang-ABCA-1.053'). "
                         "Anchors the reference window AND is the AP ground truth.")
parser.add_argument("--ref_data", type=str,
                    default="/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/ccf/raw/adata_1.h5ad",
                    help="ABCA-1 reference atlas.")
parser.add_argument("--query_data", type=str,
                    default="/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/ccf/raw/adata_2.h5ad",
                    help="ABCA-2 atlas (cross-brain query source).")
parser.add_argument("--n_ref", type=int, default=15,
                    help="Number of ABCA-1 reference slices (memory-capped).")
parser.add_argument("--result_dir", type=str,
                    default="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/ccf/stair/run_001")
parser.add_argument("--fig_dir", type=str,
                    default="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/ccf/stair/figures",
                    help="Directory for output figures")
parser.add_argument("--hvg", type=int, default=3000,
                    help="Number of highly variable genes for STAIR embedding")
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()


# -- reference window selection ────────────────────────────────────────────────
def select_reference_window(slices_ordered, anchor_label, n_ref=15):
    """n_ref reference slices centered on (and INCLUDING) the anchor slice.

    Anchor here is the ABCA-1 match slice (053/098), not the query. The query is
    cross-brain (ABCA-2) and is not present in slices_ordered, so the window is
    built around the match slice instead of around the query.
    """
    idx = slices_ordered.index(anchor_label)
    n = len(slices_ordered)
    half = n_ref // 2

    start = idx - half
    end = start + n_ref
    # clamp to bounds while keeping the window n_ref wide where possible
    if start < 0:
        start, end = 0, min(n_ref, n)
    if end > n:
        end, start = n, max(0, n - n_ref)

    selected = list(range(start, end))
    assert anchor_label in [slices_ordered[i] for i in selected], "anchor dropped from window"
    return [slices_ordered[i] for i in selected]


# ── translation-corrected MAE ──────────────────────────────────────────────────
def offset_corrected_mae(pred, gt):
    """Remove a pure global shift (the only legitimate cross-brain frame artifact),
    then MAE. Returns (corrected_mae, offset). offset is the measured frame shift (mm)."""
    offset = pred.mean() - gt.mean()
    mae = np.mean(np.abs((pred - offset) - gt))
    return mae, offset


def pcc(a, b):
    return np.corrcoef(a, b)[0, 1]


# ── paths ─────────────────────────────────────────────────────────────────────

REF_PATH   = args.ref_data
QUERY_PATH = args.query_data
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

# ── load reference (ABCA-1) and query (ABCA-2) ────────────────────────────────
print("Loading ABCA-1 reference atlas...")
adata_ref_full = ad.read_h5ad(REF_PATH)
adata_ref_full.obs_names_make_unique()
adata_ref_full.var_names_make_unique()
print(f"  Loaded: {adata_ref_full.n_obs:,} cells, {adata_ref_full.obs['section_index'].nunique()} slices")

print("Loading ABCA-2 query atlas...")
adata_query_full = ad.read_h5ad(QUERY_PATH)
adata_query_full.obs_names_make_unique()
adata_query_full.var_names_make_unique()
print(f"  Loaded: {adata_query_full.n_obs:,} cells, {adata_query_full.obs['section_index'].nunique()} slices")

# fail loudly if the ABCA-2 file lacks the fields the pipeline needs
required_cols = ["stereo_AP", "stereo_DV", "stereo_ML", "merfish_x", "merfish_y"]
missing = [c for c in required_cols if c not in adata_query_full.obs.columns]
assert not missing, f"adata_2 missing required obs columns: {missing}"

# ── resolve query / match slice ───────────────────────────────────────────────

query_label = args.query_slice
gt_slice    = args.gt_slice

query_sections = adata_query_full.obs["section_index"].astype(str).unique().tolist()
assert query_label in query_sections, f"Query slice '{query_label}' not in adata_2"

# ABCA-1 slices ordered by AP — one entry per slice, not per cell
slices_ordered = (
    adata_ref_full.obs[["section_index", "stereo_AP"]]
    .drop_duplicates(subset="section_index")
    .sort_values("stereo_AP")["section_index"]
    .astype(str)
    .tolist()
)
assert gt_slice in slices_ordered, f"Match slice '{gt_slice}' not found in ABCA-1"

# ── sanitize ABCA-1 slice names for PyTorch (dots forbidden in parameter names) ─

slice_name_map      = {s: s.replace(".", "_") for s in slices_ordered}
gt_slice_safe       = slice_name_map[gt_slice]
slices_ordered_safe = [slice_name_map[s] for s in slices_ordered]

adata_ref_full.obs["section_index"] = (
    adata_ref_full.obs["section_index"].astype(str).map(slice_name_map)
)

# ── select reference window (anchored on the match slice, includes it) ─────────
QUERY_KEY = "query"
ref_slice_labels      = select_reference_window(slices_ordered, gt_slice, n_ref=args.n_ref)
ref_slice_labels_safe = [slice_name_map[s] for s in ref_slice_labels]
assert gt_slice_safe in ref_slice_labels_safe, "match slice must be inside the reference window"

adata_ref   = adata_ref_full[adata_ref_full.obs["section_index"].isin(ref_slice_labels_safe)].copy()
adata_query = adata_query_full[adata_query_full.obs["section_index"].astype(str) == query_label].copy()

print(f"\nQuery slice (ABCA-2): {query_label}")
print(f"Match slice (ABCA-1): {gt_slice}  -> reference window anchor")
print(f"Reference: {adata_ref.n_obs:,} cells, {adata_ref.obs['section_index'].nunique()} slices")
print(f"Query:     {adata_query.n_obs:,} cells")

# AP ground truth = match slice mean AP (the frame STAIR's pred_z can actually emit)
gt_match_AP = float(adata_ref.obs.loc[adata_ref.obs["section_index"] == gt_slice_safe, "stereo_AP"].mean())
# match slice per-cell ML/DV for the spatial overlay (different cells -> overlay only)
match_mask  = adata_ref.obs["section_index"] == gt_slice_safe
gt_match_ML = adata_ref.obs.loc[match_mask, "stereo_ML"].values
gt_match_DV = adata_ref.obs.loc[match_mask, "stereo_DV"].values

# ── label the query slice ─────────────────────────────────────────────────────

adata_query.obs["section_index"] = QUERY_KEY
adata_query.obs["section_index"] = adata_query.obs["section_index"].astype("category")

# stable id so pred<->gt are matched by cell, never by position
adata_query.obs["cell_id"] = adata_query.obs_names.astype(str)

# query's OWN native CCF coords = ground truth for per-cell DV/ML (same CCFv3 frame)
gt_df = pd.DataFrame(
    {
        "AP": adata_query.obs["stereo_AP"].values,
        "DV": adata_query.obs["stereo_DV"].values,
        "ML": adata_query.obs["stereo_ML"].values,
    },
    index=adata_query.obs["cell_id"].values,
)
query_ap_native = float(gt_df["AP"].mean())  # sanity check on the 053/098 pairing

# zero out CCF coordinates in query — these are what we're predicting
adata_query.obs["stereo_AP"] = np.nan
adata_query.obs["stereo_DV"] = np.nan
adata_query.obs["stereo_ML"] = np.nan
adata_query.obsm["spatial_ccf_2d"] = np.zeros((adata_query.n_obs, 2), dtype=np.float32)
adata_query.obsm["spatial_ccf_3d"] = np.zeros((adata_query.n_obs, 3), dtype=np.float32)

# ── print / save query info ───────────────────────────────────────────────────

print(f"\n  GT AP (match slice {gt_slice}): {gt_match_AP:.4f} mm")
print(f"  Native query AP (mean, sanity): {query_ap_native:.4f} mm")
print(f"  AP pairing gap |native - match|: {abs(query_ap_native - gt_match_AP):.4f} mm")

with open(f"{RESULT_DIR}/query_info.txt", "w") as f:
    f.write(f"query_slice: {query_label}\n")
    f.write(f"match_slice: {gt_slice}\n")
    f.write(f"gt_match_AP: {gt_match_AP:.6f}\n")
    f.write(f"query_ap_native_mean: {query_ap_native:.6f}\n")
    f.write(f"n_ref: {args.n_ref}\n")

# ── concatenate reference + query ─────────────────────────────────────────────

adata = ad.concat([adata_ref, adata_query], join="inner")
adata.obs_names_make_unique()
adata.obs["section_index"] = adata.obs["section_index"].astype(str).astype("category")

# rebuild obsm (dropped by concat)
adata.obsm["spatial"]        = adata.obs[["merfish_x", "merfish_y"]].values.astype(np.float32)
adata.obsm["spatial_ccf_2d"] = adata.obs[["stereo_ML", "stereo_DV"]].fillna(0).values.astype(np.float32)
# 2D = the in-plane CCF axes (ML, DV); AP is the orthogonal across-slice (stacking) axis.
# For the query ALL three are unknown and predicted: ML/DV by pred_xy (mapping query MERFISH
# x/y into the reference ML/DV frame), AP at slice level by pred_z. Reference values are real
# anchors; the query's zeros are placeholders (fillna only hits query rows).
adata.obsm["spatial_ccf_3d"] = adata.obs[["stereo_ML", "stereo_DV", "stereo_AP"]].fillna(0).values.astype(np.float32)

print(f"\nCombined: {adata.n_obs:,} cells, {adata.obs['section_index'].nunique()} slices")

# ── slice order for HGAT (reference in AP order, query last) ──────────────────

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

preds_AP, nearest_slices = loc_pred.pred_z(loc_key="stereo_AP_slice", num_mnn=20)
predicted_AP  = preds_AP[0]
nearest_slice = nearest_slices[0]
nearest_is_match = (str(nearest_slice) == gt_slice_safe)

print(f"\n  GT AP (match {gt_slice}): {gt_match_AP:.4f} mm")
print(f"  Predicted AP:            {predicted_AP:.4f} mm")
print(f"  AP error (vs match):     {abs(predicted_AP - gt_match_AP):.4f} mm")
print(f"  Nearest ref slice:       {nearest_slice}  (== match? {nearest_is_match})")

adata_aligned_query = loc_pred.pred_xy(
    spatial_key_query="spatial",       # query in its original MERFISH x/y space
    spatial_key_ref="spatial_ccf_2d",
    spatial_key_3d="spatial_ccf_3d",
    emb_key="STAIR",
    alpha_query=2,
    alpha_ref=1,
)

adata_aligned_query.obs["pred_AP"] = adata_aligned_query.obsm["spatial_ccf_3d"][:, 2]
adata_aligned_query.obs["pred_DV"] = adata_aligned_query.obsm["spatial_ccf_3d"][:, 1]
adata_aligned_query.obs["pred_ML"] = adata_aligned_query.obsm["spatial_ccf_3d"][:, 0]

# ── align pred <-> native gt by cell_id (NOT position) ────────────────────────

# STAIR's pred_xy rebuilds the query AnnData and drops custom obs columns; the
# index (obs_names) survives. Recover cell_id from it. The isin check below is the
# guardrail: it fails loudly if obs_names diverged from the gt keys (e.g. a
# make_unique rename from a cross-atlas barcode collision between ABCA-1/ABCA-2).
if "cell_id" not in adata_aligned_query.obs.columns:
    adata_aligned_query.obs["cell_id"] = adata_aligned_query.obs_names.astype(str)

order = adata_aligned_query.obs["cell_id"].astype(str).values
assert pd.Series(order).isin(gt_df.index).all(), "query cell_id mismatch — gt/pred misaligned"
gt_aligned = gt_df.loc[order]

pred_AP = adata_aligned_query.obs["pred_AP"].values
pred_DV = adata_aligned_query.obs["pred_DV"].values
pred_ML = adata_aligned_query.obs["pred_ML"].values

gt_AP = gt_aligned["AP"].values   # native (constant within slice; per-cell AP is degenerate)
gt_DV = gt_aligned["DV"].values   # native — valid per-cell GT for DV
gt_ML = gt_aligned["ML"].values   # native — valid per-cell GT for ML

# ── evaluate ──────────────────────────────────────────────────────────────────

print("\n--- Evaluation ---")

# AP — slice-level scalar, scored against the ABCA-1 match slice (frame STAIR can emit)
ap_error_vs_match  = abs(predicted_AP - gt_match_AP)
ap_error_vs_native = abs(predicted_AP - query_ap_native)  

# DV / ML — per-cell vs the query's OWN native coords (same CCFv3 frame)
corr_DV = pcc(pred_DV, gt_DV)
corr_ML = pcc(pred_ML, gt_ML)

mae_DV_raw = np.mean(np.abs(pred_DV - gt_DV))
mae_ML_raw = np.mean(np.abs(pred_ML - gt_ML))

mae_DV_corr, offset_DV = offset_corrected_mae(pred_DV, gt_DV)
mae_ML_corr, offset_ML = offset_corrected_mae(pred_ML, gt_ML)

# AP per-cell PCC kept "as is" for the plot, though degenerate (constant within slice)
corr_AP = pcc(pred_AP, gt_AP)
err_AP  = np.abs(pred_AP - gt_AP)
err_3d  = np.sqrt((pred_AP - gt_AP) ** 2 + (pred_DV - gt_DV) ** 2 + (pred_ML - gt_ML) ** 2)

print(f"  AP  — slice-level err vs native: {ap_error_vs_native:.4f} mm "
      f"(vs match: {ap_error_vs_match:.4f} mm)")
print(f"  DV  — PCC: {corr_DV:.4f} | MAE raw: {mae_DV_raw:.4f} | "
      f"MAE corr: {mae_DV_corr:.4f} (offset {offset_DV:+.4f} mm)")
print(f"  ML  — PCC: {corr_ML:.4f} | MAE raw: {mae_ML_raw:.4f} | "
      f"MAE corr: {mae_ML_corr:.4f} (offset {offset_ML:+.4f} mm)")

results = {
    "query_slice":          query_label,
    "match_slice":          gt_slice,
    "gt_match_AP":          gt_match_AP,
    "query_ap_native_mean": query_ap_native,
    "predicted_AP":         predicted_AP,
    "AP_error_vs_match_mm": ap_error_vs_match,
    "AP_error_vs_native_mm": ap_error_vs_native,
    "nearest_ref_slice":    nearest_slice,
    "nearest_is_match":     nearest_is_match,
    "DV_PCC":               corr_DV,
    "ML_PCC":               corr_ML,
    "DV_MAE_raw":           mae_DV_raw,
    "ML_MAE_raw":           mae_ML_raw,
    "DV_MAE_corr":          mae_DV_corr,
    "ML_MAE_corr":          mae_ML_corr,
    "DV_offset_mm":         offset_DV,
    "ML_offset_mm":         offset_ML,
    "cell_AP_PCC_degenerate": corr_AP,   # kept as-is, not a valid metric
    "cell_AP_MAE":          err_AP.mean(),
    "cell_3D_MAE":          err_3d.mean(),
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

# Plot 1 — vs the MATCH slice (053/098). ML/DV are different cells, so this is a
# spatial OVERLAY (not a per-cell scatter); AP is a slice-level scalar comparison.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5),
                         gridspec_kw={"width_ratios": [2, 1]})
fig.suptitle(f"Query {query_label} vs match {gt_slice} (ABCA-1 frame)", fontsize=11)

axes[0].scatter(gt_match_ML, gt_match_DV, s=0.5, alpha=0.4, c="steelblue",
                label=f"{gt_slice} cells (ref)", rasterized=True)
axes[0].scatter(pred_ML, pred_DV, s=0.5, alpha=0.4, c="tomato",
                label=f"{query_label} (predicted)", rasterized=True)
axes[0].set_xlabel("ML (mm)"); axes[0].set_ylabel("DV (mm)")
axes[0].set_title("ML/DV spatial overlay")
axes[0].set_aspect("equal")
leg = axes[0].legend(fontsize=7, markerscale=8, loc="best")
for lh in leg.legend_handles:
    lh.set_alpha(1)

axes[1].bar(["predicted", gt_slice], [predicted_AP, gt_match_AP],
            color=["tomato", "steelblue"])
axes[1].set_ylabel("AP (mm)")
axes[1].set_title(f"AP (slice-level)\nerr = {ap_error_vs_match:.3f} mm")
axes[1].tick_params(axis="x", labelrotation=20)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/plot1_vs_match.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot 2 — per-cell vs the query's OWN native CCF for ML/DV; AP referenced to ABCA-1.
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle(f"Per-cell vs native CCF — query: {query_label}", fontsize=11)

# AP panel: ground truth = query's OWN native AP (ABCA-2), per-cell predicted AP on y.
# Native AP of the query slice itself — NOT the ABCA-1 match slice we localize against.
ax = axes[0]
ax.scatter(gt_AP, pred_AP, s=0.5, alpha=0.3, rasterized=True)
lims = [min(gt_AP.min(), pred_AP.min()), max(gt_AP.max(), pred_AP.max())]
pad = 0.05 * (lims[1] - lims[0] + 1e-6)
lims = [lims[0] - pad, lims[1] + pad]
ax.plot(lims, lims, "r--", linewidth=1, label="y=x")
ax.set_xlabel(f"Native {query_label} AP (mm)")
ax.set_ylabel("Predicted AP (mm)")
ax.set_title(f"AP | err vs native={ap_error_vs_native:.3f} mm")
ax.legend(fontsize=7)

# DV / ML panels: per-cell scatter vs native, with PCC + raw MAE + corrected MAE.
for ax, (name, pred, gt, c, mraw, mcorr, off) in zip(
    axes[1:],
    [
        ("DV", pred_DV, gt_DV, corr_DV, mae_DV_raw, mae_DV_corr, offset_DV),
        ("ML", pred_ML, gt_ML, corr_ML, mae_ML_raw, mae_ML_corr, offset_ML),
    ],
):
    ax.scatter(gt, pred, s=0.5, alpha=0.3, rasterized=True)
    lims = [min(gt.min(), pred.min()), max(gt.max(), pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1, label="y=x")
    ax.set_xlabel(f"Native {name} (mm)")
    ax.set_ylabel(f"Predicted {name} (mm)")
    ax.set_title(f"{name} | PCC={c:.3f}\nMAE {mraw:.3f} | corr {mcorr:.3f} (off {off:+.3f})")
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/plot2_vs_native.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"  Plots saved to {FIG_DIR}/")

# ── save aligned query adata ──────────────────────────────────────────────────

out_h5ad = f"{RESULT_DIR}/adata_aligned_query.h5ad"
adata_aligned_query.write_h5ad(out_h5ad)
print(f"\n  Aligned query adata saved: {out_h5ad}")

print("\nDone.")