#!/usr/bin/env python

import os
import sys
import site
from pathlib import Path

USER_SITE = site.getusersitepackages()
if os.path.isdir(USER_SITE) and USER_SITE not in sys.path:
    sys.path.insert(0, USER_SITE)
from itertools import combinations

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch
import easydict

from tqdm import tqdm

# ------------------ SANTO repo + imports ------------------
# NOTE: SANTO code lives in envs_github/SANTO
SANTO_ROOT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/envs_github/SANTO"
os.chdir(SANTO_ROOT)
if SANTO_ROOT not in sys.path:
    sys.path.insert(0, SANTO_ROOT)

from SANTO_utils import santo  # uses your patched utils

print("[SANTO] CWD:", os.getcwd())
print("[SANTO] First sys.path entry:", sys.path[0])

# ------------------ Paths ------------------
INPUT_DIR = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/santo/mouse_hypothalamic_preoptic_merfish"
)
OUTPUT_ROOT = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_merfish_pairwise/SANTO/adata_results"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

print(f"[SANTO] Input dir:  {INPUT_DIR}")
print(f"[SANTO] Output dir: {OUTPUT_ROOT}")

# ------------------ Helper: load slice and ensure .obsm['spatial'] ------------------
def load_merfish_slice(path: Path) -> ad.AnnData:
    a = sc.read_h5ad(path)
    # coords are stored in obs['coord_x'], obs['coord_y']
    if "spatial" not in a.obsm and {"coord_x", "coord_y"}.issubset(a.obs.columns):
        a.obsm["spatial"] = a.obs[["coord_x", "coord_y"]].to_numpy()
    return a

# ------------------ Build file table: mouse_id, bregma, path ------------------
def build_files_df():
    records = []
    for f in sorted(INPUT_DIR.glob("mouse_*_qc_filtered.h5ad")):
        name = f.name   # e.g. "mouse_1_-0.29_qc_filtered.h5ad"
        parts = name.split("_")
        try:
            mouse_id = int(parts[1])   # "1"
            bregma = float(parts[2])   # "-0.29"
        except Exception as e:
            print(f"[WARN] Could not parse {name}: {e}")
            continue
        records.append({"mouse_id": mouse_id, "bregma": bregma, "path": f})

    files_df = pd.DataFrame(records).sort_values(["mouse_id", "bregma"])
    print("[SANTO] Parsed files_df shape:", files_df.shape)
    print("[SANTO] Unique mice:", sorted(files_df["mouse_id"].unique()))
    return files_df

# ------------------ SANTO hyperparameters (mode='align') ------------------
def build_args():
    args = easydict.EasyDict({})
    args.epochs = 40
    args.lr = 0.001
    args.k = 20
    args.alpha = 0.1
    args.diff_omics = False
    args.mode = "align"  # IMPORTANT: pairwise alignment mode
    args.dimension = 2
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("\n[SANTO] Args:")
    for k, v in args.items():
        print(f"  {k}: {v}")
    return args

# ------------------ Main per-mouse, all-pairs run ------------------
# def run_all_pairs(files_df: pd.DataFrame, args):

#     for mouse_id in sorted(files_df["mouse_id"].unique()):
#         print(f"\n========== Mouse {mouse_id} ==========")
#         df_mouse = files_df[files_df["mouse_id"] == mouse_id].copy()
#         df_mouse = df_mouse.sort_values("bregma")

#         if df_mouse.shape[0] < 2:
#             print(f"[SANTO] Mouse {mouse_id} has < 2 slices, skipping.")
#             continue

#         # ---- Load all slices for this mouse and build combined AnnData ----
#         adatas = []
#         bregma_list = []
#         for _, row in df_mouse.iterrows():
#             bregma = row["bregma"]
#             path = row["path"]
#             print(f"[SANTO] Loading {path.name} (Bregma={bregma})")
#             a = load_merfish_slice(path)
#             a.obs["Bregma"] = bregma
#             a.obs["mouse_id"] = mouse_id
#             a.obs["slice_id"] = f"mouse{mouse_id}_b{bregma}"
#             adatas.append(a)
#             bregma_list.append(bregma)

#         bregma_list = np.array(bregma_list)
#         unique_bregma = np.sort(np.unique(bregma_list))

#         # concatenate to a single AnnData (for convenient subsetting)
#         combined = ad.concat(adatas, join="inner", index_unique="-")
#         combined.obsm["spatial"] = np.vstack([a.obsm["spatial"] for a in adatas])

#         print(
#             f"[SANTO] Combined AnnData for mouse {mouse_id}: "
#             f"{combined.n_obs} cells, {combined.n_vars} genes"
#         )
#         print(f"[SANTO] Unique Bregma values: {unique_bregma}")

#         # ---- All unordered Bregma pairs: C(n, 2) ----
#         bregma_pairs = list(combinations(unique_bregma, 2))
#         print(f"[SANTO] Will align {len(bregma_pairs)} pairwise combinations for mouse {mouse_id}")

#         for pair_idx, (b0, b1) in enumerate(bregma_pairs, start=1):
#             tag_src = f"mouse{mouse_id}_b{b0}_to_b{b1}_src_aligned"
#             tag_tgt = f"mouse{mouse_id}_b{b0}_to_b{b1}_tgt_ref"

#             out_src = OUTPUT_ROOT / f"SANTO_{tag_src}.h5ad"
#             out_tgt = OUTPUT_ROOT / f"SANTO_{tag_tgt}.h5ad"

#             # --------- SKIP IF BOTH OUTPUTS ALREADY EXIST ---------
#             if out_src.exists() and out_tgt.exists():
#                 print(
#                     f"[SANTO] Outputs already exist for mouse {mouse_id}, "
#                     f"Bregma {b0}->{b1}, skipping."
#                 )
#                 continue

#             print(
#                 f"\n[SANTO] Mouse {mouse_id}: aligning Bregma {b0} -> {b1} "
#                 f"(pair {pair_idx}/{len(bregma_pairs)})"
#             )

#             # define source and target slices
#             src = combined[combined.obs["Bregma"] == b0, :].copy()
#             tgt = combined[combined.obs["Bregma"] == b1, :].copy()

#             # run SANTO in 'align' mode
#             aligned_src_cor, trans_dict = santo(src, tgt, args)

#             # attach aligned coordinates & transform info to src AnnData
#             src.obsm["align_spatial"] = aligned_src_cor
#             src.uns["santo_meta"] = {
#                 "mouse_id": int(mouse_id),
#                 "bregma_src": float(b0),
#                 "bregma_tgt": float(b1),
#                 "pair_index": int(pair_idx),
#                 "mode": args.mode,
#             }
#             santo_uns = {}
#             for k, v in trans_dict.items():
#                 try:
#                     santo_uns[k] = np.array(v).tolist()
#                 except Exception:
#                     santo_uns[k] = v
#             src.uns["santo_transform"] = santo_uns

#             print(f"[SANTO] Writing aligned source: {out_src}")
#             src.write_h5ad(out_src, compression="gzip")

#             print(f"[SANTO] Writing reference target: {out_tgt}")
#             # save tgt as reference with its original spatial
#             tgt.write_h5ad(out_tgt, compression="gzip")

#     print("\n[SANTO] All mice processed with all pairwise slice combinations (mode='align').")

def run_all_pairs(files_df: pd.DataFrame, args):

    for mouse_id in sorted(files_df["mouse_id"].unique()):
        print(f"\n========== Mouse {mouse_id} ==========")
        df_mouse = files_df[files_df["mouse_id"] == mouse_id].copy()
        df_mouse = df_mouse.sort_values("bregma")

        if df_mouse.shape[0] < 2:
            print(f"[SANTO] Mouse {mouse_id} has < 2 slices, skipping.")
            continue

        # ---- Load all slices for this mouse and build combined AnnData ----
        adatas = []
        bregma_list = []
        for _, row in df_mouse.iterrows():
            bregma = row["bregma"]
            path = row["path"]
            print(f"[SANTO] Loading {path.name} (Bregma={bregma})")
            a = load_merfish_slice(path)
            a.obs["Bregma"] = bregma
            a.obs["mouse_id"] = mouse_id
            a.obs["slice_id"] = f"mouse{mouse_id}_b{bregma}"
            adatas.append(a)
            bregma_list.append(bregma)

        bregma_list = np.array(bregma_list)
        unique_bregma = np.sort(np.unique(bregma_list))

        # concatenate to a single AnnData (for convenient subsetting)
        combined = ad.concat(adatas, join="inner", index_unique="-")
        combined.obsm["spatial"] = np.vstack([a.obsm["spatial"] for a in adatas])

        print(
            f"[SANTO] Combined AnnData for mouse {mouse_id}: "
            f"{combined.n_obs} cells, {combined.n_vars} genes"
        )
        print(f"[SANTO] Unique Bregma values: {unique_bregma}")

        # ---- All unordered Bregma pairs: C(n, 2) ----
        bregma_pairs = list(combinations(unique_bregma, 2))
        print(f"[SANTO] Will align {len(bregma_pairs)} pairwise combinations for mouse {mouse_id}")

        for pair_idx, (b0, b1) in enumerate(bregma_pairs, start=1):
            tag_src = f"mouse{mouse_id}_b{b0}_to_b{b1}_src_aligned"
            tag_tgt = f"mouse{mouse_id}_b{b0}_to_b{b1}_tgt_ref"

            out_src = OUTPUT_ROOT / f"SANTO_{tag_src}.h5ad"
            out_tgt = OUTPUT_ROOT / f"SANTO_{tag_tgt}.h5ad"

            # (NO SKIP: always recompute and overwrite)
            print(
                f"\n[SANTO] Mouse {mouse_id}: aligning Bregma {b0} -> {b1} "
                f"(pair {pair_idx}/{len(bregma_pairs)})"
            )

            # define source and target slices
            src = combined[combined.obs["Bregma"] == b0, :].copy()
            tgt = combined[combined.obs["Bregma"] == b1, :].copy()

            # run SANTO in 'align' mode
            aligned_src_cor, trans_dict = santo(src, tgt, args)

            # attach aligned coordinates & transform info to src AnnData
            src.obsm["align_spatial"] = aligned_src_cor
            src.uns["santo_meta"] = {
                "mouse_id": int(mouse_id),
                "bregma_src": float(b0),
                "bregma_tgt": float(b1),
                "pair_index": int(pair_idx),
                "mode": args.mode,
            }
            santo_uns = {}
            for k, v in trans_dict.items():
                try:
                    santo_uns[k] = np.array(v).tolist()
                except Exception:
                    santo_uns[k] = v
            src.uns["santo_transform"] = santo_uns

            print(f"[SANTO] Writing aligned source: {out_src}")
            src.write_h5ad(out_src, compression="gzip")

            print(f"[SANTO] Writing reference target: {out_tgt}")
            tgt.write_h5ad(out_tgt, compression="gzip")

    print("\n[SANTO] All mice processed with all pairwise slice combinations (mode='align').")


# ------------------ main ------------------
if __name__ == "__main__":
    files_df = build_files_df()
    args = build_args()
    run_all_pairs(files_df, args)
