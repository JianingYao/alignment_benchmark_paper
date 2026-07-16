#!/usr/bin/env python

import argparse
import gc
import os
import sys
import traceback
from pathlib import Path

import anndata as ad
import easydict
import numpy as np
import scanpy as sc
import torch

# ------------------ SANTO repo + imports ------------------
SANTO_ROOT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/envs_github/SANTO"
os.chdir(SANTO_ROOT)
if SANTO_ROOT not in sys.path:
    sys.path.insert(0, SANTO_ROOT)

from SANTO_utils import santo

# ------------------ Inputs: fixed colon data ------------------
VISIUM_PATH = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad"
)
VISIUMHD_16UM_PATH = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad"
)
XENIUM_PATH = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad"
)

# ------------------ Outputs ------------------
OUT_ROOT = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SANTO/adata_results_fixed"
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ------------------ Runtime controls ------------------
RETRY_STAGE = int(os.getenv("SANTO_RETRY_STAGE", "0"))
SUBSAMPLE_SEED = int(os.getenv("SANTO_SUBSAMPLE_SEED", "0"))
FORCE_RERUN_EXISTING = os.getenv("SANTO_FORCE_RERUN_EXISTING", "0") == "1"

STAGE_PLANS = {
    0: {"Visium": None, "VisiumHD_16um": None, "Xenium": None},
    1: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SANTO_STAGE1_VISIUMHD_N", "50000")),
        "Xenium": int(os.getenv("SANTO_STAGE1_XENIUM_N", "80000")),
    },
    2: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SANTO_STAGE2_VISIUMHD_N", "30000")),
        "Xenium": int(os.getenv("SANTO_STAGE2_XENIUM_N", "50000")),
    },
    3: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SANTO_STAGE3_VISIUMHD_N", "20000")),
        "Xenium": int(os.getenv("SANTO_STAGE3_XENIUM_N", "20000")),
    },
    4: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SANTO_STAGE4_VISIUMHD_N", "10000")),
        "Xenium": int(os.getenv("SANTO_STAGE4_XENIUM_N", "20000")),
    },
    5: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SANTO_STAGE5_VISIUMHD_N", "8000")),
        "Xenium": int(os.getenv("SANTO_STAGE5_XENIUM_N", "20000")),
    },
    6: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SANTO_STAGE6_VISIUMHD_N", "5000")),
        "Xenium": int(os.getenv("SANTO_STAGE6_XENIUM_N", "20000")),
    },
}
if RETRY_STAGE not in STAGE_PLANS:
    raise ValueError(f"Invalid SANTO_RETRY_STAGE={RETRY_STAGE}. Valid stages: {list(STAGE_PLANS)}")

PAIR_CONFIGS = {
    0: {
        "tag": "P2CRC_Visium_to_VisiumHD",
        "src_name": "Visium",
        "tgt_name": "VisiumHD_16um",
        "src_path": VISIUM_PATH,
        "tgt_path": VISIUMHD_16UM_PATH,
    },
    1: {
        "tag": "P2CRC_Visium_to_Xenium",
        "src_name": "Visium",
        "tgt_name": "Xenium",
        "src_path": VISIUM_PATH,
        "tgt_path": XENIUM_PATH,
    },
    2: {
        "tag": "P2CRC_VisiumHD_to_Xenium",
        "src_name": "VisiumHD_16um",
        "tgt_name": "Xenium",
        "src_path": VISIUMHD_16UM_PATH,
        "tgt_path": XENIUM_PATH,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair-index",
        type=int,
        default=os.getenv("SANTO_PAIR_INDEX"),
        help="Pair index to run: 0=Visium->VisiumHD, 1=Visium->Xenium, 2=VisiumHD->Xenium. If omitted, run all three serially.",
    )
    return parser.parse_args()


def ensure_path_exists(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")



def ensure_spatial(adata: ad.AnnData, name: str) -> ad.AnnData:
    if "spatial" in adata.obsm:
        return adata

    for key in ["X_spatial", "spatial_image", "spatial_pixel"]:
        if key in adata.obsm:
            adata.obsm["spatial"] = np.asarray(adata.obsm[key]).copy()
            print(f"[{name}] using adata.obsm['{key}'] -> adata.obsm['spatial']")
            return adata

    obs_pairs = [
        ("x_centroid", "y_centroid"),
        ("x", "y"),
        ("xcoord", "ycoord"),
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
        ("array_col", "array_row"),
    ]
    for x_col, y_col in obs_pairs:
        if {x_col, y_col}.issubset(adata.obs.columns):
            adata.obsm["spatial"] = adata.obs[[x_col, y_col]].to_numpy()
            print(f"[{name}] using obs[['{x_col}', '{y_col}']] -> adata.obsm['spatial']")
            return adata

    raise KeyError(
        f"[{name}] could not find spatial coordinates. "
        f"obsm keys={list(adata.obsm.keys())}; "
        f"obs columns sample={list(adata.obs.columns[:20])}"
    )



def maybe_subsample_adata(adata: ad.AnnData, n: int | None, seed: int = 0) -> ad.AnnData:
    if n is None:
        out = adata.copy()
        out.uns["subsample_meta"] = {"used_subsampling": False}
        return out

    if adata.n_obs <= n:
        out = adata.copy()
        out.uns["subsample_meta"] = {
            "used_subsampling": False,
            "requested_n": int(n),
            "original_n_obs": int(adata.n_obs),
        }
        return out

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, size=n, replace=False))
    sub = adata[idx, :].copy()
    sub.obs["__orig_obs_name__"] = sub.obs_names.astype(str)
    sub.uns["subsample_meta"] = {
        "used_subsampling": True,
        "requested_n": int(n),
        "seed": int(seed),
        "original_n_obs": int(adata.n_obs),
        "subsampled_n_obs": int(sub.n_obs),
    }
    return sub



def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass



def is_memory_related_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    memory_markers = [
        "out of memory",
        "cuda out of memory",
        "oom",
        "cublas_status_alloc_failed",
        "cuda error: out of memory",
        "std::bad_alloc",
        "can't allocate memory",
        "cannot allocate memory",
        "not enough memory",
        "alloc failed",
    ]
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return any(marker in msg for marker in memory_markers)



def build_args() -> easydict.EasyDict:
    args = easydict.EasyDict({})
    args.epochs = 40
    args.lr = 0.001
    args.k = 5
    args.alpha = 0.1
    args.diff_omics = False
    args.mode = "align"
    args.dimension = 2
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return args



def get_output_paths(tag: str) -> tuple[Path, Path]:
    out_src = OUT_ROOT / f"SANTO_{tag}_src_aligned.h5ad"
    out_tgt = OUT_ROOT / f"SANTO_{tag}_tgt_ref.h5ad"
    return out_src, out_tgt



def handle_existing_outputs(tag: str) -> bool:
    out_src, out_tgt = get_output_paths(tag)
    src_exists = out_src.exists()
    tgt_exists = out_tgt.exists()

    if FORCE_RERUN_EXISTING:
        print(f"[INFO] FORCE_RERUN_EXISTING=1, will overwrite outputs for {tag} if present.")
        return False

    if src_exists and tgt_exists:
        print(f"[SKIP] Existing outputs found for {tag}:")
        print(f"       {out_src}")
        print(f"       {out_tgt}")
        return True

    if src_exists != tgt_exists:
        print(f"[WARN] Partial outputs detected for {tag}. Removing stale output(s) before rerun.")
        for p in [out_src, out_tgt]:
            if p.exists():
                print(f"       removing {p}")
                p.unlink()

    return False



def load_one_dataset(path: Path, name: str) -> ad.AnnData:
    print(f"[LOAD] {name}: {path}")
    ensure_path_exists(path)
    adata = sc.read_h5ad(path)
    adata = ensure_spatial(adata, name)
    return adata



def run_alignment_once(src: ad.AnnData, tgt: ad.AnnData, src_name: str, tgt_name: str, args, tag: str):
    stage_label = "full" if RETRY_STAGE == 0 else f"fallback_stage_{RETRY_STAGE}"
    print(f"\n========== RUN: {src_name} -> {tgt_name} | tag={tag} | stage={stage_label} ==========")
    print(f"[INFO] src n_obs={src.n_obs}, n_vars={src.n_vars}")
    print(f"[INFO] tgt n_obs={tgt.n_obs}, n_vars={tgt.n_vars}")

    aligned_src_cor, trans_dict = santo(src, tgt, args)
    src.obsm["align_spatial"] = aligned_src_cor

    src.uns["santo_meta"] = {
        "src_name": src_name,
        "tgt_name": tgt_name,
        "mode": args.mode,
        "lr": float(args.lr),
        "epochs": int(args.epochs),
        "k": int(args.k),
        "alpha": float(args.alpha),
        "diff_omics": bool(args.diff_omics),
        "device": str(args.device),
        "input_is_raw_not_normalized": True,
        "retry_stage": int(RETRY_STAGE),
        "stage_label": stage_label,
    }

    santo_uns = {}
    for key, value in trans_dict.items():
        try:
            santo_uns[key] = np.array(value).tolist()
        except Exception:
            santo_uns[key] = value
    src.uns["santo_transform"] = santo_uns

    out_src, out_tgt = get_output_paths(tag)
    print(f"[SAVE] {out_src}")
    src.write_h5ad(out_src, compression="gzip")
    print(f"[SAVE] {out_tgt}")
    tgt.write_h5ad(out_tgt, compression="gzip")



def run_selected_pair(pair_index: int):
    if pair_index not in PAIR_CONFIGS:
        raise ValueError(f"Invalid pair_index={pair_index}. Valid: {list(PAIR_CONFIGS)}")

    cfg = PAIR_CONFIGS[pair_index]
    tag = cfg["tag"]
    src_name = cfg["src_name"]
    tgt_name = cfg["tgt_name"]

    if handle_existing_outputs(tag):
        return

    print("\n[RUN STRATEGY]")
    print(f"  pair_index: {pair_index}")
    print(f"  tag: {tag}")
    print(f"  RETRY_STAGE: {RETRY_STAGE}")
    print(f"  SUBSAMPLE_SEED: {SUBSAMPLE_SEED}")
    print(f"  FORCE_RERUN_EXISTING: {FORCE_RERUN_EXISTING}")
    print(f"  Stage plan: {STAGE_PLANS[RETRY_STAGE]}")

    src_base = load_one_dataset(cfg["src_path"], src_name)
    tgt_base = load_one_dataset(cfg["tgt_path"], tgt_name)

    plan = STAGE_PLANS[RETRY_STAGE]
    src = maybe_subsample_adata(src_base, plan[src_name], SUBSAMPLE_SEED)
    tgt = maybe_subsample_adata(tgt_base, plan[tgt_name], SUBSAMPLE_SEED)

    args = build_args()
    print("\n[SANTO] Args:")
    for key, value in args.items():
        print(f"  {key}: {value}")

    try:
        run_alignment_once(src, tgt, src_name, tgt_name, args, tag)
    except Exception as exc:
        clear_memory()
        if is_memory_related_error(exc):
            print(f"\n[MEMORY-RELATED ERROR] {type(exc).__name__}: {exc}")
        else:
            print(f"\n[NON-MEMORY ERROR] {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
    finally:
        clear_memory()



def main():
    args = parse_args()

    if args.pair_index is None:
        print("[INFO] No --pair-index provided; running all three pairs serially.")
        for pair_index in sorted(PAIR_CONFIGS):
            run_selected_pair(pair_index)
    else:
        run_selected_pair(int(args.pair_index))

    print("\n[DONE] Requested fixed colon SANTO pairwise alignment(s) finished.")
    print(f"[OUT] {OUT_ROOT}")


if __name__ == "__main__":
    main()
