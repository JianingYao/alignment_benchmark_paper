#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import site
import sys
from pathlib import Path

USER_SITE = site.getusersitepackages()
if os.path.isdir(USER_SITE) and USER_SITE not in sys.path:
    sys.path.insert(0, USER_SITE)

import easydict
import numpy as np
import scanpy as sc
import torch


SANTO_ROOT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/envs_github/SANTO"
os.chdir(SANTO_ROOT)
if SANTO_ROOT not in sys.path:
    sys.path.insert(0, SANTO_ROOT)

try:
    from SANTO_utils import santo
    IMPORT_USED = "SANTO_utils"
except Exception:
    from SANTO_utils_ori import santo
    IMPORT_USED = "SANTO_utils_ori"


INPUT_DIR = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/maskgraphene/dlpfc/Final_processed_data"
)

OUT_DIR = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/SANTO/adata_results"
)

PAIRS_TSV = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/SANTO/running_code/dlpfc_santo_pairs_to_rerun.tsv"
)


def make_pairs_tsv() -> None:
    """
    Build the rerun list from existing SANTO output filenames.

    This guarantees the rerun covers the previous results exactly, because
    the output filenames are reused.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pat = re.compile(r"^SANTO_(pair\d+)_([0-9]+)__([0-9]+)_src_aligned\.h5ad$")
    rows = []

    for p in sorted(OUT_DIR.glob("SANTO_pair*_*__*_src_aligned.h5ad")):
        m = pat.match(p.name)
        if not m:
            continue
        pair_label, src_id, tgt_id = m.group(1), m.group(2), m.group(3)

        src_path = INPUT_DIR / f"{src_id}_preprocessed.h5ad"
        tgt_path = INPUT_DIR / f"{tgt_id}_preprocessed.h5ad"

        if not src_path.exists() or not tgt_path.exists():
            print(f"[SKIP] Missing input for {pair_label} {src_id}->{tgt_id}")
            continue

        rows.append((pair_label, src_id, tgt_id))

    if not rows:
        raise RuntimeError(
            f"No existing SANTO pair outputs found in {OUT_DIR}. "
            "Cannot infer previous pair list."
        )

    PAIRS_TSV.parent.mkdir(parents=True, exist_ok=True)

    with open(PAIRS_TSV, "w") as f:
        f.write("task_index\tpair_label\tsrc_id\ttgt_id\n")
        for i, (pair_label, src_id, tgt_id) in enumerate(rows):
            f.write(f"{i}\t{pair_label}\t{src_id}\t{tgt_id}\n")

    print(f"[SAVED] {PAIRS_TSV}")
    print(f"[N PAIRS] {len(rows)}")
    for i, row in enumerate(rows):
        print(i, row)


def load_pair_from_tsv(task_index: int):
    import pandas as pd

    if not PAIRS_TSV.exists():
        raise FileNotFoundError(
            f"Pair TSV not found: {PAIRS_TSV}. "
            "Run with --make-pairs first."
        )

    df = pd.read_csv(PAIRS_TSV, sep="\t")
    if task_index < 0 or task_index >= len(df):
        raise IndexError(f"task_index={task_index} out of range 0..{len(df)-1}")

    row = df.iloc[task_index]
    return str(row["pair_label"]), str(row["src_id"]), str(row["tgt_id"])


def make_dense(adata):
    if not isinstance(adata.X, np.ndarray):
        adata.X = np.asarray(adata.X.todense())
    return adata


def bbox_overlap_area(xy1, xy2) -> float:
    xy1 = np.asarray(xy1, dtype=float)[:, :2]
    xy2 = np.asarray(xy2, dtype=float)[:, :2]

    xy1 = xy1[np.isfinite(xy1).all(axis=1)]
    xy2 = xy2[np.isfinite(xy2).all(axis=1)]

    if xy1.shape[0] == 0 or xy2.shape[0] == 0:
        return 0.0

    xmin = max(xy1[:, 0].min(), xy2[:, 0].min())
    xmax = min(xy1[:, 0].max(), xy2[:, 0].max())
    ymin = max(xy1[:, 1].min(), xy2[:, 1].min())
    ymax = min(xy1[:, 1].max(), xy2[:, 1].max())

    if xmin >= xmax or ymin >= ymax:
        return 0.0

    return float((xmax - xmin) * (ymax - ymin))


def print_range(label: str, xy):
    xy = np.asarray(xy, dtype=float)[:, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]

    print(
        f"[COORD] {label}: "
        f"x=({xy[:,0].min():.1f},{xy[:,0].max():.1f}) "
        f"y=({xy[:,1].min():.1f},{xy[:,1].max():.1f}) "
        f"n={xy.shape[0]}",
        flush=True,
    )


def run_one_pair(pair_label: str, src_id: str, tgt_id: str):
    src_path = INPUT_DIR / f"{src_id}_preprocessed.h5ad"
    tgt_path = INPUT_DIR / f"{tgt_id}_preprocessed.h5ad"

    out_src = OUT_DIR / f"SANTO_{pair_label}_{src_id}__{tgt_id}_src_aligned.h5ad"
    out_tgt = OUT_DIR / f"SANTO_{pair_label}_{src_id}__{tgt_id}_tgt_stitched.h5ad"

    print("=" * 100, flush=True)
    print(f"[SANTO] Import used: {IMPORT_USED}", flush=True)
    print(f"[SANTO] pair: {pair_label} {src_id} -> {tgt_id}", flush=True)
    print(f"[SANTO] src: {src_path}", flush=True)
    print(f"[SANTO] tgt: {tgt_path}", flush=True)
    print(f"[SANTO] out src: {out_src}", flush=True)
    print(f"[SANTO] out tgt: {out_tgt}", flush=True)

    if not src_path.exists():
        raise FileNotFoundError(src_path)
    if not tgt_path.exists():
        raise FileNotFoundError(tgt_path)

    src = sc.read_h5ad(src_path)
    tgt = sc.read_h5ad(tgt_path)

    src = make_dense(src)
    tgt = make_dense(tgt)

    args = easydict.EasyDict({})
    args.epochs = 20
    args.lr = 0.001
    args.k = 10
    args.alpha = 0.9
    args.diff_omics = False
    args.mode = "align"
    args.dimension = 2
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[SANTO] Args:", flush=True)
    for k, v in args.items():
        print(f"  {k}: {v}", flush=True)

    print_range("source original spatial", src.obsm["spatial"])
    print_range("target original spatial", tgt.obsm["spatial"])

    print("[SANTO] Running alignment mode, no simulate_stitching, no artificial rotation...", flush=True)
    aligned_src_cor, trans_dict = santo(src, tgt, args)

    src.obsm["align_spatial"] = np.asarray(aligned_src_cor)[:, :2]

    santo_uns = {}
    for k, v in trans_dict.items():
        try:
            santo_uns[k] = np.asarray(v).tolist()
        except Exception:
            santo_uns[k] = v

    src.uns["santo_transform"] = santo_uns
    src.uns["santo_meta"] = {
        "source_id": src_id,
        "target_id": tgt_id,
        "pair_label": pair_label,
        "mode": "align",
        "note": "DLPFC pairwise SANTO rerun in alignment mode; overwrites previous stitch-mode output filenames.",
        "args": {k: str(v) for k, v in args.items()},
    }

    tgt.uns["santo_meta"] = {
        "source_id": src_id,
        "target_id": tgt_id,
        "pair_label": pair_label,
        "mode": "align",
        "note": "Reference target for DLPFC SANTO alignment-mode rerun.",
    }

    print_range("source align_spatial", src.obsm["align_spatial"])
    print_range("target spatial", tgt.obsm["spatial"])

    area = bbox_overlap_area(src.obsm["align_spatial"], tgt.obsm["spatial"])
    print(f"[SANTO] overlap_area align_spatial vs target spatial = {area:.3f}", flush=True)

    print("[SAVE]", out_src, flush=True)
    src.write_h5ad(out_src, compression="gzip")

    print("[SAVE]", out_tgt, flush=True)
    tgt.write_h5ad(out_tgt, compression="gzip")

    print("[DONE] SANTO DLPFC alignment-mode rerun complete.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-pairs", action="store_true")
    parser.add_argument("--task-index", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.make_pairs:
        make_pairs_tsv()
        return

    if args.task_index is None:
        env_idx = os.getenv("SLURM_ARRAY_TASK_ID")
        if env_idx is None:
            raise ValueError("Provide --task-index or run as a SLURM array.")
        task_index = int(env_idx)
    else:
        task_index = int(args.task_index)

    pair_label, src_id, tgt_id = load_pair_from_tsv(task_index)
    run_one_pair(pair_label, src_id, tgt_id)


if __name__ == "__main__":
    main()
