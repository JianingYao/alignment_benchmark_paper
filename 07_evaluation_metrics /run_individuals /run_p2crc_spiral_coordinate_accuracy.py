#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


# ----------------------------
# Paths (fixed for your project)
# ----------------------------
ALGO_ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/spiral/colon_pairwise/P2CRC")
RES_ROOT  = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SPIRAL")
OUT_DIR   = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/evaluation_result/colon_pairwise")
OUT_CSV   = OUT_DIR / "SPIRAL_coordinate_based.csv"

PAIR_ORDER = [
    ("Visium", "VisiumHD"),
    ("Visium", "Xenium"),
    ("VisiumHD", "Xenium"),
]

DEFAULT_K = 5


# ----------------------------
# Helpers
# ----------------------------
def _pick_xy_columns(df: pd.DataFrame) -> tuple[str, str]:
    # Prefer explicit names
    for a, b in [("x", "y"), ("X", "Y"), ("x_new", "y_new"), ("x_aligned", "y_aligned")]:
        if a in df.columns and b in df.columns:
            return a, b

    # Otherwise: choose last 2 numeric columns
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(num_cols) < 2:
        raise ValueError(f"Cannot find 2 numeric coord columns in columns={list(df.columns)[:30]}...")
    return num_cols[-2], num_cols[-1]


def _load_pair_inputs(pair_tag: str) -> dict:
    """
    Returns:
      meta0, meta1 : DataFrames indexed by obs_name
      aligned_df   : New_Coord DataFrame indexed by obs_name (for both batches)
    """
    # aligned coords
    pair_res_dir = RES_ROOT / pair_tag
    aligned_files = sorted(pair_res_dir.glob("new_coord_*_modify.csv"))
    if not aligned_files:
        raise FileNotFoundError(f"No new_coord_*_modify.csv found in {pair_res_dir}")
    aligned_path = aligned_files[0]
    aligned_df = pd.read_csv(aligned_path, index_col=0)

    # meta label files (two of them)
    gtt_dir = ALGO_ROOT / pair_tag / "gtt_input_scanpy"
    meta_files = sorted(gtt_dir.glob("*_label-1.txt"))
    if len(meta_files) != 2:
        raise FileNotFoundError(f"Expected 2 label-1.txt files in {gtt_dir}, found {len(meta_files)}")

    m0 = pd.read_csv(meta_files[0], index_col=0)
    m1 = pd.read_csv(meta_files[1], index_col=0)

    # identify which is batch 0/1
    def batch_of(m: pd.DataFrame) -> int:
        if "batch" not in m.columns:
            raise KeyError(f"'batch' column missing in meta file columns={list(m.columns)}")
        vals = pd.unique(m["batch"].astype(str))
        if len(vals) != 1:
            raise ValueError(f"Meta file has multiple batch values: {vals}")
        return int(vals[0])

    b0 = batch_of(m0)
    b1 = batch_of(m1)
    if {b0, b1} != {0, 1}:
        raise ValueError(f"Expected meta batches {{0,1}} but got {{ {b0}, {b1} }}")

    meta0 = m0 if b0 == 0 else m1
    meta1 = m1 if b1 == 1 else m0

    return {
        "aligned_path": str(aligned_path),
        "aligned_df": aligned_df,
        "meta0": meta0,
        "meta1": meta1,
    }


def mnn_ratio_accuracy(
    xy_ref: np.ndarray,
    xy_tgt: np.ndarray,
    lab_ref: np.ndarray | None,
    lab_tgt: np.ndarray | None,
    k: int = DEFAULT_K,
) -> tuple[float, float | float("nan")]:
    """
    Ratio: fraction of ref points that have >=1 mutual nearest neighbor in target.
    Accuracy: among matched ref points, fraction with label agreement (if labels provided).
    """
    xy_ref = np.asarray(xy_ref, dtype=float)
    xy_tgt = np.asarray(xy_tgt, dtype=float)

    # filter non-finite rows
    good_ref = np.isfinite(xy_ref).all(axis=1)
    good_tgt = np.isfinite(xy_tgt).all(axis=1)

    xy_ref = xy_ref[good_ref]
    xy_tgt = xy_tgt[good_tgt]
    if lab_ref is not None:
        lab_ref = np.asarray(lab_ref)[good_ref]
    if lab_tgt is not None:
        lab_tgt = np.asarray(lab_tgt)[good_tgt]

    if xy_ref.shape[0] == 0 or xy_tgt.shape[0] == 0:
        return 0.0, np.nan

    k_eff = min(k, xy_ref.shape[0], xy_tgt.shape[0])

    nn12 = NearestNeighbors(n_neighbors=k_eff).fit(xy_tgt)
    dist12, ind12 = nn12.kneighbors(xy_ref, return_distance=True)

    nn21 = NearestNeighbors(n_neighbors=k_eff).fit(xy_ref)
    ind21 = nn21.kneighbors(xy_tgt, return_distance=False)

    # make membership sets for fast mutual checks: for each tgt j, which ref i are in its knn list
    ref_in_knn_of_tgt = [set(row.tolist()) for row in ind21]

    matched = np.zeros(xy_ref.shape[0], dtype=bool)
    best_j = np.full(xy_ref.shape[0], -1, dtype=int)

    for i in range(xy_ref.shape[0]):
        cand_js = ind12[i]
        cand_ds = dist12[i]
        mutual_js = []
        mutual_ds = []
        for j, d in zip(cand_js, cand_ds):
            if i in ref_in_knn_of_tgt[j]:
                mutual_js.append(j)
                mutual_ds.append(d)
        if mutual_js:
            matched[i] = True
            best_j[i] = mutual_js[int(np.argmin(mutual_ds))]

    n_ref = xy_ref.shape[0]
    n_match = int(matched.sum())
    ratio = n_match / n_ref if n_ref > 0 else 0.0

    if lab_ref is None or lab_tgt is None or n_match == 0:
        return ratio, np.nan

    ok = 0
    for i in np.where(matched)[0]:
        j = best_j[i]
        if str(lab_ref[i]) == str(lab_tgt[j]):
            ok += 1
    acc = ok / n_match
    return ratio, acc


def eval_one_pair(A: str, B: str, k: int) -> dict:
    pair_tag = f"P2CRC_{A}_to_{B}"
    pack = _load_pair_inputs(pair_tag)
    aligned_df = pack["aligned_df"]
    meta0 = pack["meta0"]
    meta1 = pack["meta1"]

    # Ensure we have batch for splitting
    if "batch" in aligned_df.columns:
        batch_series = aligned_df["batch"].astype(str)
    else:
        # fall back: join meta batch onto aligned_df
        meta_all = pd.concat([meta0[["batch"]], meta1[["batch"]]], axis=0)
        batch_series = aligned_df.join(meta_all, how="left")["batch"].astype(str)

    # coords
    xcol, ycol = _pick_xy_columns(aligned_df)
    xy = aligned_df[[xcol, ycol]].to_numpy()

    # split indices by batch
    idx0 = np.where(batch_series.to_numpy() == "0")[0]
    idx1 = np.where(batch_series.to_numpy() == "1")[0]

    # labels: prefer 'region' if available for BOTH
    lab0 = None
    lab1 = None
    if "region" in meta0.columns and "region" in meta1.columns:
        # join region onto aligned_df
        reg_all = pd.concat([meta0[["region"]], meta1[["region"]]], axis=0)
        reg_series = aligned_df.join(reg_all, how="left")["region"]
        lab0 = reg_series.to_numpy()[idx0]
        lab1 = reg_series.to_numpy()[idx1]

    ratio, acc = mnn_ratio_accuracy(
        xy_ref=xy[idx0],
        xy_tgt=xy[idx1],
        lab_ref=lab0,
        lab_tgt=lab1,
        k=k,
    )

    return {
        "Algorithm": "SPIRAL",
        "Dataset": "P2CRC",
        "slice_ref": A,
        "slice_target": B,
        "Ratio": float(ratio),
        "Accuracy": (float(acc) if np.isfinite(acc) else np.nan),
        "aligned_file": pack["aligned_path"],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for A, B in PAIR_ORDER:
        print("\n" + "=" * 90)
        print(f"[EVAL] {A} -> {B}")
        print("=" * 90)
        row = eval_one_pair(A, B, k=args.k)
        print(f"[FILE] {row['aligned_file']}")
        print(f"[RATIO] {row['Ratio']:.4f}")
        if np.isfinite(row["Accuracy"]):
            print(f"[ACC ] {row['Accuracy']:.4f} (label=region)")
        else:
            print(f"[ACC ] NA (no shared label like 'region' for this pair)")
        rows.append({k: v for k, v in row.items() if k != "aligned_file"})

    out_df = pd.DataFrame(rows, columns=["Algorithm", "Dataset", "slice_ref", "slice_target", "Ratio", "Accuracy"])
    out_df.to_csv(OUT_CSV, index=False)
    print("\n[SAVED]", OUT_CSV)


if __name__ == "__main__":
    main()
