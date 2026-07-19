#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
RES_ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/results/simulation_pairwise/SPIRAL")
ALGO_ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/spiral/simulation")
OUT_BASE = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/evaluation_result/sim_data_pairwise/SPIRAL")

STEMS_ALL = [
    "bins_X", "bins_Y", "bins_Z",
    "cell_obs_sectioned_X", "cell_obs_sectioned_Y", "cell_obs_sectioned_Z",
    "spots_X", "spots_Y", "spots_Z",
]

LABEL_KEYS = ["cell_type_true", "domain_true"]


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------
def file_nonempty(p: Path) -> bool:
    return p.exists() and p.is_file() and p.stat().st_size > 0


def pick_xy_columns(df: pd.DataFrame) -> tuple[str, str]:
    for a, b in [
        ("x", "y"),
        ("X", "Y"),
        ("x_new", "y_new"),
        ("new_x", "new_y"),
        ("x_aligned", "y_aligned"),
        ("aligned_x", "aligned_y"),
        ("spatial_x", "spatial_y"),
    ]:
        if a in df.columns and b in df.columns:
            return a, b

    numeric_cols = []
    for c in df.columns:
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().mean() > 0.8:
            numeric_cols.append(c)

    if len(numeric_cols) < 2:
        raise ValueError(f"Cannot find 2 coordinate columns. columns={list(df.columns)}")

    return str(numeric_cols[0]), str(numeric_cols[1])


def parse_pair_dir(pair_dir: Path) -> tuple[int, int] | None:
    m = re.match(r"^pair_(\d+)_(\d+)$", pair_dir.name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def find_pair_dirs(stem: str) -> list[tuple[int, int, Path]]:
    stem_dir = RES_ROOT / stem
    if not stem_dir.exists():
        return []

    out = []
    for p in sorted(stem_dir.glob("pair_*_*")):
        if not p.is_dir():
            continue
        ab = parse_pair_dir(p)
        if ab is None:
            continue
        a, b = ab
        out.append((a, b, p))
    return out


def choose_coord_file(pair_dir: Path, a: int, b: int) -> Path | None:
    candidates = [
        pair_dir / f"new_coord_s{a}_s{b}_modify.csv",
        pair_dir / f"gtt_new_coordinate_s{a}_s{b}_louvain.csv",
        pair_dir / f"coord_0_0_s{a}_s{b}.csv",
        pair_dir / f"coord_s{a}_s{b}.csv",
        pair_dir / f"aligned_s{a}_s{b}.csv",
    ]

    for p in candidates:
        if file_nonempty(p):
            return p

    # Fallback: choose any coordinate-like CSV, but avoid cluster-only/louvain-only files.
    fallback = []
    for p in sorted(pair_dir.glob("*.csv")):
        name = p.name.lower()
        if not file_nonempty(p):
            continue
        if "cluster" in name or "louvain" in name:
            if "coordinate" not in name and "coord" not in name:
                continue
        if "coord" in name or "coordinate" in name or "new_coord" in name:
            fallback.append(p)

    return fallback[0] if fallback else None


def read_csv_indexed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df


def read_positions(stem: str, sid: int) -> pd.DataFrame:
    p = ALGO_ROOT / stem / "gtt_input_scanpy" / f"{stem}_s{sid}_positions-1.txt"
    if not p.exists():
        raise FileNotFoundError(f"Missing positions file: {p}")

    df = read_csv_indexed(p)
    xcol, ycol = pick_xy_columns(df)

    out = pd.DataFrame(index=df.index.astype(str))
    out["x"] = pd.to_numeric(df[xcol], errors="coerce")
    out["y"] = pd.to_numeric(df[ycol], errors="coerce")
    out["batch"] = str(sid)
    return out.dropna(subset=["x", "y"]).copy()


def read_label(stem: str, sid: int, label_key: str) -> pd.Series:
    p = ALGO_ROOT / stem / "gtt_input_scanpy" / f"{stem}_s{sid}_label-1.txt"
    if not p.exists():
        raise FileNotFoundError(f"Missing label file: {p}")

    df = read_csv_indexed(p)
    if label_key not in df.columns:
        raise KeyError(f"{p} missing label column '{label_key}'. available={list(df.columns)}")

    s = df[label_key].astype(str).copy()
    s.index = s.index.astype(str)
    return s


def infer_batch_from_index(index: pd.Index) -> pd.Series:
    vals = index.to_series().astype(str).str.extract(r"_s(?P<sid>\d+)_", expand=True)["sid"]
    vals.index = index
    return vals.astype("object")


def load_spiral_pair_coordinates(stem: str, a: int, b: int, pair_dir: Path) -> tuple[pd.DataFrame, str, Path]:
    """
    Return coordinates for both slices.

    Handles two SPIRAL output formats:
      1. two-slice CSV: coordinate CSV contains both batch a and batch b.
      2. one-slice-csv-plus-raw: coordinate CSV contains only the aligned/moved slice,
         so the missing counterpart is loaded from raw positions-1.txt.
    """
    coord_path = choose_coord_file(pair_dir, a, b)
    if coord_path is None:
        raise FileNotFoundError(f"No coordinate CSV found in {pair_dir}")

    df = read_csv_indexed(coord_path)
    xcol, ycol = pick_xy_columns(df)

    out = pd.DataFrame(index=df.index.astype(str))
    out["x"] = pd.to_numeric(df[xcol], errors="coerce")
    out["y"] = pd.to_numeric(df[ycol], errors="coerce")

    if "batch" in df.columns:
        out["batch"] = df["batch"].astype(str).to_numpy()
    else:
        out["batch"] = infer_batch_from_index(out.index).to_numpy()

    out = out.dropna(subset=["x", "y"]).copy()

    batch_values = sorted([str(x) for x in out["batch"].dropna().unique()])
    has_a = str(a) in set(batch_values)
    has_b = str(b) in set(batch_values)

    if has_a and has_b:
        mode = "two-slice-csv"
        out = out[out["batch"].isin([str(a), str(b)])].copy()
        return out, mode, coord_path

    # -----------------------------------------------------------------
    # one-slice-csv-plus-raw
    # -----------------------------------------------------------------
    # This is the important fix for cell_obs_sectioned_* and spots_*.
    # Example:
    #   new_coord_s0_s1_modify.csv contains only batch 0.
    #   The missing batch 1 is loaded from:
    #   algorithm-data/spiral/simulation/<stem>/gtt_input_scanpy/<stem>_s1_positions-1.txt
    # -----------------------------------------------------------------
    mode = "one-slice-csv-plus-raw"

    present_batches = set(batch_values)

    if str(a) in present_batches and str(b) not in present_batches:
        aligned_a = out[out["batch"].astype(str) == str(a)].copy()
        raw_b = read_positions(stem, b)
        merged = pd.concat([aligned_a, raw_b], axis=0)
        return merged, mode, coord_path

    if str(b) in present_batches and str(a) not in present_batches:
        raw_a = read_positions(stem, a)
        aligned_b = out[out["batch"].astype(str) == str(b)].copy()
        merged = pd.concat([raw_a, aligned_b], axis=0)
        return merged, mode, coord_path

    # If batch column is not informative, infer by index content.
    idx_as_text = out.index.astype(str)
    has_a_idx = idx_as_text.str.contains(f"_s{a}_").any()
    has_b_idx = idx_as_text.str.contains(f"_s{b}_").any()

    if has_a_idx and not has_b_idx:
        out["batch"] = str(a)
        raw_b = read_positions(stem, b)
        merged = pd.concat([out, raw_b], axis=0)
        return merged, mode, coord_path

    if has_b_idx and not has_a_idx:
        out["batch"] = str(b)
        raw_a = read_positions(stem, a)
        merged = pd.concat([raw_a, out], axis=0)
        return merged, mode, coord_path

    # Last fallback: if number of rows equals one raw slice, assume the CSV is source slice a.
    raw_a = read_positions(stem, a)
    raw_b = read_positions(stem, b)

    if len(out) == len(raw_a):
        out["batch"] = str(a)
        merged = pd.concat([out, raw_b], axis=0)
        return merged, mode, coord_path

    if len(out) == len(raw_b):
        out["batch"] = str(b)
        merged = pd.concat([raw_a, out], axis=0)
        return merged, mode, coord_path

    raise ValueError(
        f"Cannot determine SPIRAL slice membership for {coord_path}. "
        f"batch_values={batch_values}, n_rows={len(out)}, "
        f"n_raw_s{a}={len(raw_a)}, n_raw_s{b}={len(raw_b)}"
    )


# ---------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------
def mnn_ratio_accuracy(
    xy_ref: np.ndarray,
    xy_tgt: np.ndarray,
    lab_ref: np.ndarray,
    lab_tgt: np.ndarray,
    k: int,
    n_jobs: int = 1,
) -> tuple[float, float]:
    xy_ref = np.asarray(xy_ref, dtype=float)
    xy_tgt = np.asarray(xy_tgt, dtype=float)
    lab_ref = np.asarray(lab_ref).astype(str)
    lab_tgt = np.asarray(lab_tgt).astype(str)

    good_ref = np.isfinite(xy_ref).all(axis=1)
    good_tgt = np.isfinite(xy_tgt).all(axis=1)

    xy_ref = xy_ref[good_ref]
    xy_tgt = xy_tgt[good_tgt]
    lab_ref = lab_ref[good_ref]
    lab_tgt = lab_tgt[good_tgt]

    if xy_ref.shape[0] == 0 or xy_tgt.shape[0] == 0:
        return np.nan, np.nan

    k_eff = min(k, xy_ref.shape[0], xy_tgt.shape[0])
    if k_eff <= 0:
        return np.nan, np.nan

    nn12 = NearestNeighbors(n_neighbors=k_eff, n_jobs=n_jobs).fit(xy_tgt)
    dist12, ind12 = nn12.kneighbors(xy_ref, return_distance=True)

    nn21 = NearestNeighbors(n_neighbors=k_eff, n_jobs=n_jobs).fit(xy_ref)
    ind21 = nn21.kneighbors(xy_tgt, return_distance=False)

    ref_in_knn_of_tgt = [set(row.tolist()) for row in ind21]

    matched = np.zeros(xy_ref.shape[0], dtype=bool)
    best_j = np.full(xy_ref.shape[0], -1, dtype=int)

    for i in range(xy_ref.shape[0]):
        mutual_js = []
        mutual_ds = []

        for j, d in zip(ind12[i], dist12[i]):
            if i in ref_in_knn_of_tgt[j]:
                mutual_js.append(j)
                mutual_ds.append(d)

        if mutual_js:
            matched[i] = True
            best_j[i] = mutual_js[int(np.argmin(mutual_ds))]

    n_ref = xy_ref.shape[0]
    n_match = int(matched.sum())
    ratio = n_match / n_ref if n_ref > 0 else np.nan

    if n_match == 0:
        return float(ratio), 0.0

    ok = 0
    for i in np.where(matched)[0]:
        j = best_j[i]
        if str(lab_ref[i]) == str(lab_tgt[j]):
            ok += 1

    acc = ok / n_match
    return float(ratio), float(acc)


def eval_one_pair(stem: str, a: int, b: int, pair_dir: Path, label_key: str, k: int, n_jobs: int) -> dict:
    coords, mode, coord_path = load_spiral_pair_coordinates(stem, a, b, pair_dir)

    lab_a = read_label(stem, a, label_key)
    lab_b = read_label(stem, b, label_key)
    label_all = pd.concat([lab_a, lab_b], axis=0).rename(label_key)

    coords = coords.join(label_all, how="left")
    coords[label_key] = coords[label_key].fillna("NA").astype(str)

    a_df = coords[coords["batch"].astype(str) == str(a)].copy()
    b_df = coords[coords["batch"].astype(str) == str(b)].copy()

    if a_df.empty or b_df.empty:
        raise ValueError(
            f"After one-slice handling, still missing slice. "
            f"stem={stem}, pair={a}_{b}, mode={mode}, "
            f"n_a={len(a_df)}, n_b={len(b_df)}, coord_path={coord_path}"
        )

    ratio, acc = mnn_ratio_accuracy(
        xy_ref=a_df[["x", "y"]].to_numpy(),
        xy_tgt=b_df[["x", "y"]].to_numpy(),
        lab_ref=a_df[label_key].to_numpy(),
        lab_tgt=b_df[label_key].to_numpy(),
        k=k,
        n_jobs=n_jobs,
    )

    return {
        "Algorithm": "SPIRAL",
        "Dataset": stem,
        "slice_ref": a,
        "slice_target": b,
        "Ratio": ratio,
        "Accuracy": acc,
        "label_key": label_key,
        "mode": mode,
        "coord_file": str(coord_path),
        "n_ref": int(len(a_df)),
        "n_target": int(len(b_df)),
    }


def eval_one_stem(stem: str, label_key: str, k: int, n_jobs: int) -> pd.DataFrame:
    rows = []
    pair_dirs = find_pair_dirs(stem)

    if not pair_dirs:
        print(f"[WARN] No pair directories found for {stem}: {RES_ROOT / stem}", flush=True)
        return pd.DataFrame(columns=[
            "Algorithm", "Dataset", "slice_ref", "slice_target", "Ratio", "Accuracy",
            "label_key", "mode", "coord_file", "n_ref", "n_target"
        ])

    for a, b, pair_dir in pair_dirs:
        try:
            row = eval_one_pair(stem, a, b, pair_dir, label_key=label_key, k=k, n_jobs=n_jobs)
            rows.append(row)
            print(
                f"  [OK] {stem} pair_{a}_{b} {label_key}: "
                f"Ratio={row['Ratio']:.4f} Acc={row['Accuracy']:.4f} "
                f"mode={row['mode']}",
                flush=True,
            )
        except Exception as e:
            print(f"  [ERROR] {stem} pair_{a}_{b} {label_key}: {e}", flush=True)
            rows.append({
                "Algorithm": "SPIRAL",
                "Dataset": stem,
                "slice_ref": a,
                "slice_target": b,
                "Ratio": np.nan,
                "Accuracy": np.nan,
                "label_key": label_key,
                "mode": "error",
                "coord_file": "",
                "n_ref": np.nan,
                "n_target": np.nan,
            })

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs="*", default=None, help="Default: all 9 simulation stems.")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n_jobs", "--n-jobs", dest="n_jobs", type=int, default=8)
    args = ap.parse_args()

    stems = args.stems if args.stems else STEMS_ALL

    OUT_BASE.mkdir(parents=True, exist_ok=True)

    print("[INFO] SPIRAL simulation pairwise evaluation", flush=True)
    print("[INFO] This version supports: two-slice-csv and one-slice-csv-plus-raw", flush=True)
    print(f"[INFO] RES_ROOT: {RES_ROOT}", flush=True)
    print(f"[INFO] ALGO_ROOT: {ALGO_ROOT}", flush=True)
    print(f"[INFO] OUT_BASE: {OUT_BASE}", flush=True)
    print(f"[INFO] stems: {stems}", flush=True)

    for stem in stems:
        print("\n" + "=" * 100, flush=True)
        print(f"[STEM] {stem}", flush=True)

        stem_dir = RES_ROOT / stem
        if not stem_dir.exists():
            print(f"[WARN] Missing result stem folder: {stem_dir}", flush=True)
            continue

        out_stem_dir = OUT_BASE / stem
        out_stem_dir.mkdir(parents=True, exist_ok=True)

        for label_key in LABEL_KEYS:
            print(f"\n[LABEL] {label_key}", flush=True)
            df = eval_one_stem(stem, label_key=label_key, k=args.k, n_jobs=args.n_jobs)

            out_csv = out_stem_dir / f"spiral_{label_key}_coordinate_based.csv"

            keep_cols = ["Algorithm", "Dataset", "slice_ref", "slice_target", "Ratio", "Accuracy"]
            meta_cols = ["label_key", "mode", "coord_file", "n_ref", "n_target"]

            if df.empty:
                df = pd.DataFrame(columns=keep_cols + meta_cols)

            df.to_csv(out_csv, index=False)
            print(f"[SAVED] {out_csv} rows={len(df)}", flush=True)

            # Also save metadata-rich version for debugging/reproducibility.
            debug_csv = out_stem_dir / f"spiral_{label_key}_coordinate_based_debug.csv"
            df.to_csv(debug_csv, index=False)
            print(f"[SAVED] {debug_csv} rows={len(df)}", flush=True)

    print("\n[DONE] SPIRAL simulation evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
