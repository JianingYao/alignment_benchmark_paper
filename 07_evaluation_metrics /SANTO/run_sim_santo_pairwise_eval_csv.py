#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 1: simulation pairwise cell/domain accuracy for SANTO.

This script evaluates SANTO pairwise simulation outputs for all available stems
and all available source-target pairs. It writes one CSV per dataset stem and
per ground-truth label type:

  evaluation_result/sim_data_pairwise/SANTO/<stem>/
    santo_cell_type_true_coordinate_based.csv
    santo_domain_true_coordinate_based.csv

Each output CSV has the standard columns:
  Algorithm, Dataset, slice_ref, slice_target, Ratio, Accuracy

Expected SANTO input pattern:
  results/simulation_pairwise/SANTO/<stem>/SANTO_<stem>_s<src>_to_s<tgt>_src_aligned.h5ad
  results/simulation_pairwise/SANTO/<stem>/SANTO_<stem>_s<src>_to_s<tgt>_tgt_ref.h5ad

Run example:
  conda activate /dcs04/hicks/data/multi-sample-alignment-benchmark/envs/evaluation
  cd /dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/SANTO/evaluation_code
  python run_sim_santo_pairwise_eval_csv.py --stems bins_X cell_obs_sectioned_X spots_X
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

# ---------------------------------------------------------------------
# Import shared coordinate-based accuracy implementation from this folder
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from coordinate_based_accuracy import ratio_and_accuracy
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Could not import coordinate_based_accuracy.py. Make sure this script is "
        "saved in /dcs04/.../code/guan/SANTO/evaluation_code/ or that "
        "coordinate_based_accuracy.py is in the same folder."
    ) from e

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
RESULTS_ROOT = BASE / "results/simulation_pairwise/SANTO"
OUT_ROOT = BASE / "evaluation_result/sim_data_pairwise/SANTO"

ALGORITHM = "santo"
LABEL_CANDIDATES = ["cell_type_true", "domain_true"]

# SANTO_bins_X_s0_to_s1_src_aligned.h5ad
SRC_RE = re.compile(r"^SANTO_(?P<stem>.+?)_s(?P<src>\d+)_to_s(?P<tgt>\d+)_src_aligned\.h5ad$")


def slice_label(stem: str, sid: int) -> int | str:
    """Use the convention already used by existing simulation evaluation outputs."""
    if stem.startswith("bins_"):
        return int(sid)
    return f"slice_{int(sid) + 1}"


def _to_vec2(T) -> np.ndarray:
    T = np.asarray(T, dtype=float).reshape(-1)
    if T.size != 2:
        raise ValueError(f"Translation has size {T.size}, expected 2. shape={np.asarray(T).shape}")
    return T


def _apply_rigid(xy: np.ndarray, R, T) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)[:, :2]
    R = np.asarray(R, dtype=float)
    T = _to_vec2(T)
    return xy @ R.T + T


def load_light_h5ad(path: Path) -> ad.AnnData:
    """Load only obs labels, spatial coordinates, and transform metadata.

    This avoids loading the full expression matrix and is much faster for the
    simulation benchmark.
    """
    a = sc.read_h5ad(path, backed="r")

    n = int(a.n_obs)
    light = ad.AnnData(X=np.zeros((n, 1), dtype=np.float32))
    light.obs_names = a.obs_names.copy()

    for col in LABEL_CANDIDATES:
        if col in a.obs.columns:
            light.obs[col] = a.obs[col].astype(str).to_numpy()

    for key in ["align_spatial", "spatial"]:
        if key in a.obsm:
            light.obsm[key] = np.asarray(a.obsm[key])[:, :2].astype(float)

    if "santo_transform" in a.uns:
        light.uns["santo_transform"] = a.uns["santo_transform"]

    try:
        a.file.close()
    except Exception:
        pass

    return light


def ensure_align_spatial(adata: ad.AnnData) -> None:
    if "align_spatial" not in adata.obsm:
        if "spatial" not in adata.obsm:
            raise KeyError("Missing both obsm['align_spatial'] and obsm['spatial'].")
        adata.obsm["align_spatial"] = np.asarray(adata.obsm["spatial"])[:, :2].copy()


def repair_src_align_spatial_if_needed(src: ad.AnnData) -> str:
    """Repair non-finite source aligned coordinates if SANTO saved transform metadata."""
    ensure_align_spatial(src)
    xy_aligned = np.asarray(src.obsm["align_spatial"])
    if np.isfinite(xy_aligned).all():
        return "no"

    if "spatial" not in src.obsm:
        raise KeyError("Cannot repair: source missing obsm['spatial'].")
    if "santo_transform" not in src.uns:
        raise KeyError("Cannot repair: source missing uns['santo_transform'].")

    tr = src.uns["santo_transform"]
    xy0 = np.asarray(src.obsm["spatial"])[:, :2]

    if all(k in tr for k in ["coarse_R_ab", "coarse_T_ab"]):
        xy1 = _apply_rigid(xy0, tr["coarse_R_ab"], tr["coarse_T_ab"])

        fine_ok = False
        if "fine_R_ab" in tr and "fine_T_ab" in tr:
            fine_R = np.asarray(tr["fine_R_ab"], dtype=float)
            fine_T = np.asarray(tr["fine_T_ab"], dtype=float).reshape(-1)
            fine_ok = np.isfinite(fine_R).all() and np.isfinite(fine_T).all() and fine_T.size == 2

        if fine_ok:
            src.obsm["align_spatial"] = _apply_rigid(xy1, tr["fine_R_ab"], tr["fine_T_ab"])
            if not np.isfinite(np.asarray(src.obsm["align_spatial"])).all():
                raise ValueError("Repair failed: coarse+fine coordinates are still non-finite.")
            return "coarse+fine"

        src.obsm["align_spatial"] = xy1
        if not np.isfinite(np.asarray(src.obsm["align_spatial"])).all():
            raise ValueError("Repair failed: coarse-only coordinates are still non-finite.")
        return "coarse_only"

    if all(k in tr for k in ["R_ab", "T_ab"]):
        src.obsm["align_spatial"] = _apply_rigid(xy0, tr["R_ab"], tr["T_ab"])
        if not np.isfinite(np.asarray(src.obsm["align_spatial"])).all():
            raise ValueError("Repair failed: R_ab/T_ab coordinates are still non-finite.")
        return "rigid_only"

    raise KeyError(f"Unknown santo_transform keys: {list(tr.keys())}")


def discover_src_files(stems: list[str] | None) -> list[Path]:
    all_src = sorted(RESULTS_ROOT.rglob("*_src_aligned.h5ad"))
    out: list[Path] = []
    allowed = set(stems) if stems else None
    for p in all_src:
        m = SRC_RE.match(p.name)
        if not m:
            continue
        stem = m.group("stem")
        if allowed is not None and stem not in allowed:
            continue
        out.append(p)
    return out


def write_dataset_outputs(stem: str, rows_by_label: dict[str, list[list]], decimals: int = 4) -> None:
    ds_dir = OUT_ROOT / stem
    ds_dir.mkdir(parents=True, exist_ok=True)
    cols = ["Algorithm", "Dataset", "slice_ref", "slice_target", "Ratio", "Accuracy"]

    for lab in LABEL_CANDIDATES:
        rows = rows_by_label.get(lab, [])
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=cols)
        df = df.sort_values(["slice_ref", "slice_target"], kind="stable").reset_index(drop=True)
        out_csv = ds_dir / f"{ALGORITHM}_{lab}_coordinate_based.csv"
        df.to_csv(out_csv, index=False, float_format=f"%.{decimals}f")
        print(f"[WRITE] {out_csv} (rows={len(df)})", flush=True)


def evaluate_pair(src_path: Path, ratio_threshold: float) -> tuple[str, dict[str, list[list]]]:
    m = SRC_RE.match(src_path.name)
    if not m:
        raise ValueError(f"Unexpected SANTO filename: {src_path.name}")

    stem = m.group("stem")
    s_src = int(m.group("src"))
    s_tgt = int(m.group("tgt"))
    tgt_path = src_path.parent / src_path.name.replace("_src_aligned.h5ad", "_tgt_ref.h5ad")

    rows_by_label: dict[str, list[list]] = defaultdict(list)

    if not tgt_path.exists():
        print(f"[WARN] Missing target ref: {tgt_path}", flush=True)
        for lab in LABEL_CANDIDATES:
            rows_by_label[lab].append([ALGORITHM, stem, slice_label(stem, s_src), slice_label(stem, s_tgt), np.nan, np.nan])
        return stem, rows_by_label

    src = load_light_h5ad(src_path)
    tgt = load_light_h5ad(tgt_path)
    ensure_align_spatial(tgt)

    try:
        repair_status = repair_src_align_spatial_if_needed(src)
    except Exception as e:
        print(f"[ERROR] Could not prepare align_spatial for {src_path.name}: {e}", flush=True)
        for lab in LABEL_CANDIDATES:
            rows_by_label[lab].append([ALGORITHM, stem, slice_label(stem, s_src), slice_label(stem, s_tgt), np.nan, np.nan])
        return stem, rows_by_label

    for lab in LABEL_CANDIDATES:
        if lab not in src.obs.columns or lab not in tgt.obs.columns:
            print(f"  [SKIP] {stem} s{s_src}->s{s_tgt}: label '{lab}' missing in source or target", flush=True)
            rows_by_label[lab].append([ALGORITHM, stem, slice_label(stem, s_src), slice_label(stem, s_tgt), np.nan, np.nan])
            continue

        try:
            ratio, acc, _, _ = ratio_and_accuracy(
                adata1=src,
                adata2=tgt,
                slice1_name=f"{stem}_s{s_src}",
                slice2_name=f"{stem}_s{s_tgt}",
                use_rep="align_spatial",
                cluster_label=lab,
                ratio=ratio_threshold,
            )
            print(
                f"  [OK] {stem} s{s_src}->s{s_tgt} {lab}: "
                f"Ratio={ratio:.4f} Acc={acc:.4f} repair={repair_status}",
                flush=True,
            )
        except Exception as e:
            print(f"  [ERROR] {stem} s{s_src}->s{s_tgt} {lab}: {e}", flush=True)
            ratio, acc = np.nan, np.nan

        rows_by_label[lab].append([ALGORITHM, stem, slice_label(stem, s_src), slice_label(stem, s_tgt), ratio, acc])

    return stem, rows_by_label


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SANTO simulation pairwise cell/domain accuracy.")
    parser.add_argument("--stems", nargs="*", default=None, help="Optional stems, e.g. bins_X cell_obs_sectioned_X spots_X")
    parser.add_argument("--ratio-threshold", type=float, default=0.8)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    src_files = discover_src_files(args.stems)
    print(f"[SCAN] Found {len(src_files)} SANTO src_aligned files under {RESULTS_ROOT}", flush=True)
    if args.stems:
        print(f"[SCAN] Stem filter: {args.stems}", flush=True)

    if not src_files:
        print("[DONE] No SANTO files found.", flush=True)
        return

    rows_map: dict[str, dict[str, list[list]]] = defaultdict(lambda: defaultdict(list))

    for i, src_path in enumerate(src_files, start=1):
        if i == 1 or i == len(src_files) or (args.progress_every > 0 and i % args.progress_every == 0):
            print(f"\n[PROGRESS] {i}/{len(src_files)} ({100 * i / len(src_files):.1f}%)", flush=True)
        print(f"[PAIR] {src_path}", flush=True)

        stem, pair_rows = evaluate_pair(src_path, args.ratio_threshold)
        for lab, rows in pair_rows.items():
            rows_map[stem][lab].extend(rows)
        write_dataset_outputs(stem, rows_map[stem])

    print("\n[FINAL WRITE]", flush=True)
    for stem in sorted(rows_map):
        write_dataset_outputs(stem, rows_map[stem])

    print(f"\n[DONE] SANTO outputs under: {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
