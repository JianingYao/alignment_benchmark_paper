#!/usr/bin/env python3
import sys
from pathlib import Path
import re
import numpy as np
import scanpy as sc
import pandas as pd

# import evaluation function
sys.path.append("/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/SANTO")
from evaluation_code.coordinate_based_accuracy import ratio_and_accuracy


def parse_p2crc_filename(path: Path):
    m = re.match(r"^SANTO_P2CRC_(.+)_to_(.+)_src_aligned\.h5ad$", path.name)
    if m is None:
        raise ValueError(f"Cannot parse filename: {path.name}")
    return m.group(1), m.group(2)


def ensure_tgt_align_spatial(tgt):
    if "align_spatial" not in tgt.obsm:
        tgt.obsm["align_spatial"] = np.asarray(tgt.obsm["spatial"]).copy()


def apply_rigid(xy, R, T):
    xy = np.asarray(xy, dtype=float)
    R = np.asarray(R, dtype=float)
    T = np.asarray(T, dtype=float).reshape(-1)
    # allow (1,2) or (2,) or list
    if T.size != 2:
        raise ValueError(f"Translation T has unexpected size: {T.size}, shape={np.asarray(T).shape}")
    return xy @ R.T + T


def repair_align_spatial_if_needed(src):
    """
    If src.obsm['align_spatial'] has NaNs, rebuild it from src.obsm['spatial']
    using coarse (always) + fine (only if finite).
    """
    if "align_spatial" not in src.obsm:
        raise KeyError("src missing obsm['align_spatial']")
    xy_al = np.asarray(src.obsm["align_spatial"])
    if np.isfinite(xy_al).all():
        return False  # no repair needed

    if "spatial" not in src.obsm:
        raise KeyError("src missing obsm['spatial'] for repair.")
    if "santo_transform" not in src.uns:
        raise KeyError("src missing uns['santo_transform'] for repair.")

    tr = src.uns["santo_transform"]
    xy0 = np.asarray(src.obsm["spatial"])[:, :2]

    # coarse
    xy1 = apply_rigid(xy0, tr["coarse_R_ab"], tr["coarse_T_ab"])

    # fine (only if finite)
    fine_R = np.asarray(tr["fine_R_ab"], dtype=float)
    fine_T = np.asarray(tr["fine_T_ab"], dtype=float).reshape(-1)

    if np.isfinite(fine_R).all() and np.isfinite(fine_T).all() and fine_T.size == 2:
        xy2 = apply_rigid(xy1, fine_R, fine_T)
        src.obsm["align_spatial"] = xy2
        src.uns["align_spatial_repaired"] = "coarse+fine"
    else:
        src.obsm["align_spatial"] = xy1
        src.uns["align_spatial_repaired"] = "coarse_only"

    # sanity
    if not np.isfinite(np.asarray(src.obsm["align_spatial"])).all():
        raise ValueError("Repair failed: align_spatial still contains NaN/Inf.")

    return True


def choose_shared_label_col(src, tgt):
    """
    Choose a shared label column only if it is reasonable:
    - exists in both src and tgt
    - not numeric
    - not almost unique (e.g., cell_id)
    """
    preferred = ["region", "cell_type", "celltype", "annotation", "annot", "domain", "leiden", "louvain"]
    common = set(src.obs.columns).intersection(set(tgt.obs.columns))

    def ok(col, a):
        s = a.obs[col]
        if pd.api.types.is_numeric_dtype(s):
            return False
        nunique = s.astype(str).nunique()
        # reject nearly-unique IDs
        if nunique > 0.5 * a.n_obs:
            return False
        return True

    for c in preferred:
        if c in common and ok(c, src) and ok(c, tgt):
            return c

    return None


def main():
    BASE = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
    santo_dir = BASE / "results" / "P2CRC_pairwise"/ "SANTO" / "adata_results"
    out_dir = BASE / "evaluation_result" / "colon_pairwise"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "SANTO_coordinate_based.csv"

    src_files = sorted(santo_dir.glob("SANTO_P2CRC_*_to_*_src_aligned.h5ad"))
    print("[P2CRC] Found", len(src_files), "src_aligned files")
    if len(src_files) == 0:
        return

    rows = []
    ratio_threshold = 0.8

    for i, src_path in enumerate(src_files, start=1):
        src_name, tgt_name = parse_p2crc_filename(src_path)
        tgt_path = santo_dir / f"SANTO_P2CRC_{src_name}_to_{tgt_name}_tgt_ref.h5ad"
        print(f"\n=== Pair {i}/{len(src_files)}: {src_name} -> {tgt_name} ===")

        src = sc.read_h5ad(src_path)
        tgt = sc.read_h5ad(tgt_path)

        # make sure coords exist
        ensure_tgt_align_spatial(tgt)

        # repair NaNs in src align_spatial if needed
        repaired = repair_align_spatial_if_needed(src)
        if repaired:
            print("[REPAIR] src align_spatial was NaN -> rebuilt using", src.uns.get("align_spatial_repaired"))

        # label handling
        label_col = choose_shared_label_col(src, tgt)
        use_dummy = False
        if label_col is None:
            # make dummy labels so ratio computation can run; we'll set Accuracy=NaN
            src.obs["__dummy__"] = "0"
            tgt.obs["__dummy__"] = "0"
            label_col = "__dummy__"
            use_dummy = True
            print("[LABEL] No shared label column; computing Ratio only (Accuracy=NaN).")
        else:
            print(f"[LABEL] Using shared label column: {label_col}")

        sid1 = f"P2CRC_{src_name}"
        sid2 = f"P2CRC_{tgt_name}"

        ratio, acc, ref_name, target_name = ratio_and_accuracy(
            adata1=src,
            adata2=tgt,
            slice1_name=sid1,
            slice2_name=sid2,
            use_rep="align_spatial",
            cluster_label=label_col,
            ratio=ratio_threshold,
        )

        if use_dummy:
            acc = np.nan  # avoid misleading accuracy

        print(f"[RESULT] ref={ref_name} tgt={target_name} Ratio={ratio:.3f} Accuracy={acc}")

        rows.append({
            "Algorithm": "SANTO",
            "Dataset": "P2CRC",
            "slice_ref": ref_name,
            "slice_target": target_name,
            "Ratio": float(ratio),
            "Accuracy": None if pd.isna(acc) else float(acc),
            "label_col_used": label_col,
            "align_spatial_repaired": src.uns.get("align_spatial_repaired", "no"),
        })

        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print("[SAVE]", out_csv)

    print("\n[DONE] Wrote:", out_csv)


if __name__ == "__main__":
    main()
