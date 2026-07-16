#!/usr/bin/env python

"""
Coordinate-based Accuracy for SANTO — Mouse MERFISH Pairwise

Uses:
- evaluation_code.coordinate_based_accuracy.ratio_and_accuracy
- SANTO pairwise outputs for mouse MERFISH

Saves results (incrementally) to:
  /dcs04/hicks/data/multi-sample-alignment-benchmark/evaluation_result/mouse_merfish_pairwise/SANTO_coordinate_based.csv

The CSV is rewritten after each pair so partial results are preserved if the job stops early.
"""

import sys
from pathlib import Path
import re

# Add SANTO repo to Python path so we can import evaluation_code
sys.path.append("/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/SANTO")

from evaluation_code.coordinate_based_accuracy import ratio_and_accuracy
import scanpy as sc
import pandas as pd
import numpy as np


def main():
    print(">>> Starting MERFISH SANTO coordinate-based accuracy script")

    # Base project directory
    BASE = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
    print("Base directory:", BASE)

    # Paths for MERFISH SANTO outputs and evaluation CSV
    merfish_santo_dir = (
        BASE / "results" / "mouse_merfish_pairwise" / "SANTO" / "adata_results"
    )
    merfish_out_dir = BASE / "evaluation_result" / "mouse_merfish_pairwise"
    merfish_out_dir.mkdir(parents=True, exist_ok=True)
    merfish_out_csv = merfish_out_dir / "SANTO_coordinate_based.csv"

    print("[MERFISH] SANTO input dir:", merfish_santo_dir)
    print("[MERFISH] Output CSV:", merfish_out_csv)

    # MERFISH SANTO script saved files as:
    #   SANTO_mouse{mouse_id}_b{b0}_to_b{b1}_src_aligned.h5ad
    #   SANTO_mouse{mouse_id}_b{b0}_to_b{b1}_tgt_ref.h5ad

    src_files = sorted(
        merfish_santo_dir.glob("SANTO_mouse*_b*_to_b*_src_aligned.h5ad")
    )
    print(f"[MERFISH] Found {len(src_files)} src_aligned SANTO files.")

    if len(src_files) == 0:
        print("[MERFISH] No src_aligned files found. Exiting.")
        return

    def parse_merfish_filename(path: Path):
        """
        Parse SANTO_mouse{mouse_id}_b{b0}_to_b{b1}_src_aligned.h5ad
        into (mouse_id, b0, b1).
        """
        m = re.match(
            r"SANTO_mouse(\d+)_b([-\d\.]+)_to_b([-\d\.]+)_src_aligned\.h5ad",
            path.name,
        )
        if m is None:
            raise ValueError(f"Cannot parse MERFISH filename: {path.name}")
        mouse_id = int(m.group(1))
        b0 = float(m.group(2))
        b1 = float(m.group(3))
        return mouse_id, b0, b1

    parsed = [parse_merfish_filename(p) for p in src_files]
    print("[MERFISH] Example parsed entries:", parsed[:5])

    def load_merfish_santo_pair(mouse_id: int, b0: float, b1: float):
        """
        Load src_aligned + tgt_ref for a MERFISH SANTO pair.
        """
        tag_src = f"mouse{mouse_id}_b{b0}_to_b{b1}_src_aligned"
        tag_tgt = f"mouse{mouse_id}_b{b0}_to_b{b1}_tgt_ref"

        src_path = merfish_santo_dir / f"SANTO_{tag_src}.h5ad"
        tgt_path = merfish_santo_dir / f"SANTO_{tag_tgt}.h5ad"

        if not src_path.exists():
            raise FileNotFoundError(f"[MERFISH] Missing source file: {src_path}")
        if not tgt_path.exists():
            raise FileNotFoundError(f"[MERFISH] Missing target file: {tgt_path}")

        print(f"\n[MERFISH] Mouse {mouse_id}: Bregma {b0} -> {b1}")
        print(f"  src: {src_path.name}")
        print(f"  tgt: {tgt_path.name}")

        adata_src = sc.read_h5ad(src_path)
        adata_tgt = sc.read_h5ad(tgt_path)

        # SANTO aligned coords are in src.obsm["align_spatial"]
        if "align_spatial" not in adata_src.obsm:
            raise KeyError(
                f"[MERFISH] 'align_spatial' not in src obsm for {src_path}"
            )

        # For target, use spatial as align_spatial (SANTO did not modify target coords)
        if "align_spatial" not in adata_tgt.obsm:
            if "spatial" not in adata_tgt.obsm:
                raise KeyError(
                    f"[MERFISH] 'spatial' not in tgt obsm for {tgt_path}"
                )
            adata_tgt.obsm["align_spatial"] = adata_tgt.obsm["spatial"].copy()

        return adata_src, adata_tgt

    # Run coordinate-based accuracy for all MERFISH SANTO pairs found
    merfish_rows = []
    merfish_dataset_name = "mouse_merfish"  
    merfish_cluster_key = "Cell_class"     
    ratio_threshold = 0.8

    for i, path in enumerate(src_files, start=1):
        mouse_id, b0, b1 = parse_merfish_filename(path)

        adata1, adata2 = load_merfish_santo_pair(mouse_id, b0, b1)

        # Slice names in the style: mouse_10_-0.09, mouse_10_-0.04
        sid1 = f"mouse_{mouse_id}_{b0}"
        sid2 = f"mouse_{mouse_id}_{b1}"

        ratio, acc, ref_name, target_name = ratio_and_accuracy(
            adata1=adata1,
            adata2=adata2,
            slice1_name=sid1,
            slice2_name=sid2,
            use_rep="align_spatial",
            cluster_label=merfish_cluster_key,
            ratio=ratio_threshold,
        )

        print(
            f"[MERFISH] Pair {i}/{len(src_files)} | Mouse {mouse_id}, "
            f"(ref={ref_name}, tgt={target_name}) "
            f"coverage={ratio:.3f}, accuracy={acc:.3f}"
        )

        merfish_rows.append(
            {
                "Algorithm": "SANTO",
                "Dataset": merfish_dataset_name,
                "slice_ref": ref_name,
                "slice_target": target_name,
                "Ratio": ratio,
                "Accuracy": acc,
            }
        )

        # 🔹 Save incrementally after each pair
        merfish_df = pd.DataFrame(merfish_rows)
        merfish_df.to_csv(merfish_out_csv, index=False)
        print(f"[MERFISH] Written partial CSV with {len(merfish_rows)} rows to: {merfish_out_csv}")

    print("\n[MERFISH] Final results:")
    print(merfish_df.head())
    print(f"[MERFISH] Done. Final CSV at: {merfish_out_csv}")


if __name__ == "__main__":
    main()
