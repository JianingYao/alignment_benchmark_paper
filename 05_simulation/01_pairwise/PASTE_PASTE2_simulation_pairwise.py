from __future__ import annotations

import argparse
import itertools
import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from tqdm import tqdm

from paste3.paste import pairwise_align
from paste3.visualization import stack_slices_pairwise


def run_pairwise_paste3(
    adata: sc.AnnData,
    spatial_key: str,
    slice_key: str,
    out_dir: Path,
    norm: bool,
    overlap_fraction: Optional[float],
    maxIter: int,
    verbose: int = 1,
    pair_index: Optional[int] = None,
) -> pd.DataFrame:
    if slice_key not in adata.obs:
        raise KeyError(f"adata.obs must contain '{slice_key}'.")
    if spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm must contain '{spatial_key}'.")
    slice_ids = list(adata.obs[slice_key].unique())

    def _sort_key(x):
        try:
            return float(x)
        except Exception:
            return str(x)

    slice_ids = sorted(slice_ids, key=_sort_key)
    slices = [adata[adata.obs[slice_key] == sid].copy() for sid in slice_ids]

    for s in slices:
        s.var_names_make_unique()
        s.obsm[spatial_key] = np.asarray(s.obsm[spatial_key])

    out_dir.mkdir(parents=True, exist_ok=True)

    idx_pairs = list(itertools.combinations(range(len(slices)), 2))
    if pair_index is not None:
        if pair_index < 0 or pair_index >= len(idx_pairs):
            raise IndexError(
                f"pair_index {pair_index} out of range [0, {len(idx_pairs)})"
            )
        idx_pairs = [idx_pairs[pair_index]]
        suffix = f"_pair_{idx_pairs[0][0]}_{idx_pairs[0][1]}"
    else:
        suffix = ""
    meta_path = out_dir / f"meta{suffix}.jsonl"
    summary_csv_path = out_dir / f"alignment_summary{suffix}.csv"

    if verbose:
        print(f"Saving to: {out_dir}")
        print(f"Total slices: {len(slices)}")
        print(f"Slice IDs: {slice_ids}")
        print(f"Total pairs: {len(slices) * (len(slices) - 1) // 2}")
        if pair_index is not None:
            print(f"Single-pair mode: pair_index={pair_index} -> {idx_pairs[0]}")

    summary: List[Dict[str, Any]] = []

    for i, j in tqdm(idx_pairs, desc="PASTE3 pairwise"):
        sid_i = str(slice_ids[i])
        sid_j = str(slice_ids[j])
        pi_path = out_dir / f"pi_{sid_i}_vs_{sid_j}.pt"

        try:
            adata1 = slices[i].copy()
            adata2 = slices[j].copy()

            kwargs = dict(norm=norm)
            if overlap_fraction is not None:
                kwargs["overlap_fraction"] = overlap_fraction
            if maxIter is not None:
                kwargs["maxIter"] = maxIter

            t0 = time.time()
            pi12, _ = pairwise_align(adata1, adata2, **kwargs)
            elapsed = time.time() - t0

            if hasattr(pi12, "detach"):
                pi_cpu = pi12.detach().to("cpu")
            elif hasattr(pi12, "cpu"):
                pi_cpu = pi12.cpu()
            else:
                pi_cpu = pi12

            pis = [pi_cpu]
            pair_slices = [adata1, adata2]
            new_slices, _, _ = stack_slices_pairwise(pair_slices, pis)

            torch.save(pi_cpu, pi_path)

            aligned_dir = out_dir / "aligned" / f"pair_{sid_i}_vs_{sid_j}"
            aligned_dir.mkdir(parents=True, exist_ok=True)
            aligned_paths = []
            for sid, aln in zip((sid_i, sid_j), new_slices):
                h5_path = aligned_dir / f"{sid}_aligned.h5ad"
                npy_path = aligned_dir / f"{sid}_aligned_coords.npy"
                aln.write_h5ad(h5_path)
                np.save(npy_path, np.asarray(aln.obsm[spatial_key]))
                aligned_paths.append(str(h5_path))

            row = {
                "pair_i": i,
                "pair_j": j,
                "slice_id_1": sid_i,
                "slice_id_2": sid_j,
                "norm": norm,
                "overlap_fraction": overlap_fraction,
                "maxIter": maxIter,
                "elapsed_sec": elapsed,
                "pi_file_path": str(pi_path),
                "aligned_dir": str(aligned_dir),
                "aligned_h5ad_1": aligned_paths[0],
                "aligned_h5ad_2": aligned_paths[1],
            }
            summary.append(row)

            with open(meta_path, "a") as f:
                f.write(json.dumps(row) + "\n")

            del adata1, adata2, new_slices, pi12, pi_cpu

        except Exception as e:
            tb = traceback.format_exc()
            (out_dir / f"error_{sid_i}_vs_{sid_j}.txt").write_text(tb)
            summary.append(
                {
                    "pair_i": i,
                    "pair_j": j,
                    "slice_id_1": sid_i,
                    "slice_id_2": sid_j,
                    "norm": norm,
                    "overlap_fraction": overlap_fraction,
                    "maxIter": maxIter,
                    "error": str(e),
                }
            )
            if verbose:
                print(f"\nError {sid_i} vs {sid_j}: {e}\n")
            continue

    df = pd.DataFrame(summary)
    df.to_csv(summary_csv_path, index=False)
    if verbose:
        print(f"\nSaved summary CSV: {summary_csv_path}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata_path", type=str, required=True)

    parser.add_argument("--spatial_key", type=str, default="spatial")
    parser.add_argument("--slice_key", type=str, default="slice_id")

    parser.add_argument("--norm", type=int, default=0)
    parser.add_argument("--overlap_fraction", type=float, default=None)
    parser.add_argument("--maxIter", type=int, default=100)

    parser.add_argument("--out_dir", type=str, required=True)

    # array parallelism: run a single pair (0-based index into C(n,2) combinations)
    parser.add_argument("--pair_index", type=int, default=None)

    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()

    print("Reading:", args.adata_path)
    adata = sc.read_h5ad(args.adata_path)

    out_dir = Path(args.out_dir)
    if args.overlap_fraction is None:
        overlap_fraction = None
    else:
        overlap_fraction = float(args.overlap_fraction)

    run_pairwise_paste3(
        adata=adata,
        spatial_key=args.spatial_key,
        slice_key=args.slice_key,
        out_dir=out_dir,
        norm=bool(args.norm),
        overlap_fraction=overlap_fraction,
        maxIter=args.maxIter,
        verbose=args.verbose,
        pair_index=args.pair_index,
    )

if __name__ == "__main__":
    main()
