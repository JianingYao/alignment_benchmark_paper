#!/usr/bin/env python3

import os
import argparse
import warnings
import re

import numpy as np
import pandas as pd
import scanpy as sc
import INSPIRE
import torch

from resource_monitor import scalability_call

warnings.filterwarnings("ignore")


def ensure_spatial(adata: sc.AnnData) -> sc.AnnData:
    if "spatial" not in adata.obsm:
        raise ValueError("Missing .obsm['spatial'] in input AnnData.")
    if adata.obsm["spatial"].shape[1] != 2:
        raise ValueError("Spatial must be Nx2.")
    return adata


def split_into_slices(adata_all: sc.AnnData):
    if "slice_id" not in adata_all.obs.columns:
        raise ValueError("Missing .obs['slice_id'] in input AnnData.")

    slice_ids = sorted(
        adata_all.obs["slice_id"].unique().tolist(),
        key=lambda x: float(x)
    )
    slices = []
    for sid in slice_ids:
        ad = adata_all[adata_all.obs["slice_id"] == sid].copy()
        ad = ensure_spatial(ad)
        slices.append(ad)
    return slices


def pick_rad_from_stem(stem: str, fallback_rad: float) -> float:
    """
    stem examples:
      spots_X
      bins_X
      cell_obs_sectioned_X
    """
    if re.match(r"^spots_", stem):
        return 212.0
    if re.match(r"^bins_", stem):
        return 17.0
    if re.match(r"^cell_obs_sectioned_", stem):
        return 73.0
    return float(fallback_rad)


def run_inspire_alignment(
    models,
    num_hvgs,
    limit_num_genes,
    rad,
    n_factors,
    n_steps,
    batch_size,
):
    adata_st_list, adata_full = INSPIRE.utils.preprocess(
        adata_st_list=models,
        num_hvgs=num_hvgs,
        min_genes_qc=1,
        min_cells_qc=1,
        spot_size=20,
        limit_num_genes=limit_num_genes,
    )

    adata_st_list = INSPIRE.utils.build_graph_LGCN(
        adata_st_list=adata_st_list,
        rad_cutoff_list=[rad] * len(models),
    )

    model = INSPIRE.model.Model_LGCN(
        adata_st_list=adata_st_list,
        n_spatial_factors=n_factors,
        n_training_steps=n_steps,
        batch_size=batch_size,
        different_platforms=False,
    )

    model.train(adata_st_list)
    adata_full, basis_df = model.eval(adata_st_list, adata_full)
    return basis_df


def benchmark_file(args):

    print("\n===== CUDA DEBUG INFO =====")
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.__version__    =", torch.__version__)
    print("torch.version.cuda   =", torch.version.cuda)
    print("torch.cuda.is_available =", torch.cuda.is_available())
    print("torch.cuda.device_count =", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("GPU name =", torch.cuda.get_device_name(0))
    print("===========================\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    os.makedirs(args.out_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(args.adata_path))[0]
    out_csv = os.path.join(args.out_dir, f"scalability_INSPIRE_{stem}.csv")

    chosen_rad = pick_rad_from_stem(stem, args.rad)
    print(f"File stem: {stem}")
    print(f"Using rad_cutoff = {chosen_rad}")

    print("Loading AnnData (NOT timed)")
    adata_all = sc.read_h5ad(args.adata_path)
    adata_all = ensure_spatial(adata_all)
    slices = split_into_slices(adata_all)

    n_total = len(slices)
    max_k = min(args.max_slices, n_total)

    print(f"Total slices: {n_total}")
    print(f"Running k = {args.min_slices}..{max_k}")

    rows = []

    for k in range(args.min_slices, max_k + 1):
        try:
            print(f"\nRunning k={k}")
            models_k = slices[:k]

            res = scalability_call(
                run_inspire_alignment,
                models_k,
                args.num_hvgs,
                bool(args.limit_num_genes),
                float(chosen_rad),
                args.n_factors,
                args.n_steps,
                args.batch_size,
                sample_interval_s=args.sample_interval_s,
                track_gpu=(device == "cuda"),
                cuda_sync=True,
            )

            row = {
                "num_slices": k,
                "slice_range": f"0-{k-1}",
                "align_time_min": res.elapsed_min,
                "cpu_peak_mb": res.cpu_peak_mb,
                "gpu_peak_mb": (res.gpu_peak_mb if res.gpu_peak_mb is not None else np.nan),
                "device": device,
            }

            rows.append(row)

            # Force exact column order
            df = pd.DataFrame(rows)[
                [
                    "num_slices",
                    "slice_range",
                    "align_time_min",
                    "cpu_peak_mb",
                    "gpu_peak_mb",
                    "device",
                ]
            ]

            df.to_csv(out_csv, index=False)
            print("Saved partial CSV:", out_csv)

        except Exception as e:
            print(f"\n⚠️ Error at k={k}")
            print(str(e))
            print("Stopping this file. Partial results saved.")
            break

    print("\nFinished file:", args.adata_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--adata_path", type=str, required=True)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/dcs04/hicks/data/multi-sample-alignment-benchmark/evaluation_result/sim_scalability",
    )

    parser.add_argument("--min_slices", type=int, default=2)
    parser.add_argument("--max_slices", type=int, default=10)
    parser.add_argument("--sample_interval_s", type=float, default=0.05)

    parser.add_argument("--num_hvgs", type=int, default=400)
    parser.add_argument("--limit_num_genes", type=int, default=0)

    parser.add_argument("--rad", type=float, default=20)

    parser.add_argument("--n_factors", type=int, default=15)
    parser.add_argument("--n_steps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=128)

    args = parser.parse_args()
    benchmark_file(args)

if __name__ == "__main__":
    main()
