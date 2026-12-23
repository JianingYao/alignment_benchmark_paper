#!/usr/bin/env python3
"""INSPIRE 2D ALL-PAIRS alignment for ONE multi-slice .h5ad (stimulated data)."""

import re
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

import INSPIRE

warnings.filterwarnings("ignore")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_spatial(adata: sc.AnnData) -> sc.AnnData:
    if "spatial" not in adata.obsm:
        raise ValueError("Missing .obsm['spatial'] in AnnData.")
    if adata.obsm["spatial"].shape[1] < 2:
        raise ValueError("Spatial must have at least 2 columns.")
    if adata.obsm["spatial"].shape[1] != 2:
        adata.obsm["spatial"] = adata.obsm["spatial"][:, :2].copy()
    return adata


def pick_rad_from_stem(stem: str, fallback_rad: float) -> float:
    if re.match(r"^spots_", stem):
        return 212.0
    if re.match(r"^bins_", stem):
        return 17.0
    if re.match(r"^cell_obs_sectioned_", stem):
        return 73.0
    return float(fallback_rad)


def get_slices_in_numeric_order(adata_all: sc.AnnData, slice_key: str):
    if slice_key not in adata_all.obs.columns:
        raise ValueError(
            f"Missing .obs['{slice_key}'] in input AnnData. "
            f"Available obs cols (first 50): {list(adata_all.obs.columns)[:50]}"
        )

    s = adata_all.obs[slice_key].astype(str)
    uniq = sorted(s.unique().tolist(), key=lambda x: int(float(x)))

    print("\n===== SLICE/LAYER LABELS (NUMERIC ORDER) =====")
    print(f"slice_key = {slice_key}")
    print(f"n_slices  = {len(uniq)}")
    counts = s.value_counts()
    for i, sid in enumerate(uniq):
        print(f"  {i:02d}: {sid}   n={int(counts[sid])}")
    print("=============================================\n")

    return uniq


def save_pair_png(xy_a, xy_b, out_png: Path, title=None, s=0.25, alpha=0.75):
    plt.figure(figsize=(6, 3))
    ax = plt.gca()
    ax.axis("equal")
    ax.scatter(xy_a[:, 0], -xy_a[:, 1], s=s, alpha=alpha, c="red", edgecolors="none")
    ax.scatter(xy_b[:, 0], -xy_b[:, 1], s=s, alpha=alpha, c="blue", edgecolors="none")
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--adata_path", required=True, help="Single multi-slice .h5ad (e.g., spots_Z.h5ad)")
    ap.add_argument("--slice_key", default="slice_id", help="obs column containing slice ids (default: slice_id)")
    ap.add_argument("--out_base", default="2d_pairwise_stimulated", help="Base output dir")

    ap.add_argument("--rad", type=float, default=20.0)

    ap.add_argument("--num_hvgs", type=int, default=8000)
    ap.add_argument("--min_genes_qc", type=int, default=50)
    ap.add_argument("--min_cells_qc", type=int, default=50)
    ap.add_argument("--spot_size", type=float, default=1.0)
    ap.add_argument("--limit_num_genes", action="store_true", help="pass limit_num_genes=True to preprocess")

    ap.add_argument("--n_spatial_factors", type=int, default=60)
    ap.add_argument("--n_training_steps", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=2048)

    ap.add_argument("--use_eval_minibatch", action="store_true", help="use model.eval_minibatch instead of model.eval")
    ap.add_argument("--eval_batch_size", type=int, default=10000)

    ap.add_argument("--mnn_k", type=int, default=1)
    ap.add_argument("--metric", type=str, default="euclidean")
    ap.add_argument("--filter_quantile", type=float, default=0.5)

    args = ap.parse_args()

    adata_path = Path(args.adata_path)
    stem = adata_path.stem
    chosen_rad = pick_rad_from_stem(stem, args.rad)

    out_base = Path(args.out_base)
    out_root = ensure_dir(out_base / stem)
    out_model = ensure_dir(out_root / "model_outputs")
    out_pairs = ensure_dir(out_root / "pairs")

    print(f"[input] {adata_path}")
    print(f"[stem ] {stem}")
    print(f"[rad  ] using rad_cutoff = {chosen_rad}")
    print(f"[out  ] {out_root}")

    print("[load] reading AnnData...")
    adata_all = sc.read_h5ad(str(adata_path))
    adata_all = ensure_spatial(adata_all)

    uniq_slices = get_slices_in_numeric_order(adata_all, args.slice_key)
    if len(uniq_slices) < 2:
        raise ValueError("Need at least 2 slices for pairwise alignment.")

    adata_st_list = []
    for i, sid in enumerate(uniq_slices):
        ad_i = adata_all[adata_all.obs[args.slice_key].astype(str) == str(sid), :].copy()
        ad_i = ensure_spatial(ad_i)

        if "count" in ad_i.layers:
            ad_i.X = ad_i.layers["count"]

        ad_i.obs["slice_label"] = str(i)
        ad_i.obs["slice_id_raw"] = str(sid)

        ad_i.var_names_make_unique()
        ad_i.obs_names_make_unique()

        adata_st_list.append(ad_i)
        print(f"[split] slice {i:02d} sid={sid}  n={ad_i.n_obs}")

    print("[inspire] preprocess...")
    adata_st_list, adata_full = INSPIRE.utils.preprocess(
        adata_st_list=adata_st_list,
        num_hvgs=args.num_hvgs,
        min_genes_qc=args.min_genes_qc,
        min_cells_qc=args.min_cells_qc,
        spot_size=args.spot_size,
        limit_num_genes=bool(args.limit_num_genes),
    )

    print("[inspire] build_graph_LGCN...")
    rad_list = [float(chosen_rad)] * len(adata_st_list)
    adata_st_list = INSPIRE.utils.build_graph_LGCN(
        adata_st_list=adata_st_list,
        rad_cutoff_list=rad_list,
    )

    print("[inspire] train Model_LGCN...")
    model = INSPIRE.model.Model_LGCN(
        adata_st_list=adata_st_list,
        n_spatial_factors=args.n_spatial_factors,
        n_training_steps=args.n_training_steps,
        batch_size=args.batch_size,
        different_platforms=False,
    )
    model.train(adata_st_list)

    if args.use_eval_minibatch:
        print("[inspire] eval_minibatch...")
        adata_full, basis_df = model.eval_minibatch(
            adata_st_list=adata_st_list,
            adata_full=adata_full,
            batch_size=args.eval_batch_size,
        )
    else:
        print("[inspire] eval (tutorial-style)...")
        adata_full, basis_df = model.eval(adata_st_list, adata_full)

    print("[save] model outputs...")
    adata_full.write(out_model / "adata_inspire_full.h5ad")
    basis_df.to_csv(out_model / "basis_df_inspire.csv", index=True)

    if "slice_label" not in adata_full.obs.columns:
        raise ValueError(
            "slice_label not found in adata_full.obs. "
            "This should be set before preprocess(): ad_i.obs['slice_label']=str(i)."
        )

    adata_full.obs["slice_label"] = adata_full.obs["slice_label"].astype(str)
    slice_ids = sorted(adata_full.obs["slice_label"].unique().tolist(), key=lambda x: int(x))
    n_slice = len(slice_ids)
    print(f"[info] n_slice (from adata_full.obs['slice_label']) = {n_slice}")

    slices = [
        adata_full[adata_full.obs["slice_label"] == str(i), :].copy()
        for i in range(n_slice)
    ]

    print("[pairwise] ALL (i<j) using rigid_registration_MNNs...")
    for i in range(n_slice):
        for j in range(i + 1, n_slice):
            pair_dir = ensure_dir(out_pairs / f"pair_{i:02d}_{j:02d}")

            ad_i = slices[i].copy()
            ad_j = slices[j].copy()

            loc_i = np.asarray(ad_i.obsm["spatial"])[:, :2]
            loc_j = np.asarray(ad_j.obsm["spatial"])[:, :2]

            if "latent" not in ad_i.obsm or "latent" not in ad_j.obsm:
                raise ValueError(
                    f"Missing obsm['latent'] in adata_full slice {i} or {j}. "
                    f"Keys i={list(ad_i.obsm.keys())}, j={list(ad_j.obsm.keys())}"
                )

            latent_i = np.asarray(ad_i.obsm["latent"])
            latent_j = np.asarray(ad_j.obsm["latent"])

            save_pair_png(
                loc_i, loc_j,
                pair_dir / "before.png",
                title=f"Before: slice {i:02d} (red) vs slice {j:02d} (blue)"
            )

            loc_i_registered = INSPIRE.utils.rigid_registration_MNNs(
                latent_0=latent_i,
                latent_1=latent_j,
                loc0=loc_i,
                loc1=loc_j,
                k=args.mnn_k,
                metric=args.metric,
                filter_quantile=args.filter_quantile,
            )

            save_pair_png(
                loc_i_registered, loc_j,
                pair_dir / "after.png",
                title=f"After: slice {i:02d}→{j:02d}"
            )

            ad_i.obsm["loc_aligned"] = loc_i_registered
            ad_j.obsm["loc_aligned"] = loc_j

            ad_i.write(pair_dir / f"slice{i:02d}_to_slice{j:02d}.h5ad")
            ad_j.write(pair_dir / f"slice{j:02d}_ref.h5ad")

            print(f"  [ok] pair {i:02d}-{j:02d} saved -> {pair_dir}")

    print("\n[done]")
    print("root :", out_root)
    print("model:", out_model)
    print("pairs:", out_pairs)

if __name__ == "__main__":
    main()
