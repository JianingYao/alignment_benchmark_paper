#!/usr/bin/env python3
"""INSPIRE 3D reconstruction for ONE .h5ad that contains MANY slices (in .obs[slice_key])."""

import os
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
    """
    Returns slice ids sorted numerically (0,1,2,...), NOT first-appearance order.
    Also prints counts in that numeric order.
    """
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


def save_pair_png(xy0, xy1, out_png, title=None, s=0.25, alpha=0.75):
    plt.figure(figsize=(6, 3))
    ax = plt.gca()
    ax.axis("equal")
    ax.scatter(xy0[:, 0], -xy0[:, 1], s=s, alpha=alpha, c="red", edgecolors="none")
    ax.scatter(xy1[:, 0], -xy1[:, 1], s=s, alpha=alpha, c="blue", edgecolors="none")
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--adata_path", required=True, help="Single multi-slice .h5ad file (e.g., bins_Z.h5ad)")
    ap.add_argument("--slice_key", default="slice_id", help="obs column containing slice/layer ids (default: slice_id)")
    ap.add_argument("--out_base", default="3d_reconstruction_stimulated", help="Base output dir")

    ap.add_argument("--rad", type=float, default=20.0)

    ap.add_argument("--min_genes_qc", type=int, default=50)
    ap.add_argument("--min_cells_qc", type=int, default=50)
    ap.add_argument("--num_hvgs", type=int, default=8000)
    ap.add_argument("--spot_size", type=float, default=1.0)
    ap.add_argument("--min_concat_dist", type=float, default=20.0)

    ap.add_argument("--n_spatial_factors", type=int, default=60)
    ap.add_argument("--n_training_steps", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--eval_batch_size", type=int, default=10000)

    ap.add_argument("--n_sample_pairs", type=int, default=20000)
    ap.add_argument("--mnn_k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)

    args = ap.parse_args()
    np.random.seed(args.seed)

    adata_path = Path(args.adata_path)
    stem = adata_path.stem
    chosen_rad = pick_rad_from_stem(stem, args.rad)

    out_base = Path(args.out_base)
    out_no = ensure_dir(out_base / "no_aligned" / stem)
    out_al = ensure_dir(out_base / "aligned" / stem)
    figs_dir = ensure_dir(out_al / "figures")
    preprocessed_path = ensure_dir(out_no / "preprocessed_data_3d")

    print(f"[input] {adata_path}")
    print(f"[stem ] {stem}")
    print(f"[rad  ] using rad_cutoff = {chosen_rad}")

    print("[load] reading AnnData...")
    adata_all = sc.read_h5ad(str(adata_path))
    adata_all = ensure_spatial(adata_all)

    uniq_slices = get_slices_in_numeric_order(adata_all, args.slice_key)
    if len(uniq_slices) < 2:
        raise ValueError("Need at least 2 slices for 3D reconstruction.")

    slice_name_list = []
    for i, sid in enumerate(uniq_slices):
        slice_name = f"{stem}_slice{i:02d}_{sid}"
        slice_name_list.append(slice_name)

        ad = adata_all[adata_all.obs[args.slice_key].astype(str) == str(sid), :].copy()
        ad = ensure_spatial(ad)

        if "count" in ad.layers:
            ad.X = ad.layers["count"]

        ad.var_names_make_unique()
        ad.obs_names_make_unique()

        print(f"[preprocess] {slice_name}  n={ad.n_obs}")
        INSPIRE.utils.calculate_node_features_LGCN(
            adata=ad,
            slice_name=slice_name,
            preprocessed_data_path=str(preprocessed_path),
            min_genes_qc=args.min_genes_qc,
            min_cells_qc=args.min_cells_qc,
            rad_cutoff=chosen_rad,
        )

    print("[inspire] prepare_inputs_LGCN...")
    adata_st_list, adata_full = INSPIRE.utils.prepare_inputs_LGCN(
        slice_name_list=slice_name_list,
        preprocessed_data_path=str(preprocessed_path),
        num_hvgs=args.num_hvgs,
        spot_size=args.spot_size,
        min_concat_dist=args.min_concat_dist,
    )

    print("[inspire] train Model_LGCN...")
    model = INSPIRE.model.Model_LGCN(
        adata_st_list=adata_st_list,
        n_spatial_factors=args.n_spatial_factors,
        n_training_steps=args.n_training_steps,
        batch_size=args.batch_size,
    )
    model.train(adata_st_list)

    print("[inspire] eval_minibatch...")
    adata_full, basis_df = model.eval_minibatch(
        adata_st_list=adata_st_list,
        adata_full=adata_full,
        batch_size=args.eval_batch_size,
    )

    print("[save] no_aligned results...")
    adata_full.write(out_no / "adata_inspire.h5ad")
    basis_df.to_csv(out_no / "basis_df_inspire.csv", index=True)

    print("[align] rigid adjacent registration...")
    adata_full.obs["slice_label"] = adata_full.obs["slice_label"].astype(str)
    n_slice = len(set(adata_full.obs["slice_label"]))

    adata_st_list_reg = [
        adata_full[adata_full.obs["slice_label"].values.astype(str) == str(i), :].copy()
        for i in range(n_slice)
    ]
    for i in range(n_slice):
        adata_st_list_reg[i].obsm["spatial_regi"] = adata_st_list_reg[i].obsm["spatial"].copy()

    for i_slice in range(n_slice - 1):
        print(f"[align] {i_slice} -> {i_slice+1}")

        save_pair_png(
            adata_st_list_reg[i_slice].obsm["spatial_regi"],
            adata_st_list_reg[i_slice + 1].obsm["spatial_regi"],
            figs_dir / f"before_align_{i_slice}_{i_slice+1}.png",
            title=f"Before align: {i_slice} vs {i_slice+1}",
        )

        loc0 = adata_st_list_reg[i_slice].obsm["spatial_regi"]
        loc1 = adata_st_list_reg[i_slice + 1].obsm["spatial_regi"]

        latent_0 = adata_full[adata_st_list_reg[i_slice].obs.index, :].obsm["latent"]
        latent_1 = adata_full[adata_st_list_reg[i_slice + 1].obs.index, :].obsm["latent"]

        n0, n1 = latent_0.shape[0], latent_1.shape[0]
        n_sample = min(args.n_sample_pairs, n0, n1)
        if n_sample < 100:
            raise ValueError(f"Too few spots to sample for alignment (n_sample={n_sample}).")

        np.random.seed(args.seed)
        ss_0 = np.random.choice(n0, size=n_sample, replace=False)
        ss_1 = np.random.choice(n1, size=n_sample, replace=False)

        loc0_s = loc0[ss_0, :]
        loc1_s = loc1[ss_1, :]
        latent_0_s = latent_0[ss_0, :]
        latent_1_s = latent_1[ss_1, :]

        mnn_mat = INSPIRE.utils.acquire_pairs(latent_0_s, latent_1_s, k=args.mnn_k, metric="euclidean")

        idx_0, idx_1 = [], []
        for ii in range(mnn_mat.shape[0]):
            if np.sum(mnn_mat[ii, :]) > 0:
                nns = np.where(mnn_mat[ii, :] == 1)[0]
                for jj in list(nns):
                    idx_0.append(ii)
                    idx_1.append(jj)

        if len(idx_0) < 10:
            raise RuntimeError(f"Too few MNN pairs between slices {i_slice} and {i_slice+1}")

        loc0_pair = loc0_s[idx_0, :]
        loc1_pair = loc1_s[idx_1, :]

        T, _, _ = INSPIRE.utils.best_fit_transform(loc1_pair, loc0_pair)

        loc1_full = adata_st_list_reg[i_slice + 1].obsm["spatial_regi"]
        loc1_new = INSPIRE.utils.transform(loc1_full, T)
        adata_st_list_reg[i_slice + 1].obsm["spatial_regi"] = loc1_new

        save_pair_png(
            adata_st_list_reg[i_slice].obsm["spatial_regi"],
            adata_st_list_reg[i_slice + 1].obsm["spatial_regi"],
            figs_dir / f"after_align_{i_slice}_{i_slice+1}.png",
            title=f"After align: {i_slice} vs {i_slice+1}",
        )

    print("[save] aligned outputs...")
    for i_slice in range(n_slice):
        loc_tmp = np.ones((adata_st_list_reg[i_slice].shape[0], 3)) * i_slice
        loc_tmp[:, :2] = adata_st_list_reg[i_slice].obsm["spatial_regi"]
        adata_st_list_reg[i_slice].obsm["spatial_3d"] = loc_tmp
        adata_st_list_reg[i_slice].write(out_al / f"adata_3d_spatial_{i_slice}.h5ad")

    print("[save] 3D scatter png...")

    from matplotlib import cm

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.grid(False)

    colors = cm.get_cmap("tab10", n_slice)

    for i_slice in range(n_slice):
        xyz = adata_st_list_reg[i_slice].obsm["spatial_3d"]
        ax.scatter(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            s=2.0,
            alpha=0.85,
            color=colors(i_slice),
            edgecolors="none",
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Slice index")

    plt.tight_layout()
    plt.savefig(figs_dir / "spatial_3d_scatter.png", dpi=300)
    plt.close()

    adata_full.write(out_al / "adata_inspire_with_latent.h5ad")

    print("\n[done]")
    print("no_aligned:", out_no)
    print("aligned   :", out_al)

if __name__ == "__main__":
    main()
