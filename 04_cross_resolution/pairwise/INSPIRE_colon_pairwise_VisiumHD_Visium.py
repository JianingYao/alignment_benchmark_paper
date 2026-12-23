#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import warnings

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

import INSPIRE

warnings.filterwarnings("ignore")

TECH0_NAME = "visiumhd"
TECH1_NAME = "visium"

TECH0_PATH = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad"
TECH1_PATH = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad"

OUTPUT_DIR = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/vani/INSPIRE/colon_2d_alignment/visiumhd_visium"

NUM_HVGS = 1000
MIN_GENES_QC = 6
MIN_CELLS_QC = 6
SPOT_SIZE = 30

N_SPATIAL_FACTORS = 40
N_TRAINING_STEPS = 20000
BATCH_SIZE = 2048

MNN_K = 1
MNN_METRIC = "euclidean"
MNN_FILTER_QUANTILE = 0.5

TARGET_NEIGHBORS = 8
RADIUS_QUANTILE = 0.90
RADIUS_MULTIPLIER = 1.10
RADIUS_SAMPLE_SIZE = 20000
RANDOM_SEED = 1234


def log(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def ensure_spatial(adata: ad.AnnData, tech_name: str) -> None:
    """Ensure obsm['spatial'] exists and is 2D coordinates."""
    if "spatial" not in adata.obsm:
        raise KeyError(f"{tech_name}: .obsm['spatial'] not found")

    coords = np.asarray(adata.obsm["spatial"])
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"{tech_name}: .obsm['spatial'] must have shape (n_obs, >=2)")

    adata.obsm["spatial"] = coords[:, :2].astype(np.float64, copy=True)


def choose_radius(coords: np.ndarray) -> float:
    """
    Choose a radius from the actual coordinate scale.
    This does not modify INSPIRE; it only picks rad_cutoff_list values.
    """
    n = coords.shape[0]
    if n < 3:
        return 1.0

    sample_n = min(RADIUS_SAMPLE_SIZE, n)
    rng = np.random.default_rng(RANDOM_SEED)

    if sample_n < n:
        idx = np.sort(rng.choice(n, size=sample_n, replace=False))
        coords_sample = coords[idx]
    else:
        coords_sample = coords

    k = min(TARGET_NEIGHBORS + 1, n)
    nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nbrs.fit(coords)

    dists, _ = nbrs.kneighbors(coords_sample)
    kth_neighbor_dists = dists[:, -1]

    radius = float(np.quantile(kth_neighbor_dists, RADIUS_QUANTILE) * RADIUS_MULTIPLIER)
    radius = max(radius, 1e-6)
    return radius


def sanitize_obs_for_h5ad(adata: ad.AnnData) -> ad.AnnData:
    """
    Convert problematic mixed-type .obs columns so h5ad writing does not fail.
    """
    adata = adata.copy()

    numeric_first = {
        "array_row", "array_col",
        "pxl_row_in_fullres", "pxl_col_in_fullres",
        "in_tissue", "total_counts", "n_genes_by_counts"
    }

    for col in adata.obs.columns:
        s = adata.obs[col]

        if pd.api.types.is_categorical_dtype(s):
            continue

        if col in numeric_first:
            adata.obs[col] = pd.to_numeric(s, errors="coerce")
            continue

        if s.dtype == object:
            s_num = pd.to_numeric(s, errors="coerce")
            if s_num.notna().sum() == len(s):
                adata.obs[col] = s_num
            else:
                adata.obs[col] = s.astype(str)

    return adata


def make_overlay_plot(
    loc0_reg: np.ndarray,
    loc1: np.ndarray,
    out_png: Path,
    title: str,
) -> None:
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("equal")

    ax.scatter(loc0_reg[:, 0], loc0_reg[:, 1], s=1, label=f"{TECH0_NAME} registered")
    ax.scatter(loc1[:, 0], loc1[:, 1], s=1, label=f"{TECH1_NAME} reference")

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, markerscale=4)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    outdir = Path(OUTPUT_DIR)
    plots_dir = outdir / "plots"

    outdir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    log("Loading data")
    adata_0 = sc.read_h5ad(TECH0_PATH)
    adata_1 = sc.read_h5ad(TECH1_PATH)

    ensure_spatial(adata_0, TECH0_NAME)
    ensure_spatial(adata_1, TECH1_NAME)

    adata_0.var_names_make_unique()
    adata_1.var_names_make_unique()

    adata_0.obs["technology"] = TECH0_NAME
    adata_1.obs["technology"] = TECH1_NAME

    log(f"{TECH0_NAME} shape before preprocess: {adata_0.shape}")
    log(f"{TECH1_NAME} shape before preprocess: {adata_1.shape}")

    adata_st_list = [adata_0, adata_1]

    log("Running INSPIRE preprocess")
    adata_st_list, adata_full = INSPIRE.utils.preprocess(
        adata_st_list=adata_st_list,
        num_hvgs=NUM_HVGS,
        min_genes_qc=MIN_GENES_QC,
        min_cells_qc=MIN_CELLS_QC,
        spot_size=SPOT_SIZE,
        limit_num_genes=True,
    )

    n0 = adata_st_list[0].n_obs
    n1 = adata_st_list[1].n_obs

    adata_st_list[0].obs["technology"] = TECH0_NAME
    adata_st_list[1].obs["technology"] = TECH1_NAME

    log(f"{TECH0_NAME} shape after preprocess: {adata_st_list[0].shape}")
    log(f"{TECH1_NAME} shape after preprocess: {adata_st_list[1].shape}")

    rad0 = choose_radius(np.asarray(adata_st_list[0].obsm["spatial"]))
    rad1 = choose_radius(np.asarray(adata_st_list[1].obsm["spatial"]))

    log(f"Chosen radius for {TECH0_NAME}: {rad0:.4f}")
    log(f"Chosen radius for {TECH1_NAME}: {rad1:.4f}")

    log("Building LGCN graphs")
    adata_st_list = INSPIRE.utils.build_graph_LGCN(
        adata_st_list=adata_st_list,
        rad_cutoff_list=[rad0, rad1],
    )

    log("Training INSPIRE model")
    model = INSPIRE.model.Model_LGCN(
        adata_st_list=adata_st_list,
        n_spatial_factors=N_SPATIAL_FACTORS,
        n_training_steps=N_TRAINING_STEPS,
        batch_size=BATCH_SIZE,
        different_platforms=True,
    )
    model.train(adata_st_list)

    log("Evaluating INSPIRE model")
    adata_full, basis_df = model.eval(adata_st_list, adata_full)

    # Split combined object back into the two technologies by row order
    adata_0_latent = adata_full[:n0, :].copy()
    adata_1_latent = adata_full[n0:n0 + n1, :].copy()

    adata_0_latent.obs["technology"] = TECH0_NAME
    adata_1_latent.obs["technology"] = TECH1_NAME

    log("Running rigid registration")
    loc0 = np.asarray(adata_0_latent.obsm["spatial"])
    loc1 = np.asarray(adata_1_latent.obsm["spatial"])

    latent_0 = np.asarray(adata_0_latent.obsm["latent"])
    latent_1 = np.asarray(adata_1_latent.obsm["latent"])

    loc0_registered = INSPIRE.utils.rigid_registration_MNNs(
        latent_0=latent_0,
        latent_1=latent_1,
        loc0=loc0,
        loc1=loc1,
        k=MNN_K,
        metric=MNN_METRIC,
        filter_quantile=MNN_FILTER_QUANTILE,
    )

    adata_0_latent.obsm["loc_aligned"] = loc0_registered
    adata_1_latent.obsm["loc_aligned"] = loc1.copy()

    log("Saving outputs")

    adata_full_to_write = sanitize_obs_for_h5ad(adata_full)
    adata_0_to_write = sanitize_obs_for_h5ad(adata_0_latent)
    adata_1_to_write = sanitize_obs_for_h5ad(adata_1_latent)

    adata_full_to_write.write(outdir / "adata_inspire.h5ad")
    basis_df.to_csv(outdir / "basis_df_inspire.csv")

    adata_0_to_write.write(outdir / f"{TECH0_NAME}_aligned_to_{TECH1_NAME}.h5ad")
    adata_1_to_write.write(outdir / f"{TECH1_NAME}_reference.h5ad")

    make_overlay_plot(
        loc0_registered,
        loc1,
        plots_dir / f"{TECH0_NAME}_to_{TECH1_NAME}_overlay.png",
        f"{TECH0_NAME} -> {TECH1_NAME}",
    )

    summary_df = pd.DataFrame([{
        "tech0": TECH0_NAME,
        "tech1": TECH1_NAME,
        "n_obs_tech0_after_preprocess": adata_0_latent.n_obs,
        "n_obs_tech1_after_preprocess": adata_1_latent.n_obs,
        "rad_cutoff_tech0": rad0,
        "rad_cutoff_tech1": rad1,
        "n_spatial_factors": N_SPATIAL_FACTORS,
        "n_training_steps": N_TRAINING_STEPS,
        "batch_size": BATCH_SIZE,
        "mnn_k": MNN_K,
        "mnn_metric": MNN_METRIC,
        "mnn_filter_quantile": MNN_FILTER_QUANTILE,
    }])
    summary_df.to_csv(outdir / "alignment_summary.csv", index=False)

    log("Done")

if __name__ == "__main__":
    main()
