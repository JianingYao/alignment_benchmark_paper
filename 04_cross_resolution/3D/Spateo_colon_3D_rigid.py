#!/usr/bin/env python3
"""Rigid Spateo reconstruction of P2 colon: Visium HD -> Visium -> Xenium.

Fit on joint PCA of log-normalized shared genes; save shared-gene counts
and aligned coordinates for all input observations. Z is display-only.
"""
import argparse
import importlib.metadata as md
import inspect
import json
import os
import random
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("PYVISTA_EGL", "true")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
INPUTS = {
    "Visium_HD": ROOT / "processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "Visium": ROOT / "processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "Xenium": ROOT / "processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
}
ORDER = list(INPUTS)
COLORS = dict(zip(ORDER, ["#4C78A8", "#F58518", "#54A24B"]))
RESULT_DIR = ROOT / "results/colon/3D/Spateo_rigid"
PLOT_DIR = ROOT / "plots/colon/3D/Spateo_rigid"
ORIGINAL_PLOT_DIR = ROOT / "plots/colon/3D/colon_annotation"
ADATA_PATH = RESULT_DIR / "aligned_colon_P2_Spateo_rigid.h5ad"
LOG_PATH = RESULT_DIR / "logs/Spateo_rigid_colon_P2_run.json"
SEED = 0
Z_SPACING = 20
ALIGN_KWARGS = dict(
    spatial_key="spatial", key_added="align_spatial",
    rep_layer="X_pca", rep_field="obsm", dissimilarity="cos",
    max_iter=200, partial_robust_level=30,
)


def prepare_slices():
    gene_sets = []
    for path in INPUTS.values():
        a = ad.read_h5ad(path, backed="r")
        try:
            if not a.var_names.is_unique:
                raise ValueError(f"Duplicate gene names in {path}")
            gene_sets.append(set(a.var_names))
        finally:
            a.file.close()
    genes = sorted(set.intersection(*gene_sets))
    if len(genes) < 2:
        raise ValueError("Fewer than two genes shared by all three inputs.")

    slices = []
    for index, (technology, path) in enumerate(INPUTS.items()):
        full = ad.read_h5ad(path)
        if not full.obs_names.is_unique:
            raise ValueError(f"Duplicate observation IDs in {path}")
        a = full[:, genes].copy()
        a.layers["counts"] = a.X.copy()
        a.obs["lib_size_before_intersection"] = np.asarray(full.X.sum(axis=1)).ravel()
        sc.pp.normalize_total(full, target_sum=1e4)
        sc.pp.log1p(full)
        a.X = full[:, genes].X.copy()
        del full
        a.obs["original_obs_id"] = a.obs_names.astype(str)
        a.obs_names = a.obs_names.astype(str) + f"__{technology}"
        a.obs["slice_id"] = pd.Categorical([technology] * a.n_obs, categories=ORDER, ordered=True)
        a.obs["technology"] = a.obs["slice_id"].copy()
        a.obs["z_height"] = index
        a.obsm["spatial"] = np.asarray(a.obsm["spatial"], dtype=float)
        if a.obsm["spatial"].shape != (a.n_obs, 2) or not np.isfinite(a.obsm["spatial"]).all():
            raise ValueError(f"Invalid XY coordinates in {path}")
        a.uns.clear()
        slices.append(a)
        print(f"{technology}: {a.n_obs:,} observations, {len(genes)} shared genes", flush=True)
    return slices, genes


def plot_results(adata, st):
    import pyvista as pv
    try:
        pv.start_xvfb()
    except Exception:
        pass
    outputs = []
    for state, key, key3d, directory in [
        ("original", "spatial", "spatial_3D_original", ORIGINAL_PLOT_DIR),
        ("Spateo_rigid_aligned", "align_spatial", "spatial_3D", PLOT_DIR),
    ]:
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"colon_P2_{state}"
        xy = np.asarray(adata.obsm[key])
        labels = adata.obs["slice_id"].astype(str).to_numpy()
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, pair in zip(axes, zip(ORDER[:-1], ORDER[1:])):
            for technology in pair:
                points = xy[labels == technology]
                ax.scatter(*points.T, s=0.2, alpha=0.45, linewidths=0,
                           color=COLORS[technology], label=technology)
            ax.set_title(f"{state}: {pair[0]} – {pair[1]}")
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_xlabel("x (pixels)")
            ax.set_ylabel("y (pixels)")
            ax.legend(markerscale=10)
        fig.tight_layout()
        path = directory / f"{stem}_consecutive_overlay.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        outputs.append(str(path))

        plot_adata = ad.AnnData(obs=adata.obs[["technology"]].copy())
        plot_adata.obsm[key3d] = adata.obsm[key3d]
        pc, _ = st.tdr.construct_pc(
            adata=plot_adata, spatial_key=key3d, groupby="technology",
            key_added="Technology", colormap=COLORS,
        )
        png, html = directory / f"{stem}_3D.png", directory / f"{stem}_3D.html"
        st.pl.three_d_plot(
            model=pc, key="Technology", model_style="points", model_size=3,
            show_axes=True, jupyter=False, off_screen=True, cpo="iso",
            window_size=(1200, 1200), filename=str(png), plotter_filename=str(html),
        )
        pv.close_all()
        outputs.extend([str(png), str(html)])
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Plot saved AnnData without rerunning alignment.")
    args = parser.parse_args()
    import spateo as st
    import torch
    from spateo.alignment.methods.morpho_class import Morpho_pairwise
    st.__version__ = md.version("spateo-release")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}; slice order: {ORDER}", flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        run_log = json.loads(LOG_PATH.read_text())
        aligned = ad.read_h5ad(ADATA_PATH)
    else:
        defaults = inspect.signature(Morpho_pairwise).parameters
        run_log = {
            "started_at": datetime.now().astimezone().isoformat(), "status": "running",
            "inputs": {k: str(v) for k, v in INPUTS.items()}, "slice_order": ORDER,
            "parameters": {**ALIGN_KWARGS, **{k: defaults[k].default for k in
                ("beta", "lambdaVF", "K", "SVI_mode", "normalize_g", "normalize_c",
                 "separate_scale", "sparse_calculation_mode", "use_chunk", "dtype")},
                "seed": SEED, "device": device, "normalize_total": 1e4, "log1p": True,
                "normalization_basis": "all input genes before intersection",
                "group_pca_use_hvg": True, "z_spacing_display_only": Z_SPACING},
            "software_versions": {k: md.version(k) for k in
                ("spateo-release", "scanpy", "anndata", "numpy", "torch", "pyvista")},
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        LOG_PATH.write_text(json.dumps(run_log, indent=2))
        slices, genes = prepare_slices()
        st.align.group_pca(slices, batch_key="pca_batch", pca_key="X_pca")
        run_log.update(common_genes=genes, n_common_genes=len(genes),
                       n_observations={k: a.n_obs for k, a in zip(ORDER, slices)},
                       n_pcs=slices[0].obsm["X_pca"].shape[1])
        LOG_PATH.write_text(json.dumps(run_log, indent=2))
        transformation = st.align.morpho_align_transformation(
            models=slices, device=device, verbose=True, **ALIGN_KWARGS,
        )
        aligned_slices = st.align.morpho_align_apply_transformation(
            models=slices, spatial_key="spatial", key_added="align_spatial",
            transformation=transformation,
        )
        for a in aligned_slices:
            a.layers["lognorm"] = a.X.copy()
            a.X = a.layers.pop("counts")
        aligned = ad.concat(aligned_slices, join="inner", merge="same")
        z = aligned.obs["z_height"].to_numpy() * Z_SPACING
        aligned.obsm["spatial_3D_original"] = np.column_stack([aligned.obsm["spatial"], z])
        aligned.obsm["spatial_3D"] = np.column_stack([aligned.obsm["align_spatial"], z])
        aligned.write_h5ad(ADATA_PATH)
        run_log.update(anndata_output=str(ADATA_PATH), output_X="shared-gene counts",
                       transformations=[{k: np.asarray(v).tolist() for k, v in t.items()}
                                        for t in transformation],
                       alignment_finished_at=datetime.now().astimezone().isoformat())
        LOG_PATH.write_text(json.dumps(run_log, indent=2))
    run_log["plots"] = plot_results(aligned, st)
    run_log.update(status="completed", finished_at=datetime.now().astimezone().isoformat())
    LOG_PATH.write_text(json.dumps(run_log, indent=2))
    print(f"Saved AnnData: {ADATA_PATH}\nSaved log: {LOG_PATH}")

if __name__ == "__main__":
    main()
