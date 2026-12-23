#!/usr/bin/env python3
"""Merged simulation notebooks; rigid reconstruction, all filtered genes, no PCA.

Bin datasets retain sparse/chunk settings; cell/spot datasets retain defaults.
"""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Spateo rigid 3D reconstruction within one simulation AnnData.")
parser.add_argument("--dataset", required=True, choices=[f"{kind}_{axis}" for kind in
                    ("bins", "cell_obs_sectioned", "spots") for axis in "XYZ"])
parser.add_argument("--input-dir", type=Path, default=Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"),
    help="Simulation input directory, shared with Jan scripts.")
parser.add_argument("--plot-only", action="store_true", help="Plot saved AnnData without rerunning alignment.")
args = parser.parse_args()
dataset = args.dataset
axis = dataset.rsplit("_", 1)[1]
axis_index = {"X": 0, "Y": 1, "Z": 2}[axis]
chunk_options = dict(sparse_calculation_mode=True, use_chunk=True, chunk_capacity=2) if dataset.startswith("bins_") else {}


def main():
    import os
    os.environ["PYVISTA_OFF_SCREEN"] = "true"
    os.environ.setdefault("PYVISTA_EGL", "true")

    import pyvista as pv
    try:
        pv.start_xvfb()
    except Exception:
        pass

    import warnings
    from numba.core.errors import NumbaWarning
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")
    warnings.filterwarnings("ignore", category=NumbaWarning)

    import importlib.metadata as md
    import spateo as st
    try:
        st.__version__ = md.version("spateo-release")
    except md.PackageNotFoundError:
        pass

    print("Spateo version:", st.__version__)

    import torch
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0') if torch.cuda.is_available() else 'cpu'
    print("Running on:", device)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scanpy as sc
    import anndata as ad
    import numpy as np
    import random
    import json
    import inspect
    from datetime import datetime

    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    project_root = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
    adata_path = args.input_dir / f"{dataset}.h5ad"
    result_dir = project_root / "results/sim_analysis/3D/Spateo_rigid"
    plot_dir = project_root / "plots/sim_analysis/3D/Spateo_rigid"
    original_plot_dir = project_root / "plots/sim_analysis/3D/simulation_annotation"
    log_dir = result_dir / "logs"
    for directory in (result_dir, plot_dir, original_plot_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    spatial_key = "spatial"
    key_added = "align_spatial"
    partial_robust_level = 30

    from spateo.alignment.methods.morpho_class import Morpho_pairwise
    pair_defaults = inspect.signature(Morpho_pairwise).parameters
    align_defaults = inspect.signature(st.align.morpho_align_transformation).parameters
    parameters = {
        **{name: pair_defaults[name].default for name in ("beta", "lambdaVF", "K", "SVI_mode", "normalize_g")},
        **{name: align_defaults[name].default for name in ("max_iter", "rep_layer", "rep_field", "dissimilarity", "dtype")},
        "partial_robust_level": partial_robust_level,
        "seed": seed, "device": device, "log1p": True,
        "normalize_total": True, "target_sum": None, "pca": False,
        "filter_cells_min_genes": 10, "filter_genes_min_cells": 3,
        "depth_axis": axis, "depth_source": f"spatial_3d_true[:, {axis_index}]",
        **{name: pair_defaults[name].default for name in ("sparse_calculation_mode", "use_chunk", "chunk_capacity")},
        **chunk_options,
    }
    run_log = {
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "running", "input": str(adata_path), "parameters": parameters,
        "software_versions": {name: md.version(name) for name in
                              ("spateo-release", "scanpy", "anndata", "numpy", "torch", "pyvista")},
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    log_path = log_dir / f"Spateo_rigid_{dataset}_run.json"
    if args.plot_only:
        run_log = json.loads(log_path.read_text())
        adata_output = result_dir / f"aligned_{dataset}_Spateo_rigid.h5ad"
        aligned_adata = ad.read_h5ad(adata_output)
        slice_order = run_log["slice_order"]
        run_log["plotting_started_at"] = datetime.now().astimezone().isoformat()
    else:
        log_path.write_text(json.dumps(run_log, indent=2))

        adata = ad.read_h5ad(adata_path)
        sc.pp.filter_cells(adata, min_genes=10)
        sc.pp.filter_genes(adata, min_cells=3)
        adata.layers["counts"] = adata.X.copy()
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        adata.obsm[spatial_key] = np.asarray(adata.obsm[spatial_key])
        slice_order = sorted(adata.obs["slice_id"].unique(), key=lambda value: float(value))
        slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_order]
        run_log.update(slice_order=[s.item() if hasattr(s, "item") else s for s in slice_order],
                       n_cells=adata.n_obs, n_genes=adata.n_vars, dataset=dataset)
        log_path.write_text(json.dumps(run_log, indent=2))

        transformation = st.align.morpho_align_transformation(
            models=slices, spatial_key=spatial_key, key_added=key_added,
            device=device, verbose=True, partial_robust_level=partial_robust_level, **chunk_options,
        )
        aligned_slices = st.align.morpho_align_apply_transformation(
            models=slices, spatial_key=spatial_key, key_added=key_added,
            transformation=transformation,
        )

        aligned_adata = ad.concat(aligned_slices, join="inner", uns_merge="same")
        adata_output = result_dir / f"aligned_{dataset}_Spateo_rigid.h5ad"
        aligned_adata.write_h5ad(adata_output)
        run_log["anndata_output"] = str(adata_output)
        log_path.write_text(json.dumps(run_log, indent=2))

    truth = np.asarray(aligned_adata.obsm["spatial_3d_true"])
    z = truth[:, axis_index]
    plane_axes = [i for i in range(3) if i != axis_index]
    aligned_adata.obsm["spatial_truth"] = truth[:, plane_axes]
    aligned_adata.obsm["spatial_3D_original"] = np.column_stack((aligned_adata.obsm[spatial_key], z))
    aligned_adata.obsm["spatial_3D_truth"] = np.column_stack((aligned_adata.obsm["spatial_truth"], z))
    aligned_adata.obsm["spatial_3D"] = np.column_stack((aligned_adata.obsm[key_added], z))
    aligned_slices = [aligned_adata[aligned_adata.obs["slice_id"] == sid].copy()
                      for sid in slice_order]
    plot_outputs = []
    for label in ("domain_true", "cell_type_true"):
        for state, coord_key, coord_3d, directory in (
            ("original_unaligned", spatial_key, "spatial_3D_original", original_plot_dir),
            ("ground_truth", "spatial_truth", "spatial_3D_truth", original_plot_dir),
            ("Spateo_rigid_aligned", key_added, "spatial_3D", plot_dir),
        ):
            stem = f"{dataset}_{state}_{label}"
            fig, _ = st.pl.slices_2d(
                slices=aligned_slices, spatial_key=coord_key, label_key=label,
                show_legend=True, point_size=0.05, center_coordinate=False,
                save_show_or_return="return",
            )
            path = directory / f"{stem}_slices.png"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            plot_outputs.append(str(path))
            fig, _ = st.pl.overlay_slices_2d(
                slices=aligned_slices, spatial_key=coord_key, label_key=label,
                height=2, overlay_type="backward", save_show_or_return="return",
            )
            fig = fig.figure
            path = directory / f"{stem}_overlay.png"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            plot_outputs.append(str(path))
            plot_adata = ad.AnnData(obs=aligned_adata.obs[[label]].copy())
            plot_adata.obs[label] = plot_adata.obs[label].astype("string").fillna("NA").astype("category")
            plot_adata.obsm[coord_3d] = aligned_adata.obsm[coord_3d]
            pc, _ = st.tdr.construct_pc(
                adata=plot_adata, spatial_key=coord_3d, groupby=label, key_added="Annotation",
            )
            png_path = directory / f"{stem}_3D.png"
            html_path = directory / f"{stem}_3D.html"
            st.pl.three_d_plot(
                model=pc, key="Annotation", model_style="points", model_size=3,
                show_axes=True, jupyter=False, off_screen=True, cpo="iso",
                window_size=(1200, 1200), show_outline=True,
                outline_kwargs={"show_labels": False, "outline_width": 3},
                filename=str(png_path), plotter_filename=str(html_path),
            )
            plot_outputs.extend([str(png_path), str(html_path)])
            pv.close_all()

    run_log.update(status="completed", finished_at=datetime.now().astimezone().isoformat(),
                   plots=plot_outputs, camera_position="iso")
    log_path.write_text(json.dumps(run_log, indent=2))
    print(f"Saved AnnData: {adata_output}")
    print(f"Saved run log: {log_path}")

if __name__ == "__main__":
    main()
