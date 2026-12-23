#!/usr/bin/env python3

# conda activate /dcs04/hicks/data/multi-sample-alignment-benchmark/envs/Spateo/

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
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Running on:", device)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc
import anndata as ad
import numpy as np
import random
import argparse
import json
import inspect
from datetime import datetime
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--plot-only", action="store_true", help="Plot existing aligned AnnData without rerunning alignment.")
args = parser.parse_args()

seed = 0
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

project_root = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
adata_path = project_root / "raw-data/SPACEL_data/data/merfish_mouse_brain/merfish_mouse_brain.h5ad"
result_dir = project_root / "results/mouse_cortex_3D/Spateo_rigid"
plot_dir = project_root / "plots/mouse_cortex_3D/Spateo_rigid"
original_plot_dir = project_root / "plots/mouse_cortex_3D/mouse_cortex_annotation"
log_dir = result_dir / "logs"
for directory in (result_dir, plot_dir, original_plot_dir, log_dir):
    directory.mkdir(parents=True, exist_ok=True)

spatial_key = "spatial"
key_added = "align_spatial"
partial_robust_level = 30
z_spacing = 20

from spateo.alignment.methods.morpho_class import Morpho_pairwise
pair_defaults = inspect.signature(Morpho_pairwise).parameters
align_defaults = inspect.signature(st.align.morpho_align_transformation).parameters
parameters = {
    **{name: pair_defaults[name].default for name in ("beta", "lambdaVF", "K", "SVI_mode", "normalize_g")},
    **{name: align_defaults[name].default for name in ("max_iter", "rep_layer", "rep_field", "dissimilarity", "dtype")},
    "partial_robust_level": partial_robust_level,
    "seed": seed, "device": device, "log1p": False,
    "normalize_total": False, "pca": False, "z_spacing": z_spacing,
}
run_log = {
    "started_at": datetime.now().astimezone().isoformat(),
    "status": "running", "input": str(adata_path), "parameters": parameters,
    "software_versions": {name: md.version(name) for name in
                          ("spateo-release", "scanpy", "anndata", "numpy", "torch", "pyvista")},
    "cuda_version": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
log_path = log_dir / "Spateo_rigid_mouse_motor_cortex_run.json"
if args.plot_only:
    run_log = json.loads(log_path.read_text())
    adata_output = result_dir / "aligned_mouse_motor_cortex_Spateo_rigid.h5ad"
    aligned_adata = ad.read_h5ad(adata_output)
    slice_order = run_log["slice_order"]
    aligned_slices = [aligned_adata[aligned_adata.obs["slice_id"] == sid].copy()
                      for sid in slice_order]
    run_log["plotting_started_at"] = datetime.now().astimezone().isoformat()
else:
    log_path.write_text(json.dumps(run_log, indent=2))

    adata = ad.read_h5ad(adata_path)
    adata.obsm[spatial_key] = np.asarray(adata.obsm[spatial_key])

    def slice_num(s):
        return int(re.search(r"slice(\d+)$", str(s)).group(1))

    slice_order = sorted(adata.obs["slice_id"].unique(), key=slice_num)
    category_order = adata.obs["slice_id"].cat.categories.tolist()
    if slice_order != category_order:
        raise ValueError(
            f"Slice order mismatch: numeric={slice_order}; categories={category_order}"
        )
    print(f"PASS: numeric and category slice orders match ({len(slice_order)} slices).")
    slice_to_z = {s: i for i, s in enumerate(slice_order)}
    adata.obs["z_height"] = adata.obs["slice_id"].map(slice_to_z).astype("int64")
    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_order]
    run_log.update(slice_order=[str(s) for s in slice_order], n_cells=adata.n_obs, n_genes=adata.n_vars)
    log_path.write_text(json.dumps(run_log, indent=2))

    transformation = st.align.morpho_align_transformation(
        models=slices, spatial_key=spatial_key, key_added=key_added,
        device=device, verbose=True, partial_robust_level=partial_robust_level,
    )
    aligned_slices = st.align.morpho_align_apply_transformation(
        models=slices, spatial_key=spatial_key, key_added=key_added,
        transformation=transformation,
    )

    aligned_adata = ad.concat(aligned_slices, join="inner", uns_merge="same")
    z = aligned_adata.obs["z_height"].to_numpy() * z_spacing
    aligned_adata.obsm["spatial_3D_original"] = np.column_stack((aligned_adata.obsm[spatial_key], z))
    aligned_adata.obsm["spatial_3D"] = np.column_stack((aligned_adata.obsm[key_added], z))
    adata_output = result_dir / "aligned_mouse_motor_cortex_Spateo_rigid.h5ad"
    aligned_adata.write_h5ad(adata_output)
    run_log["anndata_output"] = str(adata_output)
    log_path.write_text(json.dumps(run_log, indent=2))

plot_outputs = []
for label in ("spatial_domain", "subclass"):
    for state, coord_key, coord_3d, directory in (
        ("original", spatial_key, "spatial_3D_original", original_plot_dir),
        ("Spateo_rigid_aligned", key_added, "spatial_3D", plot_dir),
    ):
        stem = f"mouse_motor_cortex_{state}_{label}"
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
