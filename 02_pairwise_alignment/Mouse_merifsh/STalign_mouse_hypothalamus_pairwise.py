# conda activate /dcs04/hicks/data/multi-sample-alignment-benchmark/envs/STalign

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import plotly
import requests
from STalign import STalign
import anndata as ad
import os
from pathlib import Path
import itertools

project_root = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")

data_dir = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/"
    "mouse_hypothalamic_preoptic_merfish"
)

plots_dir = project_root / "plots/mouse_merfish_pairwise/STalign"
results_dir = project_root / "results/mouse_merfish_pairwise/STalign"

plots_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

cluster_key = "Cell_class"
aligned_key = "STalign_spatial"

slices_by_mouse = {}

for fpath in sorted(data_dir.glob("mouse_*_qc_filtered.h5ad")):
    stem = fpath.stem
    base = stem.replace("_qc_filtered", "")
    parts = base.split("_")

    if len(parts) < 3:
        print(f"Skipping unexpected file name pattern: {fpath}")
        continue

    mouse_id = f"{parts[0]}_{parts[1]}"
    slice_name = base

    print(f"Loading slice: {slice_name} from {fpath}")
    adata = ad.read_h5ad(fpath)

    slices_by_mouse.setdefault(mouse_id, []).append((slice_name, adata))

if torch.cuda.is_available():
    device = "cuda:0"
else:
    device = "cpu"

params = {
    "niter": 10000,
    "device": device,
    "epV": 50,
}

for mouse_key, slice_list in slices_by_mouse.items():
    if len(slice_list) < 2:
        print(f"Mouse {mouse_key} has <2 slices, skipping.")
        continue

    print(f"\n=== Processing {mouse_key} with {len(slice_list)} slices ===")

    for (i, (sid1, adata1)), (j, (sid2, adata2)) in itertools.combinations(
        list(enumerate(slice_list)), 2
    ):
        print(f"\n--- Aligning pair: {sid1} vs {sid2} ---")

        slice1 = adata1.copy()
        slice2 = adata2.copy()

        xI = slice1.obs["coord_x"].to_numpy().astype(float)
        yI = slice1.obs["coord_y"].to_numpy().astype(float)

        xJ = slice2.obs["coord_x"].to_numpy().astype(float)
        yJ = slice2.obs["coord_y"].to_numpy().astype(float)

        xI = xI - xI.min() + xJ.min()
        yI = yI - yI.min() + yJ.min()

        fig, ax = plt.subplots()
        ax.scatter(xI, yI, s=1, alpha=0.1,
                   label="source with initial affine transformation")
        ax.scatter(xJ, yJ, s=1, alpha=0.1, label="target")
        ax.legend(markerscale=10)

        fig.savefig(
            plots_dir / f"{sid1}_{sid2}_affine.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        XI, YI, I, fig = STalign.rasterize(xI, yI, dx=30, blur=1.5)
        XJ, YJ, J, fig = STalign.rasterize(xJ, yJ, dx=30, blur=1.5)

        extentI = STalign.extent_from_x((YI, XI))
        extentJ = STalign.extent_from_x((YJ, XJ))

        fig, ax = plt.subplots(1, 2)
        ax[0].imshow(I[0], extent=extentI)
        ax[1].imshow(J[0], extent=extentJ)
        ax[0].invert_yaxis()
        ax[1].invert_yaxis()

        fig.savefig(
            plots_dir / f"{sid1}_{sid2}_raster.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        out = STalign.LDDMM([YI, XI], I, [YJ, XJ], J, **params)

        A = out["A"]
        v = out["v"]
        xv = out["xv"]

        if torch.cuda.is_available():
            torch.set_default_device("cuda:0")
        else:
            torch.set_default_device("cpu")

        phii = STalign.build_transform(xv, v, A, XJ=[YJ, XJ], direction="b")
        phiI = STalign.transform_image_source_to_target(
            xv, v, A, [YI, XI], I, [YJ, XJ]
        )
        phi = STalign.build_transform(xv, v, A, XJ=[YI, XI], direction="f")
        phiiJ = STalign.transform_image_target_to_source(
            xv, v, A, [YJ, XJ], J, [YI, XI]
        )

        tpointsI = STalign.transform_points_source_to_target(
            xv, v, A, np.stack([yI, xI], 1)
        )

        if tpointsI.is_cuda:
            tpointsI = tpointsI.cpu()

        xI_LDDMM = tpointsI[:, 1]
        yI_LDDMM = tpointsI[:, 0]

        fig, ax = plt.subplots()
        ax.scatter(
            xI_LDDMM,
            yI_LDDMM,
            s=1,
            alpha=0.1,
            label="source aligned",
        )
        ax.scatter(xJ, yJ, s=1, alpha=0.1, label="target")
        ax.legend(markerscale=10)

        fig.savefig(
            plots_dir / f"{sid1}_{sid2}_aligned.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        slice1.obsm[aligned_key] = np.column_stack([xI_LDDMM, yI_LDDMM])
        slice2.obsm[aligned_key] = slice2.obs[["coord_x", "coord_y"]].to_numpy()

        aligned_all = ad.concat(
            [slice1, slice2],
            label="slice_name",
            keys=[sid1, sid2],
            join="inner",
        )

        out_h5ad = results_dir / f"aligned_{sid1}_{sid2}.h5ad"
        aligned_all.write_h5ad(out_h5ad)
        print(f"Saved aligned pair to {out_h5ad}")
