# conda activate /dcs04/hicks/data/multi-sample-alignment-benchmark/envs/Spateo

import os
import itertools
import inspect
import json
import random
from datetime import datetime, timezone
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
print("Running this notebook on: ", device)

import matplotlib.pyplot as plt
import anndata as ad
import numpy as np
from pathlib import Path

seed = 0

project_root = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
base_proc = project_root / "processed-data/mouse_hypothalamic_preoptic_merfish/only_log_transformed"
base_plot = project_root / "plots/mouse_merfish_pairwise"
base_results = project_root / "results/mouse_merfish_pairwise"
annotation_plot = base_plot / "mouse_merfish_annotation"
annotation_plot.mkdir(parents=True, exist_ok=True)
for kind in ("rigid", "nonrigid"):
    (base_plot / f"Spateo_{kind}").mkdir(parents=True, exist_ok=True)
    (base_results / f"Spateo_{kind}" / "logs").mkdir(parents=True, exist_ok=True)

from spateo.alignment.methods.morpho_class import Morpho_pairwise
pairwise_defaults = inspect.signature(Morpho_pairwise).parameters
align_defaults = inspect.signature(st.align.morpho_align).parameters
run_parameters = {
    **{name: pairwise_defaults[name].default for name in ("beta", "lambdaVF", "K", "SVI_mode")},
    **{name: align_defaults[name].default for name in ("max_iter", "mode")},
    **{name: align_defaults[name].default for name in ("rep_layer", "rep_field", "dissimilarity")},
    "group_pca_enabled": False, "group_pca_use_hvg": False,
    "device": device, "seed": seed,
}
software_versions = {
    name: md.version(name)
    for name in ("spateo-release", "scanpy", "anndata", "numpy", "torch")
}

spatial_key = "spatial"
cluster_key = "Cell_class"
key_added = "align_spatial"

slices_by_mouse = {}

for fpath in sorted(base_proc.glob("mouse_*_qc_filtered.h5ad")):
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

    if "coord_x" in adata.obs.columns and "coord_y" in adata.obs.columns:
        adata.obsm[spatial_key] = adata.obs[["coord_x", "coord_y"]].to_numpy()
    else:
        raise KeyError(
            f"{fpath} does not contain 'coord_x' and 'coord_y' in .obs"
        )

    slices_by_mouse.setdefault(mouse_id, []).append((slice_name, adata))

if not slices_by_mouse:
    raise FileNotFoundError(f"No mouse_*_qc_filtered.h5ad inputs in {base_proc}")

for mouse_key, slice_list in slices_by_mouse.items():
    print(f"\n=== Processing {mouse_key} with {len(slice_list)} slices ===")
    for (sid1, adata1), (sid2, adata2) in itertools.combinations(slice_list, 2):
        pair_tag = f"{sid1}_{sid2}"
        expected_outputs = [
            annotation_plot / f"{pair_tag}.png",
            annotation_plot / f"{pair_tag}_original.png",
        ]
        for kind in ("rigid", "nonrigid"):
            tag = f"{pair_tag}_Spateo_{kind}"
            expected_outputs.extend([
                base_results / f"Spateo_{kind}" / f"aligned_{tag}.h5ad",
                base_results / f"Spateo_{kind}" / "logs" / f"{tag}.json",
                base_plot / f"Spateo_{kind}" / f"{tag}.png",
                base_plot / f"Spateo_{kind}" / f"{tag}_annotation.png",
            ])
        if all(path.is_file() and path.stat().st_size > 0 for path in expected_outputs):
            print(f"Skipping completed pair {pair_tag}")
            continue

        print(f"\n--- Aligning pair {sid1} - {sid2} ---")
        started_at = datetime.now(timezone.utc).isoformat()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        slice1 = adata1.copy()
        slice2 = adata2.copy()

        st.pl.slices_2d(
            slices=[slice1, slice2],
            label_key=cluster_key,
            spatial_key=spatial_key,
            height=4,
            center_coordinate=True,
            show_legend=True,
            legend_kwargs={
                "loc": "upper center",
                "bbox_to_anchor": (0.5, 0),
                "ncol": 5,
                "borderaxespad": -4,
                "frameon": False,
            },
        )
        fig = plt.gcf()
        for ax, sid in zip(fig.axes, (sid1, sid2)):
            ax.set_title(f"{pair_tag}: section {sid}")
        fig.savefig(
            os.path.join(
                annotation_plot,
                f"{pair_tag}.png",
            ),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        aligned_slices, _ = st.align.morpho_align(
            models=[slice1, slice2],
            spatial_key=spatial_key,
            key_added=key_added,
            device=device,
            verbose=False,
        )

        st.pl.overlay_slices_2d(
            slices=[slice1, slice2], spatial_key=spatial_key,
            height=5, overlay_type="backward",
            slices_key=False, title=f"{pair_tag}: original",
        )
        fig = plt.gcf()
        fig.savefig(annotation_plot / f"{pair_tag}_original.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        for kind in ("rigid", "nonrigid"):
            plot_dir = base_plot / f"Spateo_{kind}"
            result_dir = base_results / f"Spateo_{kind}"
            log_dir = result_dir / "logs"
            tag = f"{pair_tag}_Spateo_{kind}"
            for label in (None, cluster_key):
                st.pl.overlay_slices_2d(
                    slices=aligned_slices, spatial_key=f"{key_added}_{kind}",
                    label_key=label, height=5, overlay_type="backward",
                    slices_key=False, title=f"{pair_tag}: {kind}",
                )
                fig = plt.gcf()
                suffix = "_annotation" if label else ""
                fig.savefig(plot_dir / f"{tag}{suffix}.png", dpi=300, bbox_inches="tight")
                plt.close(fig)

            export_slices = []
            for aligned in aligned_slices:
                exported = aligned.copy()
                exported.obsm[key_added] = exported.obsm[f"{key_added}_{kind}"].copy()
                for other in ("rigid", "nonrigid"):
                    del exported.obsm[f"{key_added}_{other}"]
                export_slices.append(exported)

            aligned_all = ad.concat(
                export_slices, label="slice_name", keys=[sid1, sid2], join="inner",
                index_unique="-",
            )
            output_path = result_dir / f"aligned_{tag}.h5ad"
            aligned_all.write_h5ad(output_path)
            log = {
                "pair": [sid1, sid2], "mouse": mouse_key, "transformation": kind,
                "reference_section": sid1, "moving_section": sid2,
                "started_at_utc": started_at,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "software_versions": software_versions, "parameters": run_parameters,
                "inputs": [str(base_proc / f"{sid}_qc_filtered.h5ad") for sid in (sid1, sid2)],
                "output": str(output_path), "coordinate_key": key_added,
            }
            with (log_dir / f"{tag}.json").open("w") as handle:
                json.dump(log, handle, indent=2)
            print(f"Saved aligned pair to {output_path}")
