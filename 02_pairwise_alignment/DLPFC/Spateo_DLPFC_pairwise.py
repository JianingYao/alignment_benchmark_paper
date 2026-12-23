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
base_proc = project_root / "processed-data/dlpfc/Final_processed_data"
base_plot = project_root / "plots/DLPFC_pairwise"
base_results = project_root / "results/DLPFC_pairwise"
annotation_plot = base_plot / "DLPFC_annotation"
annotation_plot.mkdir(parents=True, exist_ok=True)
for kind in ("rigid", "nonrigid"):
    (base_plot / f"Spateo_{kind}").mkdir(parents=True, exist_ok=True)
    (base_results / f"Spateo_{kind}" / "logs").mkdir(parents=True, exist_ok=True)

from spateo.alignment.methods.morpho_class import Morpho_pairwise
pairwise_defaults = inspect.signature(Morpho_pairwise).parameters
align_defaults = inspect.signature(st.align.morpho_align).parameters
run_parameters = {
    **{name: pairwise_defaults[name].default for name in ("beta", "lambdaVF", "K")},
    **{name: align_defaults[name].default for name in ("max_iter", "mode")},
    "rep_layer": "X_pca", "rep_field": "obsm", "dissimilarity": "cos",
    "group_pca_use_hvg": True, "device": device, "seed": seed,
}
software_versions = {
    name: md.version(name)
    for name in ("spateo-release", "scanpy", "anndata", "numpy", "torch")
}

spatial_key = "spatial"
cluster_key = "annotation"
key_added = "align_spatial"

donors = {
    "Br5292": ["151507", "151508", "151509", "151510"],
    "Br5595": ["151669", "151670", "151671", "151672"],
    "Br8100": ["151673", "151674", "151675", "151676"],
}

slices = {}
for donor, sample_ids in donors.items():
    for sid in sample_ids:
        if sid in slices:
            continue
        path = os.path.join(base_proc, f"{sid}_preprocessed.h5ad")
        print(f"Loading {sid} from {path}")
        slices[sid] = st.read(path)

all_y = np.concatenate([s.obsm[spatial_key][:, 1] for s in slices.values()])
y_min = all_y.min()
y_max = all_y.max()

for sid, s in slices.items():
    coords = s.obsm[spatial_key].copy()
    coords[:, 1] = y_max - (coords[:, 1] - y_min)
    s.obsm[spatial_key] = coords

for donor, sample_ids in donors.items():
    print(f"\n=== Donor {donor} ===")
    for sid1, sid2 in itertools.combinations(sample_ids, 2):
        print(f"\n--- Aligning pair {sid1} - {sid2} ---")

        pair_tag = f"{sid1}-{sid2}"
        started_at = datetime.now(timezone.utc).isoformat()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        slice1 = slices[sid1].copy()
        slice2 = slices[sid2].copy()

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
                f"{sid1}-{sid2}.png",
            ),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        st.align.group_pca([slice1, slice2], pca_key="X_pca", random_state=seed)

        aligned_slices, _ = st.align.morpho_align(
            models=[slice1, slice2],
            rep_layer='X_pca',
            rep_field='obsm',
            dissimilarity='cos',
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
                "pair": [sid1, sid2], "donor": donor, "transformation": kind,
                "reference_section": sid1, "moving_section": sid2,
                "started_at_utc": started_at,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "software_versions": software_versions, "parameters": run_parameters,
                "inputs": [str(base_proc / f"{sid}_preprocessed.h5ad") for sid in (sid1, sid2)],
                "output": str(output_path), "coordinate_key": key_added,
            }
            with (log_dir / f"{tag}.json").open("w") as handle:
                json.dump(log, handle, indent=2)
            print(f"Saved aligned pair to {output_path}")
