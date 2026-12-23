#!/usr/bin/env python3
"""Independent Spateo pairwise alignments with rigid-only outputs for P2 colon."""
import importlib.metadata as md
import inspect
import itertools
import json
import os
import random
from datetime import datetime
from pathlib import Path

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
RESULT_BASE = ROOT / "results/colon/pairwise"
PLOT_BASE = ROOT / "plots/colon/pairwise"
COLORS = dict(zip(INPUTS, ["#4C78A8", "#F58518", "#54A24B"]))
SEED = 0
ALIGN_KWARGS = dict(
    spatial_key="spatial", key_added="align_spatial",
    rep_layer="X_pca", rep_field="obsm", dissimilarity="cos",
    max_iter=200, partial_robust_level=30,
)


def common_genes(pair):
    gene_sets = []
    for technology in pair:
        a = ad.read_h5ad(INPUTS[technology], backed="r")
        try:
            if not a.var_names.is_unique:
                raise ValueError(f"Duplicate gene names: {INPUTS[technology]}")
            gene_sets.append(set(a.var_names))
        finally:
            a.file.close()
    genes = sorted(set.intersection(*gene_sets))
    if len(genes) < 2:
        raise ValueError(f"Fewer than two shared genes: {pair}")
    return genes


def load_slice(technology, genes):
    full = ad.read_h5ad(INPUTS[technology])
    if not full.obs_names.is_unique:
        raise ValueError(f"Duplicate observation IDs: {INPUTS[technology]}")
    a = full[:, genes].copy()
    a.layers["counts"] = a.X.copy()
    a.obs["lib_size_before_intersection"] = np.asarray(full.X.sum(axis=1)).ravel()
    sc.pp.normalize_total(full, target_sum=1e4)
    sc.pp.log1p(full)
    a.X = full[:, genes].X.copy()
    a.obs["original_obs_id"] = a.obs_names.astype(str)
    a.obs["technology"] = technology
    a.obsm["spatial"] = np.asarray(a.obsm["spatial"], dtype=float)
    if a.obsm["spatial"].shape != (a.n_obs, 2) or not np.isfinite(a.obsm["spatial"]).all():
        raise ValueError(f"Invalid XY coordinates: {INPUTS[technology]}")
    a.uns.clear()
    return a


def plot_overlay(slices, pair, key, path, state):
    fig, ax = plt.subplots(figsize=(6, 6))
    for technology, a in zip(pair, slices):
        xy = np.asarray(a.obsm[key])
        ax.scatter(*xy.T, s=0.2, alpha=0.45, linewidths=0,
                   color=COLORS[technology], label=technology)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title(f"P2 {pair[0]} – {pair[1]}: {state}")
    ax.legend(markerscale=10)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_pair(slices, pair, kind):
    exported = []
    for a in slices:
        out = a.copy()
        for column in ("array_row", "array_col"):
            if column in out.obs:
                out.obs[column] = pd.to_numeric(out.obs[column], errors="raise")
        out.obsm["align_spatial"] = out.obsm[f"align_spatial_{kind}"].copy()
        for name in ("rigid", "nonrigid"):
            del out.obsm[f"align_spatial_{name}"]
        out.layers["lognorm"] = out.X.copy()
        out.X = out.layers.pop("counts")
        exported.append(out)
    return ad.concat(exported, label="slice_id", keys=pair, index_unique="__",
                     join="inner", merge="same")


def main():
    import spateo as st
    import torch
    from spateo.alignment.methods.morpho_class import Morpho_pairwise
    st.__version__ = md.version("spateo-release")
    use_gpu = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if use_gpu else None
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0") if use_gpu else "cpu"
    print(f"Device: {device}", flush=True)
    defaults = inspect.signature(Morpho_pairwise).parameters
    parameters = {
        **ALIGN_KWARGS,
        **{k: defaults[k].default for k in ("beta", "lambdaVF", "K", "SVI_mode",
            "normalize_g", "normalize_c", "separate_scale", "dtype",
            "sparse_calculation_mode", "use_chunk", "chunk_capacity", "pre_compute_dist")},
        "mode": inspect.signature(st.align.morpho_align).parameters["mode"].default,
        "seed": SEED, "device": device, "normalize_total": 1e4, "log1p": True,
        "normalization_basis": "all input genes before pairwise intersection",
        "group_pca_enabled": True, "group_pca_use_hvg": True,
    }
    versions = {k: md.version(k) for k in ("spateo-release", "scanpy", "anndata", "numpy", "torch")}
    original_dir = PLOT_BASE / "colon_annotation"
    original_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("rigid",):
        (RESULT_BASE / f"Spateo_{kind}" / "logs").mkdir(parents=True, exist_ok=True)
        (PLOT_BASE / f"Spateo_{kind}").mkdir(parents=True, exist_ok=True)

    for pair in itertools.combinations(INPUTS, 2):
        pair_kwargs = ALIGN_KWARGS.copy()
        if pair == ("Visium_HD", "Xenium"):
            pair_kwargs.update(sparse_calculation_mode=True, use_chunk=True, chunk_capacity=2)
        pair_parameters = {**parameters, **pair_kwargs}
        if pair_parameters["sparse_calculation_mode"]:
            pair_parameters["pre_compute_dist"] = False
        pair_tag = f"colon_P2_{pair[0]}_{pair[1]}"
        print(f"Aligning {pair_tag}", flush=True)
        started_at = datetime.now().astimezone().isoformat()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        genes = common_genes(pair)
        slices = [load_slice(technology, genes) for technology in pair]
        print(f"Observations: {[a.n_obs for a in slices]}; shared genes: {len(genes)}", flush=True)
        plot_overlay(slices, pair, "spatial", original_dir / f"{pair_tag}_original.png", "original")
        st.align.group_pca(slices, batch_key="pca_batch", pca_key="X_pca", random_state=SEED)
        aligned_slices, _ = st.align.morpho_align(
            models=slices, device=device, verbose=True, **pair_kwargs,
        )
        for kind in ("rigid",):
            tag = f"{pair_tag}_Spateo_{kind}"
            result_dir = RESULT_BASE / f"Spateo_{kind}"
            output = result_dir / f"aligned_{tag}.h5ad"
            exported = export_pair(aligned_slices, pair, kind)
            exported.write_h5ad(output)
            del exported
            plot_path = PLOT_BASE / f"Spateo_{kind}" / f"{tag}.png"
            plot_overlay(aligned_slices, pair, f"align_spatial_{kind}", plot_path, kind)
            log = {
                "status": "completed", "pair": list(pair), "transformation": kind,
                "reference_section": pair[0], "moving_section": pair[1],
                "started_at": started_at, "finished_at": datetime.now().astimezone().isoformat(),
                "inputs": [str(INPUTS[t]) for t in pair], "parameters": pair_parameters,
                "software_versions": versions, "cuda_version": torch.version.cuda,
                "gpu": gpu_name,
                "n_observations": {t: a.n_obs for t, a in zip(pair, slices)},
                "common_genes": genes, "n_common_genes": len(genes),
                "n_pcs": slices[0].obsm["X_pca"].shape[1],
                "output": str(output), "output_X": "shared-gene counts",
                "coordinate_key": "align_spatial", "plot": str(plot_path),
            }
            (result_dir / "logs" / f"{tag}.json").write_text(json.dumps(log, indent=2))
            print(f"Saved {output}", flush=True)
        del slices, aligned_slices, _

if __name__ == "__main__":
    main()
