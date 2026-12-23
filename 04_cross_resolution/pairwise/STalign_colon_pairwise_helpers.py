"""Shared H&E-to-H&E workflow for the three independently runnable colon pairs."""
import importlib.metadata as md
import json
import random
from datetime import datetime
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
import torch
from STalign import STalign

ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
INPUTS = {
    "Visium_HD": ROOT / "processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "Visium": ROOT / "processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "Xenium": ROOT / "processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
}
TUTORIAL = "https://jef.works/blog/2023/11/05/aligning-visium-using-STalign-with-reticulate/"
SEED = 0
MAX_IMAGE_SIZE = 2000
PARAMETERS = dict(niter=100, sigmaM=0.15, sigmaB=0.2, sigmaA=0.3,
                  a=300, epL=2e-10, epT=2e-3, epV=0.1)


def prepare_image(adata):
    """Read registered hires H&E; crop to observations, retaining image coordinates."""
    spatial = adata.uns["spatial"]
    if len(spatial) != 1:
        raise ValueError("Expected exactly one registered image library per input")
    library = next(iter(spatial))
    entry = spatial[library]
    image = np.asarray(entry["images"]["hires"])[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    resize_factor = min(1.0, MAX_IMAGE_SIZE / max(height, width))
    new_width, new_height = round(width * resize_factor), round(height * resize_factor)
    image = np.asarray(Image.fromarray(image).resize((new_width, new_height), Image.Resampling.LANCZOS))
    scale = float(entry["scalefactors"]["tissue_hires_scalef"]) * np.array(
        [new_width / width, new_height / height])
    xy = np.asarray(adata.obsm["spatial"], dtype=float) * scale
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite input coordinates")
    radius = float(entry["scalefactors"]["spot_diameter_fullres"]) * scale / 2
    lo = np.maximum(np.floor(xy.min(0) - radius).astype(int), 0)
    hi = np.minimum(np.ceil(xy.max(0) + radius).astype(int) + 1, [new_width, new_height])
    x0, y0 = lo
    x1, y1 = hi
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Observation coordinates do not overlap H&E image")
    image = STalign.normalize(image[y0:y1, x0:x1].astype(float)).transpose(2, 0, 1)
    axes = [np.arange(y0, y1, dtype=float), np.arange(x0, x1, dtype=float)]
    info = dict(library=library, image_key="uns/spatial/images/hires",
                working_scale_xy=scale.tolist(), crop_xyxy=[int(v) for v in (*lo, *hi)],
                image_shape=list(image.shape), max_image_size=MAX_IMAGE_SIZE)
    return axes, image, scale, info


def plot_points(coords, labels, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    for xy, name, color in zip(coords, labels, ["#4C78A8", "#F58518"]):
        ax.scatter(xy[:, 0], xy[:, 1], s=0.3, alpha=0.35, label=name, color=color)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.legend(markerscale=10)
    ax.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_pair(data, pair):
    """Counts in X, full-library lognorm, shared genes, and unique observation IDs."""
    pieces = []
    for name, a in zip(pair, data):
        a.obs["original_obs_id"] = a.obs_names.astype(str)
        a.obs["technology"] = name
        for key in ("array_row", "array_col"):
            if key in a.obs:
                a.obs[key] = pd.to_numeric(a.obs[key], errors="raise")
        total = np.asarray(a.X.sum(axis=1)).ravel()
        factor = 1e4 / np.where(total > 0, total, 1)
        if sparse.issparse(a.X):
            expression = a.X.astype(np.float32).multiply(factor[:, None]).tocsr()
            expression.data = np.log1p(expression.data)
        else:
            expression = np.log1p(a.X * factor[:, None])
        a.layers["lognorm"] = expression
        a.uns.clear()
        pieces.append(a)
    combined = ad.concat(pieces, label="slice_id", keys=pair, index_unique="__", join="inner")
    if not np.isfinite(combined.obsm["align_spatial"]).all():
        raise ValueError("Non-finite aligned coordinates; refusing to save")
    return combined


def load_he_landmarks(paths):
    source, target = [np.load(path, allow_pickle=True).item() for path in paths]
    if not source or set(source) != set(target):
        raise ValueError("Source and target must have the same landmark names")
    pointsI, pointsJ = [], []
    for name in sorted(source):
        left, right = np.asarray(source[name], dtype=float), np.asarray(target[name], dtype=float)
        if left.ndim != 2 or left.shape[1] != 2 or left.shape != right.shape:
            raise ValueError(f"Unpaired landmarks: {name}")
        pointsI.extend(left)
        pointsJ.extend(right)
    pointsI, pointsJ = np.asarray(pointsI)[:, ::-1].copy(), np.asarray(pointsJ)[:, ::-1].copy()
    for points in (pointsI, pointsJ):
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("At least three finite landmark pairs are required")
        if np.linalg.matrix_rank(np.column_stack([points, np.ones(len(points))])) < 3:
            raise ValueError("Landmarks must not all lie on a straight line")
    return pointsI, pointsJ


def run_pair(reference, moving, landmarks=None, prepare_landmarks=False):
    """Align moving H&E to reference H&E, then transform moving observations."""
    pair = (reference, moving)
    parameters = PARAMETERS.copy()
    if pair == ("Visium_HD", "Visium"):
        parameters.update(niter=2000, a=500, sigmaB=0.10, sigmaA=0.11)
    tag = f"colon_P2_{reference}_{moving}_STalign"
    if landmarks is not None:
        tag += "_with_landmarks" if landmarks else "_without_landmarks"
    result_dir = ROOT / "results/colon/pairwise/STalign"
    plot_dir = ROOT / "plots/colon/pairwise/STalign"
    original_dir = ROOT / "plots/colon/pairwise/colon_annotation"
    for folder in (result_dir / "logs", plot_dir, original_dir):
        folder.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().astimezone().isoformat()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if landmarks is not None and not prepare_landmarks and device == "cpu":
        raise RuntimeError("CUDA unavailable; run inside the allocated GPU job")
    torch.set_default_device(device)
    if device != "cpu":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gpu = torch.cuda.get_device_name(0) if device != "cpu" else None
    print(f"{moving} -> {reference}; device={device}; GPU={gpu}", flush=True)
    data = [ad.read_h5ad(INPUTS[name]) for name in pair]
    images = [prepare_image(a) for a in data]
    # J is fixed/reference, I is moving/source. Axes and STalign points use Y,X.
    xJ, J, scaleJ, infoJ = images[0]
    xI, I, scaleI, infoI = images[1]
    landmark_info = None
    alignment_args = {}
    if landmarks is not None:
        landmark_dir = result_dir / "landmarks"
        landmark_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"colon_P2_{reference}_{moving}"
        stems = [f"{prefix}_{moving}_HE_source", f"{prefix}_{reference}_HE_target"]
        if prepare_landmarks:
            for stem, grid, image in zip(stems, (xI, xJ), (I, J)):
                path = landmark_dir / f"{stem}.npz"
                np.savez_compressed(path, x=grid[1], y=grid[0], I=image)
                print(f"GUI input: {path}", flush=True)
            return
        if landmarks:
            paths = [landmark_dir / f"{stem}_points.npy" for stem in stems]
            pointsI, pointsJ = load_he_landmarks(paths)
            for stem, grid in zip(stems, (xI, xJ)):
                with np.load(landmark_dir / f"{stem}.npz") as saved:
                    np.testing.assert_allclose(saved["x"], grid[1])
                    np.testing.assert_allclose(saved["y"], grid[0])
            L, T = STalign.L_T_from_points(pointsI, pointsJ)
            alignment_args = dict(L=L, T=T, pointsI=pointsI, pointsJ=pointsJ)
            landmark_info = dict(paths=[str(path) for path in paths],
                                 pointsI_yx=pointsI.tolist(), pointsJ_yx=pointsJ.tolist())
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            for ax, grid, image, points, name in zip(axes, (xI, xJ), (I, J),
                                                     (pointsI, pointsJ), (moving, reference)):
                ax.imshow(image.transpose(1, 2, 0), extent=STalign.extent_from_x(grid))
                ax.scatter(points[:, 1], points[:, 0], c="red", s=15)
                for i, point in enumerate(points):
                    ax.text(point[1], point[0], str(i + 1), color="yellow")
                ax.set_title(f"{name}: landmarks")
            fig.savefig(plot_dir / f"{tag}_landmarks.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
    coords = [np.asarray(a.obsm["spatial"]) * im[2] for a, im in zip(data, images)]
    plot_points(coords, pair, original_dir / f"{tag}_original.png", f"{reference} / {moving}: before alignment")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (grid, image, _, _), xy, name in zip(axes, images, coords, pair):
        ax.imshow(image.transpose(1, 2, 0), extent=STalign.extent_from_x(grid))
        ax.scatter(xy[:, 0], xy[:, 1], s=0.2, alpha=0.15)
        ax.set_title(f"{name}: registered H&E ({reference} / {moving})")
    fig.savefig(original_dir / f"{tag}_input_HE.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Aligning H&E images (landmarks={bool(landmarks)})...", flush=True)
    previous_figures = set(plt.get_fignums())
    out = STalign.LDDMM(xI, I, xJ, J, device=device, **parameters, **alignment_args,
                       muB=torch.tensor([251, 245, 235], dtype=torch.float64, device=device) / 255)
    A, v, xv = out["A"], out["v"], out["xv"]
    if landmarks is not None:
        def cpu_array(value):
            return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        np.savez_compressed(result_dir / f"{tag}_diagnostics.npz",
                            A=cpu_array(A), v=cpu_array(v), xv_y=cpu_array(xv[0]), xv_x=cpu_array(xv[1]),
                            source_y=xI[0], source_x=xI[1], target_y=xJ[0], target_x=xJ[1],
                            source_image=I, target_image=J, scaleI=scaleI, scaleJ=scaleJ)
    energy_path = None
    for number in sorted(set(plt.get_fignums()) - previous_figures):
        diagnostic_figure = plt.figure(number)
        is_energy = len(diagnostic_figure.axes) == 3
        suffix = "convergence" if is_energy else "optimization_state"
        diagnostic_figure.savefig(plot_dir / f"{tag}_{suffix}.png", dpi=200, bbox_inches="tight")
        if is_energy:
            curves = diagnostic_figure.axes[0].lines
            history = np.column_stack([curves[0].get_xdata()] + [line.get_ydata() for line in curves])
            energy_path = result_dir / "logs" / f"{tag}_energy.csv"
            np.savetxt(energy_path, history, delimiter=",", comments="",
                       header="iteration," + ",".join(["E", "EM", "ER", "EP"][:len(curves)]))
        plt.close(diagnostic_figure)
    with torch.no_grad():
        points = torch.as_tensor(coords[1][:, ::-1].copy(), dtype=v.dtype, device=v.device)
        transformed = STalign.transform_points_source_to_target(xv, v, A, points).detach().cpu().numpy()[:, ::-1]
    data[0].obsm["align_spatial"] = np.asarray(data[0].obsm["spatial"]).copy()
    data[1].obsm["align_spatial"] = transformed / scaleJ
    output = result_dir / f"aligned_{tag}.h5ad"
    combined = export_pair(data, pair)
    combined.write_h5ad(output)
    n_genes = combined.n_vars
    del combined
    plot_points([coords[0], transformed], [reference, f"{moving} aligned"],
                plot_dir / f"{tag}_aligned_points.png", f"{moving} -> {reference}: aligned points")
    with torch.no_grad():
        warped = STalign.transform_image_source_to_target(
            xv, v, A, xI, torch.as_tensor(I, dtype=v.dtype, device=v.device), xJ
        ).detach().cpu().numpy().transpose(1, 2, 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    for ax, image, title in zip(axes, [warped, J.transpose(1, 2, 0)],
                               [f"{moving} warped -> {reference}", f"{reference} target"]):
        ax.imshow(np.clip(image, 0, 1), extent=STalign.extent_from_x(xJ))
        ax.set_title(title)
    fig.savefig(plot_dir / f"{tag}_warped_HE.png", dpi=200, bbox_inches="tight")
    plt.close("all")
    log = dict(status="completed", pair=list(pair), reference_section=reference,
               moving_section=moving, started_at=started_at,
               finished_at=datetime.now().astimezone().isoformat(),
               inputs={name: str(INPUTS[name]) for name in pair},
               images={reference: infoJ, moving: infoI}, tutorial=TUTORIAL,
               parameters={**parameters, "muB": (np.array([251, 245, 235]) / 255).tolist(),
                           "seed": SEED, "device": device, "landmarks": bool(landmarks)},
               landmark_info=landmark_info,
               energy_csv=str(energy_path) if energy_path else None,
               energy_note="Plotted history through the last internal refresh; STalign refreshes every 10 iterations.",
               gpu=gpu, cuda_version=torch.version.cuda,
               software_versions={name: md.version(name) for name in
                                  ("STalign", "torch", "anndata", "numpy", "scipy")},
               n_observations={name: a.n_obs for name, a in zip(pair, data)},
               n_common_genes=n_genes, output=str(output), coordinate_key="align_spatial",
               coordinate_units="reference full-resolution H&E pixels, XY",
               output_X="input counts, pairwise gene intersection",
               lognorm="log1p(counts * 10000 / full input library size)")
    (result_dir / "logs" / f"{tag}.json").write_text(json.dumps(log, indent=2))
    print(f"Saved {output}", flush=True)
