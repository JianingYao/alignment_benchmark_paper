"""Visium_HD H&E (source I) -> Xenium cell density (target J), with manually paired landmarks."""
import argparse
import inspect
import os
import socket
import sys
import xml.etree.ElementTree as ET
import tifffile

from STalign_colon_pairwise_helpers import (
    ROOT, INPUTS, SEED, ad, np, plt, torch, STalign, md, json, random, datetime,
    prepare_image, plot_points, export_pair,
)

TUTORIAL = "https://jef.works/STalign/notebooks/xenium-heimage-alignment.html"
XENIUM_HE = ROOT / "raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_he_image.ome.tif"
RASTER_DX_UM = 30.0
# Landmarks initialize and constrain the transformation.
PARAMETERS = dict(a=500, niter=2000, sigmaM=0.15, sigmaB=0.10, sigmaA=0.11, epV=0.1,
                  epL=2e-10, epT=0.002)


def xenium_pixel_size():
    with tifffile.TiffFile(XENIUM_HE) as handle:
        pixels = ET.fromstring(handle.ome_metadata).find(".//{*}Pixels")
    for axis in ("X", "Y"):
        if pixels.attrib.get(f"PhysicalSize{axis}Unit") not in ("µm", "um"):
            raise ValueError("Expected Xenium H&E pixel calibration in micrometres")
    return np.array([float(pixels.attrib[f"PhysicalSize{axis}"]) for axis in ("X", "Y")])


def prepare_density(xenium, working_scale):
    pixel_um = xenium_pixel_size()
    xy = np.asarray(xenium.obsm["spatial"], dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite converted Xenium coordinates")
    # Only dx requires conversion using the mean X/Y pixel size.
    dx_pixels = RASTER_DX_UM / float(pixel_um.mean())
    X, Y, density = STalign.rasterize(xy[:, 0], xy[:, 1], dx=dx_pixels, draw=False)
    grid = [Y * working_scale[1], X * working_scale[0]]
    J = STalign.normalize(np.vstack((density, density, density)))
    return grid, J, xy * working_scale, pixel_um

LANDMARK_DIR = ROOT / "results/colon/pairwise/STalign/landmarks"


def load_landmarks():
    paths = [LANDMARK_DIR / f"{name}_points.npy" for name in
             ("colon_P2_Visium_HD_Xenium_HE_source", "colon_P2_Visium_HD_Xenium_density_target")]
    source, target = [np.load(path, allow_pickle=True).item() for path in paths]
    if not source or set(source) != set(target):
        raise ValueError("Source and target must have the same landmark names")
    pointsI, pointsJ, labels = [], [], []
    for name in sorted(source):
        left, right = np.asarray(source[name], dtype=float), np.asarray(target[name], dtype=float)
        if left.ndim != 2 or left.shape[1] != 2 or left.shape != right.shape:
            raise ValueError(f"Unpaired landmarks for {name}: click source then target for each pair")
        pointsI.extend(left)
        pointsJ.extend(right)
        labels.extend(f"{name}_{i}" for i in range(len(left)))
    # Convert GUI coordinates from XY to YX without rescaling.
    pointsI, pointsJ = np.asarray(pointsI)[:, ::-1].copy(), np.asarray(pointsJ)[:, ::-1].copy()
    for points in (pointsI, pointsJ):
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("At least three finite landmark pairs are required")
        if np.linalg.matrix_rank(np.column_stack([points, np.ones(len(points))])) < 3:
            raise ValueError("Landmarks must not all lie on a straight line")
    return pointsI, pointsJ, labels, paths


def prepare_landmark_inputs():
    """Export the actual working images for point_annotator; no alignment or GPU required."""
    torch.set_default_device("cpu")
    folder = ROOT / "results/colon/pairwise/STalign/landmarks"
    folder.mkdir(parents=True, exist_ok=True)
    he = ad.read_h5ad(INPUTS["Visium_HD"], backed="r")
    cells = ad.read_h5ad(INPUTS["Xenium"], backed="r")
    try:
        xI, I, scale, _ = prepare_image(he)
        xJ, J, _, _ = prepare_density(cells, scale)
        for name, grid, image in zip(
                ("colon_P2_Visium_HD_Xenium_HE_source", "colon_P2_Visium_HD_Xenium_density_target"),
                (xI, xJ), (I, J)):
            path = folder / f"{name}.npz"
            np.savez_compressed(path, x=grid[1], y=grid[0], I=image)
            print(f"GUI input: {path}", flush=True)
    finally:
        he.file.close()
        cells.file.close()


def main():
    pointsI, pointsJ, landmark_labels, landmark_paths = load_landmarks()
    started_at = datetime.now().astimezone().isoformat()
    pair = ("Visium_HD", "Xenium")
    tag = "colon_P2_Visium_HD_Xenium_STalign_with_landmarks"
    result_dir = ROOT / "results/colon/pairwise/STalign"
    plot_dir = ROOT / "plots/colon/pairwise/STalign"
    original_dir = ROOT / "plots/colon/pairwise/colon_annotation"
    for folder in (result_dir / "logs", plot_dir, original_dir):
        folder.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    runtime = dict(started_at=started_at, hostname=socket.gethostname(), python=sys.executable,
                   slurm={k: os.environ.get(k) for k in
                          ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")},
                   CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda_available=torch.cuda.is_available(), cuda_device_count=torch.cuda.device_count(),
                   torch_version=torch.__version__, cuda_version=torch.version.cuda)
    (result_dir / "logs" / f"{tag}_runtime.json").write_text(json.dumps(runtime, indent=2))
    print(json.dumps(runtime, indent=2), flush=True)
    if not runtime["cuda_available"]:
        raise RuntimeError("CUDA is unavailable in this Python process. Run inside the allocated GPU job; CPU fallback is disabled.")
    device = "cuda:0"
    torch.set_default_device(device)
    if device != "cpu":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gpu = torch.cuda.get_device_name(0) if device != "cpu" else None
    print(f"Visium_HD H&E -> Xenium density; {device}; GPU={gpu}; {len(pointsI)} landmark pairs", flush=True)
    visium_hd, xenium = [ad.read_h5ad(INPUTS[name]) for name in pair]
    xI, I, scale, image_info = prepare_image(visium_hd)
    print("Rasterizing converted Xenium pixel coordinates (dx equivalent to 30 um)...", flush=True)
    xJ, J, xenium_xy, pixel_um = prepare_density(xenium, scale)
    # Check that GUI landmarks use these exact working coordinate grids.
    for name, grid in zip(("colon_P2_Visium_HD_Xenium_HE_source", "colon_P2_Visium_HD_Xenium_density_target"), (xI, xJ)):
        with np.load(LANDMARK_DIR / f"{name}.npz") as saved:
            np.testing.assert_allclose(saved["x"], grid[1])
            np.testing.assert_allclose(saved["y"], grid[0])
    L, T = STalign.L_T_from_points(pointsI, pointsJ)
    visium_hd_xy = np.asarray(visium_hd.obsm["spatial"]) * scale
    plot_points([visium_hd_xy, xenium_xy], pair, original_dir / f"{tag}_original.png",
                "Visium_HD / Xenium: before alignment")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, grid, image, title in zip(axes, [xI, xJ], [I, J],
            ["Visium_HD H&E: source I", "Xenium cell density: target J"]):
        ax.imshow(image.transpose(1, 2, 0), extent=STalign.extent_from_x(grid))
        ax.set_title(title)
    fig.savefig(original_dir / f"{tag}_input_HE_density.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, grid, image, points, title in zip(axes, (xI, xJ), (I, J), (pointsI, pointsJ),
            ("Visium_HD H&E landmarks", "Xenium density landmarks")):
        ax.imshow(image.transpose(1, 2, 0), extent=STalign.extent_from_x(grid))
        ax.scatter(points[:, 1], points[:, 0], c="red", s=15)
        for label, point in zip(landmark_labels, points):
            ax.annotate(label, (point[1], point[0]), color="red")
        ax.set_title(title)
    fig.savefig(plot_dir / f"{tag}_landmarks.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Running LDDMM (2000 iterations)...", flush=True)
    # Landmarks initialize the affine transformation and constrain LDDMM.
    previous_figures = set(plt.get_fignums())
    out = STalign.LDDMM(xI, I, xJ, J, L=L, T=T, pointsI=pointsI, pointsJ=pointsJ,
                       device=device, **PARAMETERS,
                       muB=torch.zeros(3, dtype=torch.float64, device=device),
                       muA=torch.ones(3, dtype=torch.float64, device=device))
    A, v, xv = out["A"], out["v"], out["xv"]
    diagnostics_path = result_dir / f"{tag}_diagnostics.npz"
    as_numpy = lambda value: value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    np.savez_compressed(diagnostics_path, A=as_numpy(A), v=as_numpy(v),
                        initial_L=as_numpy(L), initial_T=as_numpy(T), pointsI_yx=pointsI, pointsJ_yx=pointsJ,
                        xv_y=as_numpy(xv[0]), xv_x=as_numpy(xv[1]),
                        source_y=xI[0], source_x=xI[1], target_y=xJ[0], target_x=xJ[1],
                        source_image=I, target_density=J, working_scale_xy=scale,
                        WM=as_numpy(out["WM"]), WA=as_numpy(out["WA"]), WB=as_numpy(out["WB"]))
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
        points = torch.as_tensor(xenium_xy[:, ::-1].copy(), dtype=v.dtype, device=v.device)
        transformed = STalign.transform_points_target_to_source(
            xv, v, A, points).detach().cpu().numpy()[:, ::-1]
        inverse_A = torch.linalg.inv(A)
        affine_only = (points @ inverse_A[:2, :2].T + inverse_A[:2, 2]).detach().cpu().numpy()[:, ::-1]
    displacement = {
        "units": "working image pixels, XY",
        "affine_median_shift_xy": np.median(affine_only - xenium_xy, axis=0).tolist(),
        "nonrigid_additional_median_shift_xy": np.median(transformed - affine_only, axis=0).tolist(),
        "total_median_shift_xy": np.median(transformed - xenium_xy, axis=0).tolist(),
    }
    visium_hd.obsm["align_spatial"] = np.asarray(visium_hd.obsm["spatial"]).copy()
    xenium.obsm["align_spatial"] = transformed / scale
    combined = export_pair([visium_hd, xenium], pair)
    output = result_dir / f"aligned_{tag}.h5ad"
    combined.write_h5ad(output)
    n_genes = combined.n_vars
    del combined
    plot_points([visium_hd_xy, transformed], ["Visium_HD", "Xenium aligned"],
                plot_dir / f"{tag}_aligned_points.png", "Xenium -> Visium_HD: aligned points")
    with torch.no_grad():
        warped_he = STalign.transform_image_source_to_target(
            xv, v, A, xI, torch.as_tensor(I, dtype=v.dtype, device=v.device), xJ
        ).detach().cpu().numpy().transpose(1, 2, 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    for ax, image, title in zip(axes, [warped_he, J.transpose(1, 2, 0)],
            ["Visium_HD H&E warped to Xenium density", "Xenium density target"]):
        ax.imshow(np.clip(image, 0, 1), extent=STalign.extent_from_x(xJ))
        ax.set_title(title)
    fig.savefig(plot_dir / f"{tag}_warped_HE.png", dpi=200, bbox_inches="tight")
    plt.close("all")
    defaults = inspect.signature(STalign.LDDMM).parameters
    log = dict(status="completed", pair=list(pair), reference_section="Visium_HD", moving_section="Xenium",
               optimization_source="Visium_HD H&E", optimization_target="Xenium cell density",
               runtime=runtime, diagnostics=str(diagnostics_path), displacement=displacement,
               energy_csv=str(energy_path) if energy_path else None,
               energy_note="Plotted history through the last internal refresh; STalign refreshes every 10 iterations.",
               point_transform="target_to_source", landmarks=True, tutorial=TUTORIAL,
               landmark_paths=[str(p) for p in landmark_paths], landmark_labels=landmark_labels,
               pointsI_yx=pointsI.tolist(), pointsJ_yx=pointsJ.tolist(),
               started_at=started_at, finished_at=datetime.now().astimezone().isoformat(),
               inputs={name: str(INPUTS[name]) for name in pair}, image=image_info,
               xenium_coordinate_key="obsm/spatial (converted H&E pixels)",
               pixel_calibration_source=str(XENIUM_HE), xenium_pixel_size_um=pixel_um.tolist(),
               raster_dx_um=RASTER_DX_UM,
               raster_dx_pixels=RASTER_DX_UM / float(pixel_um.mean()), density_shape=list(J.shape),
               parameters={**{k: defaults[k].default for k in
                             ("a", "p", "expand", "nt", "diffeo_start", "epL", "epT", "sigmaR", "sigmaP")},
                           **PARAMETERS, "muB": [0, 0, 0], "muA": [1, 1, 1],
                           "initial_affine": "L_T_from_points", "seed": SEED, "device": device,
                           "dtype": str(v.dtype)}, gpu=gpu, cuda_version=torch.version.cuda,
               software_versions={name: md.version(name) for name in
                                  ("STalign", "torch", "anndata", "numpy", "scipy", "tifffile")},
               n_observations={"Visium_HD": visium_hd.n_obs, "Xenium": xenium.n_obs},
               n_common_genes=n_genes, output=str(output), coordinate_key="align_spatial",
               coordinate_units="Visium_HD full-resolution H&E pixels, XY",
               output_X="input counts, pairwise gene intersection",
               lognorm="log1p(counts * 10000 / full input library size)")
    (result_dir / "logs" / f"{tag}.json").write_text(json.dumps(log, indent=2))
    print(f"Saved {output}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-landmarks", action="store_true",
                        help="Export GUI inputs without running alignment")
    args = parser.parse_args()
    if args.prepare_landmarks:
        prepare_landmark_inputs()
    else:
        main()
