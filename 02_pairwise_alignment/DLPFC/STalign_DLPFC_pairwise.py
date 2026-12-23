"""Align DLPFC H&E images, then transform their registered Visium spots."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
from STalign import STalign
import anndata as ad
import os
import json
import itertools

base_proc = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/Final_processed_data"
base_images = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/raw"
base_plot = "/dcs04/hicks/data/multi-sample-alignment-benchmark/plots/DLPFC_pairwise/STalign"
base_results = "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/DLPFC_pairwise/STalign"

os.makedirs(base_plot, exist_ok=True)
os.makedirs(base_results, exist_ok=True)

spatial_key = "spatial"
aligned_key = "stalign_spatial"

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
        slices[sid] = ad.read_h5ad(path)

annotation_labels = sorted({
    label for s in slices.values()
    for label in s.obs["annotation"].astype("string").fillna("Unknown")
})
annotation_colors = dict(zip(annotation_labels, plt.get_cmap("tab10").colors))


def load_he(sid):
    spatial_dir = os.path.join(base_images, sid, "spatial")
    image = plt.imread(os.path.join(spatial_dir, "tissue_hires_image.png"))[..., :3]
    with open(os.path.join(spatial_dir, "scalefactors_json.json")) as handle:
        factors = json.load(handle)
    scale = factors["tissue_hires_scalef"]
    # CSV columns 4/5 are full-resolution pixel row/column (zero-based columns).
    xy = np.loadtxt(os.path.join(spatial_dir, "tissue_positions_list.csv"),
                    delimiter=",", usecols=(5, 4)) * scale
    radius = factors["spot_diameter_fullres"] * scale / 2
    x0, y0 = np.maximum(np.floor(xy.min(axis=0) - radius).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(xy.max(axis=0) + radius).astype(int) + 1,
                        [image.shape[1], image.shape[0]])
    image = STalign.normalize(image[y0:y1, x0:x1]).transpose(2, 0, 1)
    # Retain the original hires pixel coordinates: cropping does not move spots.
    return np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float), image, scale

if torch.cuda.is_available():
    device = "cuda:0"
    torch.set_default_device("cuda:0")
else:
    device = "cpu"

for donor, sample_ids in donors.items():
    print(f"\n=== Donor {donor} ===")

    for sid1, sid2 in itertools.combinations(sample_ids, 2):
        pair_tag = f"{sid1}-{sid2}"
        out_path = os.path.join(base_results, f"aligned_{pair_tag}.h5ad")
        expected_outputs = [out_path] + [
            os.path.join(base_plot, name) for name in (
                f"HE_{pair_tag}.png",
                f"{pair_tag}_aligned_points.png",
                f"{pair_tag}_aligned_annotation.png",
                f"{pair_tag}_warped_HE.png",
            )
        ]
        if all(os.path.isfile(path) and os.path.getsize(path) > 0
               for path in expected_outputs):
            print(f"Skipping completed pair {pair_tag}")
            continue
        print(f"\n--- Aligning pair {pair_tag} ---")

        adata1 = slices[sid1].copy()
        adata2 = slices[sid2].copy()

        XI, YI, I, scaleI = load_he(sid1)
        XJ, YJ, J, scaleJ = load_he(sid2)

        coords1 = adata1.obsm[spatial_key] * scaleI
        coords2 = adata2.obsm[spatial_key] * scaleJ

        xI = coords1[:, 0]
        yI = coords1[:, 1]
        xJ = coords2[:, 0]
        yJ = coords2[:, 1]

        extentI = STalign.extent_from_x((YI, XI))
        extentJ = STalign.extent_from_x((YJ, XJ))

        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(I.transpose(1, 2, 0), extent=extentI)
        ax[1].imshow(J.transpose(1, 2, 0), extent=extentJ)
        ax[0].scatter(xI, yI, s=1, alpha=0.2)
        ax[1].scatter(xJ, yJ, s=1, alpha=0.2)
        ax[0].set_title(f"{sid1} H&E ({pair_tag})")
        ax[1].set_title(f"{sid2} H&E ({pair_tag})")
        fig.savefig(
            os.path.join(base_plot, f"HE_{pair_tag}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        # Landmark-free Visium registration.
        params = {
            "niter": 100,
            "device": device,
            "sigmaM": 0.15,
            "sigmaB": 0.2,
            "sigmaA": 0.3,
            "a": 300,
            "epL": 2e-10,
            "epT": 2e-3,
            "epV": 0.1,
            "muB": torch.tensor([251, 245, 235], dtype=torch.float64, device=device) / 255.0,
        }

        out = STalign.LDDMM([YI, XI], I, [YJ, XJ], J, **params)

        A = out["A"]
        v = out["v"]
        xv = out["xv"]

        points_np = np.stack([yI, xI], axis=1)

        if isinstance(v, torch.Tensor):
            v_dtype = v.dtype
            v_device = v.device
        else:
            v_dtype = v[0].dtype
            v_device = v[0].device

        pointsI = torch.as_tensor(points_np, dtype=v_dtype, device=v_device)

        tpointsI = STalign.transform_points_source_to_target(xv, v, A, pointsI)

        tpointsI = tpointsI.detach().cpu()

        xI_LDDMM = tpointsI[:, 1].numpy()
        yI_LDDMM = tpointsI[:, 0].numpy()

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(xI_LDDMM, yI_LDDMM, s=1, alpha=0.1, label=f"{sid1} aligned")
        ax.scatter(xJ, yJ, s=1, alpha=0.1, label=f"{sid2} target")
        ax.legend(markerscale=10)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f"{sid1} → {sid2}: H&E alignment")
        fig.savefig(
            os.path.join(base_plot, f"{pair_tag}_aligned_points.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))
        for data, x, y, marker in zip(
            [adata1, adata2], [xI_LDDMM, xJ], [yI_LDDMM, yJ], ["o", "x"],
        ):
            labels = data.obs["annotation"].astype("string").fillna("Unknown").to_numpy()
            for label in annotation_labels:
                mask = labels == label
                ax.scatter(x[mask], y[mask], s=5, alpha=0.5,
                           color=annotation_colors[label], marker=marker, linewidths=0.4)
        handles = [Line2D([], [], color=annotation_colors[label], marker="o",
                          linestyle="None", label=label) for label in annotation_labels]
        handles += [Line2D([], [], color="black", marker=marker, linestyle="None", label=label)
                    for marker, label in [("o", f"{sid1} aligned"), ("x", f"{sid2} target")]]
        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.set_title(f"{sid1} → {sid2}: aligned annotation overlay")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        fig.savefig(os.path.join(base_plot, f"{pair_tag}_aligned_annotation.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

        with torch.no_grad():
            warped = STalign.transform_image_source_to_target(
                xv, v, A, [YI, XI],
                torch.as_tensor(I, dtype=v_dtype, device=v_device), [YJ, XJ]
            ).detach().cpu().numpy().transpose(1, 2, 0)
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
        axes[0].imshow(np.clip(warped, 0, 1), extent=extentJ)
        axes[1].imshow(J.transpose(1, 2, 0), extent=extentJ)
        axes[0].set_title(f"{sid1} warped → {sid2}")
        axes[1].set_title(f"{sid2} target (paired with {sid1})")
        fig.savefig(os.path.join(base_plot, f"{pair_tag}_warped_HE.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)
        del warped

        # Both slices use target full-resolution pixels for downstream metrics.
        adata1.obsm[aligned_key] = np.column_stack([xI_LDDMM, yI_LDDMM]) / scaleJ
        adata2.obsm[aligned_key] = adata2.obsm[spatial_key].copy()

        aligned_all = ad.concat(
            [adata1, adata2],
            label="slice_name",
            keys=[sid1, sid2],
            join="inner",
            index_unique="-",
        )

        aligned_all.write_h5ad(out_path)
        print(f"Saved aligned pair to {out_path}")
        plt.close("all")
