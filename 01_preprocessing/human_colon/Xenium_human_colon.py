#!/usr/bin/env python
import os
import tempfile
import zipfile

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import tifffile
from scipy.stats import median_abs_deviation


def unzip_into_adata(zip_path, image_path=None, alignment_path=None, crop=True, crop_pad=0.1):
    with zipfile.ZipFile(zip_path) as zf, tempfile.TemporaryDirectory() as tmpdir:
        h5_path = zf.extract("cell_feature_matrix.h5", path=tmpdir)
        cells_path = zf.extract("cells.parquet", path=tmpdir)
        adata = sc.read_10x_h5(h5_path)
        cells = pd.read_parquet(cells_path)
        cells.index = cells["cell_id"].astype(str)
        adata.obs = cells.loc[adata.obs_names]
        sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None)
        adata.obs["count_density"] = adata.obs["total_counts"] / adata.obs["cell_area"]

    if image_path is None:
        return adata

    import tifffile
    from skimage.transform import resize as sk_resize

    with tifffile.TiffFile(image_path) as t:
        l0_shape = t.series[0].levels[0].shape
        l0_h, l0_w = l0_shape[0], l0_shape[1]

    img_full = tifffile.imread(image_path, level=0)
    fullres_h, fullres_w = img_full.shape[:2]

    if img_full.ndim == 2:
        img_full = np.stack([img_full] * 3, axis=-1)
    elif img_full.shape[2] == 4:
        img_full = img_full[:, :, :3]

    coord_x = adata.obs["x_centroid"].values
    coord_y = adata.obs["y_centroid"].values

    if alignment_path is not None:
        df = pd.read_csv(alignment_path, header=None)
        cols = df.iloc[0].values
        df = df.iloc[1:].astype(float).reset_index(drop=True)
        df.columns = cols

        dapi_px = np.column_stack([coord_x, coord_y]) / 0.2125

        src = df[["fixedX", "fixedY"]].values
        dst = df[["alignmentX", "alignmentY"]].values
        n = len(src)
        src_aug = np.hstack([src, np.ones((n, 1))])
        A, _, _, _ = np.linalg.lstsq(src_aug, dst, rcond=None)

        n_cells = len(dapi_px)
        dapi_aug = np.hstack([dapi_px, np.ones((n_cells, 1))])
        he_px = dapi_aug @ A  # level-0 H&E pixel coords

        downsample_x = fullres_w / l0_w
        downsample_y = fullres_h / l0_h
        coords_px = he_px * np.array([downsample_x, downsample_y])
    else:
        x_scale = fullres_w / (coord_x.max() - coord_x.min())
        y_scale = fullres_h / (coord_y.max() - coord_y.min())
        coords_px = np.column_stack([
            (coord_x - coord_x.min()) * x_scale,
            (coord_y - coord_y.min()) * y_scale,
        ])
    adata.obsm["spatial"] = coords_px

    max_dim_low = 600
    scale_low = max_dim_low / max(fullres_h, fullres_w)
    img_lowres = sk_resize(img_full, (int(fullres_h * scale_low), int(fullres_w * scale_low), 3),
                           anti_aliasing=True, preserve_range=True).astype(np.uint8)

    max_dim_hi = 2000
    scale_hi = max_dim_hi / max(fullres_h, fullres_w)
    img_hires = sk_resize(img_full, (int(fullres_h * scale_hi), int(fullres_w * scale_hi), 3),
                          anti_aliasing=True, preserve_range=True).astype(np.uint8)

    lib_id = "xenium"
    adata.uns["spatial"] = {
        lib_id: {
            "images": {
                "lowres": img_lowres,
                "hires": img_hires,
            },
            "scalefactors": {
                "tissue_lowres_scalef": scale_low,
                "tissue_hires_scalef": scale_hi,
                "spot_diameter_fullres": 10.0,
            },
        }
    }

    return adata


def build_xenium():
    adata = unzip_into_adata(
        "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_outs.zip",
        image_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_he_image.ome.tif",
        alignment_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_he_imagealignment.csv")

    adata.write("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_outs_with_image.h5ad")


def apply_qc_filters(adata, nmads=4):
    thresholds = {}

    vals = np.log1p(adata.obs["count_density"])
    med = np.median(vals)
    mad = median_abs_deviation(vals)
    thresholds["count_density"] = med - nmads * mad
    adata.obs["low_count_density"] = vals < thresholds["count_density"]

    vals = np.log1p(adata.obs["total_counts"])
    med = np.median(vals)
    mad = median_abs_deviation(vals)
    thresholds["total_counts"] = med - nmads * mad
    adata.obs["low_total_count"] = vals < thresholds["total_counts"]

    vals = np.log1p(adata.obs["n_genes_by_counts"])
    med = np.median(vals)
    mad = median_abs_deviation(vals)
    thresholds["detected_features"] = med - nmads * mad
    adata.obs["low_detected_features"] = vals < thresholds["detected_features"]

    adata.obs["qc_controls"] = (
        (adata.obs["control_probe_counts"] > 0) |
        (adata.obs["control_codeword_counts"] > 0)
    )

    adata.obs["low_qc"] = (
        (adata.obs["count_density"] == 0)|
        adata.obs["low_total_count"] |
        adata.obs["low_detected_features"] |
        adata.obs["qc_controls"]
    )

    return adata, thresholds


def plot_qc_exclusions(adata,x_col="x_centroid", y_col="y_centroid", s=1, sample_name=None):
    """Color cells by the first QC criterion they fail."""

    qc_labels = []
    for i in range(adata.n_obs):
        obs_i = adata.obs.iloc[i]
        if obs_i["count_density"] == 0:
            qc_labels.append("zero_count_density")
        elif obs_i["low_total_count"]:
            qc_labels.append("low_total_count")
        elif obs_i["low_detected_features"]:
            qc_labels.append("low_detected_features")
        elif obs_i["qc_controls"]:
            qc_labels.append("control_probe")
        else:
            qc_labels.append("kept")

    color_map = {
        "kept": "lightgrey",
        "zero_count_density": "blue",
        "low_total_count": "green",
        "low_detected_features": "orange",
        "control_probe": "red",
    }
    colors = [color_map[label] for label in qc_labels]

    plt.figure(figsize=(7, 7))
    plt.scatter(
        adata.obs[x_col], adata.obs[y_col],
        c=colors, s=s
    )
    plt.gca().invert_yaxis()
    plt.title(f"QC-excluded cells by metric {sample_name}")

    legend_elements = [
        mpatches.Patch(color=color, label=label)
        for label, color in color_map.items()
    ]
    plt.legend(handles=legend_elements, markerscale=6, loc="upper right")
    plt.show()


def plot_qc_metrics(adata, thresholds, sample_name=None):
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5))

    axs[0,0].hist(np.log1p(adata.obs["total_counts"]), bins=100, color="black")
    axs[0,0].set_title("log(total_counts)")
    axs[0,0].axvline(thresholds["total_counts"], color="red", linestyle="--")

    axs[0,1].hist(np.log1p(adata.obs["cell_area"]), bins=100, color="black")
    axs[0,1].set_title("log(cell_area)")

    axs[0, 2].hist(np.log1p(adata.obs["count_density"]), bins=100, color="black")
    axs[0, 2].axvline(thresholds["count_density"], color="red", linestyle="--", label="Low QC cutoff")
    axs[0, 2].axvline(0, color="blue", linestyle=":", label="count_density = 0")
    axs[0, 2].set_title("log(total_counts / cell_area)")
    axs[0, 2].legend()

    axs[1,0].hist(np.log1p(adata.obs["n_genes_by_counts"]), bins=100, color="black")
    axs[1,0].set_title("log(n_genes_by_counts)")
    axs[1,0].axvline(thresholds["detected_features"], color="red", linestyle="--")

    if sample_name:
        fig.suptitle(f"QC metrics for {sample_name}", fontsize=16)

    plt.tight_layout()
    plt.show()


def reorient_xenium(adata):
    lib_id = list(adata.uns['spatial'].keys())[0]

    # Get full-res width from scale factor before rotation
    sf = adata.uns['spatial'][lib_id]['scalefactors']['tissue_hires_scalef']
    img_w = adata.uns['spatial'][lib_id]['images']['hires'].shape[1] / sf

    # Rotate images 90° CCW
    for key in adata.uns['spatial'][lib_id]['images']:
        img = adata.uns['spatial'][lib_id]['images'][key]
        adata.uns['spatial'][lib_id]['images'][key] = np.rot90(img, k=1)

    coords = adata.obsm['spatial'].copy()
    new_x = coords[:, 1]
    new_y = img_w - coords[:, 0]
    adata.obsm['spatial'] = np.column_stack([new_x, new_y])

    return adata


def minmax_scale_spatial_inplace(adata):
    xy = adata.obsm["spatial"]

    if "spatial_original" not in adata.obsm:
        adata.obsm["spatial_original"] = xy.copy()

    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)

    adata.obsm["spatial"] = (xy - xy_min) / (xy_max - xy_min)

    return adata


def inspect_spatial(adata, name):
    print(f"\n--- {name} ---")
    print("obsm['spatial'] shape:", adata.obsm["spatial"].shape)
    print("obsm x-range:", adata.obsm["spatial"][:, 0].min(), "to", adata.obsm["spatial"][:, 0].max())
    print("obsm y-range:", adata.obsm["spatial"][:, 1].min(), "to", adata.obsm["spatial"][:, 1].max())

    print("uns['spatial'] keys:", adata.uns["spatial"].keys())
    for lib in adata.uns["spatial"]:
        print(f"  library_id: {lib}")
        print("   subkeys:", adata.uns["spatial"][lib].keys())
        if "images" in adata.uns["spatial"][lib]:
            for res, img in adata.uns["spatial"][lib]["images"].items():
                print(f"   image '{res}' shape:", img.shape)
        if "scalefactors" in adata.uns["spatial"][lib]:
            print("   scalefactors:", adata.uns["spatial"][lib]["scalefactors"])


def check_image_coordinate_system_tol(adata, name, image_key="hires", tol=500):
    print(f"\n=== {name} ===")

    coords = adata.obsm["spatial"]
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()

    for lib in adata.uns["spatial"]:
        block = adata.uns["spatial"][lib]
        img = block["images"][image_key]
        sf = block["scalefactors"]

        scale = sf["tissue_hires_scalef"] if image_key == "hires" else sf["tissue_lowres_scalef"]
        h_px, w_px = img.shape[:2]
        w_full = w_px / scale
        h_full = h_px / scale

        x_ok = (x_min >= -tol) and (x_max <= w_full + tol)
        y_ok = (y_min >= -tol) and (y_max <= h_full + tol)

        print(f"library_id: {lib}")
        print(f"image extent in fullres coords: x=[0, {w_full:.2f}], y=[0, {h_full:.2f}]")
        print(f"obsm extent: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
        print(f"within extent with tol={tol}: {x_ok and y_ok}")


def plot_he_with_coords(adata, title="", image_key="hires", s=1, alpha=0.3):
    lib = list(adata.uns["spatial"].keys())[0]
    img = adata.uns["spatial"][lib]["images"][image_key]
    sf = adata.uns["spatial"][lib]["scalefactors"]
    scale = sf["tissue_hires_scalef"] if image_key == "hires" else sf["tissue_lowres_scalef"]

    coords = adata.obsm["spatial"] * scale

    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.scatter(coords[:, 0], coords[:, 1], s=s, alpha=alpha)
    plt.title(title)
    plt.axis("off")
    plt.show()


def run_qc():
    #!/usr/bin/env python

    adata_dict = {}

    adata=sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_outs_with_image.h5ad")

    adata, thresholds = apply_qc_filters(adata, nmads=4)

    adata_dict["Xenium_P2"] = {
            "adata": adata,
            "qc_thresholds": thresholds
        }

    for sample_name, data in adata_dict.items():
        adata = data["adata"]
        thresholds = data["qc_thresholds"]
        plot_qc_metrics(adata, thresholds, sample_name)

    # QC plots use native centroids. Alignment uses image coordinates in obsm["spatial"].

    for sample_name, data in adata_dict.items():
        adata = data["adata"]
        thresholds = data["qc_thresholds"]
        plot_qc_exclusions( adata, x_col="x_centroid", y_col="y_centroid", s=1, sample_name=sample_name)

    output_dir_not_scaled= "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/"

    for sample_name, data in adata_dict.items():
        adata = data["adata"]

        adata_filtered = adata[~adata.obs["low_qc"]].copy()

        print(f"Sample: {sample_name}")
        print(f"  Original cells: {adata.n_obs}")
        print(f"  Filtered cells: {adata_filtered.n_obs}")
        print(f"  Removed cells:  {adata.obs['low_qc'].sum()}")

        data["adata_filtered"] = adata_filtered

        output_path = os.path.join(output_dir_not_scaled, f"{sample_name}_qc_filtered_with_image.h5ad")
        adata_filtered.write(output_path)
        print(f"  Saved to: {output_path}")

    lib = list(adata.uns["spatial"].keys())[0]
    sf = adata.uns["spatial"][lib]["scalefactors"]["tissue_lowres_scalef"]
    img = adata.uns["spatial"][lib]["images"]["lowres"]
    coords = adata.obsm["spatial"] * sf

    plt.figure(figsize=(10, 10))
    plt.imshow(img)
    plt.scatter(coords[:, 0], coords[:, 1], s=0.05, alpha=0.2, c="red")
    plt.title("Xenium cells on lowres H&E")
    plt.axis("off")
    plt.savefig("xenium_overlay_check.png", dpi=200, bbox_inches="tight")
    plt.show()

    adata= reorient_xenium(adata)

    lib = list(adata.uns["spatial"].keys())[0]
    sf = adata.uns["spatial"][lib]["scalefactors"]["tissue_lowres_scalef"]
    img = adata.uns["spatial"][lib]["images"]["lowres"]
    coords = adata.obsm["spatial"] * sf

    plt.figure(figsize=(10, 10))
    plt.imshow(img)
    plt.scatter(coords[:, 0], coords[:, 1], s=0.05, alpha=0.2, c="red")
    plt.title("Xenium cells on lowres H&E")
    plt.axis("off")
    plt.savefig("xenium_overlay_check.png", dpi=200, bbox_inches="tight")
    plt.show()

    output_dir= "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/colon_scaled_data"

    for sample_name, data in adata_dict.items():
        adata = data["adata"]

        minmax_scale_spatial_inplace(adata)
        adata_filtered = adata[~adata.obs["low_qc"]].copy()

        print(f"Sample: {sample_name}")
        print(f"  Original cells: {adata.n_obs}")
        print(f"  Filtered cells: {adata_filtered.n_obs}")
        print(f"  Removed cells:  {adata.obs['low_qc'].sum()}")

        data["adata_filtered"] = adata_filtered

        output_path = os.path.join(output_dir, f"{sample_name}_qc_filtered_with_image_scaled.h5ad")
        adata_filtered.write(output_path)
        print(f"  Saved to: {output_path}")

    data_import=sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad")

    print(f"  control_probe_counts > 0: {(data_import.obs['control_probe_counts'] > 0).sum()}")
    print(f"  control_codeword_counts > 0: {(data_import.obs['control_codeword_counts'] > 0).sum()}")

    coords = data_import.obsm["spatial"]
    print(f"n={data_import.n_obs}, x=[{coords[:,0].min():.1f}, {coords[:,0].max():.1f}], y=[{coords[:,1].min():.1f}, {coords[:,1].max():.1f}]")

    with tifffile.TiffFile("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_he_image.ome.tif") as t:
        for i, level in enumerate(t.series[0].levels):
            print(f"level {i}: {level.shape}")

    visium_v2 = sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad")
    visium_hd_16 = sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad")
    xenium = sc.read_h5ad("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad")

    slices = {
        "Visium V2": visium_v2,
        "Visium HD 16µm": visium_hd_16,
        "Xenium": xenium,
    }

    print(f"{'Slice':<20} {'n_cells':>8} {'x_min':>10} {'x_max':>10} {'y_min':>10} {'y_max':>10} {'x_range':>10} {'y_range':>10} {'centroid_x':>11} {'centroid_y':>11}")
    print("-" * 120)
    for name, adata in slices.items():
        coords = adata.obsm["spatial"]
        xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
        ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
        print(f"{name:<20} {adata.n_obs:>8} {xmin:>10.1f} {xmax:>10.1f} {ymin:>10.1f} {ymax:>10.1f} "
              f"{xmax-xmin:>10.1f} {ymax-ymin:>10.1f} {coords[:,0].mean():>11.1f} {coords[:,1].mean():>11.1f}")

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    colors = {"Visium V2": "tab:blue", "Visium HD 16µm": "tab:orange", "Xenium": "tab:green"}

    ax = axes[0]
    for name, adata in slices.items():
        coords = adata.obsm["spatial"]
        ax.scatter(coords[:, 0], coords[:, 1], s=0.3, alpha=0.2, c=colors[name], label=name)
    ax.set_title("All slices overlaid (obsm['spatial'])")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.legend(markerscale=10)

    ax = axes[1]
    for name, adata in slices.items():
        coords = adata.obsm["spatial"]
        xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
        ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
        rect = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                              fill=False, edgecolor=colors[name], linewidth=2, label=name)
        ax.add_patch(rect)
        ax.plot((xmin + xmax) / 2, (ymin + ymax) / 2, 'x', color=colors[name], markersize=10)
    ax.set_title("Bounding boxes + centroids")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.invert_yaxis()
    ax.legend()

    for i, (name, adata) in enumerate(slices.items()):
        ax = axes[2]
        coords = adata.obsm["spatial"]
        if adata.n_obs > 50000:
            ax.hexbin(coords[:, 0], coords[:, 1], gridsize=80, cmap="Greens" if "Xen" in name else "Oranges",
                      alpha=0.5, mincnt=1)
        else:
            ax.scatter(coords[:, 0], coords[:, 1], s=0.3, alpha=0.3, c=colors[name], label=name)
    ax.set_title("All slices (hexbin for dense)")
    ax.set_aspect("equal")
    ax.invert_yaxis()

    plt.tight_layout()
    plt.show()
    print("\nSaved coordinate_space_comparison.png")

    inspect_spatial(visium_v2, "Visium V2")
    inspect_spatial(visium_hd_16, "Visium HD 16um")
    inspect_spatial(xenium, "Xenium")

    check_image_coordinate_system_tol(visium_v2, "Visium V2")
    check_image_coordinate_system_tol(visium_hd_16, "Visium HD 16um")
    check_image_coordinate_system_tol(xenium, "Xenium")

    plot_he_with_coords(visium_v2, title="Visium V2", s=6, alpha=0.5)
    plot_he_with_coords(visium_hd_16, title="Visium HD 16um", s=1, alpha=0.25)
    plot_he_with_coords(xenium, title="Xenium", s=1, alpha=0.15)


if __name__ == "__main__":
    build_xenium()
    run_qc()
