import numpy as np
import pandas as pd
import anndata as ad
from pathlib import Path
import matplotlib.pyplot as plt
import zipfile, tempfile, os
from scipy.io import mmread
from scipy.stats import median_abs_deviation
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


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

    # get level-0 shape without loading it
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
    """
    # crop full-res image to cell bounding box
    if crop:
        pad_x = (coords_px[:, 0].max() - coords_px[:, 0].min()) * crop_pad
        pad_y = (coords_px[:, 1].max() - coords_px[:, 1].min()) * crop_pad
        x_min = max(0, int(coords_px[:, 0].min() - pad_x))
        x_max = min(fullres_w, int(coords_px[:, 0].max() + pad_x))
        y_min = max(0, int(coords_px[:, 1].min() - pad_y))
        y_max = min(fullres_h, int(coords_px[:, 1].max() + pad_y))

        img_full = img_full[y_min:y_max, x_min:x_max]
        coords_px[:, 0] -= x_min
        coords_px[:, 1] -= y_min
        fullres_h, fullres_w = img_full.shape[:2]
    """
    adata.obsm["spatial"] = coords_px

    # lowres
    max_dim_low = 600
    scale_low = max_dim_low / max(fullres_h, fullres_w)
    img_lowres = sk_resize(img_full, (int(fullres_h * scale_low), int(fullres_w * scale_low), 3),
                           anti_aliasing=True, preserve_range=True).astype(np.uint8)

    # hires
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

adata = unzip_into_adata(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_outs.zip",
    image_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_he_image.ome.tif",
    alignment_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_he_imagealignment.csv")

adata.write("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_xenium/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_outs_with_image.h5ad")

