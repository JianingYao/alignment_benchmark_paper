#!/usr/bin/env python

from pathlib import Path
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from statsmodels import robust
import spotsweeper.local_outliers as lo
import spotsweeper.plot_QC as plot_QC
import spotsweeper.plot_QCpdf as pdf
import gzip
import os
import shutil


def unzip_into_adata(data_path, library_id=None):
    """Read the feature matrix and spatial metadata from a Space Ranger output directory."""
    data_path = Path(data_path)
    spatial_path = data_path / "spatial"

    for gz_file in spatial_path.glob("*.gz"):
        out_file = gz_file.with_suffix('')
        print(f"Unzipping {gz_file.name} -> {out_file.name}")
        with gzip.open(gz_file, 'rb') as f_in, open(out_file, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_file.unlink()

    parquet_file = spatial_path / "tissue_positions.parquet"
    csv_file = spatial_path / "tissue_positions_list.csv"
    if parquet_file.exists() and not csv_file.exists():
        print(f"Converting {parquet_file.name} → {csv_file.name}")
        df = pd.read_parquet(parquet_file)
        expected_cols = [
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres"
        ]
        df = df[expected_cols]
        df.to_csv(csv_file, index=False, header=False)

    print(f"Reading Visium HD data from: {data_path}")
    adata = sc.read_visium(
        path=str(data_path),
        count_file="filtered_feature_bc_matrix.h5",
        library_id=library_id,
        load_images=True
    )

    return adata


def mad_based_cutoffs(x, direction="both", log=False, nmads=3):
    """Compute one- or two-sided cutoffs in units of median absolute deviation."""
    x = np.array(x)
    if log:
        x = np.log1p(x)

    med = np.median(x)
    mad = robust.mad(x, c=1)
    lower = med - nmads * mad
    upper = med + nmads * mad

    if log:
        lower, upper = np.expm1(lower), np.expm1(upper)

    if direction == "lower":
        return lower
    elif direction == "higher":
        return upper
    else:
        return lower, upper


def prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-"):
    mask1 = ~adata.var_names.str.startswith(Gene1Pattern)
    mask2 = ~adata.var_names.str.startswith(Gene2Pattern)
    keep = mask1 & mask2
    adata._inplace_subset_var(keep)
    return adata

sample_files = {
    "Visium_HD_Human_Colon_Cancer_P1": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P1/binned_outputs/square_016um",
    "Visium_HD_Human_Colon_Cancer_P2": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2/binned_outputs/square_016um",
    "Visium_HD_Human_Colon_Cancer_P5": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P5/binned_outputs/square_016um",
    "Visium_HD_Human_Colon_Normal_P3": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium_hd/Visium_HD_Human_Colon_Normal_P3/binned_outputs/square_016um",
    "Visium_HD_Human_Colon_Normal_P5": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium_hd/Visium_HD_Human_Colon_Normal_P5/binned_outputs/square_016um"
}

adata_dict = {}

for sample_name, data_path in sample_files.items():

    print(f"Loading {sample_name}")
    adata = unzip_into_adata(data_path, library_id=None)

    adata.var_names_make_unique()
    print("Raw shape:", adata.shape)

    if "in_tissue" not in adata.obs:
        raise ValueError(f"{sample_name}: 'in_tissue' missing in .obs")

    before = adata.n_obs
    adata = adata[adata.obs["in_tissue"] == 1].copy()
    after = adata.n_obs
    print(f"Spots retained after in_tissue filter: {after}/{before}")

    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    adata.obs["region"] = "sample1"
    lo.local_outliers(adata, metric="total_counts", sample_key="region", direction="lower", log=True)
    lo.local_outliers(adata, metric="n_genes_by_counts", sample_key="region", direction="lower", log=True)
    adata.obs.rename(columns={"n_genes_by_counts_outliers": "n_genes_outliers"}, inplace=True)
    lo.local_outliers(adata, metric="pct_counts_mt", sample_key="region", direction="higher", log=False)
    adata.obs.rename(columns={"pct_counts_mt_outliers": "mt_outliers"}, inplace=True)

    sc.pl.spatial(
        adata,
        img_key="hires",
        color=["total_counts_outliers", "n_genes_outliers", "mt_outliers"],
        size=1.5,
        title=f"{sample_name}: Spotsweeper outliers",
        show=False,
    )
    plt.show()
    plt.close()

    # Keep only spots that pass all three outlier filters
    before = adata.n_obs
    adata = adata[
        (~adata.obs["total_counts_outliers"]) &
        (~adata.obs["n_genes_outliers"]) &
        (~adata.obs["mt_outliers"]),
        :
    ].copy()
    after = adata.n_obs
    print(f"Remaining spots after Spotsweeper QC: {after}/{before}")

    sc.pp.filter_genes(adata, min_cells=3)
    print("Shape after filter_genes(min_cells=3):", adata.shape)

    prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-")
    print("Shape after removing ERCC/MT genes:", adata.shape)
    sc.pl.spatial(
        adata,
        img_key="hires",
        title=f"{sample_name} annotation (post-QC)",
        show=False,
    )
    plt.show()
    plt.close()
    print(f"Saved annotation plot")

    adata_dict[sample_name] = {
        "adata": adata}

output_dir= "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd"

for sample_name, data in adata_dict.items():
    adata = data["adata"]

    output_path = os.path.join(output_dir, f"{sample_name}_qc_filtered_16_um.h5ad")
    adata.write(output_path)
    print(f"  → Would save to: {output_path}")
