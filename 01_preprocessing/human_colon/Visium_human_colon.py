#!/usr/bin/env python

from pathlib import Path
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from statsmodels import robust
import spotsweeper.local_outliers as lo
import spotsweeper.plot_QC as plot_QC
import spotsweeper.plot_QCpdf as pdf
import gzip
import os
import shutil
import anndata as ad


def unzip_into_adata(data_path):
    """Read the feature matrix and spatial metadata from a Space Ranger output directory."""
    data_path = Path(data_path)
    spatial_path = data_path / "spatial"

    for gz_file in spatial_path.glob("*.gz"):
        out_file = gz_file.with_suffix('')
        print(f"Unzipping {gz_file.name} -> {out_file.name}")
        with gzip.open(gz_file, 'rb') as f_in:
            with open(out_file, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        gz_file.unlink()

    adata = sc.read_visium(path=str(data_path))

    return adata


def mad_based_cutoffs(x, direction="both", log=False, nmads=6):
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


def local_outliers_spotsweeper(adata, metric="total_counts", sample_key="region"):
    lo.local_outliers(adata, metric = metric, sample_key = "region")

    return adata


def plot_qc_metrics(adata, thresholds, sample_name=None, bins=100):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    sns.histplot(np.log1p(adata.obs["total_counts"]), bins=bins, ax=axs[0], color="steelblue")
    axs[0].set_title("log(total_counts)")
    axs[0].axvline(np.log1p(thresholds["low_total"]), color="red", linestyle="--", label="Low")
    axs[0].axvline(np.log1p(thresholds["high_total"]), color="green", linestyle="--", label="High")
    axs[0].legend()

    sns.histplot(np.log1p(adata.obs["n_genes_by_counts"]), bins=bins, ax=axs[1], color="steelblue")
    axs[1].set_title("log(n_genes_by_counts)")
    axs[1].axvline(np.log1p(thresholds["low_genes"]), color="red", linestyle="--", label="Low")
    axs[1].legend()

    sns.histplot(adata.obs["pct_counts_mt"], bins=bins, ax=axs[2], color="steelblue")
    axs[2].set_title("pct_counts_mt")
    axs[2].axvline(thresholds["high_mt"], color="orange", linestyle="--", label="High")
    axs[2].legend()

    if sample_name:
        fig.suptitle(f"QC metrics for {sample_name}", fontsize=16)

    plt.tight_layout()
    plt.show()


def prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-"):
    mask1 = ~adata.var_names.str.startswith(Gene1Pattern)
    mask2 = ~adata.var_names.str.startswith(Gene2Pattern)
    keep = mask1 & mask2
    adata._inplace_subset_var(keep)
    return adata

sample_files = {
    "Visium_V2_Human_Colon_Cancer_P2": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2",
    "Visium_V2_Human_Colon_Normal_P3": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium/Visium_V2_Human_Colon_Normal_P3",
    "Visium_V2_Human_Colon_Normal_P5": "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/human_colon_visium/Visium_V2_Human_Colon_Normal_P5"}

adata_dict = {}

for sample_name, data_path in sample_files.items():

    print(f"Loading {sample_name}")
    adata = unzip_into_adata(data_path)

    adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=float)

    adata.var_names_make_unique()
    print("Raw shape:", adata.shape)

    if "in_tissue" not in adata.obs:
        raise ValueError(f"{sample_name}: 'in_tissue' missing in .obs")

    before = adata.n_obs
    adata.obs["in_tissue"] = adata.obs["in_tissue"].astype(int)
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

output_dir= "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium"

for sample_name, data in adata_dict.items():
    adata = data["adata"]

    output_path = os.path.join(output_dir, f"{sample_name}_qc_filtered.h5ad")
    adata.write(output_path)
    print(f"  → Would save to: {output_path}")
