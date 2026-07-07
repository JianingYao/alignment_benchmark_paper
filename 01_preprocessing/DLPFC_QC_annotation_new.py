# modified from Vani's Visium_dlpfc_QC.ipynb
# DLPFC Visium QC + Annotation + Preprocessing
# Raw data: /dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/raw
# Output:   /dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/Final_processed_data
# conda activate ./envs/preprocessing_JM

import os
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import spotsweeper.local_outliers as lo

# Paths
raw_dir = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/raw")
out_dir = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/Final_processed_data")
out_dir.mkdir(parents=True, exist_ok=True)

annot_path = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/DLPFC/GSE144136/barcode_level_layer_map.tsv")
plot_dir = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/plots/DLPFC_annotation")
plot_dir.mkdir(parents=True, exist_ok=True)

# Load manual annotation table
# barcode \t sample_id \t layer_label
annot_df = pd.read_csv(
    annot_path,
    sep="\t",
    header=None,
    names=["barcode", "sample_id", "annotation"],
)
annot_df["sample_id"] = annot_df["sample_id"].astype(str)

# Helper: remove genes starting with ERCC / MT-
def prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-"):
    mask1 = ~adata.var_names.str.startswith(Gene1Pattern)
    mask2 = ~adata.var_names.str.startswith(Gene2Pattern)
    keep = mask1 & mask2
    adata._inplace_subset_var(keep)
    return adata

# Process ONE Visium sample
def process_visium_sample(sample_dir: Path):
    sample_name = sample_dir.name
    print(f"\n=== Processing {sample_name} ===")

    count_files = list(sample_dir.glob("*filtered_feature_*.h5"))
    if not count_files:
        raise FileNotFoundError(f"No filtered_feature_*.h5 file found in {sample_dir}")
    count_file = count_files[0]

    # 1. Read data
    adata = sc.read_visium(
        path=str(sample_dir),
        count_file=str(count_file.name),
    )
    adata.var_names_make_unique()
    print("Raw shape:", adata.shape)

    # 2. Add manual annotation & retain only annotated + in_tissue spots
    # Get annotation rows for this sample
    annot_sub = annot_df[annot_df["sample_id"] == sample_name].copy()
    if annot_sub.empty:
        raise ValueError(f"No annotation rows found for sample_id={sample_name} in {annot_path}")

    # Map barcode -> annotation
    mapping = dict(zip(annot_sub["barcode"], annot_sub["annotation"]))
    adata.obs["annotation"] = adata.obs_names.map(mapping)

    # Keep only spots that appear in the annotation file
    before = adata.n_obs
    adata = adata[~adata.obs["annotation"].isna(), :].copy()
    after = adata.n_obs
    print(f"Spots retained after matching annotation: {after}/{before}")

    # Retain only in_tissue spots
    if "in_tissue" not in adata.obs:
        raise ValueError(f"{sample_name}: 'in_tissue' missing in .obs")

    before = adata.n_obs
    adata = adata[adata.obs["in_tissue"] == 1].copy()
    after = adata.n_obs
    print(f"Spots retained after in_tissue filter: {after}/{before}")

    # Make annotation categorical
    adata.obs["annotation"] = adata.obs["annotation"].astype("category")
    print("Annotation value counts:")
    print(adata.obs["annotation"].value_counts())

    # 3. Compute QC metrics and mitochondrial metrics
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    # Now have: total_counts, n_genes_by_counts, pct_counts_mt in adata.obs

    # 4. Spotsweeper: detect local outliers & retain QC-passing spots
    adata.obs["region"] = "sample1"
    lo.local_outliers(adata, metric="total_counts", sample_key="region", direction="lower", log=True)
    lo.local_outliers(adata, metric="n_genes_by_counts", sample_key="region", direction="lower", log=True)
    adata.obs.rename(columns={"n_genes_by_counts_outliers": "n_genes_outliers"}, inplace=True)
    lo.local_outliers(adata, metric="pct_counts_mt", sample_key="region", direction="higher", log=False)
    adata.obs.rename(columns={"pct_counts_mt_outliers": "mt_outliers"}, inplace=True)

    # Plot Spotsweeper outliers
    fig_out = plot_dir / f"{sample_name}_spotsweeper_outliers.png"
    sc.pl.spatial(
        adata,
        img_key="hires",
        color=["total_counts_outliers", "n_genes_outliers", "mt_outliers"],
        size=1.5,
        title=f"{sample_name}: Spotsweeper outliers",
        show=False,
    )
    plt.savefig(fig_out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Spotsweeper outlier plot → {fig_out}")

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

    # 5. Remove lowly expressed genes + ERCC/MT genes
    sc.pp.filter_genes(adata, min_cells=3)
    print("Shape after filter_genes(min_cells=3):", adata.shape)

    prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-")
    print("Shape after removing ERCC/MT genes:", adata.shape)

    # 6. Normalize, log1p, HVG
    # For some methods we may want to use raw counts, so we will store the normalized data in .raw
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=2000)
    print("Number of HVGs:", adata.var["highly_variable"].sum())
    hvg = adata.var["highly_variable"]
    print("Any ERCC in HVGs?", any(adata.var_names[hvg].str.startswith("ERCC")))
    print("Any MT- in HVGs?", any(adata.var_names[hvg].str.startswith("MT-")))

    # 7. Save processed data
    out_path = out_dir / f"{sample_name}_preprocessed.h5ad"
    adata.write(out_path)
    print(f"Saved processed AnnData → {out_path}")

    # 8. Manual annotation plotting on remaining spots
    fig_annot = plot_dir / f"{sample_name}_annotation.png"
    sc.pl.spatial(
        adata,
        img_key="hires",
        color="annotation",
        title=f"{sample_name} annotation (post-QC)",
        show=False,
    )
    plt.savefig(fig_annot, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved annotation plot → {fig_annot}")

    return out_path

# ------------------------------------------------------------------
# Process ALL samples in the raw directory
# ------------------------------------------------------------------
def process_all_samples(raw_dir, out_dir):
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    sample_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])

    print(f"Found {len(sample_dirs)} samples in {raw_dir}")
    for d in sample_dirs:
        try:
            process_visium_sample(d)
        except Exception as e:
            print(f"Failed on {d.name}: {e}")

if __name__ == "__main__":
    process_all_samples(raw_dir, out_dir)
