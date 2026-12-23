# modified from Vani's Visium_dlpfc_QC.ipynb
# conda activate ./envs/preprocessing_JM

from pathlib import Path
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import spotsweeper.local_outliers as lo

ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")


def read_annotations(annot_path):
    annot_df = pd.read_csv(
        annot_path,
        sep="\t",
        header=None,
        names=["barcode", "sample_id", "annotation"],
    )
    annot_df["sample_id"] = annot_df["sample_id"].astype(str)
    return annot_df


def prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-"):
    mask1 = ~adata.var_names.str.startswith(Gene1Pattern)
    mask2 = ~adata.var_names.str.startswith(Gene2Pattern)
    keep = mask1 & mask2
    adata._inplace_subset_var(keep)
    return adata


def process_visium_sample(sample_dir, annot_df, counts_dir, out_dir, plot_dir):
    sample_name = sample_dir.name
    print(f"\n=== Processing {sample_name} ===")

    count_files = list(sample_dir.glob("*filtered_feature_*.h5"))
    if not count_files:
        raise FileNotFoundError(f"No filtered_feature_*.h5 file found in {sample_dir}")
    count_file = count_files[0]

    adata = sc.read_visium(
        path=str(sample_dir),
        count_file=str(count_file.name),
    )
    adata.var_names_make_unique()
    print("Raw shape:", adata.shape)

    annot_sub = annot_df[annot_df["sample_id"] == sample_name].copy()
    if annot_sub.empty:
        raise ValueError(f"No annotation rows found for sample_id={sample_name}")

    mapping = dict(zip(annot_sub["barcode"], annot_sub["annotation"]))
    adata.obs["annotation"] = adata.obs_names.map(mapping)

    before = adata.n_obs
    adata = adata[~adata.obs["annotation"].isna(), :].copy()
    after = adata.n_obs
    print(f"Spots retained after matching annotation: {after}/{before}")

    if "in_tissue" not in adata.obs:
        raise ValueError(f"{sample_name}: 'in_tissue' missing in .obs")

    before = adata.n_obs
    adata = adata[adata.obs["in_tissue"] == 1].copy()
    after = adata.n_obs
    print(f"Spots retained after in_tissue filter: {after}/{before}")

    adata.obs["annotation"] = adata.obs["annotation"].astype("category")
    print("Annotation value counts:")
    print(adata.obs["annotation"].value_counts())

    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    adata.obs["region"] = "sample1"
    lo.local_outliers(adata, metric="total_counts", sample_key="region", direction="lower", log=True)
    lo.local_outliers(adata, metric="n_genes_by_counts", sample_key="region", direction="lower", log=True)
    adata.obs.rename(columns={"n_genes_by_counts_outliers": "n_genes_outliers"}, inplace=True)
    lo.local_outliers(adata, metric="pct_counts_mt", sample_key="region", direction="higher", log=False)
    adata.obs.rename(columns={"pct_counts_mt_outliers": "mt_outliers"}, inplace=True)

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

    sc.pp.filter_genes(adata, min_cells=3)
    print("Shape after filter_genes(min_cells=3):", adata.shape)

    prefilter_specialgenes(adata, Gene1Pattern="ERCC", Gene2Pattern="MT-")
    print("Shape after removing ERCC/MT genes:", adata.shape)

    counts_path = counts_dir / f"{sample_name}_preprocessed.h5ad"
    adata.write(counts_path)
    print(f"Saved QC counts to {counts_path}")

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=2000)
    print("Number of HVGs:", adata.var["highly_variable"].sum())
    hvg = adata.var["highly_variable"]
    print("Any ERCC in HVGs?", any(adata.var_names[hvg].str.startswith("ERCC")))
    print("Any MT- in HVGs?", any(adata.var_names[hvg].str.startswith("MT-")))

    out_path = out_dir / f"{sample_name}_preprocessed.h5ad"
    adata.write(out_path)
    print(f"Saved processed AnnData → {out_path}")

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

    return counts_path, out_path


def main(root=ROOT):
    data_dir = root / "processed-data/dlpfc"
    raw_dir = data_dir / "raw"
    counts_dir = data_dir / "Final_processed_non_normalised"
    out_dir = data_dir / "Final_processed_data"
    plot_dir = root / "plots/DLPFC_annotation"
    for folder in (counts_dir, out_dir, plot_dir):
        folder.mkdir(parents=True, exist_ok=True)
    annot_df = read_annotations(root / "raw-data/DLPFC/GSE144136/barcode_level_layer_map.tsv")
    for sample in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        try:
            process_visium_sample(sample, annot_df, counts_dir, out_dir, plot_dir)
        except Exception as exc:
            print(f"Failed on {sample.name}: {exc}")


if __name__ == "__main__":
    main()
