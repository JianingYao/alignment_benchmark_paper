"""Build raw and log2 Zhuang atlases. spatial_ccf_3d stores ML, DV and AP in millimeters."""

import os
import numpy as np
import pandas as pd
import anndata as ad

BASE    = "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/ccf"
OUT_RAW = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/ccf/raw"
OUT_LOG = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/ccf/log2"

DATASETS = ["Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-3", "Zhuang-ABCA-4"]

os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_LOG, exist_ok=True)


def get_paths(ds, normalized):
    suffix = "log2" if normalized else "raw"
    return {
        "h5ad": f"{BASE}/expression_matrices/{ds}/20230830/{ds}-{suffix}.h5ad",
        "meta": f"{BASE}/metadata/{ds}/20241115/cell_metadata.csv",
        "ccf":  f"{BASE}/metadata/{ds}-CCF/20230830/ccf_coordinates.csv",
    }


def build_single(ds, meta, ccf):
    """Join expression, cell metadata and atlas coordinates by cell label."""
    results = {}
    for normalized, label in [(False, "raw"), (True, "log2")]:
        paths = get_paths(ds, normalized)
        print(f"    Loading {label} h5ad...")
        adata = ad.read_h5ad(paths["h5ad"])

        qc_cells = meta.index.intersection(adata.obs_names)
        adata = adata[qc_cells].copy()

        obs_cols = [
            "donor_label", "donor_sex", "donor_genotype",
            "cluster_alias", "high_quality_transfer",
            "x", "y",  # native MERFISH coords
        ]
        adata.obs = adata.obs.join(meta[obs_cols], how="left")

        ccf_renamed = ccf[["x", "y", "z", "parcellation_index"]].rename(
            columns={"x": "ccf_x", "y": "ccf_y", "z": "ccf_z"}
        )
        adata.obs = adata.obs.join(ccf_renamed, how="left")

        adata = adata[adata.obs["ccf_x"].notna()].copy()
        adata = adata[adata.obs["parcellation_index"] != 0].copy()

        # Allen CCF axes (x, y, z) correspond to (AP, DV, ML) in millimeters.
        adata.obs["stereo_AP"] = adata.obs["ccf_x"].values
        adata.obs["stereo_DV"] = adata.obs["ccf_y"].values
        adata.obs["stereo_ML"] = adata.obs["ccf_z"].values

        adata.obs["section_index"] = (
            adata.obs["brain_section_label"].astype(str).astype("category")
        )

        adata.obs = adata.obs.rename(columns={"x": "merfish_x", "y": "merfish_y"})
        adata.obs = adata.obs.drop(columns=["ccf_x", "ccf_y", "ccf_z"])

        adata.obsm["spatial"]         = adata.obs[["merfish_x", "merfish_y"]].values.astype(np.float32)
        adata.obsm["spatial_ccf_2d"]  = adata.obs[["stereo_ML", "stereo_DV"]].values.astype(np.float32)
        adata.obsm["spatial_ccf_3d"]  = adata.obs[["stereo_ML", "stereo_DV", "stereo_AP"]].values.astype(np.float32)

        results[label] = adata

    return results["raw"], results["log2"]

raw_adatas = {}
log_adatas = {}

for ds in DATASETS:
    short = ds.split("-")[-1]
    print(f"\n{'='*60}")
    print(f"Processing {ds}")
    print(f"{'='*60}")

    print("  Loading metadata...")
    meta = pd.read_csv(get_paths(ds, False)["meta"], index_col="cell_label")
    print("  Loading CCF coordinates...")
    ccf  = pd.read_csv(get_paths(ds, False)["ccf"],  index_col="cell_label")
    print(f"  Metadata: {len(meta):,} cells | CCF: {len(ccf):,} cells")

    adata_raw, adata_log = build_single(ds, meta, ccf)

    n_cells  = adata_raw.n_obs
    n_slices = adata_raw.obs["section_index"].nunique()
    ap_min   = adata_raw.obs["stereo_AP"].min()
    ap_max   = adata_raw.obs["stereo_AP"].max()
    print(f"  Result: {n_cells:,} cells | {n_slices} slices | AP {ap_min:.2f}–{ap_max:.2f} mm")

    for adata, out_dir, label in [
        (adata_raw, OUT_RAW, "raw"),
        (adata_log, OUT_LOG, "log2"),
    ]:
        out_path = f"{out_dir}/adata_{short}.h5ad"
        print(f"  Writing {label}: {out_path}...")
        adata.write_h5ad(out_path)

    raw_adatas[short] = adata_raw
    log_adatas[short] = adata_log

print(f"\n{'='*60}")
print("Building combined atlas (all 4 datasets)")
print(f"{'='*60}")

for adatas, out_dir, label in [
    (raw_adatas, OUT_RAW, "raw"),
    (log_adatas, OUT_LOG, "log2"),
]:
    adata_all = ad.concat(
        list(adatas.values()),
        join="inner",
        label="dataset",
        keys=list(adatas.keys()),
        index_unique="-",
    )
    adata_all.obs_names_make_unique()
    adata_all.obs["section_index"] = (
        adata_all.obs["section_index"].astype(str).astype("category")
    )
    adata_all.obsm["spatial"]        = adata_all.obs[["merfish_x", "merfish_y"]].values.astype(np.float32)
    adata_all.obsm["spatial_ccf_2d"] = adata_all.obs[["stereo_ML", "stereo_DV"]].values.astype(np.float32)
    adata_all.obsm["spatial_ccf_3d"] = adata_all.obs[["stereo_ML", "stereo_DV", "stereo_AP"]].values.astype(np.float32)

    out_path = f"{out_dir}/adata_ABCA_all.h5ad"
    print(f"  Writing {label} combined: {out_path}...")
    adata_all.write_h5ad(out_path)
    print(f"  Done: {adata_all.n_obs:,} cells, {adata_all.obs['section_index'].nunique()} slices")

print(f"\n{'='*60}")
print("Summary")
print(f"{'='*60}")
for short, adata in raw_adatas.items():
    n_slices = adata.obs["section_index"].nunique()
    print(f"  adata_{short}.h5ad   {adata.n_obs:>9,} cells   {n_slices:>3} slices  →  raw/ and log2/")
print(f"\n  Output dirs:")
print(f"    {OUT_RAW}")
print(f"    {OUT_LOG}")
