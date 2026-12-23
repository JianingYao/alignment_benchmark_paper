#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def print_header(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def download_and_report(label: str, func, *args, **kwargs):
    print_header(label)
    result = func(*args, **kwargs)

    if isinstance(result, list):
        print(f"Downloaded / found {len(result)} files:")
        for p in result:
            print("  ", p)
    else:
        print("Downloaded / found:")
        print("  ", result)

    return result


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Download Allen-CCF-2020 atlas files and Zhuang-ABCA-1/2/3/4 "
            "MERFISH data using the official Allen ABC Atlas AbcProjectCache."
        )
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default="/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/ccf",
        help="Local ABC Atlas cache directory.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force redownload even if the file already exists.",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Skip file hash checking. Useful on HPC if hash checking is slow.",
    )
    parser.add_argument(
        "--no-verify-load",
        action="store_true",
        help="Skip lightweight verification of metadata/expression files.",
    )
    args = parser.parse_args()

    from abc_atlas_access.abc_atlas_cache.abc_project_cache import AbcProjectCache

    base_dir = Path(args.base_dir).expanduser().resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    print_header("Initialize ABC Atlas cache")
    print("Base directory:", base_dir)

    abc_cache = AbcProjectCache.from_cache_dir(base_dir)

    abc_cache.load_latest_manifest()
    print("Current manifest:", abc_cache.current_manifest)

    datasets = [
        "Zhuang-ABCA-1",
        "Zhuang-ABCA-2",
        "Zhuang-ABCA-3",
        "Zhuang-ABCA-4",
    ]

    ccf_dataset = "Allen-CCF-2020"
    taxonomy_dataset = "WMB-taxonomy"

    summary = {
        "base_dir": str(base_dir),
        "manifest": str(abc_cache.current_manifest),
        "datasets": datasets,
        "downloaded_files": {},
    }

    print_header("Available Allen-CCF-2020 image volume files")
    print(abc_cache.list_image_volume_files(ccf_dataset))

    summary["downloaded_files"][ccf_dataset] = {}

    ccf_img_paths = download_and_report(
        "Download Allen-CCF-2020 image volumes",
        abc_cache.get_directory_image_volumes,
        ccf_dataset,
    )
    summary["downloaded_files"][ccf_dataset]["image_volumes"] = [
        str(p) for p in ccf_img_paths
    ]

    ccf_meta_paths = download_and_report(
        "Download Allen-CCF-2020 metadata",
        abc_cache.get_directory_metadata,
        ccf_dataset,
    )
    summary["downloaded_files"][ccf_dataset]["metadata"] = [
        str(p) for p in ccf_meta_paths
    ]

    print_header("Available WMB-taxonomy metadata files")
    print(abc_cache.list_metadata_files(taxonomy_dataset))

    taxonomy_paths = download_and_report(
        "Download WMB-taxonomy metadata",
        abc_cache.get_directory_metadata,
        taxonomy_dataset,
    )
    summary["downloaded_files"][taxonomy_dataset] = {
        "metadata": [str(p) for p in taxonomy_paths]
    }

    for d in datasets:
        print_header(f"Processing {d}")

        summary["downloaded_files"][d] = {}

        print_header(f"{d}: available metadata files")
        print(abc_cache.list_metadata_files(d))

        meta_paths = download_and_report(
            f"{d}: download all metadata",
            abc_cache.get_directory_metadata,
            d,
        )
        summary["downloaded_files"][d]["metadata"] = [str(p) for p in meta_paths]

        # CCF coordinates are stored as metadata under Zhuang-ABCA-X-CCF.
        d_ccf = f"{d}-CCF"
        print_header(f"{d_ccf}: available metadata files")
        print(abc_cache.list_metadata_files(d_ccf))

        ccf_coord_paths = download_and_report(
            f"{d_ccf}: download CCF coordinate metadata",
            abc_cache.get_directory_metadata,
            d_ccf,
        )
        summary["downloaded_files"][d]["ccf_coordinates"] = [
            str(p) for p in ccf_coord_paths
        ]

        print_header(f"{d}: available expression matrix files")
        expression_files = abc_cache.list_expression_matrix_files(d)
        print(expression_files)

        expression_paths = []
        for file_name in expression_files:
            p = download_and_report(
                f"{d}: download expression matrix {file_name}",
                abc_cache.get_file_path,
                directory=d,
                file_name=file_name,
                force_download=args.force_download,
                skip_hash_check=args.skip_hash_check,
            )
            expression_paths.append(p)

        summary["downloaded_files"][d]["expression_matrices"] = [
            str(p) for p in expression_paths
        ]

    if not args.no_verify_load:
        print_header("Verification: load small metadata tables")

        parcellation = abc_cache.get_metadata_dataframe(
            directory=ccf_dataset,
            file_name="parcellation_to_parcellation_term_membership_acronym",
        )
        print("Allen CCF parcellation metadata shape:", parcellation.shape)
        print(parcellation.head())

        cluster_details = abc_cache.get_metadata_dataframe(
            directory=taxonomy_dataset,
            file_name="cluster_to_cluster_annotation_membership_pivoted",
            keep_default_na=False,
        )
        print("WMB taxonomy cluster annotation shape:", cluster_details.shape)
        print(cluster_details.head())

        print_header("Verification: load Zhuang metadata and CCF coordinates")

        for d in datasets:
            print(f"\n--- {d} ---")

            cell = abc_cache.get_metadata_dataframe(
                directory=d,
                file_name="cell_metadata",
                dtype={"cell_label": str},
            )
            print("cell_metadata shape:", cell.shape)
            print("columns:", list(cell.columns))

            ccf = abc_cache.get_metadata_dataframe(
                directory=f"{d}-CCF",
                file_name="ccf_coordinates",
                dtype={"cell_label": str},
            )
            print("ccf_coordinates shape:", ccf.shape)
            print("columns:", list(ccf.columns))

            n_sections = cell["brain_section_label"].nunique()
            print("number of sections:", n_sections)

            import anndata as ad

            expression_files = abc_cache.list_expression_matrix_files(d)
            for file_name in expression_files:
                path = abc_cache.get_file_path(directory=d, file_name=file_name)
                adata = ad.read_h5ad(path, backed="r")
                print(f"{file_name}: shape={adata.shape}, path={path}")
                adata.file.close()

    summary_path = base_dir / "download_summary_zhuang_abca_1_4_ccf.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print_header("Done")
    print("All files are under:")
    print(base_dir)
    print("Summary JSON:")
    print(summary_path)

if __name__ == "__main__":
    main()
