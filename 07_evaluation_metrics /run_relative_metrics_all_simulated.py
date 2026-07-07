#!/usr/bin/env python3

import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


DEFAULT_DATASETS = [
    "cell_obs_sectioned_X",
    "cell_obs_sectioned_Y",
    "cell_obs_sectioned_Z",
    "spots_X",
    "spots_Y",
    "spots_Z",
]


def get_xy(adata, key):
    """
    Extract the first two coordinate columns from an AnnData obsm key.
    """
    if key not in adata.obsm:
        raise ValueError(
            f"Missing adata.obsm['{key}']. "
            f"Available keys: {list(adata.obsm.keys())}"
        )

    xy = np.asarray(adata.obsm[key])

    if xy.ndim != 2:
        raise ValueError(
            f"adata.obsm['{key}'] must be a 2D array. "
            f"Found shape: {xy.shape}"
        )

    if xy.shape[1] < 2:
        raise ValueError(
            f"adata.obsm['{key}'] must have at least 2 columns. "
            f"Found shape: {xy.shape}"
        )

    return xy[:, :2].astype(float)


def mse_coordinates(pred_xy, true_xy):
    """
    Calculate mean squared coordinate error.

    MSE = mean(
        (x_pred - x_true)^2 +
        (y_pred - y_true)^2
    )
    """
    if pred_xy.shape != true_xy.shape:
        raise ValueError(
            f"Shape mismatch: predicted {pred_xy.shape}, "
            f"true {true_xy.shape}"
        )

    diff = pred_xy - true_xy
    mse = np.mean(np.sum(diff**2, axis=1))

    return float(mse)


def estimate_similarity_transform(source_xy, target_xy, allow_scale=True):
    """
    Estimate a similarity transform:

        target_xy ≈ scale * source_xy @ R.T + translation

    Returns
    -------
    angle_deg
        Rotation angle in degrees.

    translation
        Translation vector [tx, ty].

    R
        2 x 2 rotation matrix.

    scale
        Estimated scaling factor.
    """
    if source_xy.shape != target_xy.shape:
        raise ValueError(
            f"Shape mismatch: source {source_xy.shape}, "
            f"target {target_xy.shape}"
        )

    source_centroid = source_xy.mean(axis=0)
    target_centroid = target_xy.mean(axis=0)

    source_centered = source_xy - source_centroid
    target_centered = target_xy - target_centroid

    H = source_centered.T @ target_centered
    U, singular_values, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    # Correct reflection if necessary.
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    if allow_scale:
        source_variance = np.sum(source_centered**2)

        if source_variance == 0:
            raise ValueError(
                "Cannot estimate scaling because the source "
                "coordinate variance is zero."
            )

        scale = np.sum(singular_values) / source_variance
    else:
        scale = 1.0

    translation = (
        target_centroid
        - scale * (source_centroid @ R.T)
    )

    angle_rad = np.arctan2(R[1, 0], R[0, 0])
    angle_deg = np.degrees(angle_rad)

    return float(angle_deg), translation, R, float(scale)


def apply_similarity_transform(xy, R, translation, scale):
    """
    Apply a similarity transform to coordinates.
    """
    return scale * (xy @ R.T) + translation


def find_pair_files(pair_dir):
    """
    Find the moving and reference .h5ad files in one pair folder.

    Expected file patterns:
        slice00_to_slice01.h5ad
        slice01_ref.h5ad
    """
    moving_candidates = sorted(
        pair_dir.glob("slice*_to_slice*.h5ad")
    )

    reference_candidates = sorted(
        pair_dir.glob("slice*_ref.h5ad")
    )

    if len(moving_candidates) != 1:
        raise ValueError(
            f"Expected exactly one moving file matching "
            f"'slice*_to_slice*.h5ad' in {pair_dir}, "
            f"but found {len(moving_candidates)}: "
            f"{[path.name for path in moving_candidates]}"
        )

    if len(reference_candidates) != 1:
        raise ValueError(
            f"Expected exactly one reference file matching "
            f"'slice*_ref.h5ad' in {pair_dir}, "
            f"but found {len(reference_candidates)}: "
            f"{[path.name for path in reference_candidates]}"
        )

    return moving_candidates[0], reference_candidates[0]


def evaluate_pair(
    dataset_name,
    pair_dir,
    aligned_key,
    true_key,
    original_key,
    allow_scale,
):
    """
    Evaluate one moving-reference pair.

    Returns one dictionary containing all output metrics.
    """
    moving_path, reference_path = find_pair_files(pair_dir)

    print(f"  Moving file:   {moving_path.name}")
    print(f"  Reference file:{reference_path.name}")

    moving = sc.read_h5ad(moving_path)
    reference = sc.read_h5ad(reference_path)

    # Moving-slice coordinates.
    moving_original = get_xy(moving, original_key)
    moving_aligned = get_xy(moving, aligned_key)
    moving_true = get_xy(moving, true_key)

    # Reference-slice coordinates.
    reference_aligned = get_xy(reference, aligned_key)
    reference_true = get_xy(reference, true_key)

    # ------------------------------------------------------------
    # Absolute coordinate errors.
    # ------------------------------------------------------------
    moving_absolute_mse = mse_coordinates(
        moving_aligned,
        moving_true,
    )

    reference_absolute_mse = mse_coordinates(
        reference_aligned,
        reference_true,
    )

    # ------------------------------------------------------------
    # Learn the anchor transform from the reference slice.
    # ------------------------------------------------------------
    (
        anchor_angle_deg,
        anchor_translation,
        anchor_R,
        anchor_scale,
    ) = estimate_similarity_transform(
        reference_true,
        reference_aligned,
        allow_scale=allow_scale,
    )

    # Transform true coordinates into the aligned reference frame.
    moving_true_relative = apply_similarity_transform(
        moving_true,
        anchor_R,
        anchor_translation,
        anchor_scale,
    )

    reference_true_relative = apply_similarity_transform(
        reference_true,
        anchor_R,
        anchor_translation,
        anchor_scale,
    )

    # ------------------------------------------------------------
    # Anchor-corrected relative errors.
    # ------------------------------------------------------------
    moving_relative_mse = mse_coordinates(
        moving_aligned,
        moving_true_relative,
    )

    reference_anchor_fit_mse = mse_coordinates(
        reference_aligned,
        reference_true_relative,
    )

    # ------------------------------------------------------------
    # Estimate the transform applied to the moving slice.
    # ------------------------------------------------------------
    (
        moving_algorithm_angle_deg,
        moving_algorithm_translation,
        _,
        moving_algorithm_scale,
    ) = estimate_similarity_transform(
        moving_original,
        moving_aligned,
        allow_scale=allow_scale,
    )

    return {
        "dataset": dataset_name,
        "pair": pair_dir.name,
        "status": "success",
        "error": "",

        "moving_file": str(moving_path),
        "reference_file": str(reference_path),

        "moving_n_obs": moving.n_obs,
        "ref_n_obs": reference.n_obs,

        "moving_absolute_mse_loc_aligned_vs_spatial_3d_true_xy":
            moving_absolute_mse,

        "ref_absolute_mse_loc_aligned_vs_spatial_3d_true_xy":
            reference_absolute_mse,

        "moving_relative_mse_anchor_corrected_xy":
            moving_relative_mse,

        "ref_anchor_fit_mse_xy":
            reference_anchor_fit_mse,

        "anchor_rotation_degrees_ref_true_to_ref_aligned":
            anchor_angle_deg,

        "anchor_translation_x":
            float(anchor_translation[0]),

        "anchor_translation_y":
            float(anchor_translation[1]),

        "anchor_scale":
            anchor_scale,

        "moving_algorithm_rotation_degrees_original_to_aligned":
            moving_algorithm_angle_deg,

        "moving_algorithm_translation_x":
            float(moving_algorithm_translation[0]),

        "moving_algorithm_translation_y":
            float(moving_algorithm_translation[1]),

        "moving_algorithm_scale":
            moving_algorithm_scale,
    }


def evaluate_dataset(
    dataset_dir,
    output_dir,
    aligned_key,
    true_key,
    original_key,
    allow_scale,
):
    """
    Evaluate every pair in one dataset and save one combined CSV.
    """
    dataset_name = dataset_dir.name
    pairs_dir = dataset_dir / "pairs"

    print("\n" + "=" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"Pairs directory: {pairs_dir}")
    print("=" * 80)

    if not pairs_dir.exists():
        print(f"WARNING: Pairs directory does not exist: {pairs_dir}")
        return None

    pair_dirs = sorted(
        path
        for path in pairs_dir.glob("pair_*")
        if path.is_dir()
    )

    if not pair_dirs:
        print(f"WARNING: No pair directories found in {pairs_dir}")
        return None

    print(f"Found {len(pair_dirs)} pair directories.")

    results = []

    for pair_index, pair_dir in enumerate(pair_dirs, start=1):
        print(
            f"\n[{dataset_name}] "
            f"Pair {pair_index}/{len(pair_dirs)}: {pair_dir.name}"
        )

        try:
            result = evaluate_pair(
                dataset_name=dataset_name,
                pair_dir=pair_dir,
                aligned_key=aligned_key,
                true_key=true_key,
                original_key=original_key,
                allow_scale=allow_scale,
            )

            results.append(result)

            print(
                "  Moving relative MSE:",
                result["moving_relative_mse_anchor_corrected_xy"],
            )

        except Exception as exc:
            print(f"  ERROR: {exc}")

            traceback.print_exc()

            # Store the failure as a row and continue.
            results.append(
                {
                    "dataset": dataset_name,
                    "pair": pair_dir.name,
                    "status": "failed",
                    "error": str(exc),
                    "moving_file": "",
                    "reference_file": "",
                }
            )

    results_df = pd.DataFrame(results)

    if "pair" in results_df.columns:
        results_df = (
            results_df
            .sort_values("pair")
            .reset_index(drop=True)
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = (
        output_dir
        / f"{dataset_name}_relative_alignment_metrics_all_pairs.csv"
    )

    results_df.to_csv(output_csv, index=False)

    success_count = int(
        (results_df["status"] == "success").sum()
    )

    failed_count = int(
        (results_df["status"] == "failed").sum()
    )

    print("\n" + "-" * 80)
    print(f"Completed dataset: {dataset_name}")
    print(f"Successful pairs: {success_count}")
    print(f"Failed pairs:     {failed_count}")
    print(f"Saved CSV:        {output_csv}")
    print("-" * 80)

    return output_csv


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate relative coordinate alignment metrics "
            "for all simulated INSPIRE pairwise results."
        )
    )

    parser.add_argument(
        "--base_dir",
        default=(
            "/dcs04/hicks/data/multi-sample-alignment-benchmark/"
            "code/vani/INSPIRE/2d_pairwise_stimulated"
        ),
        help=(
            "Directory containing cell_obs_sectioned_X/Y/Z "
            "and spots_X/Y/Z."
        ),
    )

    parser.add_argument(
        "--output_dir",
        default=(
            "/dcs04/hicks/data/multi-sample-alignment-benchmark/"
            "evaluation_result/"
            "simulated_pairwise_relative_metrics/"
            "INSPIRE"
        ),
        help=(
            "Directory where the six combined INSPIRE CSV "
            "files will be saved."
        ),
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Dataset folders to evaluate.",
    )

    parser.add_argument(
        "--aligned_key",
        default="loc_aligned",
        help=(
            "AnnData obsm key containing algorithm-aligned "
            "coordinates."
        ),
    )

    parser.add_argument(
        "--true_key",
        default="spatial_3d_true",
        help=(
            "AnnData obsm key containing ground-truth "
            "simulation coordinates."
        ),
    )

    parser.add_argument(
        "--original_key",
        default="spatial",
        help=(
            "AnnData obsm key containing original input "
            "coordinates."
        ),
    )

    parser.add_argument(
        "--no_scale",
        action="store_true",
        help=(
            "Use a rigid transform without scaling. "
            "By default, similarity transforms allow scaling."
        ),
    )

    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    allow_scale = not args.no_scale

    print("=" * 80)
    print("Running INSPIRE relative alignment metrics")
    print("=" * 80)
    print(f"Base directory:   {base_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Datasets:         {args.datasets}")
    print(f"Aligned key:      {args.aligned_key}")
    print(f"True key:         {args.true_key}")
    print(f"Original key:     {args.original_key}")
    print(f"Allow scaling:    {allow_scale}")
    print("=" * 80)

    generated_csvs = []

    for dataset_name in args.datasets:
        dataset_dir = base_dir / dataset_name

        if not dataset_dir.exists():
            print(
                f"\nWARNING: Dataset directory not found: "
                f"{dataset_dir}"
            )
            continue

        output_csv = evaluate_dataset(
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            aligned_key=args.aligned_key,
            true_key=args.true_key,
            original_key=args.original_key,
            allow_scale=allow_scale,
        )

        if output_csv is not None:
            generated_csvs.append(output_csv)

    print("\n" + "=" * 80)
    print("All requested INSPIRE datasets completed")
    print("=" * 80)

    if generated_csvs:
        print("Generated CSV files:")

        for csv_path in generated_csvs:
            print(f"  {csv_path}")
    else:
        print("No CSV files were generated.")


if __name__ == "__main__":
    main()
