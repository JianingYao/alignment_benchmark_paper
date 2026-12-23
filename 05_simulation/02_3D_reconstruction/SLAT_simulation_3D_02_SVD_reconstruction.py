"""Reconstruct simulated Spot 3D SLAT coordinates from Jan's saved matches.

Uses the same unweighted, no-scaling SVD rigid fit as the mouse cortex
SLAT_SVD reconstruction. The original SLAT matching files are read only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np

ROOT = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark')
INPUT_ROOT = ROOT / 'results/sim_data/3D/SLAT'
OUTPUT_ROOT = ROOT / 'final_result/sim_analysis/3D/SLAT_SVD'


def fit_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return rotation/reflection and translation for source @ R + t."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    x, y = source - source_center, target - target_center
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError('Matched points do not span a 2D plane')
    u, _, vt = np.linalg.svd(x.T @ y)
    rotation = u @ vt  # Reflection allowed, matching the real-data reconstruction.
    translation = target_center - source_center @ rotation
    return rotation, translation


def reconstruct(adata: ad.AnnData) -> dict:
    ids = adata.obs['slice_id'].astype(str).to_numpy()
    order = sorted(set(ids), key=int)
    if order != [str(i) for i in range(10)]:
        raise ValueError(f'Expected slices 0 through 9; found {order}')
    xy = np.asarray(adata.obsm['spatial'], dtype=np.float64)
    match_xy = np.asarray(adata.obsm['spatial_match_prev'], dtype=np.float64)
    if xy.shape != (adata.n_obs, 2) or match_xy.shape != xy.shape:
        raise ValueError('Expected two-dimensional spatial and spatial_match_prev coordinates')
    if not np.isfinite(xy).all():
        raise ValueError('Original coordinates contain nonfinite values')

    aligned = xy.copy()
    transforms = {
        '0': {'reference': '0', 'rotation': np.eye(2).tolist(),
              'translation': [0.0, 0.0], 'determinant': 1.0}
    }
    for i in range(1, len(order)):
        sid, previous = order[i], order[i - 1]
        ref = np.flatnonzero(ids == previous)
        moving = np.flatnonzero(ids == sid)
        obs = adata.obs.iloc[moving]
        index_values = obs['match_prev_idx'].to_numpy(dtype=float)
        if not np.isfinite(index_values).all() or not np.equal(index_values, np.floor(index_values)).all():
            raise ValueError(f'{sid}: missing or noninteger match_prev_idx')
        indices = index_values.astype(int)
        if not (obs['match_prev_slice'].astype(str) == previous).all():
            raise ValueError(f'{sid}: match_prev_slice is not {previous}')
        if (indices < 0).any() or (indices >= len(ref)).any():
            raise ValueError(f'{sid}: match_prev_idx is out of range')
        if not np.allclose(match_xy[moving], xy[ref[indices]], rtol=1e-7, atol=1e-7):
            raise ValueError(f'{sid}: stored partner coordinates disagree with match indices')

        target = aligned[ref[indices]]
        rotation, translation = fit_transform(xy[moving], target)
        aligned[moving] = xy[moving] @ rotation + translation
        determinant = float(np.linalg.det(rotation))
        transforms[sid] = {
            'reference': previous, 'n_matches': len(moving),
            'rotation': rotation.tolist(), 'translation': translation.tolist(),
            'determinant': determinant, 'reflection': determinant < 0,
            'matched_point_rmse': float(np.sqrt(np.mean(np.sum((aligned[moving] - target) ** 2, axis=1)))),
        }
        print(f'{sid} -> {previous}: {len(moving)} matches, det={determinant:.3f}', flush=True)

    adata.obsm['align_spatial'] = aligned
    adata.uns['slat_svd'] = {
        'parameters': {
            'method': 'SLAT correspondence + SVD',
            'matching': 'all saved forward match_prev_idx, equal weights',
            'allow_reflection': True, 'confidence_filter': False, 'scaling': False,
            'coordinate_convention': 'align_spatial = spatial @ rotation + translation',
            'reference_slice': '0', 'slice_order': order,
            'transform_frame': 'original slice to slice 0 coordinate frame',
        },
        'transforms': transforms,
    }
    return transforms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis', choices=('X', 'Y', 'Z', 'all'), default='all')
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    axes = 'XYZ' if args.axis == 'all' else args.axis
    for axis in axes:
        dataset = f'spots_{axis}'
        source = INPUT_ROOT / dataset / 'adata_results' / f'SLAT_{dataset}_3D_reconstruction.h5ad'
        destination = args.output_root / dataset / f'SLAT_SVD_{dataset}_3D_reconstruction.h5ad'
        metadata = destination.with_suffix('.json')
        if not source.is_file():
            raise FileNotFoundError(source)
        if destination.exists() or destination.is_symlink() or metadata.exists():
            raise FileExistsError(f'Refusing to overwrite existing result: {destination}')
        print(f'Reading {source}', flush=True)
        adata = ad.read_h5ad(source)
        transforms = reconstruct(adata)
        destination.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(destination)
        metadata.write_text(json.dumps({
            'source': str(source), 'output': str(destination), 'n_obs': adata.n_obs,
            'n_slices': 10, 'reference_slice': '0', 'transforms': transforms,
        }, indent=2) + '\n')
        print(f'Saved {destination}', flush=True)

if __name__ == '__main__':
    main()
