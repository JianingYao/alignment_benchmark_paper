from pathlib import Path
import argparse
from datetime import datetime, timezone
import importlib.metadata as md
import json
import re

import anndata as ad
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark')
INPUT = ROOT / 'results/mouse_cortex_3D/SLAT/SLAT_mouse_motor_cortex.h5ad'
RESULTS = ROOT / 'final_result/mouse_cortex_3D/SLAT_SVD'
PLOTS = ROOT / 'plots/mouse_cortex_3D/SLAT_SVD'
Z_SPACING = 20


def fit_transform(source, target):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    x, y = source - source_center, target - target_center
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError('Matched points do not span a 2D plane.')
    u, _, vt = np.linalg.svd(x.T @ y)
    rotation = u @ vt
    translation = target_center - source_center @ rotation
    return rotation, translation


def reconstruct(adata):
    ids = adata.obs['slice_id'].astype(str).to_numpy()
    order = sorted(set(ids), key=lambda s: int(re.search(r'slice(\d+)$', s)[1]))
    xy = np.asarray(adata.obsm['spatial'], dtype=float)[:, :2]
    if not np.isfinite(xy).all():
        raise ValueError('Input spatial coordinates contain nonfinite values.')
    aligned = xy.copy()
    z_index = np.zeros(adata.n_obs, dtype=int)
    transforms = {order[0]: {'reference': order[0], 'rotation': np.eye(2).tolist(),
                            'translation': [0.0, 0.0], 'determinant': 1.0}}
    for i, sid in enumerate(order[1:], 1):
        previous = order[i - 1]
        ref = np.flatnonzero(ids == previous)
        moving = np.flatnonzero(ids == sid)
        obs = adata.obs.iloc[moving]
        index_values = obs['match_prev_idx'].to_numpy(dtype=float)
        if not np.isfinite(index_values).all() or not np.equal(index_values, np.floor(index_values)).all():
            raise ValueError(f'{sid}: invalid correspondence indices.')
        indices = index_values.astype(int)
        if not (obs['match_prev_slice'].astype(str) == previous).all() or (indices < 0).any() or (indices >= len(ref)).any():
            raise ValueError(f'{sid}: correspondence does not reference {previous}.')
        stored = np.asarray(adata.obsm['spatial_match_prev'])[moving, :2]
        if not np.allclose(stored, xy[ref[indices]], rtol=1e-7, atol=1e-7):
            raise ValueError(f'{sid}: saved partner coordinates disagree with indexed coordinates.')
        target = aligned[ref[indices]]
        rotation, translation = fit_transform(xy[moving], target)
        aligned[moving] = xy[moving] @ rotation + translation
        z_index[moving] = i
        determinant = float(np.linalg.det(rotation))
        transforms[sid] = {
            'reference': previous, 'n_matches': len(moving),
            'rotation': rotation.tolist(), 'translation': translation.tolist(),
            'determinant': determinant, 'reflection': determinant < 0,
            'matched_point_rmse': float(np.sqrt(np.mean(np.sum((aligned[moving] - target) ** 2, axis=1)))),
        }
        print(f'[{i}/{len(order)-1}] {sid} -> {previous}; matches={len(moving)}; det={determinant:.0f}', flush=True)
    adata.obsm['align_spatial'] = aligned
    adata.obs['z_height'] = z_index
    adata.obsm['spatial_3D_original'] = np.column_stack((xy, z_index * Z_SPACING))
    adata.obsm['spatial_3D'] = np.column_stack((aligned, z_index * Z_SPACING))
    return order, transforms


def plot_3d(adata, label, output):
    labels = adata.obs[label].astype('string').fillna('Unannotated').astype(str)
    categories = sorted(labels.unique())
    colors = plt.get_cmap('tab20' if len(categories) <= 20 else 'gist_ncar')(
        np.linspace(0, 1, len(categories)))
    xyz = adata.obsm['spatial_3D']
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    for category, color in zip(categories, colors):
        points = xyz[labels.to_numpy() == category]
        ax.scatter(*points.T, s=0.3, color=color, alpha=0.7, linewidths=0, depthshade=False)
    ax.view_init(elev=20, azim=-60)
    ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1))
    ax.set_axis_off()
    ax.set_title(f'SLAT correspondence + SVD: {label}')
    handles = [Line2D([], [], marker='o', linestyle='', color=c, label=k, markersize=5)
               for k, c in zip(categories, colors)]
    fig.legend(handles=handles, loc='lower center', ncol=min(4, len(categories)), frameon=False)
    fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.18)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=INPUT)
    args = parser.parse_args()
    adata = ad.read_h5ad(args.input)
    order, transforms = reconstruct(adata)
    parameters = {
        'method': 'SLAT correspondence + SVD', 'allow_reflection': True,
        'matching': 'all saved forward match_prev_idx, equal weights',
        'confidence_filter': False, 'scaling': False,
        'coordinate_convention': 'align_spatial = spatial @ rotation + translation',
        'transform_frame': 'original slice to first-slice coordinate frame',
        'slice_order': order, 'reference_slice': order[0],
        'z_spacing': Z_SPACING, 'z_role': 'display only',
        'camera_elevation': 20, 'camera_azimuth': -60,
    }
    adata.uns['slat_svd'] = {'parameters': parameters, 'transforms': transforms}
    RESULTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    logs = RESULTS / 'logs'
    logs.mkdir(exist_ok=True)
    output = RESULTS / 'aligned_mouse_motor_cortex_SLAT_SVD.h5ad'
    if output.is_symlink():
        raise ValueError(f'Refusing to overwrite symlink: {output}')
    adata.write_h5ad(output)
    plots = []
    for label in ('spatial_domain', 'subclass'):
        path = PLOTS / f'mouse_motor_cortex_SLAT_SVD_aligned_{label}_3D.png'
        plot_3d(adata, label, path)
        plots.append(str(path))
    log = {'status': 'completed', 'finished_at': datetime.now(timezone.utc).isoformat(),
           'input': str(args.input), 'anndata_output': str(output), 'plots': plots,
           'n_cells': adata.n_obs, 'n_genes': adata.n_vars,
           'parameters': parameters, 'transforms': transforms,
           'software_versions': {name: md.version(name) for name in ('anndata', 'numpy', 'matplotlib')}}
    (logs / 'SLAT_SVD_mouse_motor_cortex_run.json').write_text(json.dumps(log, indent=2))
    print(f'Saved AnnData: {output}', flush=True)
    for path in plots:
        print(f'Saved plot: {path}', flush=True)

if __name__ == '__main__':
    main()
