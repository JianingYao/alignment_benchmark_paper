#!/usr/bin/env python3
"""Cell-only simulation pairwise alignment following the mouse MERFISH pipeline."""
import argparse
from pathlib import Path

ROOT = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True,
                        choices=[f'cell_obs_sectioned_{axis}' for axis in 'XYZ'])
    return parser.parse_args()


def main():
    args = parse_args()
    import inspect
    import itertools
    import json
    import random
    import importlib.metadata as md
    from datetime import datetime
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import anndata as ad
    import torch
    from STalign import STalign

    input_path = ROOT / 'processed-data/simulation' / f'{args.dataset}.h5ad'
    result_dir = ROOT / 'results/sim_analysis/pairwise/STalign' / args.dataset
    plot_dir = ROOT / 'plots/sim_analysis/pairwise/STalign' / args.dataset
    original_dir = ROOT / 'plots/sim_analysis/pairwise/simulation_annotation/STalign' / args.dataset
    log_dir = result_dir / 'logs'
    for directory in (result_dir, plot_dir, original_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    seed = 0
    params = dict(niter=10000, epV=50, device=device)
    defaults = {k: v.default for k, v in inspect.signature(STalign.LDDMM).parameters.items()
                if v.default is not inspect.Parameter.empty}
    defaults.update(params)
    versions = {k: md.version(k) for k in ('STalign', 'anndata', 'numpy', 'torch', 'matplotlib')}
    adata = ad.read_h5ad(input_path)
    order = sorted(adata.obs['slice_id'].unique(), key=float)
    pairs = list(itertools.combinations(order, 2))
    labels = ('domain_true', 'cell_type_true')
    palettes = {}
    for label in labels:
        categories = sorted(adata.obs[label].astype(str).unique())
        colors = plt.get_cmap('tab20', len(categories))
        palettes[label] = {value: colors(i) for i, value in enumerate(categories)}

    def overlay(models, coords, path, title, label=None):
        fig, ax = plt.subplots(figsize=(7, 7))
        if label is None:
            for a, xy in zip(models, coords):
                sid = str(a.obs['slice_id'].iloc[0])
                ax.scatter(xy[:, 0], xy[:, 1], s=1, alpha=0.2, label=f'slice {sid}')
        else:
            for category, color in palettes[label].items():
                for i, (a, xy) in enumerate(zip(models, coords)):
                    mask = a.obs[label].astype(str).to_numpy() == category
                    ax.scatter(xy[mask, 0], xy[mask, 1], s=1, alpha=0.3,
                               color=color, label=category if i == 0 else None)
        ax.set(title=title, xlabel='x (µm)', ylabel='y (µm)')
        ax.set_aspect('equal')
        ax.legend(markerscale=6, fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    for index, (sid1, sid2) in enumerate(pairs, 1):
        tag = f'{args.dataset}_slice{sid1}-slice{sid2}_STalign'
        output = result_dir / f'aligned_{tag}.h5ad'
        log_path = log_dir / f'{tag}.json'
        if log_path.exists():
            old = json.loads(log_path.read_text())
            paths = [output, *map(Path, old.get('plots', []))]
            if (old.get('status') == 'completed'
                    and old.get('initialization') == 'input coordinates; no initial translation'
                    and all(p.is_file() and p.stat().st_size for p in paths)):
                print(f'[{index}/{len(pairs)}] Skipping completed {tag}', flush=True)
                continue
        print(f'[{index}/{len(pairs)}] Aligning {tag}', flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device != 'cpu':
            torch.cuda.manual_seed_all(seed)
        record = dict(status='running', input=str(input_path), source_slice=str(sid1),
                      target_slice=str(sid2), started_at=datetime.now().astimezone().isoformat(),
                      seed=seed, software_versions=versions, lddmm_parameters=defaults,
                      rasterization=dict(dx=30, blur=1.5), initialization='input coordinates; no initial translation',
                      expression='input X preserved; no normalization/log1p/filtering',
                      coordinate_key='align_spatial',
                      gpu=torch.cuda.get_device_name(0) if device != 'cpu' else None)
        log_path.write_text(json.dumps(record, indent=2, default=str))
        try:
            models = [adata[adata.obs['slice_id'] == sid].copy() for sid in (sid1, sid2)]
            xyI, xyJ = [np.asarray(a.obsm['spatial'], dtype=float).copy() for a in models]
            title = f'{args.dataset}: source {sid1} → target {sid2}'
            plots = []
            for label in (None, *labels):
                path = original_dir / f'{tag}_original_{label or "points"}.png'
                overlay(models, [xyI, xyJ], path, title + ' | original', label)
                plots.append(str(path))
            XI, YI, I, _ = STalign.rasterize(xyI[:, 0], xyI[:, 1], dx=30, blur=1.5)
            XJ, YJ, J, _ = STalign.rasterize(xyJ[:, 0], xyJ[:, 1], dx=30, blur=1.5)
            plt.close('all')
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            for ax, image, X, Y, sid in zip(axes, (I, J), (XI, XJ), (YI, YJ), (sid1, sid2)):
                ax.imshow(image[0], extent=STalign.extent_from_x((Y, X)))
                ax.invert_yaxis()
                ax.set_title(f'slice {sid} cell density')
            fig.suptitle(title)
            path = plot_dir / f'{tag}_raster.png'
            fig.savefig(path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            plots.append(str(path))
            out = STalign.LDDMM([YI, XI], I, [YJ, XJ], J, **params)
            for number, fig_id in enumerate(plt.get_fignums(), 1):
                path = plot_dir / f'{tag}_lddmm_diagnostic{number}.png'
                plt.figure(fig_id).savefig(path, dpi=200, bbox_inches='tight')
                plots.append(str(path))
            plt.close('all')
            points = torch.as_tensor(xyI[:, [1, 0]].copy(),
                                     dtype=out['A'].dtype, device=out['A'].device)
            with torch.no_grad():
                moved = STalign.transform_points_source_to_target(out['xv'], out['v'], out['A'], points)
            moved = moved.detach().cpu().numpy()[:, [1, 0]]
            if not np.isfinite(moved).all():
                raise ValueError('Non-finite aligned coordinates')
            models[0].obsm['align_spatial'] = moved
            models[1].obsm['align_spatial'] = xyJ
            for label in (None, *labels):
                path = plot_dir / f'{tag}_aligned_{label or "points"}.png'
                overlay(models, [moved, xyJ], path, title + ' | aligned', label)
                plots.append(str(path))
            merged = ad.concat(models, join='inner', uns_merge='same', label='slice_name',
                               keys=[str(sid1), str(sid2)], index_unique='-')
            merged.write_h5ad(output)
            record.update(status='completed', output=str(output), plots=plots,
                          n_observations=[a.n_obs for a in models], n_genes=merged.n_vars)
            del merged, models, out, points, moved
        except Exception as exc:
            record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            plt.close('all')
            record['finished_at'] = datetime.now().astimezone().isoformat()
            log_path.write_text(json.dumps(record, indent=2, default=str))

if __name__ == '__main__':
    main()
