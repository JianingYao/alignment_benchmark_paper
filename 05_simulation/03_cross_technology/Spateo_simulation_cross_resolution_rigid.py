#!/usr/bin/env python3
"""Rigid cross-technology alignment of bins, cells and spots at each simulation slice."""
import argparse
from pathlib import Path

ROOT = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis', required=True, choices=list('XYZ'))
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'processed-data/simulation')
    return parser.parse_args()


def main():
    args = parse_args()
    import os
    import random
    import inspect
    import json
    import importlib.metadata as md
    from datetime import datetime
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import scanpy as sc
    import anndata as ad
    import torch
    import spateo as st
    from spateo.alignment.methods.morpho_class import Morpho_pairwise

    st.__version__ = md.version('spateo-release')
    seed = 0
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0') if torch.cuda.is_available() else 'cpu'
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    chunk = dict(sparse_calculation_mode=True, use_chunk=True, chunk_capacity=2)
    technologies = ('bins', 'cell_obs_sectioned', 'spots')
    pair_defaults = inspect.signature(Morpho_pairwise).parameters
    align_defaults = inspect.signature(st.align.morpho_align_transformation).parameters
    parameters = {
        **{k: pair_defaults[k].default for k in ('beta', 'lambdaVF', 'K', 'SVI_mode',
           'partial_robust_level', 'normalize_g', 'sparse_calculation_mode', 'use_chunk', 'chunk_capacity')},
        **{k: align_defaults[k].default for k in ('max_iter', 'rep_layer', 'rep_field', 'dissimilarity', 'dtype')},
        **chunk, 'partial_robust_level': 30, 'seed': seed, 'device': device, 'pca': True, 'hvg': False,
        'rep_layer': 'X_pca', 'rep_field': 'obsm', 'dissimilarity': 'cos',
        'preprocessing_scope': 'each technology separately at the selected slice',
        'min_genes': 10, 'min_cells': 3, 'normalize_total_target_sum': None, 'log1p': True,
    }
    versions = {k: md.version(k) for k in ('spateo-release', 'scanpy', 'anndata', 'numpy', 'torch')}
    base_results = ROOT / 'results/sim_analysis/cross_technology'
    base_plots = ROOT / 'plots/sim_analysis/cross_technology'
    original_dir = base_plots / 'simulation_annotation' / args.axis
    original_dir.mkdir(parents=True, exist_ok=True)
    for kind in ('rigid',):
        (base_results / f'Spateo_{kind}' / args.axis / 'logs').mkdir(parents=True, exist_ok=True)
        (base_plots / f'Spateo_{kind}' / args.axis).mkdir(parents=True, exist_ok=True)

    inputs = {tech: args.input_dir / f'{tech}_{args.axis}.h5ad' for tech in technologies}
    datasets = {tech: ad.read_h5ad(path, backed='r') for tech, path in inputs.items()}
    order = sorted(datasets['bins'].obs['slice_id'].unique(), key=float)
    for tech in technologies:
        if set(datasets[tech].obs['slice_id'].unique()) != set(order):
            raise ValueError(f'Slice IDs differ across technologies: {tech}')
    labels = ('domain_true', 'cell_type_true')

    def plot_pair(models, key, folder, tag):
        outputs = []
        for label in labels:
            fig, _ = st.pl.slices_2d(slices=models, spatial_key=key, label_key=label,
                                    center_coordinate=False, show_legend=True,
                                    save_show_or_return='return')
            fig.suptitle(tag)
            path = folder / f'{tag}_{label}_slices.png'
            fig.savefig(path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            outputs.append(str(path))
            grid, _ = st.pl.overlay_slices_2d(slices=models, spatial_key=key,
                        label_key=label, height=5, overlay_type='backward', slices_key=False,
                        title=tag, save_show_or_return='return')
            fig = grid.figure
            path = folder / f'{tag}_{label}_overlay.png'
            fig.savefig(path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            outputs.append(str(path))
        return outputs

    try:
        for index, sid in enumerate(order, 1):
            group_tag = f'{args.axis}_slice{sid}'
            tag = f'{group_tag}_Spateo_rigid'
            result_dir = base_results / 'Spateo_rigid' / args.axis
            plot_dir = base_plots / 'Spateo_rigid' / args.axis
            log_path = result_dir / 'logs' / f'{tag}.json'
            if log_path.is_file():
                record = json.loads(log_path.read_text())
                expected = [record['output'], *record['plots'], *record['original_plots']]
                if (record.get('status') == 'completed'
                        and all(record.get('parameters', {}).get(k) == parameters[k]
                                for k in ('pca', 'hvg', 'rep_layer', 'rep_field', 'dissimilarity'))
                        and all(
                        Path(f).is_file() and Path(f).stat().st_size > 0 for f in expected)):
                    print(f'[{index}/{len(order)}] Skipping completed {tag}', flush=True)
                    continue
            print(f'[{index}/{len(order)}] Aligning {tag}: {technologies}', flush=True)
            started = datetime.now().astimezone().isoformat()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            slices = []
            for tech in technologies:
                source = datasets[tech]
                a = source[source.obs['slice_id'] == sid].to_memory()
                sc.pp.filter_cells(a, min_genes=10)
                sc.pp.filter_genes(a, min_cells=3)
                a.layers['counts'] = a.X.copy()
                sc.pp.normalize_total(a)
                sc.pp.log1p(a)
                a.obs['slice_id_number'] = a.obs['slice_id'].copy()
                a.obs['slice_id'] = tech
                a.obs['technology'] = tech
                a.obs['original_obs_id'] = a.obs_names.astype(str)
                a.obs_names = [f'{name}__{tech}' for name in a.obs_names]
                slices.append(a)
            common = slices[0].var_names
            for a in slices[1:]:
                common = common.intersection(a.var_names, sort=False)
            slices = [a[:, common].copy() for a in slices]
            original_plots = plot_pair(slices, 'spatial', original_dir, f'{group_tag}_original')
            st.align.group_pca(slices, batch_key='pca_batch', pca_key='X_pca',
                               use_hvg=False, use_highly_variable=False, random_state=seed)
            transformation = st.align.morpho_align_transformation(
                models=slices, spatial_key='spatial', key_added='align_spatial',
                rep_layer='X_pca', rep_field='obsm', dissimilarity='cos',
                device=device, verbose=True, partial_robust_level=30, **chunk)
            aligned = st.align.morpho_align_apply_transformation(
                models=slices, spatial_key='spatial', key_added='align_spatial',
                transformation=transformation)
            exported = ad.concat(aligned, join='inner', uns_merge='same',
                                 label='slice_name', keys=list(technologies))
            if not np.isfinite(exported.obsm['align_spatial']).all():
                raise ValueError(f'Non-finite aligned coordinates: {tag}')
            output = result_dir / f'aligned_{tag}.h5ad'
            exported.write_h5ad(output)
            plots = plot_pair(aligned, 'align_spatial', plot_dir, tag)
            record = dict(status='completed', axis=args.axis, slice_id=str(sid),
                          inputs={k: str(v) for k, v in inputs.items()},
                          technology_order=list(technologies), transformation='rigid',
                          parameters=parameters, software_versions=versions,
                          gpu=gpu, cuda_version=torch.version.cuda, started_at=started,
                          finished_at=datetime.now().astimezone().isoformat(),
                          output=str(output), coordinate_key='align_spatial',
                          n_observations={k: a.n_obs for k, a in zip(technologies, aligned)},
                          n_common_genes=exported.n_vars, n_pcs=slices[0].obsm['X_pca'].shape[1],
                          original_plots=original_plots, plots=plots)
            log_path.write_text(json.dumps(record, indent=2))
            plt.close('all')
            del exported, aligned, slices, transformation
    finally:
        for a in datasets.values():
            a.file.close()

if __name__ == '__main__':
    main()
