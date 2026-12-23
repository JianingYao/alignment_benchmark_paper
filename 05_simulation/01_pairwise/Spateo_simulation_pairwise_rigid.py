#!/usr/bin/env python3
"""Align pairs of simulated sections using rigid Spateo."""
import argparse
from pathlib import Path

ROOT = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=[f'{kind}_{axis}'
                        for kind in ('bins', 'cell_obs_sectioned', 'spots') for axis in 'XYZ'])
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'processed-data/simulation')
    return parser.parse_args()


def export_pair(aligned, kind, pair):
    import anndata as ad
    pieces = []
    for a in aligned:
        exported = a.copy()
        exported.obsm['align_spatial'] = exported.obsm[f'align_spatial_{kind}'].copy()
        for mode in ('rigid', 'nonrigid'):
            del exported.obsm[f'align_spatial_{mode}']
        for key in ('iter_spatial', 'VecFld_morpho'):
            exported.uns.pop(key, None)
        pieces.append(exported)
    return ad.concat(pieces, join='inner', label='slice_name', keys=[str(s) for s in pair],
                     index_unique='-', uns_merge='same')


def main():
    args = parse_args()
    import os
    import itertools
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
    chunk = dict(sparse_calculation_mode=True, use_chunk=True, chunk_capacity=2) if args.dataset.startswith('bins_') else {}
    pair_defaults = inspect.signature(Morpho_pairwise).parameters
    align_defaults = inspect.signature(st.align.morpho_align).parameters
    parameters = {
        **{k: pair_defaults[k].default for k in ('beta', 'lambdaVF', 'K', 'SVI_mode',
           'partial_robust_level', 'normalize_g', 'sparse_calculation_mode', 'use_chunk', 'chunk_capacity')},
        **{k: align_defaults[k].default for k in ('max_iter', 'mode', 'rep_layer', 'rep_field', 'dissimilarity', 'dtype')},
        **chunk, 'seed': seed, 'device': device, 'pca': False, 'hvg': False,
        'preprocessing_scope': 'whole input AnnData before splitting',
        'min_genes': 10, 'min_cells': 3, 'normalize_total_target_sum': None, 'log1p': True,
    }
    versions = {k: md.version(k) for k in ('spateo-release', 'scanpy', 'anndata', 'numpy', 'torch')}
    base_results = ROOT / 'results/sim_analysis/pairwise'
    base_plots = ROOT / 'plots/sim_analysis/pairwise'
    original_dir = base_plots / 'simulation_annotation' / args.dataset
    original_dir.mkdir(parents=True, exist_ok=True)
    for kind in ('rigid',):
        (base_results / f'Spateo_{kind}' / args.dataset / 'logs').mkdir(parents=True, exist_ok=True)
        (base_plots / f'Spateo_{kind}' / args.dataset).mkdir(parents=True, exist_ok=True)

    input_path = args.input_dir / f'{args.dataset}.h5ad'
    adata = ad.read_h5ad(input_path)
    sc.pp.filter_cells(adata, min_genes=10)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.layers['counts'] = adata.X.copy()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    order = sorted(adata.obs['slice_id'].unique(), key=float)
    pairs = list(itertools.combinations(order, 2))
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

    for index, (sid1, sid2) in enumerate(pairs, 1):
        pair_tag = f'{args.dataset}_slice{sid1}-slice{sid2}'
        logs = [base_results / f'Spateo_{kind}' / args.dataset / 'logs' /
                f'{pair_tag}_Spateo_{kind}.json' for kind in ('rigid',)]
        complete = all(p.is_file() for p in logs)
        if complete:
            for p in logs:
                record = json.loads(p.read_text())
                expected = [record['output'], *record['plots'], *record['original_plots']]
                complete &= record.get('status') == 'completed' and all(
                    Path(f).is_file() and Path(f).stat().st_size > 0 for f in expected)
        if complete:
            print(f'[{index}/{len(pairs)}] Skipping completed {pair_tag}', flush=True)
            continue
        print(f'[{index}/{len(pairs)}] Aligning {pair_tag}', flush=True)
        started = datetime.now().astimezone().isoformat()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        slices = [adata[adata.obs['slice_id'] == sid].copy() for sid in (sid1, sid2)]
        original_plots = plot_pair(slices, 'spatial', original_dir, f'{pair_tag}_original')
        aligned, pis = st.align.morpho_align(models=slices, spatial_key='spatial',
                    key_added='align_spatial', device=device, verbose=True, **chunk)
        del pis
        for kind, log_path in zip(('rigid',), logs):
            tag = f'{pair_tag}_Spateo_{kind}'
            result_dir = base_results / f'Spateo_{kind}' / args.dataset
            plot_dir = base_plots / f'Spateo_{kind}' / args.dataset
            exported = export_pair(aligned, kind, (sid1, sid2))
            if not np.isfinite(exported.obsm['align_spatial']).all():
                raise ValueError(f'Non-finite aligned coordinates: {tag}')
            output = result_dir / f'aligned_{tag}.h5ad'
            exported.write_h5ad(output)
            plots = plot_pair(aligned, f'align_spatial_{kind}', plot_dir, tag)
            record = dict(status='completed', dataset=args.dataset, input=str(input_path),
                          pair=[str(sid1), str(sid2)], reference_section=str(sid1), moving_section=str(sid2),
                          transformation=kind, parameters=parameters, software_versions=versions,
                          gpu=gpu, cuda_version=torch.version.cuda, started_at=started,
                          finished_at=datetime.now().astimezone().isoformat(),
                          output=str(output), coordinate_key='align_spatial',
                          n_observations=[a.n_obs for a in aligned], n_common_genes=exported.n_vars,
                          original_plots=original_plots, plots=plots)
            log_path.write_text(json.dumps(record, indent=2))
            del exported
        plt.close('all')
        del aligned, slices

if __name__ == '__main__':
    main()
