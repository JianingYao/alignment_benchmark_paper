#!/usr/bin/env python3
"""Cumulative rigid alignment benchmark, with a fresh process for each k.

Uses resource_monitor (CPU RSS and PyTorch peak allocated GPU memory).
Only transformation fitting and application are timed; no plotting or H5AD export.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=[f'{kind}_{axis}'
                        for kind in ('bins', 'cell_obs_sectioned', 'spots') for axis in 'XYZ'])
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'processed-data/simulation')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/sim_analysis/scalability/Spateo')
    parser.add_argument('--min-slices', type=int, default=2)
    parser.add_argument('--max-slices', type=int, default=10)
    parser.add_argument('--bin-mode', choices=('chunk', 'no_chunk'), default='chunk',
                        help='Bin only: enable sparse/chunk (capacity=2), or disable both.')
    parser.add_argument('--k', type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def run_tag(args):
    return f'{args.dataset}_{args.bin_mode}' if args.dataset.startswith('bins_') else args.dataset


def run_alignment(models, device, chunk):
    import spateo as st
    transformation = st.align.morpho_align_transformation(
        models=models, spatial_key='spatial', key_added='align_spatial',
        device=device, partial_robust_level=30, verbose=True, **chunk)
    return st.align.morpho_align_apply_transformation(
        models=models, spatial_key='spatial', key_added='align_spatial',
        transformation=transformation)


def worker(args, log_dir):
    import importlib.metadata as md
    import inspect
    import random
    from datetime import datetime
    import anndata as ad
    import numpy as np
    import scanpy as sc
    import torch
    import spateo as st
    from spateo.alignment.methods.morpho_class import Morpho_pairwise
    from resource_monitor import scalability_call

    st.__version__ = md.version('spateo-release')
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_gpu = torch.cuda.is_available()
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0') if use_gpu else 'cpu'
    gpu = torch.cuda.get_device_name(0) if use_gpu else None
    if use_gpu:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    chunk = {}
    if args.dataset.startswith('bins_'):
        enabled = args.bin_mode == 'chunk'
        chunk = dict(sparse_calculation_mode=enabled, use_chunk=enabled,
                     chunk_capacity=2 if enabled else 1)
    pair_defaults = inspect.signature(Morpho_pairwise).parameters
    align_defaults = inspect.signature(st.align.morpho_align_transformation).parameters
    parameters = {
        **{k: pair_defaults[k].default for k in ('beta', 'lambdaVF', 'K', 'SVI_mode',
            'normalize_g', 'sparse_calculation_mode', 'use_chunk', 'chunk_capacity')},
        **{k: align_defaults[k].default for k in ('max_iter', 'rep_layer', 'rep_field',
                                                'dissimilarity', 'dtype')},
        **chunk, 'partial_robust_level': 30, 'seed': seed, 'pca': False, 'hvg': False,
        'min_genes': 10, 'min_cells': 3, 'normalize_total_target_sum': None, 'log1p': True,
    }
    path = args.input_dir / f'{args.dataset}.h5ad'
    record = dict(status='running', input=str(path), parameters=parameters,
                  started_at=datetime.now().astimezone().isoformat(), device=device, gpu=gpu,
                  cuda_version=torch.version.cuda,
                  software_versions={k: md.version(k) for k in
                                     ('spateo-release', 'scanpy', 'anndata', 'numpy', 'torch')},
                  measurement=dict(wrapper='resource_monitor.scalability_call',
                      sample_interval_s=0.05, track_gpu=use_gpu, cuda_sync=True,
                      timed_steps=['morpho_align_transformation', 'morpho_align_apply_transformation'],
                      fresh_process_per_k=True, cpu_memory='worker process RSS',
                      gpu_memory='PyTorch peak allocated memory'))
    log_path = log_dir / f'{run_tag(args)}_k{args.k}.json'
    log_path.write_text(json.dumps(record, indent=2))
    try:
        adata = ad.read_h5ad(path)
        sc.pp.filter_cells(adata, min_genes=10)
        sc.pp.filter_genes(adata, min_cells=3)
        adata.layers['counts'] = adata.X.copy()
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        order = sorted(adata.obs['slice_id'].unique(), key=float)
        if not 2 <= args.k <= len(order):
            raise ValueError(f'k={args.k} requires at least that many nonempty slices; found {len(order)}')
        selected = order[:args.k]
        models = [adata[adata.obs['slice_id'] == sid].copy() for sid in selected]
        record.update(slice_ids=[str(s) for s in selected],
                      n_observations=sum(a.n_obs for a in models), n_genes=adata.n_vars)
        del adata
        result = scalability_call(run_alignment, models, device, chunk,
                                  sample_interval_s=0.05, track_gpu=use_gpu, cuda_sync=True)
        row = dict(num_slices=args.k, slice_range=f'{selected[0]}-{selected[-1]}',
                   align_time_min=result.elapsed_min, cpu_peak_mb=result.cpu_peak_mb,
                   gpu_peak_mb=result.gpu_peak_mb if result.gpu_peak_mb is not None else '',
                   device='cuda' if use_gpu else 'cpu', status='completed', error='', returncode=0)
        record.update(status='completed', result=row)
    except Exception as exc:
        oom = isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)) or 'out of memory' in str(exc).lower()
        record.update(status='oom' if oom else 'failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record['finished_at'] = datetime.now().astimezone().isoformat()
        log_path.write_text(json.dumps(record, indent=2))


def main():
    args = parse_args()
    if not 2 <= args.min_slices <= args.max_slices:
        raise ValueError('Require 2 <= min-slices <= max-slices')
    log_dir = args.output_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.k is not None:
        worker(args, log_dir)
        return
    tag = run_tag(args)
    output = args.output_dir / f'scalability_spateo_{tag}.csv'
    rows = []
    for k in range(args.min_slices, args.max_slices + 1):
        print(f'[{tag}] Starting k={k}', flush=True)
        log_path = log_dir / f'{tag}_k{k}.json'
        console_path = log_dir / f'{tag}_k{k}.log'
        log_path.write_text(json.dumps(dict(status='running',
                            started_at=datetime.now().astimezone().isoformat())))
        with console_path.open('w') as console:
            proc = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                        '--dataset', args.dataset, '--input-dir', str(args.input_dir),
                        '--output-dir', str(args.output_dir), '--bin-mode', args.bin_mode,
                        '--k', str(k)], check=False, stdout=console, stderr=subprocess.STDOUT)
        record = json.loads(log_path.read_text())
        if proc.returncode != 0 or record.get('status') != 'completed':
            status = record.get('status')
            if status not in ('oom', 'failed'):
                status = 'terminated' if proc.returncode < 0 else 'failed'
            error = record.get('error', f'Worker exit code {proc.returncode}; see {console_path}')
            row = dict(num_slices=k, slice_range=f'0-{k-1}', align_time_min=float('nan'),
                       cpu_peak_mb=float('nan'), gpu_peak_mb=float('nan'),
                       device=record.get('device', ''), status=status, error=error,
                       returncode=proc.returncode)
            record.update(status=status, error=error, result=row,
                          finished_at=datetime.now().astimezone().isoformat())
        record.update(returncode=proc.returncode, console_log=str(console_path))
        log_path.write_text(json.dumps(record, indent=2))
        rows.append(record['result'])
        with output.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"k={k}: {rows[-1]['status']}\nSaved: {output}", flush=True)

if __name__ == '__main__':
    main()
