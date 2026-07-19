"""Mouse motor cortex 3D reconstruction — MPARI evaluation.

Mean Pairwise Adjusted Rand Index (MPARI) over every unordered slice pair
(C(33,2) = 528 pairs/method), computed via mean_pairwise_ari.py's k-NN label
transfer + ARI, matching the mouse_mortor_3D_reconstruction.ipynb notebook's
evaluation section. Reads directly from the results/mouse_cortex_3D h5ad files.

Only methods with true aligned/registered coordinates are scored here —
'Unaligned' has no shared coordinate frame across slices, so cross-slice kNN
there wouldn't measure anything real. Two SPACEL outputs are included:
'SPACEL (labels)' (mouse_motor_aligned_3d_labels.h5ad) and 'SPACEL (clusters)'
(mouse_motor_aligned_3d_correct.h5ad) — both use obsm['spatial_aligned'], with
domain labels joined in from the raw reference (see RAW_PATH below).
"""

import warnings
warnings.filterwarnings('ignore')

import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mean_pairwise_ari import SliceData, compute_directional_mpari

RESULTS_DIR = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark/results/mouse_cortex_3D')
FIG_DIR     = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark/evaluation_result/mouse_cortex_3D/figures')
FIG_DIR.mkdir(parents=True, exist_ok=True)

# raw (pre-alignment) MERFISH data — canonical reference for spatial_domain.
# SPACEL's own 'spatial_domain' column is an arbitrary permutation of this
# reference (same cells, same clustering, just renumbered), so we join the
# reference domain back in by cell barcode rather than trusting SPACEL's own
# column, exactly like 3d_plots.py.
RAW_PATH = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/SPACEL_data/data/merfish_mouse_brain/merfish_mouse_brain.h5ad')

MPARI_K             = 5
MPARI_METRIC         = 'euclidean'
MPARI_TIE_BREAK      = 'nearest'
MPARI_MAX_PER_SLICE  = 8000   # cap cells/slice so C(33,2) pairs stay tractable

_cmap = plt.get_cmap('tab20')
METHOD_PALETTE = {
    'STAIR':             _cmap(0),
    'STAligner':         _cmap(2),
    'SLAT':              _cmap(4),
    'SPACEL (labels)':   _cmap(6),
    'SPACEL (clusters)': _cmap(7),   # tab20's dark/light pair partner of SPACEL (labels)
    'STACKer':           _cmap(8),
    'INSPIRE':           _cmap(10),
    'STITCH3D':          _cmap(12),
    'SANTO':             _cmap(14),
    'SPIRAL':            _cmap(16),
    'ICP-based SLAT':    _cmap(5),
    'GPSA':              _cmap(18),
    'PASTE':             _cmap(1),
    'PASTE2':            _cmap(3),
}

METHOD_MAPPING = {
    'SLAT': {
        'path'  : RESULTS_DIR / 'SLAT' / 'SLAT_mouse_motor_cortex.h5ad',
        'use_rep': 'spatial',
        'slice_key': 'slice_id',
    },
    'SPACEL (labels)': {
        'path'  : RESULTS_DIR / 'SPACEL' / 'mouse_motor_aligned_3d_labels_final.h5ad',
        'use_rep': 'spatial_aligned',
        'slice_key': 'slice_id',
        'use_raw_domain': True,
    },
    'SPACEL (clusters)': {
        'path'  : RESULTS_DIR / 'SPACEL' / 'mouse_motor_aligned_3d_with_clusters_final.h5ad',
        'use_rep': 'spatial_aligned',
        'slice_key': 'slice_id',
        'use_raw_domain': True,
    },
    'STAIR': {
        'path'  : RESULTS_DIR / 'STAIR' / 'mouse_motor_cortex_STAIR_aligned.h5ad',
        'use_rep': 'transform_fine',
        'slice_key': 'slice_id',
    },
    'STAligner': {
        'path'  : RESULTS_DIR / 'STAligner' / 'staligner_3d_mouse_results.h5ad',
        'use_rep': 'spatial',
        'slice_key': 'batch',
    },
    'INSPIRE': {
        'path'  : RESULTS_DIR / 'INSPIRE' / 'adata_3d_reconstructed_all_slices.h5ad',
        'use_rep': 'spatial_regi',
        'slice_key': 'slice_id',
    },
    'GPSA': {
        'path'  : RESULTS_DIR / 'GPSA' / 'gpsa_3d.h5ad',
        'use_rep': 'gpsa_3d',
        'slice_key': 'slice_id',
    },
    'PASTE': {
        'path'  : RESULTS_DIR / 'PASTE' / 'paste_3d.h5ad',
        'use_rep': 'spatial',
        'slice_key': 'slice_id',
    },
    'PASTE2': {
        'path'  : RESULTS_DIR / 'PASTE2' / 'paste2_3d.h5ad',
        'use_rep': 'spatial',
        'slice_key': 'slice_id',
    },
}


def _xy_array(adata, xy_key):
    """Return the (N, 2) XY array for an obsm entry, handling DataFrame-backed obsm."""
    xy = adata.obsm[xy_key]
    if isinstance(xy, pd.DataFrame):
        xy = xy[['X', 'Y']].to_numpy()
    return np.asarray(xy, dtype=float)[:, :2]


def split_into_slices(adata, xy_key, slice_key, domain_reference=None):
    """Split one AnnData into per-slice (xy, domain) arrays, ordered by slice."""
    if pd.api.types.is_numeric_dtype(adata.obs[slice_key]):
        cats = sorted(adata.obs[slice_key].unique().tolist())
    else:
        cats = adata.obs[slice_key].astype('category').cat.categories.tolist()

    xy_all = _xy_array(adata, xy_key)
    if domain_reference is not None:
        dom_all = domain_reference.reindex(adata.obs_names).astype(str).to_numpy()
    else:
        dom_all = adata.obs['spatial_domain'].astype(str).to_numpy()

    slice_vals = adata.obs[slice_key].to_numpy()
    slices_xy, slices_dom = [], []
    for c in cats:
        mask = slice_vals == c
        slices_xy.append(xy_all[mask])
        slices_dom.append(dom_all[mask])
    return slices_xy, slices_dom


def evaluate_method_mpari_all_pairs(slices_xy, slices_dom, method_name,
                                     k=MPARI_K, metric=MPARI_METRIC,
                                     tie_break=MPARI_TIE_BREAK,
                                     max_per_slice=MPARI_MAX_PER_SLICE,
                                     seed=42):
    """MPARI for every unordered pair (i, j), i < j — mean of both ordered ARIs."""
    rng = np.random.default_rng(seed)

    sds = []
    for i, (xy, lab) in enumerate(zip(slices_xy, slices_dom)):
        if len(xy) > max_per_slice:
            sel = rng.choice(len(xy), max_per_slice, replace=False)
            xy, lab = xy[sel], lab[sel]
        sds.append(SliceData(
            name=str(i),
            coords=np.asarray(xy, dtype=float),
            labels=np.asarray(lab).astype(str),
            ids=np.array([f'{i}_{j}' for j in range(len(xy))], dtype=str),
        ))

    n = len(sds)
    rows = []
    for i, j in combinations(range(n), 2):
        _, m_fwd = compute_directional_mpari(
            source=sds[i], target=sds[j],
            k=k, metric=metric, tie_break=tie_break, save_predictions=False,
        )
        _, m_rev = compute_directional_mpari(
            source=sds[j], target=sds[i],
            k=k, metric=metric, tie_break=tie_break, save_predictions=False,
        )
        rows.append(dict(
            method=method_name,
            slice_a=i, slice_b=j,
            slice_distance=j - i,
            mpari=0.5 * (m_fwd['ari'] + m_rev['ari']),
            ari_forward=m_fwd['ari'],
            ari_reverse=m_rev['ari'],
            mean_label_transfer_accuracy=0.5 * (
                m_fwd['label_transfer_accuracy'] + m_rev['label_transfer_accuracy']
            ),
            n_a=int(m_fwd['n_source']),
            n_b=int(m_fwd['n_target']),
            k_requested=k,
        ))
    return pd.DataFrame(rows)


def main():
    print(f'Loading raw reference: {RAW_PATH}')
    raw_adata = sc.read_h5ad(RAW_PATH)
    raw_domain = raw_adata.obs['spatial_domain'].astype(str)

    results_per_method = {}
    for name, cfg in METHOD_MAPPING.items():
        print(f'Loading {name}: {cfg["path"]}')
        adata = sc.read_h5ad(cfg['path'])
        domain_reference = raw_domain if cfg.get('use_raw_domain') else None
        slices_xy, slices_dom = split_into_slices(
            adata, cfg['use_rep'], cfg['slice_key'], domain_reference=domain_reference,
        )
        print(f'  {name}: {len(slices_xy)} slices, cells/slice min/median/max = '
              f'{min(len(x) for x in slices_xy)} / '
              f'{int(np.median([len(x) for x in slices_xy]))} / '
              f'{max(len(x) for x in slices_xy)}')

        df = evaluate_method_mpari_all_pairs(slices_xy, slices_dom, method_name=name)
        results_per_method[name] = df
        print(f'{name:10s}  pairs={len(df):>4}  '
              f'MPARI mean={df.mpari.mean():.3f}  median={df.mpari.median():.3f}')

    mpari_df = pd.concat(results_per_method.values(), ignore_index=True)
    mpari_df.to_csv(FIG_DIR / 'mpari_per_pair.csv', index=False)

    # ---------- order methods by median MPARI (best on the left) ----------
    order_mpari = (
        mpari_df.groupby('method')['mpari']
                .median()
                .sort_values(ascending=False)
                .index.tolist()
    )

    # ---------- consistent palette ----------
    fallback_cycle = plt.cm.tab10(np.linspace(0, 1, 10))
    colors_mpari = [
        METHOD_PALETTE.get(m, fallback_cycle[i % 10]) for i, m in enumerate(order_mpari)
    ]

    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(1.05 * len(order_mpari) + 2.0, 4.8), dpi=220, facecolor='white')
    ax.set_facecolor('white')

    data_by_method = [mpari_df.loc[mpari_df.method == m, 'mpari'].dropna().values
                      for m in order_mpari]

    bp = ax.boxplot(
        data_by_method,
        positions=np.arange(len(order_mpari)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color='black', linewidth=1.6),
        whiskerprops=dict(color='0.25', linewidth=1.0),
        capprops=dict(color='0.25', linewidth=1.0),
        boxprops=dict(linewidth=0.9, edgecolor='0.25'),
    )
    for patch, c in zip(bp['boxes'], colors_mpari):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)

    # overlay individual pair scores
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data_by_method):
        if len(vals) == 0:
            continue
        jitter = rng.uniform(-0.2, 0.2, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=4,
            color=colors_mpari[i],
            edgecolor='none',
            alpha=0.30,
            zorder=2,
        )

    # median markers
    medians = [np.median(v) if len(v) else np.nan for v in data_by_method]
    ax.scatter(
        np.arange(len(order_mpari)), medians,
        marker='D', s=24, facecolor='white', edgecolor='black',
        linewidth=0.9, zorder=5,
    )

    # ---------- styling ----------
    mpari_ymin = min(0.0, float(np.nanmin([v.min() if len(v) else np.nan for v in data_by_method])) - 0.02)
    mpari_ymax = max(1.02, float(np.nanmax([v.max() if len(v) else np.nan for v in data_by_method])) + 0.02)

    ax.set_xticks(np.arange(len(order_mpari)))
    ax.set_xticklabels(order_mpari, rotation=15, ha='right',
                       fontsize=13, fontweight='bold')
    ax.set_ylabel('MPARI', fontsize=13)
    ax.set_xlabel('')
    ax.set_ylim(mpari_ymin, mpari_ymax)
    ax.tick_params(axis='y', labelsize=12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('0.25')
    ax.spines['bottom'].set_color('0.25')
    ax.tick_params(axis='both', which='both', length=3, color='0.25')
    ax.grid(axis='y', linestyle=':', linewidth=0.6, color='0.8', zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'mpari_boxplot.png', dpi=300, bbox_inches='tight', facecolor='white', transparent=False)
    fig.savefig(FIG_DIR / 'mpari_boxplot.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ---------- caption + summary table ----------
    n_per_method = {m: int(len(v)) for m, v in zip(order_mpari, data_by_method)}
    print(
        f'Figure: Mouse motor cortex - MPARI across all unordered slice pairs '
        f'(C(N=33, 2) = 528 pairs/method; k = {MPARI_K}, metric = {MPARI_METRIC}, '
        f'tie-break = {MPARI_TIE_BREAK}, <= {MPARI_MAX_PER_SLICE:,} cells/slice; each '
        f'pair score is the mean of the two ordered ARIs).  '
        f'n per method: ' + ', '.join(f'{m}={n}' for m, n in n_per_method.items()) + '.'
    )

    mpari_summary = (
        mpari_df.groupby('method')['mpari']
                .agg(['count', 'mean', 'std', 'median',
                      lambda s: s.quantile(.25),
                      lambda s: s.quantile(.75)])
                .rename(columns={'<lambda_0>': 'q25', '<lambda_1>': 'q75'})
                .loc[order_mpari]
                .round(4)
    )
    mpari_summary.to_csv(FIG_DIR / 'mpari_summary.csv')
    print(mpari_summary)
    print(f'Saved -> {FIG_DIR / "mpari_per_pair.csv"}')
    print(f'Saved -> {FIG_DIR / "mpari_summary.csv"}')
    print(f'Saved -> {FIG_DIR / "mpari_boxplot.png"} / .pdf')


if __name__ == '__main__':
    main()
