"""Mouse motor cortex 3D reconstruction — MNN-based label accuracy evaluation.

For each method, walks every pair of *consecutive* slices (32 pairs on the
33-slice atlas), computes mutual nearest neighbours (MNN) on the aligned XY
coordinates, and reports the fraction of MNN edges whose spatial_domain label
matches between the two slices. Neighbourhood size k is increased adaptively
until >= coverage_target of the smaller slice's cells participate in >= 1 MNN
edge (or k_max is reached) — same protocol as the mouse_mortor_3D_reconstruction
.ipynb notebook's Section 12, adapted to read directly from the
results/mouse_cortex_3D h5ad files.

Only methods with true aligned/registered coordinates are scored here —
'Unaligned' has no shared coordinate frame across slices, so cross-slice MNN
there wouldn't measure anything real. Two SPACEL outputs are included:
'SPACEL (labels)' (mouse_motor_aligned_3d_labels_final.h5ad) and
'SPACEL (clusters)' (mouse_motor_aligned_3d_with_clusters_final.h5ad) — both
use obsm['spatial_aligned'], with domain labels joined in from the raw
reference (see RAW_PATH below).
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

from mpari_evaluation import (
    RESULTS_DIR, FIG_DIR, RAW_PATH, METHOD_PALETTE, METHOD_MAPPING,
    split_into_slices,
)

MNN_COVERAGE_TARGET = 0.8
MNN_K0               = 1
MNN_K_STEP            = 5
MNN_K_MAX             = 200
MNN_MAX_PER_SLICE     = 8000   # match the MPARI setup for fair comparison


def _knn(query, index, k):
    k = min(k, len(index))
    nn = NearestNeighbors(n_neighbors=k, p=2)
    nn.fit(index)
    return nn.kneighbors(query, return_distance=False)


def _mnn_pairs(xy_a, xy_b, k):
    """Return the MNN edge set as {(idx_a, idx_b)} (mutual k-nearest-neighbours)."""
    ind_ab = _knn(xy_a, xy_b, k)
    ind_ba = _knn(xy_b, xy_a, k)
    set_ab = {(i, j) for i, neigh in enumerate(ind_ab) for j in neigh}
    set_ba = {(j, i) for j, neigh in enumerate(ind_ba) for i in neigh}
    return set_ab & set_ba


def mnn_pair_accuracy(xy_a, lab_a, xy_b, lab_b,
                       coverage_target=MNN_COVERAGE_TARGET,
                       k0=MNN_K0, k_step=MNN_K_STEP, k_max=MNN_K_MAX):
    """Adaptive-k MNN label accuracy between two aligned slices."""
    xy_a = np.asarray(xy_a, dtype=float); xy_b = np.asarray(xy_b, dtype=float)
    lab_a = np.asarray(lab_a).astype(str); lab_b = np.asarray(lab_b).astype(str)
    if xy_a.shape[0] <= xy_b.shape[0]:
        xy_ref, lab_ref, xy_tgt, lab_tgt = xy_a, lab_a, xy_b, lab_b
    else:
        xy_ref, lab_ref, xy_tgt, lab_tgt = xy_b, lab_b, xy_a, lab_a

    n_ref = len(xy_ref)
    if n_ref == 0 or len(xy_tgt) == 0:
        return dict(accuracy=np.nan, coverage=0.0, k=0, n_edges=0,
                    n_ref_matched=0, n_ref=n_ref)

    k = max(1, k0)
    while True:
        edges = _mnn_pairs(xy_ref, xy_tgt, k)
        if not edges:
            coverage = 0.0
            accuracy = np.nan
        else:
            ref_matched = {i for i, _ in edges}
            coverage = len(ref_matched) / n_ref
            correct  = sum(1 for i, j in edges if lab_ref[i] == lab_tgt[j])
            accuracy = correct / len(edges)
        if coverage >= coverage_target or k >= k_max:
            return dict(accuracy=accuracy, coverage=coverage, k=k,
                        n_edges=len(edges),
                        n_ref_matched=int(round(coverage * n_ref)),
                        n_ref=n_ref)
        k += k_step


def evaluate_method_mnn_consecutive(slices_xy, slices_dom, method_name,
                                     coverage_target=MNN_COVERAGE_TARGET,
                                     k_max=MNN_K_MAX,
                                     max_per_slice=MNN_MAX_PER_SLICE,
                                     seed=42):
    """MNN accuracy for every consecutive slice pair (i, i+1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(len(slices_xy) - 1):
        xy_a, lab_a = slices_xy[i],   slices_dom[i]
        xy_b, lab_b = slices_xy[i + 1], slices_dom[i + 1]
        if len(xy_a) > max_per_slice:
            sel = rng.choice(len(xy_a), max_per_slice, replace=False)
            xy_a, lab_a = xy_a[sel], lab_a[sel]
        if len(xy_b) > max_per_slice:
            sel = rng.choice(len(xy_b), max_per_slice, replace=False)
            xy_b, lab_b = xy_b[sel], lab_b[sel]
        m = mnn_pair_accuracy(xy_a, lab_a, xy_b, lab_b,
                               coverage_target=coverage_target, k_max=k_max)
        m.update(dict(method=method_name, pair_index=i, slice_a=i, slice_b=i + 1))
        rows.append(m)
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

        df = evaluate_method_mnn_consecutive(slices_xy, slices_dom, method_name=name)
        results_per_method[name] = df
        print(f'{name:10s}  pairs={len(df):>4}  '
              f'MNN accuracy mean={df.accuracy.mean():.3f}  median={df.accuracy.median():.3f}')

    mnn_df = pd.concat(results_per_method.values(), ignore_index=True)
    mnn_df.to_csv(FIG_DIR / 'mnn_accuracy_per_pair.csv', index=False)

    # ---------- order methods by median MNN accuracy (best on the left) ----------
    order_mnn = (
        mnn_df.groupby('method')['accuracy']
              .median()
              .sort_values(ascending=False)
              .index.tolist()
    )

    # ---------- consistent palette (shared with mpari_evaluation.py) ----------
    fallback_cycle = plt.cm.tab10(np.linspace(0, 1, 10))
    colors_mnn = [
        METHOD_PALETTE.get(m, fallback_cycle[i % 10]) for i, m in enumerate(order_mnn)
    ]

    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(1.05 * len(order_mnn) + 2.0, 4.8), dpi=220, facecolor='white')
    ax.set_facecolor('white')

    data_by_method = [mnn_df.loc[mnn_df.method == m, 'accuracy'].dropna().values
                      for m in order_mnn]

    bp = ax.boxplot(
        data_by_method,
        positions=np.arange(len(order_mnn)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color='black', linewidth=1.6),
        whiskerprops=dict(color='0.25', linewidth=1.0),
        capprops=dict(color='0.25', linewidth=1.0),
        boxprops=dict(linewidth=0.9, edgecolor='0.25'),
    )
    for patch, c in zip(bp['boxes'], colors_mnn):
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
            color=colors_mnn[i],
            edgecolor='none',
            alpha=0.30,
            zorder=2,
        )

    # median markers
    medians = [np.median(v) if len(v) else np.nan for v in data_by_method]
    ax.scatter(
        np.arange(len(order_mnn)), medians,
        marker='D', s=24, facecolor='white', edgecolor='black',
        linewidth=0.9, zorder=5,
    )

    # ---------- styling ----------
    mnn_ymin = min(0.0, float(np.nanmin([v.min() if len(v) else np.nan for v in data_by_method])) - 0.02)
    mnn_ymax = max(1.02, float(np.nanmax([v.max() if len(v) else np.nan for v in data_by_method])) + 0.02)

    ax.set_xticks(np.arange(len(order_mnn)))
    ax.set_xticklabels(order_mnn, rotation=15, ha='right',
                       fontsize=13, fontweight='bold')
    ax.set_ylabel('MNN label accuracy\n(consecutive slice pairs)', fontsize=13)
    ax.set_xlabel('')
    ax.set_ylim(mnn_ymin, mnn_ymax)
    ax.tick_params(axis='y', labelsize=12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('0.25')
    ax.spines['bottom'].set_color('0.25')
    ax.tick_params(axis='both', which='both', length=3, color='0.25')
    ax.grid(axis='y', linestyle=':', linewidth=0.6, color='0.8', zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'mnn_accuracy_boxplot.png', dpi=300, bbox_inches='tight', facecolor='white', transparent=False)
    fig.savefig(FIG_DIR / 'mnn_accuracy_boxplot.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ---------- caption + summary table ----------
    n_slices = len(next(iter(results_per_method.values()))) + 1
    n_per_method = {m: int(len(v)) for m, v in zip(order_mnn, data_by_method)}
    print(
        f'Figure: Mouse motor cortex - MNN label accuracy per consecutive slice pair '
        f'(N={n_slices} slices, {n_slices - 1} consecutive pairs/method; '
        f'coverage_target = {MNN_COVERAGE_TARGET}, k0 = {MNN_K0}, k_step = {MNN_K_STEP}, '
        f'k_max = {MNN_K_MAX}, <= {MNN_MAX_PER_SLICE:,} cells/slice).  '
        f'n per method: ' + ', '.join(f'{m}={n}' for m, n in n_per_method.items()) + '.'
    )

    mnn_summary = (
        mnn_df.groupby('method')['accuracy']
              .agg(['count', 'mean', 'std', 'median',
                    lambda s: s.quantile(.25),
                    lambda s: s.quantile(.75)])
              .rename(columns={'<lambda_0>': 'q25', '<lambda_1>': 'q75'})
              .loc[order_mnn]
              .round(4)
    )
    mnn_summary.to_csv(FIG_DIR / 'mnn_accuracy_summary.csv')
    print(mnn_summary)
    print(f'Saved -> {FIG_DIR / "mnn_accuracy_per_pair.csv"}')
    print(f'Saved -> {FIG_DIR / "mnn_accuracy_summary.csv"}')
    print(f'Saved -> {FIG_DIR / "mnn_accuracy_boxplot.png"} / .pdf')


if __name__ == '__main__':
    main()
