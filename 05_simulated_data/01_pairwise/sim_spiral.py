#!/usr/bin/env python3
# SPIRAL pairwise on simulation data with resume/skip
# - Mid files: /algorithm-data/spiral/simulation/<stem>/
# - Final coords: /results/simulation_pairwise/SPIRAL/<stem>/pair_i_j/new_coord_s{i}_s{j}_modify.csv

import os
import sys
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors

# Prefer GitHub SPIRAL if present (optional)
SPIRAL_REPO = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/envs_github/SPIRAL"
if os.path.isdir(SPIRAL_REPO) and SPIRAL_REPO not in sys.path:
    sys.path.insert(0, SPIRAL_REPO)

from spiral.main import SPIRAL_integration
from spiral.utils import layer_map
from spiral.layers import MeanAggregator
from spiral.CoordAlignment import CoordAlignment

# -------- POT compatibility patch (POT>=0.9 has no ot.gromov.cg) --------
import ot
def _gwd_fgw(self, M, C1, C2, p, q, G_init=None, alpha=0.5, armijo=False, **kwargs):
    return ot.gromov.fused_gromov_wasserstein(
        M, C1, C2,
        p=p, q=q,
        loss_fun="square_loss",
        alpha=alpha,
        armijo=armijo,
        G0=G_init,
        max_iter=200,
        log=False,
    )
CoordAlignment.gwd = _gwd_fgw
# -----------------------------------------------------------------------

SIM_DIR = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation")
ALGO_ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/spiral/simulation")
FINAL_ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark/results/simulation_pairwise/SPIRAL")

KNN = 6  # edge_KNN_6.csv


def ensure_spatial(adata, name):
    if "spatial" in adata.obsm:
        return adata
    if {"x_centroid", "y_centroid"}.issubset(adata.obs.columns):
        adata.obsm["spatial"] = adata.obs[["x_centroid", "y_centroid"]].to_numpy()
        return adata
    raise KeyError(f"[{name}] missing obsm['spatial'].")


def subset_slice_to_memory(adata, slice_key, sid, n_per_slice, seed):
    mask = (adata.obs[slice_key].to_numpy() == sid)
    idx = np.where(mask)[0]
    if idx.size == 0:
        raise ValueError(f"slice {sid} has 0 obs")

    if n_per_slice is not None and idx.size > n_per_slice:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=n_per_slice, replace=False)

    view = adata[idx, :]
    if getattr(adata, "isbacked", False):
        sub = view.to_memory()
    else:
        sub = view.copy()

    sub = ensure_spatial(sub, f"slice{sid}")
    sub.var_names_make_unique()
    return sub


def write_edge_knn_colon(obs_names, xy, out_path, k=KNN):
    xy = np.asarray(xy)[:, :2]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xy)
    _, nbrs = nn.kneighbors(xy)
    lines = []
    for i in range(xy.shape[0]):
        src = obs_names[i]
        for j in nbrs[i, 1:]:
            lines.append(f"{src}:{obs_names[j]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(lines).to_csv(out_path, index=False, header=False)


def write_gtt_inputs_for_slice(stem, adata_slice, gtt_dir, sid):
    gtt_dir.mkdir(parents=True, exist_ok=True)

    a = adata_slice.copy()
    a.obs_names = [f"{stem}_s{sid}_{x}" for x in a.obs_names.astype(str)]

    # features
    X = a.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    feat = pd.DataFrame(X, index=a.obs_names, columns=a.var_names)
    feat_path = gtt_dir / f"{stem}_s{sid}_features-1.txt"
    feat.to_csv(feat_path)

    # meta (batch required)
    meta = pd.DataFrame(index=a.obs_names)
    meta["batch"] = str(sid)
    for col in ["domain_true", "cell_type_true"]:
        if col in a.obs.columns:
            meta[col] = a.obs[col].astype(str).to_numpy()
    meta_path = gtt_dir / f"{stem}_s{sid}_label-1.txt"
    meta.to_csv(meta_path)

    # coords
    pos = pd.DataFrame(a.obsm["spatial"], index=a.obs_names, columns=["x", "y"])
    pos_path = gtt_dir / f"{stem}_s{sid}_positions-1.txt"
    pos.to_csv(pos_path)

    # edges
    edge_path = gtt_dir / f"{stem}_s{sid}_edge_KNN_{KNN}.csv"
    write_edge_knn_colon(a.obs_names.tolist(), a.obsm["spatial"], edge_path, k=KNN)

    return str(feat_path), str(edge_path), str(meta_path), str(pos_path)


def run_spiral_for_pair_light(feat_file, edge_file, meta_file, out_embed_csv):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available (SPIRAL_integration calls .cuda()).")

    N = pd.read_csv(feat_file[0], header=0, index_col=0).shape[1]
    M = 1

    zdim = 16
    znoise_dim = 4
    hidden = 256

    params = argparse.Namespace(
        seed=0,
        AEdims=[N, [hidden], zdim],
        AEdimsR=[zdim, [hidden], N],
        GSdims=[hidden, zdim],
        zdim=zdim,
        znoise_dim=znoise_dim,
        CLdims=[znoise_dim, [], M],
        DIdims=[zdim - znoise_dim, [16], M],
        beta=1.0,
        agg_class=MeanAggregator,
        num_samples=KNN,
        N_WALKS=KNN,
        WALK_LEN=1,
        N_WALK_LEN=KNN,
        NUM_NEG=KNN,
        epochs=20,
        batch_size=512,
        lr=1e-3,
        weight_decay=5e-4,
        alpha1=N,
        alpha2=1.0,
        alpha3=1.0,
        alpha4=1.0,
        lamda=1.0,
        Q=10.0,
    )

    SPII = SPIRAL_integration(params, feat_file, edge_file, meta_file)
    SPII.train()

    SPII.model.eval()
    all_idx = np.arange(SPII.feat.shape[0])
    all_layer, all_mapping = layer_map(all_idx.tolist(), SPII.adj, len(SPII.params.GSdims))
    all_rows = SPII.adj.tolil().rows[all_layer[0]]

    device = next(SPII.model.parameters()).device
    all_feature = torch.tensor(
        SPII.feat.iloc[all_layer[0], :].values,
        dtype=torch.float32,
        device=device
    )

    all_embed, *_ = SPII.model(
        all_feature, all_layer, all_mapping, all_rows,
        SPII.params.lamda, SPII.de_act, SPII.cl_act
    )
    embed = all_embed[-1].detach().cpu().numpy()

    embed_df = pd.DataFrame(embed, index=SPII.feat.index, columns=[f"GTT_{i}" for i in range(embed.shape[1])])
    Path(out_embed_csv).parent.mkdir(parents=True, exist_ok=True)
    embed_df.to_csv(out_embed_csv)
    return out_embed_csv


def run_alignment_for_pair(meta_file, coord_file, embed_file, out_dir, flags, ub,
                           resolution=0.5, alpha=0.5, types="weighted_mean", R_dirs=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embed = pd.read_csv(embed_file, header=0, index_col=0)

    ann = anndata.AnnData(np.zeros((embed.shape[0], 1)))
    ann.obs_names = embed.index
    ann.obsm["spiral"] = embed.to_numpy()

    sc.pp.neighbors(ann, use_rep="spiral")
    sc.tl.louvain(ann, resolution=resolution)

    cluster_file = out_dir / f"SPIRAL{flags}_louvain.csv"
    ann.obs[["louvain"]].to_csv(cluster_file)

    input_file = [meta_file, coord_file, embed_file, str(cluster_file)]
    CA = CoordAlignment(
        input_file=input_file,
        output_dirs=str(out_dir) + "/",
        ub=np.array(ub, dtype=str),
        flags=flags,
        clust_cate="louvain",
        R_dirs=R_dirs,
        alpha=alpha,
        types=types,
    )

    out_coord = out_dir / f"new_coord{flags}_modify.csv"
    CA.New_Coord.to_csv(out_coord)
    return str(out_coord)


def parse_default_subsample(stem, n_bins, n_cell):
    if stem.startswith("bins_"):
        return n_bins
    if stem.startswith("cell_obs_sectioned_"):
        return n_cell
    return None  # spots full slice


def file_nonempty(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def run_one_dataset(h5ad_path: Path, n_per_slice: int | None, skip_existing: bool, skip_inputs: bool):
    stem = h5ad_path.stem
    print("\n" + "=" * 90)
    print("[DATASET]", stem, "|", h5ad_path)
    print("[SUBSAMPLE]", n_per_slice)
    print("=" * 90)

    backed = stem.startswith("bins_")
    adata = sc.read_h5ad(h5ad_path, backed="r" if backed else None)
    adata = ensure_spatial(adata, stem)

    slice_key = "slice_id"
    slices = sorted(pd.unique(adata.obs[slice_key]))
    slices = [int(x) for x in slices]
    assert len(slices) == 10, f"expected 10 slices, got {len(slices)}"
    print("[SLICES]", slices)

    data_root = ALGO_ROOT / stem
    gtt_dir = data_root / "gtt_input_scanpy"
    pair_out_root = data_root / "gtt_output"
    pair_out_root.mkdir(parents=True, exist_ok=True)

    final_root = FINAL_ROOT / stem
    final_root.mkdir(parents=True, exist_ok=True)

    # prepare per-slice inputs (reuse if present)
    feat_files, edge_files, meta_files, coord_files = {}, {}, {}, {}
    for sid in slices:
        feat_path = gtt_dir / f"{stem}_s{sid}_features-1.txt"
        edge_path = gtt_dir / f"{stem}_s{sid}_edge_KNN_{KNN}.csv"
        meta_path = gtt_dir / f"{stem}_s{sid}_label-1.txt"
        pos_path  = gtt_dir / f"{stem}_s{sid}_positions-1.txt"

        if skip_inputs and file_nonempty(feat_path) and file_nonempty(edge_path) and file_nonempty(meta_path) and file_nonempty(pos_path):
            pass
        else:
            sub = subset_slice_to_memory(adata, slice_key, sid, n_per_slice, seed=1000 + sid)
            write_gtt_inputs_for_slice(stem, sub, gtt_dir, sid)

        feat_files[sid] = str(feat_path)
        edge_files[sid] = str(edge_path)
        meta_files[sid] = str(meta_path)
        coord_files[sid] = str(pos_path)

    pairs = list(itertools.combinations(slices, 2))
    print("[PAIRS]", len(pairs), "(expected 45)")

    done_ct = 0
    for a, b in pairs:
        pair_tag = f"pair_{a}_{b}"
        algo_pair_dir = pair_out_root / pair_tag
        final_pair_dir = final_root / pair_tag
        algo_pair_dir.mkdir(parents=True, exist_ok=True)
        final_pair_dir.mkdir(parents=True, exist_ok=True)

        out_embed = algo_pair_dir / f"SPIRAL_{stem}_s{a}_s{b}_embed_512.csv"
        out_coord = final_pair_dir / f"new_coord_s{a}_s{b}_modify.csv"

        if skip_existing and file_nonempty(out_coord):
            done_ct += 1
            print(f"[SKIP] {stem} {pair_tag} (coord exists)")
            continue

        feat_file  = [feat_files[a], feat_files[b]]
        edge_file  = [edge_files[a], edge_files[b]]
        meta_file  = [meta_files[a], meta_files[b]]
        coord_file = [coord_files[a], coord_files[b]]

        print("-" * 80)
        print(f"[RUN] {stem} {pair_tag}")

        # If embed exists, reuse it to save time
        if skip_existing and file_nonempty(out_embed):
            embed_file = str(out_embed)
            print(f"[REUSE] embed exists: {out_embed}")
        else:
            embed_file = run_spiral_for_pair_light(feat_file, edge_file, meta_file, str(out_embed))

        flags = f"_s{a}_s{b}"
        _ = run_alignment_for_pair(
            meta_file=meta_file,
            coord_file=coord_file,
            embed_file=embed_file,
            out_dir=str(final_pair_dir),
            flags=flags,
            ub=[str(a), str(b)],
            R_dirs=None,
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[DONE DATASET] {stem} | already_done={done_ct}/45")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None, help="e.g. bins_X cell_obs_sectioned_Z (default: all 9)")
    ap.add_argument("--n_per_slice_bins", type=int, default=6000)
    ap.add_argument("--n_per_slice_cell", type=int, default=6000)
    ap.add_argument("--skip_existing", action="store_true", help="Skip pairs with existing final coord; reuse existing embeddings.")
    ap.add_argument("--skip_inputs", action="store_true", help="Reuse existing per-slice GTT inputs if present.")
    args = ap.parse_args()

    all_files = [
        SIM_DIR / "bins_X.h5ad",
        SIM_DIR / "bins_Y.h5ad",
        SIM_DIR / "bins_Z.h5ad",
        SIM_DIR / "cell_obs_sectioned_X.h5ad",
        SIM_DIR / "cell_obs_sectioned_Y.h5ad",
        SIM_DIR / "cell_obs_sectioned_Z.h5ad",
        SIM_DIR / "spots_X.h5ad",
        SIM_DIR / "spots_Y.h5ad",
        SIM_DIR / "spots_Z.h5ad",
    ]

    if args.datasets:
        wanted = set(args.datasets)
        files = [p for p in all_files if p.stem in wanted]
    else:
        files = all_files

    for p in files:
        n_per_slice = parse_default_subsample(p.stem, args.n_per_slice_bins, args.n_per_slice_cell)
        run_one_dataset(p, n_per_slice, skip_existing=args.skip_existing, skip_inputs=args.skip_inputs)


if __name__ == "__main__":
    main()
