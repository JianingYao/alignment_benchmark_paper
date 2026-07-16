#!/usr/bin/env python3
import argparse
import gc
import os
import sys
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors

# ----------------------------
# Prefer GitHub SPIRAL if present
# ----------------------------
SPIRAL_REPO = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/envs_github/SPIRAL"
if os.path.isdir(SPIRAL_REPO) and SPIRAL_REPO not in sys.path:
    sys.path.insert(0, SPIRAL_REPO)

from spiral.main import SPIRAL_integration
from spiral.utils import layer_map
from spiral.layers import MeanAggregator
from spiral.CoordAlignment import CoordAlignment

# ----------------------------
# POT>=0.9 compatibility patch
# ----------------------------
import ot


def _gwd_fgw(self, M, C1, C2, p, q, G_init=None, alpha=0.5, armijo=False, **kwargs):
    return ot.gromov.fused_gromov_wasserstein(
        M,
        C1,
        C2,
        p=p,
        q=q,
        loss_fun="square_loss",
        alpha=alpha,
        armijo=armijo,
        G0=G_init,
        max_iter=200,
        log=False,
    )


CoordAlignment.gwd = _gwd_fgw

# ------------------ Inputs (fixed colon data) ------------------
VISIUM_PATH = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad"
)
VISIUMHD_16UM_PATH = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad"
)
XENIUM_PATH = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad"
)

# ------------------ Outputs ------------------
ALGO_ROOT = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/spiral/colon_pairwise_fixed/P2CRC"
)
FINAL_ROOT = Path(
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/SPIRAL/fixed_results"
)

KNN = 6
MEMORY_EXIT_CODE = 86
RETRY_STAGE = int(os.getenv("SPIRAL_RETRY_STAGE", "0"))
FORCE_RERUN_EXISTING = os.getenv("SPIRAL_FORCE_RERUN_EXISTING", "0") == "1"
MAX_GENES = int(os.getenv("SPIRAL_MAX_GENES", "3000"))

STAGE_PLANS = {
    0: {"Visium": None, "VisiumHD_16um": None, "Xenium": None},
    1: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SPIRAL_STAGE1_VISIUMHD_N", "50000")),
        "Xenium": int(os.getenv("SPIRAL_STAGE1_XENIUM_N", "80000")),
    },
    2: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SPIRAL_STAGE2_VISIUMHD_N", "30000")),
        "Xenium": int(os.getenv("SPIRAL_STAGE2_XENIUM_N", "50000")),
    },
    3: {
        "Visium": None,
        "VisiumHD_16um": int(os.getenv("SPIRAL_STAGE3_VISIUMHD_N", "20000")),
        "Xenium": int(os.getenv("SPIRAL_STAGE3_XENIUM_N", "20000")),
    },
}
if RETRY_STAGE not in STAGE_PLANS:
    raise ValueError(f"Invalid SPIRAL_RETRY_STAGE={RETRY_STAGE}. Valid stages: {list(STAGE_PLANS)}")

PAIR_CONFIGS = {
    0: {
        "tag": "P2CRC_Visium_to_VisiumHD",
        "A": "Visium",
        "B": "VisiumHD_16um",
        "A_path": VISIUM_PATH,
        "B_path": VISIUMHD_16UM_PATH,
        "A_seed": 0,
        "B_seed": 1,
        "ub": ["0", "1"],
    },
    1: {
        "tag": "P2CRC_Visium_to_Xenium",
        "A": "Visium",
        "B": "Xenium",
        "A_path": VISIUM_PATH,
        "B_path": XENIUM_PATH,
        "A_seed": 0,
        "B_seed": 1,
        "ub": ["0", "1"],
    },
    2: {
        "tag": "P2CRC_VisiumHD_to_Xenium",
        "A": "VisiumHD_16um",
        "B": "Xenium",
        "A_path": VISIUMHD_16UM_PATH,
        "B_path": XENIUM_PATH,
        "A_seed": 0,
        "B_seed": 1,
        "ub": ["0", "1"],
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair-index",
        type=int,
        default=os.getenv("SPIRAL_PAIR_INDEX"),
        help="Pair index to run: 0=Visium->VisiumHD, 1=Visium->Xenium, 2=VisiumHD->Xenium",
    )
    return parser.parse_args()


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def is_memory_related_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    memory_markers = [
        "out of memory",
        "cuda out of memory",
        "oom",
        "cublas_status_alloc_failed",
        "cuda error: out of memory",
        "std::bad_alloc",
        "can't allocate memory",
        "cannot allocate memory",
        "not enough memory",
        "alloc failed",
        "killed",
    ]
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return any(marker in msg for marker in memory_markers)


def ensure_path_exists(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")


def ensure_spatial(adata: ad.AnnData, name: str) -> ad.AnnData:
    if "spatial" in adata.obsm:
        return adata

    for key in ["X_spatial", "spatial_image", "spatial_pixel"]:
        if key in adata.obsm:
            adata.obsm["spatial"] = np.asarray(adata.obsm[key]).copy()
            print(f"[{name}] using adata.obsm['{key}'] -> adata.obsm['spatial']")
            return adata

    obs_pairs = [
        ("x_centroid", "y_centroid"),
        ("x", "y"),
        ("xcoord", "ycoord"),
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
        ("array_col", "array_row"),
    ]
    for x_col, y_col in obs_pairs:
        if {x_col, y_col}.issubset(adata.obs.columns):
            adata.obsm["spatial"] = adata.obs[[x_col, y_col]].to_numpy()
            print(f"[{name}] using obs[['{x_col}', '{y_col}']] -> adata.obsm['spatial']")
            return adata

    raise KeyError(
        f"[{name}] could not find spatial coordinates. obsm keys={list(adata.obsm.keys())}; "
        f"obs columns sample={list(adata.obs.columns[:20])}"
    )


def zscore_xy(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)[:, :2]
    mu = xy.mean(axis=0)
    sd = xy.std(axis=0)
    sd[sd == 0] = 1.0
    return (xy - mu) / sd


def sample_obs_idx(n_obs: int, n_keep: int | None, seed: int) -> np.ndarray:
    if n_keep is None or n_obs <= n_keep:
        return np.arange(n_obs)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_obs, size=n_keep, replace=False)
    return np.sort(idx)


def hvg_list(x: ad.AnnData):
    if "highly_variable" in x.var.columns:
        hv = x.var.index[x.var["highly_variable"].astype(bool)].astype(str).to_numpy()
        return hv
    return None


def choose_genes_pair(a: ad.AnnData, b: ad.AnnData, max_genes: int) -> np.ndarray:
    shared = np.intersect1d(a.var_names.astype(str), b.var_names.astype(str))
    if shared.size == 0:
        raise ValueError("No shared genes between the two datasets.")

    ha = hvg_list(a)
    hb = hvg_list(b)

    cand = shared
    if ha is not None and hb is not None:
        inter = np.intersect1d(shared, np.intersect1d(ha, hb))
        if inter.size > 0:
            cand = inter
    elif ha is not None:
        inter = np.intersect1d(shared, ha)
        if inter.size > 0:
            cand = inter
    elif hb is not None:
        inter = np.intersect1d(shared, hb)
        if inter.size > 0:
            cand = inter

    if cand.size > max_genes:
        cand = cand[:max_genes]
    return cand


def load_ref_dataset(path: Path, name: str, backed: bool) -> ad.AnnData:
    ensure_path_exists(path)
    adata = sc.read_h5ad(path, backed="r" if backed else None)
    adata = ensure_spatial(adata, name)
    return adata


def load_pair_subset(path: Path, name: str, genes: np.ndarray, n_keep: int | None, seed: int, backed: bool) -> ad.AnnData:
    adata = sc.read_h5ad(path, backed="r" if backed else None)
    adata = ensure_spatial(adata, name)

    obs_idx = sample_obs_idx(adata.n_obs, n_keep, seed)
    view = adata[obs_idx, genes]
    sub = view.to_memory() if getattr(adata, "isbacked", False) else view.copy()
    sub = ensure_spatial(sub, name)
    sub.var_names_make_unique()
    sub.uns["subsample_meta"] = {
        "used_subsampling": n_keep is not None and len(obs_idx) < adata.n_obs,
        "requested_n": None if n_keep is None else int(n_keep),
        "original_n_obs": int(adata.n_obs),
        "subsampled_n_obs": int(sub.n_obs),
        "seed": int(seed),
        "retry_stage": int(RETRY_STAGE),
    }
    if sub.uns["subsample_meta"]["used_subsampling"]:
        sub.obs["__orig_obs_name__"] = sub.obs_names.astype(str)
    return sub


def get_pair_paths(pair_tag: str, A: str, B: str):
    data_root = ALGO_ROOT / pair_tag
    gtt_dir = data_root / "gtt_input_scanpy"
    out_dir = data_root / "gtt_output"
    final_dir = FINAL_ROOT / pair_tag
    flags = f"_{A}_{B}"
    embed_path = out_dir / f"SPIRAL_{pair_tag}_embed_512.csv"
    cluster_path = final_dir / f"SPIRAL{flags}_louvain.csv"
    coord_path = final_dir / f"new_coord{flags}_modify.csv"
    return data_root, gtt_dir, out_dir, final_dir, embed_path, cluster_path, coord_path, flags


def outputs_complete(pair_tag: str, A: str, B: str) -> bool:
    _, _, _, final_dir, _, cluster_path, coord_path, _ = get_pair_paths(pair_tag, A, B)
    if FORCE_RERUN_EXISTING:
        print(f"[INFO] FORCE_RERUN_EXISTING=1, will overwrite outputs for {pair_tag} if present.")
        return False
    if coord_path.exists() and cluster_path.exists():
        print(f"[SKIP] Existing outputs found for {pair_tag}:")
        print(f"       {cluster_path}")
        print(f"       {coord_path}")
        return True
    if coord_path.exists() != cluster_path.exists():
        print(f"[WARN] Partial final outputs detected for {pair_tag}. Removing stale output(s).")
        for p in [cluster_path, coord_path]:
            if p.exists():
                print(f"       removing {p}")
                p.unlink()
    final_dir.mkdir(parents=True, exist_ok=True)
    return False


def write_edge_knn_colon(obs_names, xy, out_path: Path, k: int = KNN):
    xy = np.asarray(xy, dtype=float)[:, :2]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xy)
    _, nbrs = nn.kneighbors(xy)

    lines = []
    for i in range(xy.shape[0]):
        src = obs_names[i]
        for j in nbrs[i, 1:]:
            lines.append(f"{src}:{obs_names[j]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(lines).to_csv(out_path, index=False, header=False)


def write_gtt_inputs_for_sample(pair_tag: str, sample_tag: str, adata: ad.AnnData, gtt_dir: Path, batch_id: int):
    gtt_dir.mkdir(parents=True, exist_ok=True)

    a = adata.copy()
    a.obs_names = [f"{pair_tag}_{sample_tag}_{x}" for x in a.obs_names.astype(str)]

    X = a.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    feat = pd.DataFrame(X, index=a.obs_names, columns=a.var_names)
    feat_path = gtt_dir / f"{pair_tag}_{sample_tag}_features-1.txt"
    feat.to_csv(feat_path)

    meta = pd.DataFrame(index=a.obs_names)
    meta["batch"] = str(batch_id)
    if "region" in a.obs.columns:
        meta["region"] = a.obs["region"].astype(str).to_numpy()
    meta_path = gtt_dir / f"{pair_tag}_{sample_tag}_label-1.txt"
    meta.to_csv(meta_path)

    xy = zscore_xy(a.obsm["spatial"])
    pos = pd.DataFrame(xy, index=a.obs_names, columns=["x", "y"])
    pos_path = gtt_dir / f"{pair_tag}_{sample_tag}_positions-1.txt"
    pos.to_csv(pos_path)

    edge_path = gtt_dir / f"{pair_tag}_{sample_tag}_edge_KNN_{KNN}.csv"
    write_edge_knn_colon(a.obs_names.tolist(), xy, edge_path, k=KNN)

    return str(feat_path), str(edge_path), str(meta_path), str(pos_path)


def run_spiral_for_pair_light(feat_file, edge_file, meta_file, out_embed_csv):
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

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Submit this script on a GPU node (SBATCH --gres=gpu:1).")

    SPII = SPIRAL_integration(params, feat_file, edge_file, meta_file)
    SPII.train()

    SPII.model.eval()
    all_idx = np.arange(SPII.feat.shape[0])
    all_layer, all_mapping = layer_map(all_idx.tolist(), SPII.adj, len(SPII.params.GSdims))
    all_rows = SPII.adj.tolil().rows[all_layer[0]]

    device = next(SPII.model.parameters()).device
    all_feature = torch.tensor(SPII.feat.iloc[all_layer[0], :].values, dtype=torch.float32, device=device)

    all_embed, *_ = SPII.model(
        all_feature,
        all_layer,
        all_mapping,
        all_rows,
        SPII.params.lamda,
        SPII.de_act,
        SPII.cl_act,
    )
    embed = all_embed[-1].detach().cpu().numpy()

    embed_df = pd.DataFrame(embed, index=SPII.feat.index, columns=[f"GTT_{i}" for i in range(embed.shape[1])])
    Path(out_embed_csv).parent.mkdir(parents=True, exist_ok=True)
    embed_df.to_csv(out_embed_csv)
    return out_embed_csv


def run_alignment_for_pair(meta_file, coord_file, embed_file, out_dir: Path, flags: str, ub, resolution=0.5, alpha=0.5, types="weighted_mean"):
    out_dir.mkdir(parents=True, exist_ok=True)

    embed = pd.read_csv(embed_file, header=0, index_col=0)
    ann = ad.AnnData(np.zeros((embed.shape[0], 1)))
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
        R_dirs=None,
        alpha=alpha,
        types=types,
    )

    out_coord = out_dir / f"new_coord{flags}_modify.csv"
    CA.New_Coord.to_csv(out_coord)
    return str(cluster_file), str(out_coord)


def run_selected_pair(pair_index: int):
    if pair_index not in PAIR_CONFIGS:
        raise ValueError(f"Invalid pair_index={pair_index}. Valid: {list(PAIR_CONFIGS)}")

    cfg = PAIR_CONFIGS[pair_index]
    pair_tag = cfg["tag"]
    A = cfg["A"]
    B = cfg["B"]

    if outputs_complete(pair_tag, A, B):
        return

    stage_label = "full" if RETRY_STAGE == 0 else f"fallback_stage_{RETRY_STAGE}"
    print("\n[RUN STRATEGY]")
    print(f"  pair_index: {pair_index}")
    print(f"  pair_tag: {pair_tag}")
    print(f"  RETRY_STAGE: {RETRY_STAGE} ({stage_label})")
    print(f"  FORCE_RERUN_EXISTING: {FORCE_RERUN_EXISTING}")
    print(f"  MAX_GENES: {MAX_GENES}")
    print(f"  Stage plan: {STAGE_PLANS[RETRY_STAGE]}")

    plan = STAGE_PLANS[RETRY_STAGE]
    a_backed = A != "Visium"
    b_backed = B != "Visium"

    refA = load_ref_dataset(cfg["A_path"], A, backed=a_backed)
    refB = load_ref_dataset(cfg["B_path"], B, backed=b_backed)
    genes = choose_genes_pair(refA, refB, max_genes=MAX_GENES)
    print(f"[GENES] shared genes used = {len(genes)}")

    adA = load_pair_subset(cfg["A_path"], A, genes, plan[A], seed=cfg["A_seed"], backed=a_backed)
    adB = load_pair_subset(cfg["B_path"], B, genes, plan[B], seed=cfg["B_seed"], backed=b_backed)
    print(f"[OBS] {A}: n={adA.n_obs}, vars={adA.n_vars} | {B}: n={adB.n_obs}, vars={adB.n_vars}")

    _, gtt_dir, out_dir, final_dir, embed_path, _, _, flags = get_pair_paths(pair_tag, A, B)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    fa, ea, ma, pa = write_gtt_inputs_for_sample(pair_tag, A, adA, gtt_dir, batch_id=0)
    fb, eb, mb, pb = write_gtt_inputs_for_sample(pair_tag, B, adB, gtt_dir, batch_id=1)

    feat_file = [fa, fb]
    edge_file = [ea, eb]
    meta_file = [ma, mb]
    coord_file = [pa, pb]

    print(f"[MID] {gtt_dir}")
    embed_file = run_spiral_for_pair_light(feat_file, edge_file, meta_file, str(embed_path))
    print(f"[EMBED] {embed_file}")

    cluster_file, aligned_path = run_alignment_for_pair(
        meta_file=meta_file,
        coord_file=coord_file,
        embed_file=embed_file,
        out_dir=final_dir,
        flags=flags,
        ub=cfg["ub"],
        alpha=0.5,
        types="weighted_mean",
    )
    print(f"[CLUSTER] {cluster_file}")
    print(f"[ALIGNED] {aligned_path}")


def main():
    args = parse_args()
    if args.pair_index is None:
        raise ValueError("Please provide --pair-index (0, 1, or 2). This parallel runner is intended for one pair per task.")

    ALGO_ROOT.mkdir(parents=True, exist_ok=True)
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        run_selected_pair(int(args.pair_index))
    except Exception as exc:
        clear_memory()
        if is_memory_related_error(exc):
            print(f"\n[MEMORY-RELATED ERROR] {type(exc).__name__}: {exc}")
            traceback.print_exc()
            sys.exit(MEMORY_EXIT_CODE)
        print(f"\n[NON-MEMORY ERROR] {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
    finally:
        clear_memory()

    print("\n[DONE] Requested fixed colon SPIRAL pairwise alignment finished.")
    print(f"[MID] {ALGO_ROOT}")
    print(f"[OUT] {FINAL_ROOT}")


if __name__ == "__main__":
    main()
