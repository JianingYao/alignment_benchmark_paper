#!/usr/bin/env python3
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import scanpy as sc
import anndata as ad
import torch
import easydict
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------ SANTO repo + imports ------------------
SANTO_ROOT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/guan/envs_github/SANTO"
os.chdir(SANTO_ROOT)
if SANTO_ROOT not in sys.path:
    sys.path.insert(0, SANTO_ROOT)

from SANTO_utils import santo


# ------------------ Defaults (based on your sim sizes) ------------------
def default_subsample_n(stem: str):
    # bins_*: huge -> MUST subsample per slice
    if stem.startswith("bins_"):
        return 6000
    # cell_*: 600k total -> subsample recommended
    if stem.startswith("cell_obs_sectioned_"):
        return 6000
    # spots_*: ~4,356 per slice -> OK to keep full slice
    if stem.startswith("spots_"):
        return None
    return 6000


def ensure_spatial(adata: ad.AnnData, name: str) -> ad.AnnData:
    if "spatial" in adata.obsm:
        return adata
    raise KeyError(f"[{name}] Missing obsm['spatial'].")


def build_args(epochs: int, lr: float, k: int, alpha: float) -> easydict.EasyDict:
    args = easydict.EasyDict({})
    args.epochs = epochs
    args.lr = lr
    args.k = k
    args.alpha = alpha
    args.diff_omics = False
    args.mode = "align"
    args.dimension = 2
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return args


def json_safe(d):
    out = {}
    for k, v in d.items():
        try:
            out[k] = np.array(v).tolist()
        except Exception:
            out[k] = v
    return out


def get_slice_ids(obs_slice):
    vals = np.unique(obs_slice)
    try:
        vals = np.array(sorted(vals, key=lambda x: float(x)))
    except Exception:
        pass
    return vals


def all_pairs(slice_ids):
    pairs = []
    for i in range(len(slice_ids)):
        for j in range(i + 1, len(slice_ids)):
            pairs.append((slice_ids[i], slice_ids[j]))
    return pairs  # 45 pairs for 10 slices


# --------- CRITICAL FIX HERE: backed subset -> to_memory() ----------
def load_subsampled_slice(adata_backed, slice_to_idx, sid, n, seed, label):
    idx_all = slice_to_idx[sid]

    if (n is not None) and (len(idx_all) > n):
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx_all, size=n, replace=False)
    else:
        idx = idx_all

    # sorting is nicer for backed IO
    idx = np.sort(idx)

    # In backed mode, you cannot .copy() without filename.
    # Use .to_memory() to load the subset into RAM.
    view = adata_backed[idx, :]
    sub = view.to_memory()

    sub = ensure_spatial(sub, label)
    sub.uns["subsample_meta"] = {"n_subsample": None if n is None else int(n), "seed": int(seed)}
    sub.uns["slice_id_value"] = str(sid)
    sub.obs["__orig_idx__"] = idx  # helpful for debugging / traceability
    return sub


def run_one_pair(src: ad.AnnData, tgt: ad.AnnData, args, out_src: Path, out_tgt: Path, meta: dict, skip_existing: bool):
    if skip_existing and out_src.exists() and out_tgt.exists():
        print(f"[SKIP] {out_src.name}")
        return

    aligned_src_cor, trans_dict = santo(src, tgt, args)

    src.obsm["align_spatial"] = aligned_src_cor
    src.uns["santo_meta"] = meta
    src.uns["santo_transform"] = json_safe(trans_dict)

    out_src.parent.mkdir(parents=True, exist_ok=True)
    print(f"[SAVE] {out_src}")
    src.write_h5ad(out_src, compression="gzip")
    print(f"[SAVE] {out_tgt}")
    tgt.write_h5ad(out_tgt, compression="gzip")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--out_root", default="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/simulation_pairwise/SANTO", type=str)
    parser.add_argument("--n_per_slice", default=-1, type=int, help="-1=auto, 0=no subsample, >0=subsample per slice")
    parser.add_argument("--pair_index", default=-1, type=int, help="-1=all pairs, else run one pair (0..44)")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--epochs", default=40, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--k", default=5, type=int)
    parser.add_argument("--alpha", default=0.1, type=float)
    parser.add_argument("--seed", default=0, type=int)
    args_cli = parser.parse_args()

    in_path = Path(args_cli.input)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    stem = in_path.stem
    out_dir = Path(args_cli.out_root) / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if args_cli.n_per_slice == -1:
        n_per_slice = default_subsample_n(stem)
    elif args_cli.n_per_slice == 0:
        n_per_slice = None
    else:
        n_per_slice = int(args_cli.n_per_slice)

    santo_args = build_args(args_cli.epochs, args_cli.lr, args_cli.k, args_cli.alpha)

    print("[INPUT]", in_path)
    print("[OUT]", out_dir)
    print("[SUBSAMPLE] n_per_slice =", n_per_slice)
    print("[SANTO args]", {k: str(v) for k, v in santo_args.items()})

    # backed read to avoid loading bins_* huge matrices into RAM
    adata = sc.read_h5ad(in_path, backed="r")

    if "slice_id" not in adata.obs.columns:
        raise KeyError("Expected obs['slice_id'] in simulation data.")
    if "spatial" not in adata.obsm.keys():
        raise KeyError("Expected obsm['spatial'] in simulation data.")

    obs_slice = adata.obs["slice_id"].to_numpy()
    slice_ids = get_slice_ids(obs_slice)

    # build indices per slice (cast to int32 to reduce RAM)
    slice_to_idx = {}
    for sid in slice_ids:
        slice_to_idx[sid] = np.where(obs_slice == sid)[0].astype(np.int32)

    pairs = all_pairs(slice_ids)
    print(f"[SLICES] {list(slice_ids)}")
    print(f"[PAIRS] total={len(pairs)} (expected 45 for 10 slices)")

    if args_cli.pair_index >= 0:
        if args_cli.pair_index >= len(pairs):
            raise ValueError(f"pair_index out of range: {args_cli.pair_index} (max {len(pairs)-1})")
        pairs_to_run = [pairs[args_cli.pair_index]]
    else:
        pairs_to_run = pairs

    for (sid_src, sid_tgt) in pairs_to_run:
        tag = f"{stem}_s{sid_src}_to_s{sid_tgt}"
        out_src = out_dir / f"SANTO_{tag}_src_aligned.h5ad"
        out_tgt = out_dir / f"SANTO_{tag}_tgt_ref.h5ad"

        seed_src = args_cli.seed + int(sid_src) * 1000 + int(sid_tgt) * 10 + 1
        seed_tgt = args_cli.seed + int(sid_src) * 1000 + int(sid_tgt) * 10 + 2

        src = load_subsampled_slice(adata, slice_to_idx, sid_src, n_per_slice, seed_src, label=f"{stem}:slice{sid_src}")
        tgt = load_subsampled_slice(adata, slice_to_idx, sid_tgt, n_per_slice, seed_tgt, label=f"{stem}:slice{sid_tgt}")

        meta = {
            "dataset": stem,
            "src_slice_id": str(sid_src),
            "tgt_slice_id": str(sid_tgt),
            "mode": santo_args.mode,
            "epochs": int(santo_args.epochs),
            "k": int(santo_args.k),
            "alpha": float(santo_args.alpha),
            "diff_omics": bool(santo_args.diff_omics),
            "n_per_slice": None if n_per_slice is None else int(n_per_slice),
        }

        print(f"\n========== RUN {tag} ==========")
        print(f"[SRC] n_obs={src.n_obs:,} n_vars={src.n_vars}")
        print(f"[TGT] n_obs={tgt.n_obs:,} n_vars={tgt.n_vars}")

        run_one_pair(src, tgt, santo_args, out_src, out_tgt, meta, skip_existing=args_cli.skip_existing)

    print("\n[DONE] Finished:", stem)
    print("[OUT]", out_dir)


if __name__ == "__main__":
    main()
