#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Run SPIRAL (ultra-light) + MERFISH CoordAlignment on all slice pairs.

Usage (inside SPIRAL env):
    python code/guan/SPIRAL/running_data/spiral_merfish_all_pairs.py --max_pairs 5
    python code/guan/SPIRAL/running_data/spiral_merfish_all_pairs.py
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import scanpy as sc
import anndata as ad

from spiral.main import SPIRAL_integration
from spiral.utils import layer_map
from spiral.layers import MeanAggregator
from merfish_spiral_coord_alignment import CoordAlignment

# ---------------------------------------------------------------------
# Global paths
# ---------------------------------------------------------------------
spiral_merfish_root = (
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/"
    "algorithm-data/spiral/mouse_merfish"
)

gtt_dir   = os.path.join(spiral_merfish_root, "gtt_input_scanpy")
out_dir   = os.path.join(spiral_merfish_root, "gtt_output")
align_dir = os.path.join(spiral_merfish_root, "gtt_align_output")

os.makedirs(out_dir, exist_ok=True)
os.makedirs(align_dir, exist_ok=True)

# graph params 
KNN = 6


# ---------------------------------------------------------------------
# SPIRAL ultra-light integration for one pair
# ---------------------------------------------------------------------
def run_spiral_for_group_ultralight(slice_list):
    """
    Run an *ultra-light* SPIRAL model on a group of slices and save embeddings.
    
    Parameters
    ----------
    slice_list : list[str]
        List of MERFISH slice IDs, e.g. ["mouse_10_-0.04", "mouse_10_-0.09"].
    
    Returns
    -------
    out_path : str
        Path to saved embedding CSV.
    batch_size : int
        Batch size used in training (for later reuse).
    """
    # ensure string
    samples = np.array(slice_list, dtype=str)

    # group tag used in output filenames
    group_tag   = "_".join(samples)          # e.g. "mouse_10_-0.04_mouse_10_-0.09"
    flag_prefix = "-".join(samples) + "_"    # e.g. "mouse_10_-0.04-mouse_10_-0.09_"

    feat_file  = []
    edge_file  = []
    meta_file  = []

    flags_for_name = ""
    for sid in samples:
        prefix = f"{flag_prefix}{sid}"
        feat_file.append(os.path.join(gtt_dir, f"{prefix}_features-1.txt"))
        edge_file.append(os.path.join(gtt_dir, f"{prefix}_edge_KNN_{KNN}.csv"))
        meta_file.append(os.path.join(gtt_dir, f"{prefix}_label-1.txt"))
        flags_for_name += f"_{sid}"

    # basic sanity check: all files exist
    print("[CHECK] Files for this group:")
    for f in feat_file:
        print("  feat:", f, "  (exists:", os.path.exists(f), ")")
    for e in edge_file:
        print("  edge:", e, "  (exists:", os.path.exists(e), ")")
    for m in meta_file:
        print("  meta:", m, "  (exists:", os.path.exists(m), ")")

    # number of genes (columns)
    N = pd.read_csv(feat_file[0], header=0, index_col=0).shape[1]
    # number of slices (batches)
    M = 1 if len(samples) == 2 else len(samples)

    # -----------------------------
    # define an even lighter model
    # -----------------------------
    zdim       = 8      # latent dimension (smaller than before)
    znoise_dim = 2      # noise dim
    hidden     = 128    # hidden size

    cl_in_dim = znoise_dim         # classifier input
    di_in_dim = zdim - znoise_dim  # discriminator input (8 - 2 = 6)

    epochs     = 5      # fewer epochs
    batch_size = 256    # smaller batch

    params = argparse.Namespace(
        seed = 0,

        # encoder / decoder
        AEdims  = [N,      [hidden], zdim],   # N -> 128 -> 8
        AEdimsR = [zdim,   [hidden], N],      # 8 -> 128 -> N

        # GraphSAGE
        GSdims  = [hidden, zdim],             # 128 -> 8

        # latent dims
        zdim       = zdim,
        znoise_dim = znoise_dim,

        # classifier & discriminator
        CLdims = [cl_in_dim, [], M],          # [2, [], M]
        DIdims = [di_in_dim, [16], M],        # [6, [16], M]

        beta      = 1.0,
        agg_class = MeanAggregator,
        num_samples = KNN,

        # random-walk negative sampling (kept small)
        N_WALKS    = KNN,
        WALK_LEN   = 1,
        N_WALK_LEN = KNN,
        NUM_NEG    = KNN,

        # training
        epochs       = epochs,
        batch_size   = batch_size,
        lr           = 1e-3,
        weight_decay = 5e-4,

        # loss weights
        alpha1 = N,     # decoder
        alpha2 = 1.0,   # GraphSAGE
        alpha3 = 1.0,   # classifier
        alpha4 = 1.0,   # discriminator
        lamda  = 1.0,   # GRL
        Q      = 10.0,  # negative loss weight
    )

    # GPU check
    if not torch.cuda.is_available():
        print("[WARN] torch.cuda.is_available() is False. SPIRAL usually expects GPU.")
    else:
        device_name = torch.cuda.get_device_name(0)
        print(f"[INFO] Using GPU device: {device_name}")

    # -----------------------------
    # run SPIRAL integration
    # -----------------------------
    print(f"[SPIRAL-ULTRA] Starting training for group {group_tag}: {list(samples)}")
    SPII = SPIRAL_integration(params, feat_file, edge_file, meta_file)
    SPII.train()
    print(f"[SPIRAL-ULTRA] Training finished for group {group_tag}")

    # -----------------------------
    # extract embeddings
    # -----------------------------
    SPII.model.eval()
    all_idx = np.arange(SPII.feat.shape[0])

    all_layer, all_mapping = layer_map(
        all_idx.tolist(), SPII.adj, len(SPII.params.GSdims)
    )
    all_rows = SPII.adj.tolil().rows[all_layer[0]]

    device = next(SPII.model.parameters()).device
    all_feature = torch.tensor(
        SPII.feat.iloc[all_layer[0], :].values,
        dtype=torch.float32,
        device=device,
    )

    all_embed, ae_out, clas_out, disc_out = SPII.model(
        all_feature,
        all_layer,
        all_mapping,
        all_rows,
        SPII.params.lamda,
        SPII.de_act,
        SPII.cl_act,
    )

    [ae_embed, gs_embed, embed] = all_embed
    embed = embed.detach().cpu().numpy()

    embed_cols = [f"GTT_{i}" for i in range(embed.shape[1])]
    embed_df   = pd.DataFrame(embed, index=SPII.feat.index, columns=embed_cols)

    out_path = os.path.join(
        out_dir,
        f"SPIRAL_{group_tag}{flags_for_name}_embed_{batch_size}.csv"
    )
    embed_df.to_csv(out_path)
    print(f"[SPIRAL-ULTRA] Saved embeddings to: {out_path}")

    return out_path, batch_size


# ---------------------------------------------------------------------
# SPIRAL alignment for one MERFISH pair
# ---------------------------------------------------------------------
def run_spiral_alignment_for_pair_merfish(
    slice_pair,
    batch_size=256,
    resolution=0.5,
    alpha=0.5,
    types="weighted_mean",
):
    """
    Run SPIRAL-alignment (CoordAlignment) for a 2-slice MERFISH pair.

    Parameters
    ----------
    slice_pair : list or tuple of str
        e.g. ["mouse_10_-0.04", "mouse_10_-0.09"]
    batch_size : int
        Must match the batch_size used in SPIRAL training (for file name).
    resolution : float
        Louvain resolution for clustering on the SPIRAL embedding.
    alpha : float
        CoordAlignment alpha parameter.
    types : str
        CoordAlignment 'types' parameter, e.g. 'weighted_mean'.

    Returns
    -------
    out_coord_file : str
        Path to saved aligned coordinates CSV.
    """
    # ---- basic sanity checks ----
    if len(slice_pair) != 2:
        raise ValueError(
            "slice_pair must have length 2, e.g. ['mouse_10_-0.04', 'mouse_10_-0.09']."
        )

    s1, s2 = map(str, slice_pair)
    samples = [s1, s2]

    print(f"[ALIGN-MERFISH] Running alignment for pair: {s1} vs {s2}")

    # prefixes used for SPIRAL gtt inputs
    flags1    = f"{s1}-{s2}"    # used in *_features-1.txt, *_label-1.txt, *_positions-1.txt
    flags     = "".join(f"_{s}" for s in samples)   # e.g. "_mouse_10_-0.04_mouse_10_-0.09"
    group_tag = f"{s1}_{s2}"                        # e.g. "mouse_10_-0.04_mouse_10_-0.09"

    # ---- file lists (meta, coord) ----
    meta_file  = []
    coord_file = []

    for s in samples:
        prefix = f"{flags1}_{s}"
        meta_file.append(os.path.join(gtt_dir,  f"{prefix}_label-1.txt"))
        coord_file.append(os.path.join(gtt_dir, f"{prefix}_positions-1.txt"))

    # ---- embedding file from SPIRAL-ULTRA ----
    embed_file = os.path.join(
        out_dir,
        f"SPIRAL_{group_tag}{flags}_embed_{batch_size}.csv"
    )
    if not os.path.exists(embed_file):
        raise FileNotFoundError(f"Embedding file not found: {embed_file}")

    print(f"[ALIGN-MERFISH] Using embedding: {embed_file}")

    # ------------------------------------------------------------------
    # 1) Louvain clustering on the SPIRAL embedding
    # ------------------------------------------------------------------
    embed = pd.read_csv(embed_file, header=0, index_col=0)

    ann = ad.AnnData(np.zeros((embed.shape[0], 1)))
    ann.obs_names = embed.index
    ann.obsm["X_spiral"] = embed.to_numpy()

    sc.pp.neighbors(ann, use_rep="X_spiral")
    sc.tl.louvain(ann, resolution=resolution)

    clusters = ann.obs["louvain"].copy()

    # build batch label from cell ID prefix
    batch_vec = []
    for cid in clusters.index:
        if cid.startswith(s1 + "__"):
            batch_vec.append(s1)
        elif cid.startswith(s2 + "__"):
            batch_vec.append(s2)
        else:
            raise ValueError(
                f"Cell ID '{cid}' does not start with {s1}__ or {s2}__"
            )

    # DataFrame with the correct columns for CoordAlignment
    cluster_df = pd.DataFrame(
        {
            "clusters": clusters.values,
            "batch": batch_vec,
        },
        index=clusters.index,
    )

    cluster_file = os.path.join(
        align_dir,
        f"SPIRAL_{group_tag}{flags}_louvain_clusters_merfish.csv"
    )
    cluster_df.to_csv(cluster_file)
    print(f"[ALIGN-MERFISH] Saved cluster labels: {cluster_file}")

    # ------------------------------------------------------------------
    # 2) Run CoordAlignment
    # ------------------------------------------------------------------
    input_file = [
        meta_file,    # list of *_label-1.txt
        coord_file,   # list of *_positions-1.txt
        embed_file,   # SPIRAL embedding
        cluster_file, # contains 'clusters' and 'batch'
    ]

    ub = samples                    # batch labels (must match 'batch' column)
    clust_cate = "louvain_merfish"  # label used for naming

    # put intermediate GW files into a tmp/ subfolder
    tmp_dir = os.path.join(align_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    print("[ALIGN-MERFISH] Calling CoordAlignment...")
    CA = CoordAlignment(
        input_file=input_file,
        output_dirs=tmp_dir + "/",   # embed_*, coord_*, gwd_pi_* etc go here
        ub=ub,
        flags=flags,
        clust_cate=clust_cate,
        R_dirs=None,                 # ignored in R-free version
        alpha=alpha,
        types=types,
    )

    New_Coord = CA.New_Coord

    out_coord_file = os.path.join(
        align_dir,
        f"new_coord{flags}_{clust_cate}.csv"
    )
    New_Coord.to_csv(out_coord_file)
    print(f"[ALIGN-MERFISH] Saved aligned coordinates to: {out_coord_file}")

    return out_coord_file


# ---------------------------------------------------------------------
# Discover all unordered slice pairs from gtt_input_scanpy
# ---------------------------------------------------------------------
def discover_pairs_from_gtt(gtt_dir):
    """
    Discover all unordered slice pairs from gtt_input_scanpy filenames.

    Assumes filenames like:
      mouse_10_-0.04-mouse_10_-0.09_mouse_10_-0.04_features-1.txt

    where:
      base     = pair_tag + "_" + slice_id
      pair_tag = s1 + "-" + s2
      s1, s2 look like "mouse_10_-0.04", "mouse_10_-0.09".
    """
    feature_files = [
        f for f in os.listdir(gtt_dir)
        if f.endswith("_features-1.txt")
    ]

    pair_tags = set()
    for fname in feature_files:
        base = fname.replace("_features-1.txt", "")
        # base = "<pair_tag>_<slice_id>"
        # find last occurrence of "_mouse_"
        pos = base.rfind("_mouse_")
        if pos == -1:
            # unexpected filename, skip
            continue
        pair_tag = base[:pos]  # e.g. "mouse_10_-0.04-mouse_10_-0.09"
        pair_tags.add(pair_tag)

    pairs = set()
    for tag in pair_tags:
        # tag = "mouse_10_-0.04-mouse_10_-0.09"
        split_idx = tag.rfind("-mouse_")
        if split_idx == -1:
            raise ValueError(f"Cannot parse pair tag: {tag}")
        s1 = tag[:split_idx]       # "mouse_10_-0.04"
        s2 = tag[split_idx + 1:]   # "mouse_10_-0.09"
        pair = tuple(sorted([s1, s2]))
        pairs.add(pair)

    pairs = sorted(pairs)
    print(f"[INFO] Discovered {len(pairs)} unique slice pairs from gtt_input_scanpy.")
    return pairs


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max_pairs",
        type=int,
        default=None,
        help="Optionally limit the number of pairs to process (for testing).",
    )
    args = parser.parse_args()

    print("gtt_dir   :", gtt_dir)
    print("out_dir   :", out_dir)
    print("align_dir :", align_dir)

    # discover all pairs based on existing gtt_input_scanpy files
    all_pairs = discover_pairs_from_gtt(gtt_dir)

    if args.max_pairs is not None:
        all_pairs = all_pairs[: args.max_pairs]
        print(f"[INFO] Restricting to first {len(all_pairs)} pairs for testing.")

    print(f"[RUN] Will process {len(all_pairs)} pairs in total.\n")

    for i, (s1, s2) in enumerate(all_pairs, start=1):
        print("=" * 60)
        print(f"[PAIR {i}/{len(all_pairs)}] {s1} vs {s2}")

        # 1) SPIRAL integration (ultralight)
        embed_path, bs = run_spiral_for_group_ultralight([s1, s2])

        # 2) SPIRAL alignment (GW-based CoordAlignment)
        aligned_path = run_spiral_alignment_for_pair_merfish(
            [s1, s2],
            batch_size=bs,
            resolution=0.5,
            alpha=0.5,
            types="weighted_mean",
        )

        print(f"[DONE] Pair {s1} vs {s2}")
        print(f"       Embedding:     {embed_path}")
        print(f"       Aligned coord: {aligned_path}\n")


if __name__ == "__main__":
    main()
