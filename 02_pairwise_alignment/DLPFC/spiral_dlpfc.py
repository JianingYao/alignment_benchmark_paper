#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
import anndata
import torch

from spiral.main import SPIRAL_integration
from spiral.utils import layer_map
from spiral.layers import MeanAggregator
from spiral.CoordAlignment import CoordAlignment

# ---------------------------------------------------------------------
# Global paths & constants
# ---------------------------------------------------------------------
DATA_ROOT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/spiral/human_dlpfc"

gtt_dir   = os.path.join(DATA_ROOT, "gtt_input_scanpy")
out_dir   = os.path.join(DATA_ROOT, "gtt_output")
align_dir = os.path.join(out_dir, "SPIRAL_alignment")

os.makedirs(out_dir, exist_ok=True)
os.makedirs(align_dir, exist_ok=True)

KNN = 6  # must match your *_edge_KNN_6.csv

# ---------------------------------------------------------------------
# All within-donor pairs (12 slices -> 18 pairs)
# ---------------------------------------------------------------------
ALL_PAIRS = [
    # Donor 1: 151507–151510
    [151507, 151508],
    [151507, 151509],
    [151507, 151510],
    [151508, 151509],
    [151508, 151510],
    [151509, 151510],

    # Donor 2: 151669–151672
    [151669, 151670],
    [151669, 151671],
    [151669, 151672],
    [151670, 151671],
    [151670, 151672],
    [151671, 151672],

    # Donor 3: 151673–151676
    [151673, 151674],
    [151673, 151675],
    [151673, 151676],
    [151674, 151675],
    [151674, 151676],
    [151675, 151676],
]


# ---------------------------------------------------------------------
# ORIGINAL light model helper
# ---------------------------------------------------------------------
def run_spiral_for_group_light(slice_list, group_tag):
    """
    Run a lighter SPIRAL model on a group of slices and save embeddings.

    slice_list: list of ints, e.g. [151507,151508]
    group_tag:  short string used in output filename, e.g. '151507_151508'
    """
    samples = np.array(slice_list)

    # reconstruct same prefix used when writing features/edges
    flag_prefix = "-".join(str(s) for s in slice_list) + "_"

    feat_file  = []
    edge_file  = []
    meta_file  = []

    flags_for_name = ""
    for sid in samples:
        feat_file.append(os.path.join(gtt_dir, f"{flag_prefix}{sid}_features-1.txt"))
        edge_file.append(os.path.join(gtt_dir, f"{flag_prefix}{sid}_edge_KNN_{KNN}.csv"))
        meta_file.append(os.path.join(gtt_dir, f"{flag_prefix}{sid}_label-1.txt"))
        flags_for_name += f"_{sid}"

    # number of genes
    N = pd.read_csv(feat_file[0], header=0, index_col=0).shape[1]
    # number of slices => M=1 for pair, else len(samples)
    M = 1 if len(samples) == 2 else len(samples)

    # --------- LIGHT MODEL DIMS ----------
    zdim       = 16          # latent dim (was 32)
    znoise_dim = 2           # noise dim  (was 4)
    hidden     = 256         # hidden size (was 512)

    # CL input dim = znoise_dim
    cl_in_dim = znoise_dim
    # DI input dim = zdim - znoise_dim
    di_in_dim = zdim - znoise_dim
    # -------------------------------------

    params = argparse.Namespace(
        seed = 0,

        # encoder / decoder
        AEdims  = [N,   [hidden], zdim],     # N -> 256 -> 16
        AEdimsR = [zdim,[hidden], N],        # 16 -> 256 -> N

        # GraphSAGE
        GSdims  = [hidden, zdim],            # 256 -> 16

        # latent dims
        zdim        = zdim,
        znoise_dim  = znoise_dim,

        # classifier & discriminator
        CLdims      = [cl_in_dim, [], M],          # [2, [], M]
        DIdims      = [di_in_dim, [16], M],        # [14, [16], M]

        beta        = 1.0,
        agg_class   = MeanAggregator,  # from spiral.layers
        num_samples = KNN,

        # random walk stuff
        N_WALKS    = KNN,
        WALK_LEN   = 1,
        N_WALK_LEN = KNN,
        NUM_NEG    = KNN,

        # training (lighter)
        epochs       = 20,
        batch_size   = 512,
        lr           = 1e-3,
        weight_decay = 5e-4,

        # loss weights
        alpha1 = N,    # decoder
        alpha2 = 1.0,  # GraphSAGE
        alpha3 = 1.0,  # classifier
        alpha4 = 1.0,  # discriminator
        lamda  = 1.0,  # GRL
        Q      = 10.0, # negative loss weight
    )

    # sanity check: GPU available?
    if not torch.cuda.is_available():
        print("[WARN] torch.cuda.is_available() is False. SPIRAL expects GPU and may crash.")
    else:
        print(f"[INFO] Using GPU device: {torch.cuda.get_device_name(0)}")

    # ---- run SPIRAL ----
    print(f"[SPIRAL-LIGHT] Starting training for group {group_tag}: {slice_list}")
    SPII = SPIRAL_integration(params, feat_file, edge_file, meta_file)
    SPII.train()
    print(f"[SPIRAL-LIGHT] Training finished for group {group_tag}")

    # ---- extract embeddings ----
    SPII.model.eval()
    all_idx = np.arange(SPII.feat.shape[0])

    all_layer, all_mapping = layer_map(
        all_idx.tolist(), SPII.adj, len(SPII.params.GSdims)
    )
    all_rows = SPII.adj.tolil().rows[all_layer[0]]

    # put features on same device as model
    device = next(SPII.model.parameters()).device
    all_feature = torch.tensor(
        SPII.feat.iloc[all_layer[0], :].values,
        dtype=torch.float32,
        device=device
    )

    all_embed, ae_out, clas_out, disc_out = SPII.model(
        all_feature, all_layer, all_mapping, all_rows,
        SPII.params.lamda, SPII.de_act, SPII.cl_act
    )

    [ae_embed, gs_embed, embed] = all_embed
    embed = embed.detach().cpu().numpy()

    embed_cols = [f"GTT_{i}" for i in range(embed.shape[1])]
    embed_df   = pd.DataFrame(embed, index=SPII.feat.index, columns=embed_cols)

    out_path = os.path.join(
        out_dir,
        f"SPIRAL_{group_tag}{flags_for_name}_embed_{SPII.params.batch_size}.csv"
    )
    embed_df.to_csv(out_path)
    print(f"[SPIRAL-LIGHT] Saved embeddings to: {out_path}")

    # return path + batch size for convenience
    return out_path, SPII.params.batch_size


# ---------------------------------------------------------------------
# ORIGINAL alignment helper for a pair
# ---------------------------------------------------------------------
def run_spiral_alignment_for_pair(
    slice_pair,
    batch_size=512,
    resolution=0.5,
    alpha=0.5,
    types="weighted_mean",
    R_dirs=None,
):
    """
    Run SPIRAL-alignment (CoordAlignment) for a 2-slice pair.

    Parameters
    ----------
    slice_pair : list or tuple of int
        e.g. [151507, 151508]
    batch_size : int
        Must match the batch_size used in SPIRAL training (for file name).
    resolution : float
        Louvain resolution for clustering on the SPIRAL embedding.
    alpha : float
        CoordAlignment alpha parameter.
    types : str
        CoordAlignment 'types' parameter, e.g. 'weighted_mean'.
    R_dirs : str or None
        Path to R home, e.g. '/.../lib/R'. Use None to let rpy2 find R or to skip
        Procrustes if you patched CoordAlignment accordingly.
    """
    samples = np.array(slice_pair, dtype=str)
    if len(samples) != 2:
        raise ValueError("slice_pair must have length 2, e.g. [151507, 151508].")

    # group tag used in SPIRAL training; must match run_spiral_for_group_light
    group_tag = f"{samples[0]}_{samples[1]}"

    # prefix used when creating features/labels/coords
    flags1 = "-".join(samples)                  # e.g. "151507-151508"
    flags  = "".join(f"_{s}" for s in samples)  # e.g. "_151507_151508"

    # ------------------------------------------------------------------
    # Collect meta / coord file lists
    # ------------------------------------------------------------------
    feat_file  = []
    meta_file  = []
    coord_file = []

    for s in samples:
        prefix = f"{flags1}_{s}"
        feat_file.append(os.path.join(gtt_dir,  f"{prefix}_features-1.txt"))
        meta_file.append(os.path.join(gtt_dir,  f"{prefix}_label-1.txt"))
        coord_file.append(os.path.join(gtt_dir, f"{prefix}_positions-1.txt"))

    # ------------------------------------------------------------------
    # 1) Load SPIRAL embedding for this pair
    # ------------------------------------------------------------------
    embed_file = os.path.join(
        out_dir,
        f"SPIRAL_{group_tag}{flags}_embed_{batch_size}.csv"
    )
    if not os.path.exists(embed_file):
        raise FileNotFoundError(f"Embedding file not found: {embed_file}")

    print(f"[ALIGN] Using embedding: {embed_file}")
    embed = pd.read_csv(embed_file, header=0, index_col=0)

    # ------------------------------------------------------------------
    # 2) Cluster on the SPIRAL embedding (Louvain)
    # ------------------------------------------------------------------
    ann = anndata.AnnData(np.zeros((embed.shape[0], 1)))
    ann.obs_names = embed.index
    ann.obsm["spiral"] = embed.to_numpy()

    sc.pp.neighbors(ann, use_rep="spiral")
    sc.tl.louvain(ann, resolution=resolution)

    cluster_file = os.path.join(
        out_dir,
        f"SPIRAL{flags}_louvain.csv"
    )
    ann.obs[["louvain"]].to_csv(cluster_file)
    print(f"[ALIGN] Saved cluster labels: {cluster_file}")

    # ------------------------------------------------------------------
    # 3) Run CoordAlignment (SPIRAL-alignment)
    # ------------------------------------------------------------------
    input_file = [
        meta_file,   # list of *_label-1.txt (with 'batch' column)
        coord_file,  # list of *_positions-1.txt
        embed_file,  # SPIRAL embedding (Ncell x zdim)
        cluster_file # clusters; column 'louvain'
    ]

    ub = samples
    clust_cate = "louvain"

    print("[ALIGN] Running CoordAlignment...")
    CA = CoordAlignment(
        input_file=input_file,
        output_dirs=align_dir + "/",  # CoordAlignment concatenates strings
        ub=ub,
        flags=flags,
        clust_cate=clust_cate,
        R_dirs=R_dirs,
        alpha=alpha,
        types=types,
    )

    New_Coord = CA.New_Coord
    out_coord_file = os.path.join(
        align_dir,
        f"new_coord{flags}_modify.csv"
    )
    New_Coord.to_csv(out_coord_file)
    print(f"[ALIGN] Saved aligned coordinates to: {out_coord_file}")

    return out_coord_file


# ---------------------------------------------------------------------
# Main: run SPIRAL-light + alignment for ALL within-donor pairs
# ---------------------------------------------------------------------
def main():
    print("[MAIN] Starting SPIRAL-light + alignment for all DLPFC pairs")
    print(f"[MAIN] ALL_PAIRS: {ALL_PAIRS}")

    for pair in ALL_PAIRS:
        print("\n" + "=" * 70)
        print(f"[MAIN] Processing pair: {pair}")
        print("=" * 70)

        group_tag = f"{pair[0]}_{pair[1]}"

        # 1) SPIRAL-light
        embed_path, bs = run_spiral_for_group_light(pair, group_tag)

        # 2) Alignment (R_dirs=None to avoid rpy2/R if you patched CoordAlignment)
        aligned_path = run_spiral_alignment_for_pair(
            pair,
            batch_size=bs,
            R_dirs=None
        )

        print(f"[MAIN] Done pair {pair}")
        print(f"[MAIN]   Embedding : {embed_path}")
        print(f"[MAIN]   Aligned   : {aligned_path}")

    print("\n[MAIN] All pairs processed.")


if __name__ == "__main__":
    main()
