#!/usr/bin/env python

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

DATA_ROOT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/algorithm-data/spiral/human_dlpfc"

gtt_dir   = os.path.join(DATA_ROOT, "gtt_input_scanpy")
out_dir   = os.path.join(DATA_ROOT, "gtt_output")
align_dir = os.path.join(out_dir, "SPIRAL_alignment")

os.makedirs(out_dir, exist_ok=True)
os.makedirs(align_dir, exist_ok=True)

KNN = 6

ALL_PAIRS = [
    [151507, 151508],
    [151507, 151509],
    [151507, 151510],
    [151508, 151509],
    [151508, 151510],
    [151509, 151510],

    [151669, 151670],
    [151669, 151671],
    [151669, 151672],
    [151670, 151671],
    [151670, 151672],
    [151671, 151672],

    [151673, 151674],
    [151673, 151675],
    [151673, 151676],
    [151674, 151675],
    [151674, 151676],
    [151675, 151676],
]


def run_spiral_for_group_light(slice_list, group_tag):
    """
    Run a lighter SPIRAL model on a group of slices and save embeddings.

    slice_list: list of ints, e.g. [151507,151508]
    group_tag:  short string used in output filename, e.g. '151507_151508'
    """
    samples = np.array(slice_list)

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

    N = pd.read_csv(feat_file[0], header=0, index_col=0).shape[1]
    M = 1 if len(samples) == 2 else len(samples)

    zdim       = 16
    znoise_dim = 2
    hidden     = 256

    cl_in_dim = znoise_dim
    di_in_dim = zdim - znoise_dim

    params = argparse.Namespace(
        seed = 0,

        AEdims  = [N,   [hidden], zdim],
        AEdimsR = [zdim,[hidden], N],

        GSdims  = [hidden, zdim],

        zdim        = zdim,
        znoise_dim  = znoise_dim,

        CLdims      = [cl_in_dim, [], M],
        DIdims      = [di_in_dim, [16], M],

        beta        = 1.0,
        agg_class   = MeanAggregator,
        num_samples = KNN,

        N_WALKS    = KNN,
        WALK_LEN   = 1,
        N_WALK_LEN = KNN,
        NUM_NEG    = KNN,

        epochs       = 20,
        batch_size   = 512,
        lr           = 1e-3,
        weight_decay = 5e-4,

        alpha1 = N,
        alpha2 = 1.0,
        alpha3 = 1.0,
        alpha4 = 1.0,
        lamda  = 1.0,
        Q      = 10.0,
    )

    if not torch.cuda.is_available():
        print("[WARN] torch.cuda.is_available() is False. SPIRAL expects GPU and may crash.")
    else:
        print(f"[INFO] Using GPU device: {torch.cuda.get_device_name(0)}")

    print(f"[SPIRAL-LIGHT] Starting training for group {group_tag}: {slice_list}")
    SPII = SPIRAL_integration(params, feat_file, edge_file, meta_file)
    SPII.train()
    print(f"[SPIRAL-LIGHT] Training finished for group {group_tag}")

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

    return out_path, SPII.params.batch_size


def run_spiral_alignment_for_pair(
    slice_pair,
    batch_size=512,
    resolution=0.5,
    alpha=0.5,
    types="weighted_mean",
    R_dirs=None,
):
    """Run SPIRAL-alignment (CoordAlignment) for a 2-slice pair."""
    samples = np.array(slice_pair, dtype=str)
    if len(samples) != 2:
        raise ValueError("slice_pair must have length 2, e.g. [151507, 151508].")

    group_tag = f"{samples[0]}_{samples[1]}"

    flags1 = "-".join(samples)
    flags  = "".join(f"_{s}" for s in samples)

    feat_file  = []
    meta_file  = []
    coord_file = []

    for s in samples:
        prefix = f"{flags1}_{s}"
        feat_file.append(os.path.join(gtt_dir,  f"{prefix}_features-1.txt"))
        meta_file.append(os.path.join(gtt_dir,  f"{prefix}_label-1.txt"))
        coord_file.append(os.path.join(gtt_dir, f"{prefix}_positions-1.txt"))

    embed_file = os.path.join(
        out_dir,
        f"SPIRAL_{group_tag}{flags}_embed_{batch_size}.csv"
    )
    if not os.path.exists(embed_file):
        raise FileNotFoundError(f"Embedding file not found: {embed_file}")

    print(f"[ALIGN] Using embedding: {embed_file}")
    embed = pd.read_csv(embed_file, header=0, index_col=0)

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

    input_file = [
        meta_file,
        coord_file,
        embed_file,
        cluster_file
    ]

    ub = samples
    clust_cate = "louvain"

    print("[ALIGN] Running CoordAlignment...")
    CA = CoordAlignment(
        input_file=input_file,
        output_dirs=align_dir + "/",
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


def main():
    print("[MAIN] Starting SPIRAL-light + alignment for all DLPFC pairs")
    print(f"[MAIN] ALL_PAIRS: {ALL_PAIRS}")

    for pair in ALL_PAIRS:
        print("\n" + "=" * 70)
        print(f"[MAIN] Processing pair: {pair}")
        print("=" * 70)

        group_tag = f"{pair[0]}_{pair[1]}"

        embed_path, bs = run_spiral_for_group_light(pair, group_tag)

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
