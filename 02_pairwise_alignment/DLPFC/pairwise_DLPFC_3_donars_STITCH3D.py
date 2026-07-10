#!/usr/bin/env python3

import pandas as pd
import numpy as np
import scanpy as sc
import anndata as ad
import scipy.io
import os
import itertools
import STitch3D
import warnings

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# ============================================================
# Paths
# ============================================================

raw_path = "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/DLPFC/GSE144136"
spatial_path = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/dlpfc/raw"

out_root = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/vani/STitch3D/pairwise_results_DLPFC_all"
os.makedirs(out_root, exist_ok=True)


# ============================================================
# DLPFC slice groups
# Each group has 4 consecutive DLPFC sections
# Pairwise combinations will be run within each group
# ============================================================

dlpfc_groups = {
    "BR5292": [151507, 151508, 151509, 151510],
    "BR5491": [151669, 151670, 151671, 151672],
    "BR5595": [151673, 151674, 151675, 151676],
}

# Same distance pattern used in the STitch3D DLPFC tutorial:
# slice1 -> slice2 = 10
# slice2 -> slice3 = 300
# slice3 -> slice4 = 10
distance_pattern = [10.0, 300.0, 10.0]


# ============================================================
# Load single-cell reference
# Same structure as STitch3D tutorial
# ============================================================

print("Loading single-cell reference...")

mat = scipy.io.mmread(
    f"{raw_path}/GSE144136_GeneBarcodeMatrix_Annotated.mtx"
)

meta = pd.read_csv(
    f"{raw_path}/GSE144136_CellNames.csv",
    index_col=0
)

meta.index = meta.x.values

group = [i.split(".")[1].split("_")[0] for i in list(meta.x.values)]
condition = [i.split(".")[1].split("_")[1] for i in list(meta.x.values)]
celltype = [i.split(".")[0] for i in list(meta.x.values)]

meta["group"] = group
meta["condition"] = condition
meta["celltype"] = celltype

genename = pd.read_csv(
    f"{raw_path}/GSE144136_GeneNames.csv",
    index_col=0
)

genename.index = genename.x.values

adata_ref = ad.AnnData(X=mat.tocsr().T)
adata_ref.obs = meta
adata_ref.var = genename

adata_ref = adata_ref[
    adata_ref.obs.condition.values.astype(str) == "Control",
    :
].copy()

print("Reference loaded:", adata_ref.shape)


# ============================================================
# Load annotation file
# ============================================================

anno_df = pd.read_csv(
    f"{raw_path}/barcode_level_layer_map.tsv",
    sep="\t",
    header=None
)


# ============================================================
# Cell types used by STitch3D
# Same as tutorial
# ============================================================

celltype_list_use = [
    "Astros_1", "Astros_2", "Astros_3", "Endo", "Micro/Macro",
    "Oligos_1", "Oligos_2", "Oligos_3",
    "Ex_1_L5_6", "Ex_2_L5", "Ex_3_L4_5", "Ex_4_L_6", "Ex_5_L5",
    "Ex_6_L4_6", "Ex_7_L4_6", "Ex_8_L5_6", "Ex_9_L5_6", "Ex_10_L2_4"
]


# ============================================================
# Load all DLPFC slices
# ============================================================

all_slice_ids = [
    151507, 151508, 151509, 151510,
    151669, 151670, 151671, 151672,
    151673, 151674, 151675, 151676
]

adata_dict = {}

for sid in all_slice_ids:

    print(f"Loading spatial slice {sid}...")

    adata_st = sc.read_visium(
        path=f"{spatial_path}/{sid}",
        count_file=f"{sid}_filtered_feature_bc_matrix.h5"
    )

    anno_df_i = anno_df.iloc[
        anno_df[1].values.astype(str) == str(sid)
    ].copy()

    anno_df_i.columns = ["barcode", "slice_id", "layer"]
    anno_df_i.index = anno_df_i["barcode"]

    adata_st.obs = adata_st.obs.join(anno_df_i, how="left")
    adata_st = adata_st[adata_st.obs["layer"].notna()].copy()

    adata_st.obs["slice_id"] = str(sid)

    adata_dict[sid] = adata_st

    print(f"Slice {sid} loaded:", adata_st.shape)


# ============================================================
# Run pairwise STitch3D
# All combinations within each 4-slice DLPFC group
# ============================================================

for group_name, slice_idx in dlpfc_groups.items():

    print("\n" + "#" * 80)
    print(f"Running pairwise STitch3D for group: {group_name}")
    print(f"Slices: {slice_idx}")
    print("#" * 80)

    group_out = os.path.join(out_root, group_name)
    os.makedirs(group_out, exist_ok=True)

    for i, j in itertools.combinations(range(len(slice_idx)), 2):

        sid1 = slice_idx[i]
        sid2 = slice_idx[j]

        # For pairwise distance:
        # sum the original adjacent distances between the two slices
        pair_distance = sum(distance_pattern[i:j])

        print("\n" + "=" * 80)
        print(f"Running STitch3D pairwise: {group_name} | {sid1} to {sid2}")
        print(f"Using slice distance: {pair_distance} microns")
        print("=" * 80)

        save_path = os.path.join(group_out, f"{sid1}_to_{sid2}")
        os.makedirs(save_path, exist_ok=True)

        # Pairwise only: two slices at a time
        adata_st1 = adata_dict[sid1].copy()
        adata_st2 = adata_dict[sid2].copy()

        adata_st_list_raw = [adata_st1, adata_st2]

        # Step 1: align spots
        adata_st_list = STitch3D.utils.align_spots(
            adata_st_list_raw,
            plot=True
        )

        # Step 2: preprocess
        # Only one distance is passed because there are only two slices
        adata_st, adata_basis = STitch3D.utils.preprocess(
            adata_st_list,
            adata_ref,
            celltype_ref=celltype_list_use,
            sample_col="group",
            slice_dist_micron=[pair_distance],
            n_hvg_group=500
        )

        # Step 3: build model
        model = STitch3D.model.Model(
            adata_st,
            adata_basis
        )

        # Step 4: train model
        model.train()

        # Step 5: save STitch3D results
        result = model.eval(
            adata_st_list_raw,
            save=True,
            output_path=save_path
        )

        print(f"Finished pair: {group_name} | {sid1}_to_{sid2}")
        print(f"Saved to: {save_path}")


print("\nAll DLPFC pairwise STitch3D runs completed.")
