#!/usr/bin/env python
# coding: utf-8

# Template for Merfish processing 
# 
# --> for the example, we are using the mouse hypothalamic preoptic, sequenced with MERFISH
# 
# Builds on classic FISH, in situ hybdridization, imaging-based spatial transcriptomics technology and not a sequencing based one. It uses barcoded probes and multiple rounds of imaging to read out thousands of transcripts at subcellular resolution 
# 

# In[ ]:


get_ipython().system(' which python')

# Standard library
# --- Standard library ---
import glob
import math
import os
import tempfile
import zipfile
from pathlib import Path

# --- Data science / statistics ---
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import median_abs_deviation

# --- Single-cell & spatial data ---
import anndata as ad
import scanpy as sc
import spatialdata as sd
from shapely.geometry import Point
import geopandas as gpd
from spatialdata import SpatialData
from spatialdata.models import PointsModel, TableModel

# --- Plotting ---
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# In[2]:


import os

folder = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/mouse_hypothalamic_preoptic_merfish"
num_files = len([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))])
print(num_files)


# In[3]:


import os

folder = "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/mouse_hypothalamic_preoptic_merfish/slices_h5ad_annotations"
num_files = len([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))])
print(num_files)


# In[4]:


def apply_qc_filters(adata, treshold_total_counts=0, treshold_detected_features=0):

    thresholds = {
        "total_counts": treshold_total_counts,
        "detected_features": treshold_detected_features
    }

    # --- Total counts ---
    adata.obs["low_total_count"] = adata.obs["total_counts"] == 0

    # --- Detected features ---
    adata.obs["low_detected_features"] = adata.obs["n_genes_by_counts"] == 0

    # --- Combined flag ---
    adata.obs["low_qc"] = (
        adata.obs["low_total_count"] |
        adata.obs["low_detected_features"]
    )

    return adata, thresholds

def plot_qc_metrics(adata, thresholds, sample_name=None):
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))  # smaller figure size

    # Total counts
    axs[0].hist(np.log1p(adata.obs["total_counts"]), bins=60, color="black")
    axs[0].set_title("log(total_counts)", fontsize=10)
    axs[0].axvline(thresholds["total_counts"], color="red", linestyle="--")
    axs[0].tick_params(axis='both', which='major', labelsize=8)

    # Detected features
    axs[1].hist(np.log1p(adata.obs["n_genes_by_counts"]), bins=60, color="black")
    axs[1].set_title("log(n_genes_by_counts)", fontsize=10)
    axs[1].axvline(thresholds["detected_features"], color="red", linestyle="--")
    axs[1].tick_params(axis='both', which='major', labelsize=8)

    # Optional title
    if sample_name:
        fig.suptitle(f"QC metrics for {sample_name}", fontsize=12, y=1.02)

    plt.tight_layout(pad=1.0, w_pad=1.5)
    plt.show()

def plot_qc_exclusions_grid_from_dict(adata_dict, x_col="coord_x", y_col="coord_y", s=1, ncols=5):
    color_map = {
        "kept": "lightgrey",
        "low_total_count": "green",
        "low_detected_features": "orange"
    }

    # Pre-compute legend
    legend_elements = [
        mpatches.Patch(color=color, label=label)
        for label, color in color_map.items()
    ]

    # Grid size
    n = len(adata_dict)
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3), squeeze=False)

    for idx, (sample_name, data) in enumerate(adata_dict.items()):
        adata = data["adata"]
        obs = adata.obs

        # Assign QC labels
        qc_labels = []
        for i in range(adata.n_obs):
            if obs.iloc[i]["low_total_count"]:
                qc_labels.append("low_total_count")
            elif obs.iloc[i]["low_detected_features"]:
                qc_labels.append("low_detected_features")
            else:
                qc_labels.append("kept")

        colors = [color_map[label] for label in qc_labels]

        # Determine grid position
        row, col = divmod(idx, ncols)
        ax = axs[row, col]
        ax.scatter(obs[x_col], obs[y_col], c=colors, s=s)
        ax.invert_yaxis()
        ax.set_title(sample_name, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    # Turn off empty subplots
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        fig.delaxes(axs[row, col])

    # Add a shared legend
    fig.legend(handles=legend_elements, loc="upper center", ncol=len(color_map), fontsize=8, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout()
    plt.show()


# In[5]:


data_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/mouse_hypothalamic_preoptic_merfish/slices_h5ad_annotations"
file_paths = sorted(glob.glob(os.path.join(data_dir, "*.h5ad")))

# --- Dictionary to store results ---
adata_dict = {}

# --- Loop through each file and process ---
for filepath in file_paths:
    # Extract and format sample name
    name = os.path.splitext(os.path.basename(filepath))[0]
    sample_name = f"mouse_{name}"
    print(f"Loading sample: {sample_name} from {filepath}")

    # Load the AnnData object
    adata = sc.read_h5ad(filepath)

    # Create a boolean mask for genes NOT containing 'Blank'
    mask = ~adata.var_names.str.contains("^Blank", regex=True)

    # Subset to keep only genes that are NOT blank
    adata = adata[:, mask].copy()

    # ------- !!!!!!!! -----------
    # ------ ONLY KEEP CELLS THAT HAVE ANNOTATIONS -----
    """
    annot_cols = ["Cell_class", "Neuron_cluster_ID"]

    # Determine which cells are annotated
    mask_annot = adata.obs[annot_cols].notna().all(axis=1)

    n_before = adata.n_obs
    n_after = mask_annot.sum()
    n_removed = n_before - n_after

    print(f"{sample_name}: kept {n_after}/{n_before} cells ", f"({n_removed} removed for missing annotation)")

    # Filter AnnData
    adata = adata[mask_annot].copy()
    """

    # --- QC METRICS ---
    # Total transcript counts per cell (sum across genes)
    adata.obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()

    # Number of detected genes per cell (non-zero counts)
    adata.obs["n_genes_by_counts"] = np.asarray((adata.X > 0).sum(axis=1)).ravel()

    # --- Apply QC filters ---
    adata, thresholds = apply_qc_filters(adata)  # this uses your simplified version with == 0 thresholds

    # --- Normalize and log-transform ---
    # the columns below are overwrittten with normlisation and log1p
    #sc.pp.normalize_total(adata, target_sum=1e4) --> this has been already done by the dataset
    sc.pp.log1p(adata)

    # --- Store processed object ---
    adata_dict[sample_name] = {
        "adata": adata,
        "qc_thresholds": thresholds
    }


# In[6]:


# check that all files have been imported 
len(adata_dict)


# In[6]:


# Plot QC exclusions grid
plot_qc_exclusions_grid_from_dict(adata_dict, x_col="coord_x", y_col="coord_y", s=1, ncols=5)


# In[7]:


# output directory, to specificy 
out_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/mouse_hypothalamic_preoptic_merfish/only_log_transformed/"
os.makedirs(out_dir, exist_ok=True)

# --- Loop through and save ---
for sample_name, data in adata_dict.items():
    adata = data["adata"]
    out_path = os.path.join(out_dir, f"{sample_name}_qc_filtered.h5ad")
    print(f"Saving {sample_name} → {out_path}")
    adata.write(out_path)

