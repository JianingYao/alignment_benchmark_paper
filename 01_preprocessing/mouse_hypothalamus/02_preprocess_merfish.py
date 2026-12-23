import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc

ROOT = Path("/dcs04/hicks/data/multi-sample-alignment-benchmark")
DATASET = "mouse_hypothalamic_preoptic_merfish"


def plot_qc_exclusions(samples, x_col="coord_x", y_col="coord_y", s=1, ncols=5):
    color_map = {
        "kept": "lightgrey",
        "low_total_count": "green",
        "low_detected_features": "orange"
    }

    legend_elements = [
        mpatches.Patch(color=color, label=label)
        for label, color in color_map.items()
    ]

    n = len(samples)
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3), squeeze=False)

    for idx, (sample_name, obs) in enumerate(samples.items()):

        qc_labels = []
        for i in range(len(obs)):
            if obs.iloc[i]["low_total_count"]:
                qc_labels.append("low_total_count")
            elif obs.iloc[i]["low_detected_features"]:
                qc_labels.append("low_detected_features")
            else:
                qc_labels.append("kept")

        colors = [color_map[label] for label in qc_labels]

        row, col = divmod(idx, ncols)
        ax = axs[row, col]
        ax.scatter(obs[x_col], obs[y_col], c=colors, s=s)
        ax.invert_yaxis()
        ax.set_title(sample_name, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        fig.delaxes(axs[row, col])

    fig.legend(handles=legend_elements, loc="upper center", ncol=len(color_map), fontsize=8, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout()
    plt.show()


def process_slice(filepath, counts_dir, log_dir):
    adata = sc.read_h5ad(filepath)
    adata = adata[:, ~adata.var_names.str.contains("^Blank", regex=True)].copy()
    obs = adata.obs
    obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
    obs["n_genes_by_counts"] = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    # Preserve the original cell index in both outputs, including flagged cells.
    obs["low_total_count"] = obs["total_counts"] == 0
    obs["low_detected_features"] = obs["n_genes_by_counts"] == 0
    obs["low_qc"] = obs["low_total_count"] | obs["low_detected_features"]

    name = f"mouse_{filepath.stem}"
    print(f"{name}: {obs['low_total_count'].sum()} zero counts, "
          f"{obs['low_detected_features'].sum()} zero genes, {obs['low_qc'].sum()} flagged")
    filename = f"{name}_qc_filtered.h5ad"
    adata.write(counts_dir / filename)
    sc.pp.log1p(adata)
    adata.write(log_dir / filename)
    return obs[["coord_x", "coord_y", "low_total_count", "low_detected_features"]].copy()


def main(root=ROOT):
    input_dir = root / "raw-data" / DATASET / "slices_h5ad_annotations"
    output_dir = root / "processed-data" / DATASET
    counts_dir = output_dir / "non_normalised"
    log_dir = output_dir / "only_log_transformed"
    counts_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    samples = {}
    for filepath in sorted(input_dir.glob("*.h5ad")):
        samples[f"mouse_{filepath.stem}"] = process_slice(filepath, counts_dir, log_dir)
    if not samples:
        raise FileNotFoundError(f"No H5AD files found in {input_dir}")
    plot_qc_exclusions(samples)


if __name__ == "__main__":
    main()
