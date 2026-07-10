import os
import numpy as np
import scanpy as sc
import matplotlib.colors as mcolors
import INSPIRE
import warnings

warnings.filterwarnings("ignore")

data_dir = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/mouse_hypothalamic_preoptic_merfish"
res_path = "Results/INSPIRE_registration_merfish"
os.makedirs(res_path, exist_ok=True)

# Get all h5ad files
all_files = [f for f in os.listdir(data_dir) if f.endswith("_qc_filtered.h5ad")]

# Group files by mouse number
from collections import defaultdict
mouse_files = defaultdict(list)
for f in all_files:
    mouse_num = int(f.split("_")[1])
    mouse_files[mouse_num].append(f)

# Sort files for each mouse
for mouse_num in mouse_files:
    mouse_files[mouse_num] = sorted(mouse_files[mouse_num])

# Loop over each mouse
for mouse_num, h5ad_files in mouse_files.items():
    print(f"Processing Mouse {mouse_num} with {len(h5ad_files)} slices")
    
    adata_st_list = []
    for f in h5ad_files:
        adata = sc.read_h5ad(f"{data_dir}/{f}")
        
        # Remove ambiguous cells
        if "Cell_class" in adata.obs.columns:
            adata = adata[adata.obs["Cell_class"].astype(str) != "Ambiguous", :]
        
        # Create obsm['spatial'] if missing
        if "spatial" not in adata.obsm:
            adata.obsm['spatial'] = np.stack([adata.obs['coord_x'].values,
                                              adata.obs['coord_y'].values], axis=1)
        adata_st_list.append(adata)
    
    # Example: rotate/translate the first Bregma
    theta = 0.5
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    adata_st_list[0].obsm["spatial"] = adata_st_list[0].obsm["spatial"] @ R.T + np.array([-2000, 0]).reshape((1, -1))
    
    # INSPIRE preprocessing
    adata_st_list, adata_full = INSPIRE.utils.preprocess(
        adata_st_list=adata_st_list,
        num_hvgs=155,
        min_genes_qc=1,
        min_cells_qc=1,
        spot_size=20,
        limit_num_genes=True
    )
    rad_cutoff_list = [30] * len(adata_st_list)
    adata_st_list = INSPIRE.utils.build_graph_LGCN(adata_st_list=adata_st_list,
                                                   rad_cutoff_list=rad_cutoff_list)
    model = INSPIRE.model.Model_LGCN(adata_st_list=adata_st_list,
                                     n_spatial_factors=15,
                                     n_training_steps=10000,
                                     batch_size=1024,
                                     different_platforms=False)
    model.train(adata_st_list)
    adata_full, basis_df = model.eval(adata_st_list, adata_full)
    basis = np.array(basis_df.values)
    sc.pl.spatial(adata_full, color=["Proportion of spatial factor "+str(i+1) for i in range(15)], spot_size=20.)

    
    # Plot spatial factors and UMAP
    import umap
    reducer = umap.UMAP(n_neighbors=30,
                        n_components=2,
                        metric="correlation",
                        n_epochs=None,
                        learning_rate=1.0,
                        min_dist=0.3,
                        spread=1.0,
                        set_op_mix_ratio=1.0,
                        local_connectivity=1,
                        repulsion_strength=1,
                        negative_sample_rate=5,
                        a=None,
                        b=None,
                        random_state=1234,
                        metric_kwds=None,
                        angular_rp_forest=False,
                        verbose=True)
    embedding = reducer.fit_transform(adata_full.obsm['latent'])
    adata_full.obsm["X_umap"] = embedding
    
    # Assign slice colors
    adata = adata_full
    size = 0.05
    umap_coords = adata.obsm["X_umap"]
    n_cells = umap_coords.shape[0]
    np.random.seed(1234)
    order = np.arange(n_cells)
    np.random.shuffle(order)
    
    unique_slices = sorted(adata.obs["slice"].unique())
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cmap = plt.get_cmap("tab20")
    slice_colors_dict = {s: cmap(i % 20) for i, s in enumerate(unique_slices)}
    adata.obs["slice_color"] = adata.obs["slice"].map(slice_colors_dict)
    
    # Plot UMAP
    f = plt.figure(figsize=(5,5))
    ax3 = f.add_subplot(1,1,1)
    scatter2 = ax3.scatter(
        umap_coords[order, 0],
        umap_coords[order, 1],
        s=size,
        c=adata.obs["slice_color"][order],
        rasterized=True,
        marker='o'
    )
    ax3.tick_params(axis='both', bottom=False, top=False, left=False, right=False,
                    labelleft=False, labelbottom=False, grid_alpha=0)
    
    # Legend
    legend_elements_slice = [
        Line2D([0], [0], marker='o', color="w", label=f'Slice {s}',
               markerfacecolor=c, markersize=10)
        for s, c in slice_colors_dict.items()
    ]
    ax3.legend(handles=legend_elements_slice, loc="upper left", bbox_to_anchor=(1, 1.),
               frameon=False, markerscale=.8, fontsize=10, handletextpad=0., ncol=1)
    f.subplots_adjust(hspace=0.02, wspace=0.1)
    plt.show()
    
    # Spatial plot
    sc.pl.spatial(adata_full, color=["Proportion of spatial factor "+str(i+1) for i in range(15)], spot_size=20.)
    
    # UMAP plot for spatial factors
    sc.pl.umap(adata_full, color=["Proportion of spatial factor "+str(i+1) for i in range(15)])
    
    # Convert slice_color to hex and drop original
    adata_full.obs["slice_color_hex"] = adata_full.obs["slice_color"].apply(lambda x: mcolors.to_hex(x) if isinstance(x, tuple) else str(x))
    adata_full.obs = adata_full.obs.drop(columns=["slice_color"])
    
    # Save
    adata_full.write(f"{res_path}/adata_merfish_inspire_Animal_{mouse_num}.h5ad")
    basis_df.to_csv(f"{res_path}/basis_df_merfish_inspire_Animal_{mouse_num}.csv")
    
    print(f"Mouse {mouse_num} processed and saved.\n")
