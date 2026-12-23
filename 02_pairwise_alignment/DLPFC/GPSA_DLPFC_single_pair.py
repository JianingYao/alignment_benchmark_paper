import os
import argparse
import numpy as np
import torch
import scanpy as sc
import anndata
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score

from gpsa import VariationalGPSA, rbf_kernel


def scale_spatial_coords(X, max_val=10.0):
    X = X - X.min(0)
    X = X / X.max(0)
    return X * max_val


def process_visium_slice(adata):
    """
    Use precomputed HVGs stored in adata.var['highly_variable']
    and subset directly.
    """
    adata = adata.copy()
    adata.var_names_make_unique()

    if "highly_variable" not in adata.var:
        raise ValueError(
            "This AnnData object does not contain adata.var['highly_variable'].\n"
            "Compute HVGs first or call the original preprocessing."
        )

    hvg_mask = adata.var["highly_variable"].to_numpy()
    adata = adata[:, hvg_mask].copy()

    return adata


def select_smooth_genes_knn_r2(
    adata_ref,
    genes,
    n_genes_keep=10,
    r2_threshold=0.1,
    n_neighbors=2,
):
    ad = adata_ref[:, genes]

    X_knn = ad.obsm["spatial"]
    Y_knn = np.asarray(ad.X.todense())

    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X_knn)
    distances, indices = nbrs.kneighbors(X_knn)

    preds = Y_knn[indices[:, 1]]
    r2_vals = r2_score(Y_knn, preds, multioutput="raw_values")

    gene_idx_to_keep = np.where(r2_vals > r2_threshold)[0]
    if len(gene_idx_to_keep) == 0:
        raise ValueError(
            "No genes passed the R^2 threshold; try lowering r2_threshold."
        )

    gene_names = ad.var_names.to_numpy()
    gene_names_selected = gene_names[gene_idx_to_keep]
    r2_selected = r2_vals[gene_idx_to_keep]
    order = np.argsort(-r2_selected)

    gene_names_ordered = gene_names_selected[order]
    if n_genes_keep < len(gene_names_ordered):
        gene_names_ordered = gene_names_ordered[:n_genes_keep]

    return gene_names_ordered


def build_pairwise_tensors(
    adata1,
    adata2,
    gene_names,
    max_coord=10.0,
    standardize=True,
):
    """
    Restrict slices to gene_names, build X, Y, and n_samples_list.

    Returns:
        X (np.ndarray), Y (np.ndarray), n_samples_list, ad1, ad2
    """
    ad1 = adata1[:, gene_names].copy()
    ad2 = adata2[:, gene_names].copy()

    X1 = ad1.obsm["spatial"]
    X2 = ad2.obsm["spatial"]

    X1 = scale_spatial_coords(X1, max_val=max_coord)
    X2 = scale_spatial_coords(X2, max_val=max_coord)

    Y1 = np.asarray(ad1.X.todense())
    Y2 = np.asarray(ad2.X.todense())

    if standardize:
        Y1 = (Y1 - Y1.mean(0)) / (Y1.std(0) + 1e-8)
        Y2 = (Y2 - Y2.mean(0)) / (Y2.std(0) + 1e-8)

    X = np.vstack([X1, X2])
    Y = np.vstack([Y1, Y2])

    n_samples_list = [ad1.n_obs, ad2.n_obs]

    return X, Y, n_samples_list, ad1, ad2


def run_gpsa_pairwise_visium(
    adata1: anndata.AnnData,
    adata2: anndata.AnnData,
    n_genes_keep: int = 10,
    r2_threshold: float = 0.1,
    m_G: int = 200,
    m_X_per_view: int = 200,
    n_epochs: int = 5000,
    print_every: int = 50,
    device: str = "cuda",
):
    """
    GPSA pairwise alignment pipeline mimicking the original Visium example code.

    - QC + HVG per slice
    - Intersection of genes
    - KNN-based R^2 smoothness filter on slice 1
    - Build tensors, train VariationalGPSA
    - Return aligned AnnData slices with .obsm['gpsa_ccs']
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    s1 = process_visium_slice(adata1)
    s2 = process_visium_slice(adata2)

    shared_genes = s1.var_names.intersection(s2.var_names)
    if len(shared_genes) == 0:
        raise ValueError("No shared genes between the two slices after HVG filtering.")
    s1 = s1[:, shared_genes].copy()
    s2 = s2[:, shared_genes].copy()

    genes_for_knn = s1.var_names.to_numpy()
    gene_names_to_keep = select_smooth_genes_knn_r2(
        s1,
        genes_for_knn,
        n_genes_keep=n_genes_keep,
        r2_threshold=r2_threshold,
        n_neighbors=2,
    )

    X, Y, n_samples_list, s1_sub, s2_sub = build_pairwise_tensors(
        s1, s2, gene_names_to_keep, max_coord=10.0, standardize=True
    )

    x = torch.from_numpy(X).float().to(device)
    y = torch.from_numpy(Y).float().to(device)

    data_dict = {
        "expression": {
            "spatial_coords": x,
            "outputs": y,
            "n_samples_list": n_samples_list,
        }
    }

    N_LATENT_GPS = {"expression": None}
    n_spatial_dims = 2

    model = VariationalGPSA(
        data_dict,
        n_spatial_dims=n_spatial_dims,
        m_X_per_view=m_X_per_view,
        m_G=m_G,
        data_init=True,
        minmax_init=False,
        grid_init=False,
        n_latent_gps=N_LATENT_GPS,
        mean_function="identity_fixed",
        kernel_func_warp=rbf_kernel,
        kernel_func_data=rbf_kernel,
        fixed_view_idx=0,
    ).to(device)

    view_idx, Ns, _, _ = model.create_view_idx_dict(data_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    def train_step():
        model.train()
        G_means, G_samples, F_latent_samples, F_samples = model.forward(
            X_spatial={"expression": x}, view_idx=view_idx, Ns=Ns, S=5
        )
        loss = model.loss_fn(data_dict, F_samples)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item(), G_means

    last_G_means = None
    for t in range(n_epochs):
        loss, last_G_means = train_step()
        if (t + 1) % print_every == 0:
            print(f"[GPSA] iter {t+1}/{n_epochs}, neg-ELBO={loss:.3e}")

    G_all = last_G_means["expression"].detach().cpu().numpy()
    idx1 = view_idx["expression"][0]
    idx2 = view_idx["expression"][1]

    aligned1 = G_all[idx1, :]
    aligned2 = G_all[idx2, :]

    adata1_aligned = adata1.copy()
    adata2_aligned = adata2.copy()

    adata1_aligned.obsm["gpsa_ccs"] = aligned1
    adata2_aligned.obsm["gpsa_ccs"] = aligned2

    return adata1_aligned, adata2_aligned, model, gene_names_to_keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata1", type=str, required=True,
                        help="Path to first Visium AnnData (.h5ad)")
    parser.add_argument("--adata2", type=str, required=True,
                        help="Path to second Visium AnnData (.h5ad)")
    parser.add_argument("--outdir", type=str, required=True,
                        help="Directory to save aligned AnnData files")
    parser.add_argument("--n_genes_keep", type=int, default=10)
    parser.add_argument("--r2_threshold", type=float, default=0.1)
    parser.add_argument("--m_G", type=int, default=200)
    parser.add_argument("--m_X_per_view", type=int, default=200)
    parser.add_argument("--n_epochs", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print(f"Loading slices:\n  {args.adata1}\n  {args.adata2}")
    ad1 = sc.read_h5ad(args.adata1)
    ad2 = sc.read_h5ad(args.adata2)

    ad1_aligned, ad2_aligned, model, genes_used = run_gpsa_pairwise_visium(
        ad1,
        ad2,
        n_genes_keep=args.n_genes_keep,
        r2_threshold=args.r2_threshold,
        m_G=args.m_G,
        m_X_per_view=args.m_X_per_view,
        n_epochs=args.n_epochs,
        device=args.device,
    )

    out1 = os.path.join(args.outdir, "slice1_aligned.h5ad")
    out2 = os.path.join(args.outdir, "slice2_aligned.h5ad")
    genes_txt = os.path.join(args.outdir, "genes_used.txt")

    print(f"Saving aligned AnnData to:\n  {out1}\n  {out2}")
    ad1_aligned.write(out1)
    ad2_aligned.write(out2)

    with open(genes_txt, "w") as f:
        for g in genes_used:
            f.write(f"{g}\n")

    print("Done.")

if __name__ == "__main__":
    main()
