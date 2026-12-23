#!/usr/bin/env python3
"""
Simulation of the benchmark dataset.

This script generates the multi-resolution spatial transcriptomics dataset used
for the alignment benchmark in the manuscript. The tissue model, expression
model, and multi-resolution sectioning are implemented in the Albis package
(A muLti-resolution Biological In-silico Simulator; installed from
/dcs04/hicks/data/Jan/sim_project/albis). 

Briefly, Albis places a population of cells inside a spherical tissue volume,
partitions the volume into an irregular central core surrounded by angular
wedge domains, assigns each cell a type according to a domain-specific
composition, and draws per-cell, per-gene counts from a negative-binomial model
with cell-type marker programs, shared markers, and non-informative background
genes. Counts are expanded into individual transcript coordinates, which are
then observed at three resolutions from the same ground truth: single-cell
(transcripts assigned to the containing cell boundary), square bins
(VisiumHD-like), and circular spots (Visium-like). The volume is cut into
serial sections along each of the three axes; every section receives an
independent per-gene multiplicative batch effect, and a second copy of the
section coordinates is rigidly rotated and translated to provide an unaligned
version for benchmarking alignment methods.

All parameters that define this particular run are collected in the ``PARAMS``
dictionary below and passed to ``albis.simulate_3d_molecule_sphere_multires``.
Parameters not listed there take the Albis package defaults. The random seed is
fixed so the dataset is reproducible.
"""

import os

import numpy as np
import albis as ab


# ---------------------------------------------------------------------------
#   Output location
# ---------------------------------------------------------------------------
OUTDIR = "/dcs04/hicks/data/Jan/sim_project/benchmarking_albis_code/sim_out_molecule3d_albis"


# ---------------------------------------------------------------------------
#   Simulation parameters for the benchmark dataset
# ---------------------------------------------------------------------------

# Cell radii in microns, drawn from a truncated log-normal distribution.
CELL_RADIUS_KWARGS = dict(
    radius_dist="lognormal",
    r_mean=7.5,
    r_sigma=0.28,
    r_min=4.0,
    r_max=14.0,
)

# Cell-type composition per domain, shape (n_domains, n_cell_types) = (6, 8).
# Row d gives the probabilities with which a cell in domain d is assigned each
# of the 8 cell types. Domains 0-3 are mildly enriched for a specific pair of
# types, domain 4 is close to uniform with a shallow gradient, and domain 5 is
# an exactly uniform mixture.
DOMAIN_TYPE_MIX = np.array([
    [0.18, 0.18, 0.13, 0.12, 0.11, 0.10, 0.09, 0.09],   # domain 0: types 1-2
    [0.11, 0.12, 0.18, 0.18, 0.13, 0.10, 0.09, 0.09],   # domain 1: types 3-4
    [0.10, 0.11, 0.12, 0.13, 0.18, 0.18, 0.09, 0.09],   # domain 2: types 5-6
    [0.10, 0.10, 0.11, 0.12, 0.13, 0.13, 0.16, 0.15],   # domain 3: types 7-8
    [0.14, 0.13, 0.12, 0.11, 0.12, 0.13, 0.13, 0.12],   # domain 4: near-uniform
    [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125],  # domain 5: uniform
], dtype=float)


PARAMS = dict(
    # Tissue volume: sphere of radius 6000 um (12 mm diameter).
    sphere_R_um=6000.0,

    # Capture windows. The cell-level modality is cropped to a 12 x 24 mm
    # Xenium-like field; the bin and spot modalities are cropped to a
    # 6.5 x 6.5 mm Visium-like field centred on the tissue.
    xenium_capture_window_um=(12000.0, 24000.0),
    capture_window_um=(6500.0, 6500.0),
    capture_window_center_um=(0.0, 0.0),

    # Spatial domains: one central core plus five angular wedges, with
    # irregular boundaries. The core radius is 55% of the sphere radius and is
    # perturbed direction-dependently; wedge boundaries are warped by a smooth
    # noise field, and a fraction of cells within a narrow band of each
    # wedge-wedge and core-wedge boundary are relabelled to the neighbouring
    # domain to blur the transitions.
    n_domains=6,
    core_frac=0.55,
    core_bump_amp=0.25,
    wedge_angle_amp_deg=25.0,
    noise_terms=16,
    noise_freq_range=(3.0, 6.0),
    boundary_fuzz_width_deg=6.0,
    boundary_fuzz_flip_prob=0.15,
    core_fuzz_width_um=300.0,
    core_fuzz_flip_prob=0.25,

    # Cell population: 600,000 non-overlapping cells.
    n_cells=600_000,
    cell_radius_kwargs=CELL_RADIUS_KWARGS,
    allow_cell_overlap=False,

    # Eight cell types, assigned per cell from the domain composition matrix.
    n_cell_types=8,
    domain_type_mix=DOMAIN_TYPE_MIX,

    # Gene panel and negative-binomial expression model. Each cell type has 80
    # marker genes, a quarter of which are shared with other types; 10% of the
    # panel carries no cell-type signal. Unique markers are up-regulated
    # 3.5-fold and shared markers 2.5-fold relative to baseline; per-gene
    # baseline levels and per-cell size factors are log-normal, and the
    # per-gene dispersion is centred at theta = 25.
    marker_genes_per_type=80,
    noise_gene_frac=0.10,
    shared_marker_frac=0.25,
    base_gene_lognormal=(0.7, 0.7),
    marker_foldchange=3.5,
    shared_marker_foldchange=2.5,
    noise_scale=0.9,
    cell_size_lognormal=(0.0, 0.35),
    domain_size_factors=None,
    theta=25.0,
    theta_jitter=2.0,

    # Transcript placement and cell-level observation. Cell radii are set so
    # that 95% of a cell's transcripts fall within its own boundary; each
    # transcript is then assigned to the nearest containing cell, searching up
    # to the 8 closest cells.
    inside_prob=0.95,
    assign_k=8,

    # Serial sectioning and batch effects: 10 sections per axis, each with an
    # independent per-gene log-normal batch factor (sigma = 0.22).
    n_slices=10,
    batch_sigma=0.22,

    # Bin and spot geometry: 8 um square bins; 27.5 um spots on a 100 um grid.
    bin_size_um=8.0,
    spot_spacing_um=100.0,
    spot_radius_um=27.5,

    # Unaligned coordinates: each section is independently rotated by up to
    # 270 degrees and translated by up to 3000 um in x and y.
    max_deg=270.0,
    max_shift=3000.0,
    base_seed_unaligned=12345,

    # All three modalities are produced along all three sectioning axes.
    output_modalities=("cell", "bin", "spot"),
    slice_axes=("X", "Y", "Z"),
    sparse_X=True,

    # Random seed for the whole simulation.
    seed=2025,
)


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    # Build the 3D tissue once, then section, capture, and apply batch effects
    # for every requested modality and axis in a single call.
    sim = ab.simulate_3d_molecule_sphere_multires(**PARAMS)

    ad_true = sim["adata_cell_true"]
    ad_obs = sim["adata_cell_obs"]

    # Cell-level counts for the intact (un-sectioned) volume, in 3D:
    #   cell_true.h5ad - clean negative-binomial counts, one program per cell
    #   cell_obs.h5ad  - same cells, counts with segmentation spillover from
    #                    neighbours (inside_prob / assign_k); obs labels
    #                    (cell_type_true, domain_true) are unchanged.
    # These are NOT consumed by the alignment benchmark itself - that runs on the
    # sectioned cell / bin / spot files below. They are kept as an un-sectioned,
    # batch-effect-free reference: the ground truth the sectioned data is derived
    # from, useful for sanity checks and for quantifying the spillover-only effect
    # (cell_true vs cell_obs) in isolation.
    ad_true.write_h5ad(os.path.join(OUTDIR, "cell_true.h5ad"), compression="gzip")
    ad_obs.write_h5ad(os.path.join(OUTDIR, "cell_obs.h5ad"), compression="gzip")

    # Sectioned cell-level data per axis, with batch effects and both the
    # aligned and the unaligned section coordinates.
    for AX, sec in sim["adata_cell_sectioned"].items():
        sec.write_h5ad(os.path.join(OUTDIR, f"cell_obs_sectioned_{AX}.h5ad"), compression="gzip")

    # Bin and spot data, all sections, cropped to the 6.5 x 6.5 mm capture window.
    for AX, adb in sim["bin_adatas"].items():
        adb.write_h5ad(os.path.join(OUTDIR, f"bins_{AX}.h5ad"), compression="gzip")

    for AX, ads in sim["spot_adatas"].items():
        ads.write_h5ad(os.path.join(OUTDIR, f"spots_{AX}.h5ad"), compression="gzip")

    meta = sim["meta"]
    print("Done. Outputs saved to:", OUTDIR)
    print("Total molecules kept (assigned to some cell):", meta.get("n_molecules_total"))
    print("Capture settings:", meta.get("captures"))
    print("Domain irregularity:", meta.get("domain_irregularity"))


if __name__ == "__main__":
    main()
