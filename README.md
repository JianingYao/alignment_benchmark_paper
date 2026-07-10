# Benchmarking 3D Tissue Alignment and Registration for Spatial Omics

This repository contains analysis code for a benchmark study of 3D tissue alignment and registration methods for spatial omics data. The workflows cover preprocessing, pairwise section alignment, 3D reconstruction, cross-technology registration, common coordinate framework alignment, simulated data experiments, and evaluation metrics.

## Abstract

"Recent advancements in technologies to profile transcriptomics, proteomics, and chromatin ac-21
cessibility have led to the generation of spatial atlas with consecutive tissue sections within a22
donor, single tissue sections across donors, or with one tissue block using non-consecutive and23
serial sections. An important data analysis task is to align these tissue sections in a pairwise24
manner or to either reconstruct a 3D tissue block or to register to common coordinate framework.25
Although several alignment and registration algorithms have been developed, there currently26
lacks a benchmark to systematically evaluate their performance. Here, we present a benchmark27
evaluation of 14 algorithms to perform 3D tissue alignment and registration to evaluate their28
performance and usability. Using both synthetic and experimentally derived datasets spanning29
multiple tissue types and spatial technologies, we evaluate these methods using gene-based ac-30
curacy metrics as well as cell-type and spatial-domain alignment accuracy. Although SPACEL31
and INSPIRE showed the most consistent performance across tasks, we found that no single32
algorithm is universally optimal, with performance strongly depending on both the alignment33
task and the spatial transcriptomic acquisition technology. In addition, deep-learning methods34
adapted more effectively to increasing data complexity compared to optimal transport methods.35
Finally, we provide practical recommendations for users and developers which offers a road map36
to for future methods development in 3D tissue alignment and registration for spatial omics."

## Repository Structure

| Directory | Description |
| --- | --- |
| `01_preprocessing/` | Dataset preprocessing and quality-control notebooks/scripts for DLPFC, MERFISH, Visium, Visium HD, and Xenium data. |
| `02_pairwise_alignment/` | Pairwise alignment workflows for DLPFC and mouse MERFISH datasets across benchmarked methods. |
| `03_3D_reconstruction /` | 3D reconstruction workflows for methods including SLAT, SPACEL, STAIR, and STAligner. |
| `04_cross_technology/` | Cross-platform alignment workflows for pairwise and 3D colon spatial omics experiments. |
| `05_simulated_data/` | Simulated experiment organization for pairwise, 3D reconstruction, cross-technology, and scalability tasks. |
| `06_CCF/` | Common coordinate framework alignment scripts. |
| `07_evaluation_metrics /` | Metric scripts for coordinate accuracy, gene feature similarity, scalability, and simulated-data evaluation. |

## Benchmark Scope

The benchmark evaluates alignment and registration algorithms across multiple spatial omics settings:

- Pairwise tissue section alignment
- 3D tissue block reconstruction
- Cross-technology registration
- Common coordinate framework alignment
- Synthetic and experimentally derived datasets
- Gene-based, cell-type, spatial-domain, coordinate-based, and scalability metrics

## Using This Repository

The code is organized by analysis stage. A typical workflow starts with preprocessing, runs one or more alignment methods for the relevant task, and then applies the evaluation scripts:

1. Prepare or quality-control input datasets in `01_preprocessing/`.
2. Run task-specific alignment workflows in `02_pairwise_alignment/`, `03_3D_reconstruction /`, `04_cross_technology/`, or `06_CCF/`.
3. Evaluate outputs with scripts in `07_evaluation_metrics /`.

Individual scripts and notebooks are method- and dataset-specific. Before running a workflow, update local input/output paths and install the dependencies required by the corresponding alignment package.

## Notes

- Some directory names currently include trailing spaces, such as `03_3D_reconstruction /` and `07_evaluation_metrics /`; preserve those names when referencing paths from the command line or scripts.
- Large data files and generated outputs are not stored in this repository unless explicitly added.
- Method-specific package installation should follow the original documentation for each alignment algorithm.
