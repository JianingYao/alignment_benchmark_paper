# Benchmarking 3D Tissue Alignment and Registration for Spatial Omics

This repository contains analysis code for a benchmark study of 3D tissue alignment and registration methods for spatial omics data. The workflows cover preprocessing, pairwise section alignment, 3D reconstruction, cross-technology registration, common coordinate framework alignment, simulated data experiments, and evaluation metrics.

## Abstract
Recent advancements in technologies to profile transcriptomics, proteomics, and chromatin accessibility 
have led to the generation of spatial atlas with consecutive tissue sections within a
donor, single tissue sections across donors, or with one tissue block using non-consecutive and
serial sections. An important data analysis task is to align these tissue sections in a pairwise
manner or to either reconstruct a 3D tissue block or to register to common coordinate framework.
Although several alignment and registration algorithms have been developed, there currently
lacks a benchmark to systematically evaluate their performance. Here, we present a benchmark
evaluation of 14 algorithms to perform 3D tissue alignment and registration to evaluate their
performance and usability. Using both synthetic and experimentally derived datasets spanning
multiple tissue types and spatial technologies, we evaluate these methods using gene-based accuracy 
metrics as well as cell-type and spatial-domain alignment accuracy. Although SPACEL
and INSPIRE showed the most consistent performance across tasks, we found that no single
algorithm is universally optimal, with performance strongly depending on both the alignment
task and the spatial transcriptomic acquisition technology. In addition, deep-learning methods
adapted more effectively to increasing data complexity compared to optimal transport methods.
Finally, we provide practical recommendations for users and developers which offers a road map
to for future methods development in 3D tissue alignment and registration for spatial omics.

## Repository Structure

| Directory | Description |
| --- | --- |
| `01_preprocessing/` | Dataset preprocessing and quality-control notebooks/scripts for DLPFC, MERFISH, Visium, Visium HD, and Xenium data. |
| `02_pairwise_alignment/` | Pairwise alignment workflows for DLPFC and mouse MERFISH datasets across benchmarked methods. |
| `03_3D_reconstruction /` | 3D reconstruction workflows across benchmarked methods. |
| `04_cross_technology/` | Cross-platform alignment workflows for pairwise and 3D colon spatial omics experiments. |
| `05_simulated_data/` | Simulated experiment organization for pairwise, 3D reconstruction, cross-technology, and scalability tasks. |
| `06_CCF/` | Common coordinate framework alignment scripts. |
| `07_evaluation_metrics /` | Metric scripts for coordinate accuracy, gene feature similarity, scalability, and simulated-data evaluation. |

## Using This Repository

The code is organized by analysis stage. A typical workflow starts with preprocessing, runs one or more alignment methods for the relevant task, and then applies the evaluation scripts:

1. Prepare or quality-control input datasets in `01_preprocessing/`.
2. Run task-specific alignment workflows in `02_pairwise_alignment/`, `03_3D_reconstruction /`, `04_cross_technology/`, or `06_CCF/`.
3. Evaluate outputs with scripts in `07_evaluation_metrics /`.

Individual scripts and notebooks are method- and dataset-specific. Before running a workflow, update local input/output paths and install the dependencies required by the corresponding alignment package.

