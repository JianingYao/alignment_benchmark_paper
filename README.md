# Benchmarking 3D Tissue Alignment and Registration for Spatial Omics

This repository contains analysis code for a benchmark study of 3D tissue alignment and registration methods for spatial omics data. The workflows cover preprocessing, pairwise section alignment, 3D reconstruction, cross-technology registration, common coordinate framework alignment, simulated data experiments, and evaluation metrics.

![Overview of spatial transcriptomics data, alignment methods, benchmark tasks, and evaluation metrics](Figure_intro.png)

## Abstract

Recent advances in spatial omics have enabled tissue atlases spanning serial sections, donors, and experimental technologies. Aligning these datasets is essential for comparing spatial organization, reconstructing three-dimensional tissue architecture, and registering sections to a common coordinate framework. However, systematic comparisons of alignment accuracy, computational efficiency, and usability remain limited. Here, we benchmarked 15 tissue alignment and registration algorithms using experimental and simulated spatial transcriptomics datasets across pairwise alignment, three-dimensional reconstruction, cross-resolution alignment, and atlas registration tasks. We assessed spatial-domain and cell-type correspondence, spatial gene-expression similarity, computational scalability, and usability. Simulated datasets with known spatial coordinates additionally enabled direct evaluation of geometric accuracy and reconstruction stability. No single method performed best across all settings: performance depended on the task, spatial resolution, and tissue characteristics, and strong pairwise alignment did not necessarily translate into reliable three-dimensional reconstruction. Evaluation metrics captured complementary aspects of alignment quality, highlighting the importance of using multiple criteria for comprehensive assessment. These findings provide practical guidance for method selection and identify priorities for improving the accuracy, scalability, and accessibility of spatial omics alignment.

## Benchmarked Algorithms

We evaluated 15 algorithms across the study. The set of methods varied by task and dataset.

GPSA, INSPIRE, PASTE, PASTE2, SANTO, SLAT, SPACEL, Spateo, SPIRAL, STaCker, STAIR, STalign, STAligner, STitch3D, and STUtility.

## Repository Structure

| Directory | Contents |
| --- | --- |
| [01_preprocessing](01_preprocessing/) | Prepare human DLPFC, mouse hypothalamus, and human colon datasets and build the Zhuang mouse brain atlas reference. |
| [02_pairwise_alignment](02_pairwise_alignment/) | Align pairs of human dorsolateral prefrontal cortex (DLPFC) Visium sections and mouse hypothalamus MERFISH sections within donors. |
| [03_3D_reconstruction](03_3D_reconstruction/) | Reconstruct the mouse primary motor cortex from serial MERFISH sections. |
| [04_cross_resolution](04_cross_resolution/) | Align human colon cancer sections profiled with Visium, Visium HD, and Xenium in pairwise and three-dimensional analyses. |
| [05_simulation](05_simulation/) | Generate matched cell-, bin-, and spot-level datasets with ALBIS and run pairwise alignment, 3D reconstruction, cross-resolution alignment, and scalability experiments. |
| [06_CCF](06_CCF/) | Register Zhuang mouse brain sections to a common coordinate framework (CCF) using STalign and STAIR. |
| [07_evaluation](07_evaluation/) | Evaluate label correspondence, gene expression similarity, geometric accuracy, tissue correspondence, and agreement between metrics. Monitor runtime and peak memory usage. |

## Using This Repository

1. For experimental data, start with [preprocessing](01_preprocessing/) and select the workflow for your alignment task. For simulated data, start with [data generation](05_simulation/00_data_simulation/).
2. Install the dependencies for the selected method and update the input and output paths in its script or notebook.
3. Use the [evaluation scripts](07_evaluation/) to score the aligned coordinates.

## Citation

If you use this code or benchmark in your research, please cite our preprint.

Yao, J., Matthias, J., Gui, G., Padmakumar, V., Wang, A., Luan, S., Chen, Y., Younes, L., Maynard, K. R., Martinowich, K., & Hicks, S. C. (2026). A systematic benchmark evaluation of algorithms for 3D tissue alignment and registration with spatial omics [Preprint]. *bioRxiv*. [https://doi.org/10.64898/2026.11.23.768628](https://doi.org/10.64898/2026.11.23.768628)

```bibtex
@article{yao2026systematic,
  author  = {Yao, Jianing and Matthias, Jan and Gui, Guan and Padmakumar, Vani and
             Wang, An and Luan, Shu and Chen, Yiqun and Younes, Laurent and
             Maynard, Kristen R. and Martinowich, Keri and Hicks, Stephanie C.},
  title   = {A systematic benchmark evaluation of algorithms for {3D} tissue alignment and registration with spatial omics},
  journal = {bioRxiv},
  year    = {2026},
  note    = {Preprint},
  doi     = {10.64898/2026.11.23.768628},
  url     = {https://doi.org/10.64898/2026.11.23.768628}
}
```
