library(Seurat)
library(magrittr)
library(tidyverse)
library(Seurat)
library(SpatialExperiment)
library(zellkonverter)
library(here)
library(stringr)

M_df <- read_csv("/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/mouse_hypothalamic_preoptic_merfish/Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv")

for(i in colnames(M_df)[10:170]){
  M_df[[i]][is.na(M_df[[i]])] <- 0
}

seu_ls <- list()

for(i in levels(as.factor(M_df$Animal_ID))){
  for(j in levels(as.factor(M_df$Bregma[M_df$Animal_ID==i]))){
    idx = M_df$Animal_ID==i & M_df$Bregma == j & M_df$Cell_class != "Ambiguous"
    seu_ls[[paste0(i,"_",j)]] <- CreateSeuratObject(counts = M_df[idx,c(10:170)] %>% as.matrix() %>% `row.names<-`(M_df$Cell_ID[idx]) %>% t(),
                                                    meta.data = M_df[idx,1:9] %>% as.data.frame %>% `row.names<-`(M_df$Cell_ID[idx]) %>%
                                                      mutate(coord_x = Centroid_X, coord_y = Centroid_Y))
  }

}

print("finished with creating Seurat objects")

output_dir <- "/dcs04/hicks/data/multi-sample-alignment-benchmark/raw-data/mouse_hypothalamic_preoptic_merfish/slices_h5ad_annotations"

for (slice_name in names(seu_ls)) {
  message("Processing slice: ", slice_name)

  seu_obj <- seu_ls[[slice_name]]

  rownames(seu_obj) <- make.names(rownames(seu_obj), unique = TRUE)

  sce <- as.SingleCellExperiment(seu_obj)

  spe <- SpatialExperiment(
    assays = assays(sce),
    rowData = rowData(sce),
    colData = colData(sce)
  )

  if (!"coord_x" %in% colnames(colData(spe))) {
    colData(spe)$coord_x <- seu_obj@meta.data$coord_x
  }
  if (!"coord_y" %in% colnames(colData(spe))) {
    colData(spe)$coord_y <- seu_obj@meta.data$coord_y
  }

  coldata_cols <- intersect(
    c("Animal_ID", "Bregma", "coord_x", "coord_y", "Section_ID",
    "Cell_class", "Neuron_cluster_ID"),
    colnames(colData(spe))
  )

  out_file <- file.path(output_dir, paste0(slice_name, ".h5ad"))

  writeH5AD(
    spe,
    file = out_file,
    X_name = "counts",
    colData = coldata_cols
  )

  message("Exported ", slice_name, " → ", out_file)
}
