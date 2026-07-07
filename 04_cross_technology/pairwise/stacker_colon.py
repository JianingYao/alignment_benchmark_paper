# Preparation: make relevant imports, set seed, confirm GPU recognized.
import random
import numpy as np
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

import os
import skimage
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import warnings
import scanpy as sc
import sys
import anndata as ad
import pickle
import collections
from itertools import combinations
from skimage.transform import resize as sk_resize

sys.path.append('/dcs04/hicks/data/multi-sample-alignment-benchmark/code/Jan/misc/stacker/code')

from libs.utils import simple_efm_kwargs_generator
from libs.models import STaCkerSemiSupervised
from libs.alignment import stacker_register
from libs.utils.image.transcriptome import createCompositeImg
from libs.utils.auxiliary import *

rng = np.random.default_rng(SEED)

num_gpus = len(tf.config.list_physical_devices("GPU"))
gpus_color = '\033[0;32m' if num_gpus > 0 else '\033[0;31m'
gpus_string = f"{gpus_color}{num_gpus}\033[0m"
print(f'Recognized GPUs: {gpus_string}')

import numpy as np
from skimage.color import rgb2gray
# Function to enforce grayscale images for all resolutions in the AnnData object

def prepare_image(adata, lib, res):
    img = adata.uns["spatial"][lib]["images"].get(res, None)
    if img is None:
        return

    # PIL → numpy
    if hasattr(img, "convert"):
        img = np.array(img)

    # RGB → grayscale
    if img.ndim == 3:
        img = img.mean(axis=2)

    # float32 in [0,1]
    img = img.astype(np.float32)
    if img.max() > 1:
        img /= 255.0

    adata.uns["spatial"][lib]["images"][res] = img

def plot_staligner_alignment(adata_target, adata_ref, save_path=None, title="STACKER Alignment slice 2 moving"):
    """
    pairs: list or array of (i,j) index pairs after MNN/ICP alignment
           where i indexes adata_target spots
                 j indexes adata_ref spots
    """

    import matplotlib.pyplot as plt
    import numpy as np

    X1 = adata_target.obsm['spatial_aligned']
    X2 = adata_ref.obsm['spatial_aligned']

    x1, y1 = X1[:,0], X1[:,1]
    x2, y2 = X2[:,0], X2[:,1]

    # ---- PLOT ----
    plt.figure(figsize=(6,6))

    # points – same style as your original function
    plt.scatter(x1, y1, s=5, c='blue', alpha=0.6, label='slice 1')
    plt.scatter(x2, y2, s=5, c='red',  alpha=0.6, label='slice 2')

    plt.legend()
    plt.title(title)
    plt.gca().set_aspect('equal', 'box')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def run_pairwise(subjects= None, outdir= None, out_image=None):

    for subj, files in subjects.items():
        
        print(f"\n=== Sample {subj} ===")

        # load all slices
        slices = {os.path.basename(f): sc.read_h5ad(f) for f in files}
        
        print(slices)

        # iterate through all pairwise comparisons
        for f1, f2 in combinations(files, 2):

            print(f"Aligning:\n  {os.path.basename(f1)}\n  {os.path.basename(f2)}")

            s1 = os.path.basename(f1)
            s2 = os.path.basename(f2)

            slice_1 = slices[s1].copy()
            slice_2 = slices[s2].copy()

            tech_1 = os.path.basename(f1).replace(".h5ad", "").split("_Human")[0]
            tech_2 = os.path.basename(f2).replace(".h5ad", "").split("_Human")[0]

            section_ids = [tech_1, tech_2]
    
            # ------ clustering ------ 
            adata_merged = ad.concat([slice_1, slice_2], join="inner", label="slice_id",
                                        keys=[tech_1, tech_2],index_unique=None)
            sc.pp.filter_cells(adata_merged, min_counts=1)
            
            sc.pp.normalize_total(adata_merged, target_sum=1e4)
            sc.pp.log1p(adata_merged)

            sc.pp.highly_variable_genes(
                adata_merged,
                batch_key="slice_id",
                flavor="seurat",
                n_top_genes=3000)

            adata_merged = adata_merged[:, adata_merged.var["highly_variable"]].copy()

            sc.pp.scale(adata_merged, max_value=10)
            sc.tl.pca(adata_merged, n_comps=50)

            sc.external.pp.harmony_integrate(adata_merged, key="slice_id")
            sc.pp.neighbors(adata_merged, use_rep="X_pca_harmony", n_neighbors=30)
            sc.tl.leiden(adata_merged, resolution=0.8)

            filtered_slices = {}
            for sl_name, sl_key, sl_obj in [(s1, tech_1, slice_1), (s2, tech_2, slice_2)]:
                mask = adata_merged.obs["slice_id"] == sl_key
                leiden_vals = adata_merged.obs.loc[mask, "leiden"]
                surviving_barcodes = leiden_vals.index

                filtered_slices[sl_name] = sl_obj[surviving_barcodes].copy()

                df_slice = pd.DataFrame({
                    "spotID": leiden_vals.index.tolist(),
                    "cluster": leiden_vals.values.astype(str)
                })

                assert len(df_slice) > 0, f"Empty cluster df for {sl_name}"
                assert len(df_slice) == filtered_slices[sl_name].n_obs, \
                    f"Row count mismatch for {sl_name}: {len(df_slice)} vs {filtered_slices[sl_name].n_obs}"

                out_path = f"/dcs04/hicks/data/multi-sample-alignment-benchmark/code/Jan/colon_4_alignment/pairwise/stacker_cluster/slice_{sl_name}.csv"
                df_slice.to_csv(out_path, index=False)
            
            slice_1 = filtered_slices[s1]
            slice_2 = filtered_slices[s2]

            print("--------- ---------- Exported cluster file for integrated slices -------------")
 
            # ------ rebuilding order within the slice to match expected format --> in order for it to run with Stacker 
            for sl in [slice_1, slice_2]:
                # identify library ID
                lib_id = list(sl.uns["spatial"].keys())[0]

                # extract blocks
                spatial_block = sl.uns["spatial"]
                lib_block     = sl.uns["spatial"][lib_id]  # the inner block with images + scalefactors

                # rebuild ordered uns
                new_uns = collections.OrderedDict()
                new_uns["spatial"] = spatial_block
                new_uns[lib_id]    = {lib_id: lib_block}

                # append everything else afterwards
                for k in sl.uns.keys():
                    if k not in ["spatial", lib_id]:
                        new_uns[k] = sl.uns[k]

                sl.uns = new_uns

            # need to remove highres, stacker gets confused and uses this one instead
            for sl in [slice_1, slice_2]:

                # get the Visium slice name inside .uns["spatial"] --> i.e 151508
                name = list(sl.uns["spatial"].keys())[0]

                low = sl.uns["spatial"][name]["images"]["lowres"]
                sl.uns["spatial"][name]["images"]["hires"] = low.copy()
            
            # remove pxl_row_in_hires and pxl_col_in_hires from .obs
            for sl in [slice_1, slice_2]:
                for col in ["pxl_row_in_hires", "pxl_col_in_hires"]:
                    if col in sl.obs: del sl.obs[col]
     
            # ----- construct composite image using cluster contour maps + image 
            clust_file_slice_1= f"/dcs04/hicks/data/multi-sample-alignment-benchmark/code/Jan/colon_4_alignment/pairwise/stacker_cluster/slice_{s1}.csv"
            clust_file_slice_2= f"/dcs04/hicks/data/multi-sample-alignment-benchmark/code/Jan/colon_4_alignment/pairwise/stacker_cluster/slice_{s2}.csv"
            
            #debug
            for sl_name, sl_obj, clust_file in [
                (s1, slice_1, clust_file_slice_1),
                (s2, slice_2, clust_file_slice_2)
            ]:
                df = pd.read_csv(clust_file)
                csv_ids = set(df["spotID"].astype(str))
                obs_ids = set(sl_obj.obs_names.astype(str))
                overlap = csv_ids & obs_ids
                print(f"\n[{sl_name}]")
                print(f"  CSV rows:       {len(csv_ids)}")
                print(f"  obs_names:      {len(obs_ids)}")
                print(f"  Overlap:        {len(overlap)}")
                print(f"  CSV sample:     {list(csv_ids)[:3]}")
                print(f"  obs sample:     {list(obs_ids)[:3]}")
                
            # debug 
            lib = list(slice_2.uns["spatial"].keys())[0]
            scale = slice_2.uns["spatial"][lib]["scalefactors"]["tissue_lowres_scalef"]
            coords = slice_2.obsm["spatial"] * scale
            img = slice_2.uns["spatial"][lib]["images"]["lowres"]
            print("Image shape:", img.shape)
            print("Coord range x:", coords[:,0].min(), coords[:,0].max())
            print("Coord range y:", coords[:,1].min(), coords[:,1].max())

            # run stacker
            slice_1_cmp=createCompositeImg(slice_1,clust_file=clust_file_slice_1,res="lowres",maskval=0,med_filter_size=4,trimMax=2)
            slice_2_cmp=createCompositeImg(slice_2,clust_file=clust_file_slice_2,res="lowres",maskval=0,med_filter_size=4,trimMax=2)
            
            # images have different image size, need to be the same here 
            ref_lib  = list(slice_1_cmp.uns["spatial"].keys())[0]
            mov_lib  = list(slice_2_cmp.uns["spatial"].keys())[0]

            for res in ["lowres", "hires"]:
                ref_img = slice_1_cmp.uns["spatial"][ref_lib]["images"][res]
                mov_img = slice_2_cmp.uns["spatial"][mov_lib]["images"][res]

                if ref_img.shape != mov_img.shape:
                    print(f"Resizing {res}: {mov_img.shape} → {ref_img.shape}")
                    mov_img_resized = sk_resize(
                        mov_img,
                        ref_img.shape,
                        anti_aliasing=True,
                        preserve_range=True
                    ).astype(mov_img.dtype)
                    slice_2_cmp.uns["spatial"][mov_lib]["images"][res] = mov_img_resized

            # Also update scalefactors of slice_2_cmp to match slice_1_cmp
            slice_2_cmp.uns["spatial"][mov_lib]["scalefactors"]["tissue_lowres_scalef"] = \
                slice_1_cmp.uns["spatial"][ref_lib]["scalefactors"]["tissue_lowres_scalef"]

            # Create the STaCKer model, load the appropriate weights, and then get the predictor component
            model_sm = STaCkerSemiSupervised(img_shape=(256,256,3),
                                                lbl_shape=(256,256,3),
                                                auxiliary_outputs=['def_output', 'inv_def_output'],
                                                efm_kwargs=simple_efm_kwargs_generator(dict_inputs=True,
                                                                                    dict_outputs=True,
                                                                                    output_names_list=['moved_img',
                                                                                                        'def_output',
                                                                                                        'inv_def_output',
                                                                                                        'moved_lbl']))

            model_sm.load_weights('/dcs04/hicks/data/multi-sample-alignment-benchmark/code/Jan/misc/stacker/data/stacker-params-sample/checkpoints/variables/variables')
            model_sm = model_sm.references.base_model

            model_sm.get_input_signature()

            # checking images are grayscale
            for comp in [slice_1_cmp, slice_2_cmp]:
                # extract the only key inside .uns["spatial"]
                lib = list(comp.uns["spatial"].keys())[0]
                for res in ["hires", "lowres"]:
                    prepare_image(comp, lib, res)

            # run registration
            rs = stacker_register(slices=[slice_1_cmp,slice_2_cmp],
                alignment_mode='templated',
                ref_index=0,
                spatial_strategy='points',
                spatial_target='lowres', # changed to lowres to mach previous steps 
                apply_masks=False,      
                mask_fn=None,           #
                max_reg_dim=512,
                mode='affine',
                model=model_sm,
                dense_moving_img_name='sm_semi_base_moving_img',
                dense_fixed_img_name='sm_semi_base_fixed_img',
                dense_deff_name='def_output',
                dense_inv_deff_name='inv_def_output',
                type_of_prep='Affine'   
               )
            
            # extract coordinates for reference and aligned slice 
            slice_1_cmp.obsm["spatial_aligned"] = rs[0].obsm['spatial']
            slice_2_cmp.obsm["spatial_aligned"] = rs[1].obsm['spatial']
            
            # ----- sanity checks ----- check if slices have moved 
            same_ref = np.allclose(slice_1_cmp.obsm["spatial_aligned"],slice_1_cmp.obsm["spatial"])
            print("Reference slice identical after alignment?  -->", same_ref)

            # 2. Check if slice_2 aligned coords differ from original coords
            diff_moving = not np.allclose(
                slice_2_cmp.obsm["spatial_aligned"],
                slice_2_cmp.obsm["spatial"])
            print("Moving slice changed after alignment? -->", diff_moving)

            # spot count checks
            orig1 = slice_1.obs.shape[0]
            orig2 = slice_2.obs.shape[0]
            al1   = slice_1_cmp.obs.shape[0]
            al2   = slice_2_cmp.obs.shape[0]

            if orig1 != al1:
                raise ValueError(f"ERROR: slice_1 spot count changed ({orig1} → {al1}). Aborting.")

            if orig2 != al2:
                raise ValueError(f"ERROR: slice_2 spot count changed ({orig2} → {al2}). Aborting.")

            adata_concat = sc.concat([slice_1_cmp, slice_2_cmp], label="slice_id", keys=section_ids)

            # ----------------- error in data type for saving 
            # ---- fix obs dtypes so .write_h5ad doesn't choke on object columns ----

            # 1) in_tissue (this is the one crashing)
            if "in_tissue" in adata_concat.obs.columns:
                x = adata_concat.obs["in_tissue"]

                # unwrap [1] / array([1]) / (1,)
                if x.dtype == "object":
                    x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)

                # coerce -> numeric -> bool
                x = pd.to_numeric(x, errors="coerce").fillna(0)
                adata_concat.obs["in_tissue"] = (x != 0)

            # 2) common integer coord columns that sometimes become object
            for col in ["array_row", "array_col"]:
                if col in adata_concat.obs.columns:
                    x = adata_concat.obs[col]
                    if x.dtype == "object":
                        x = x.apply(lambda v: v[0] if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else v)
                    adata_concat.obs[col] = pd.to_numeric(x, errors="coerce").round().astype("Int64")

            # 3) last-resort: any remaining object columns -> string (prevents h5py string conversion error)
            obj_cols = adata_concat.obs.columns[adata_concat.obs.dtypes == "object"]
            if len(obj_cols) > 0:
                for c in obj_cols:
                    adata_concat.obs[c] = adata_concat.obs[c].astype(str)
            
            outfile = outdir + f"Colon_Alignment_{s1}_vs_{s2}_STACKER.h5ad"
            adata_concat.write(outfile)

            image_path=out_image + f"/Colon_Alignment_{s1}_vs_{s2}_STACKER.png"
            plot_staligner_alignment(slice_1_cmp, slice_2_cmp, save_path=image_path, title="STACKER Alignment")

            
    return 


paths = [
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium/Visium_V2_Human_Colon_Cancer_P2_qc_filtered.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_visium_hd/Visium_HD_Human_Colon_Cancer_P2_qc_filtered_16_um.h5ad",
    "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/human_colon_xenium/Xenium_P2_qc_filtered_with_image.h5ad",
] 
by_technology = {"P2_cross_tech": paths}

out_images="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stacker/images/"
outdir_path="/dcs04/hicks/data/multi-sample-alignment-benchmark/results/colon_pairwise/stacker/adata_results/"

run_pairwise(subjects= by_technology, outdir= outdir_path, out_image=out_images)
