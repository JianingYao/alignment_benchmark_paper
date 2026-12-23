"""Visium H&E -> Visium HD H&E, without landmarks.

Tutorial: https://jef.works/blog/2023/11/05/aligning-visium-using-STalign-with-reticulate/
Use --prepare-landmarks to export the two point_annotator GUI inputs without alignment.
"""
import argparse
from STalign_colon_pairwise_helpers import run_pair

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-landmarks", action="store_true")
    args = parser.parse_args()
    run_pair("Visium_HD", "Visium", landmarks=False,
             prepare_landmarks=args.prepare_landmarks)
