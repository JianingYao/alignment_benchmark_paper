"""Centroid position error for simulated 3D reconstruction.

Example: centroid_position_error(truth_xy, prediction_in_reference_frame)
"""
import numpy as np
from utils.inputs import points


def centroid_position_error(truth, predicted):
    """Return the Euclidean error and signed displacement in the input units."""
    x, y = points(truth, 2), points(predicted, 2)
    if x.shape != y.shape:
        raise ValueError("Expected matching observations.")
    delta = y.mean(0) - x.mean(0)
    return float(np.linalg.norm(delta)), delta
