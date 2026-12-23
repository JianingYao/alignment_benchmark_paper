"""Residual in-plane rotation for simulated 3D reconstruction.

Example: rotation_error(relative_transform.q). Flips have no signed rotation.
"""
import numpy as np
from .flip_detection import is_reflected


def rotation_error(q):
    """Return degrees in [-180, 180) for a row-vector transform."""
    if is_reflected(q):
        return float("nan")
    return float((np.degrees(np.arctan2(q[0, 1], q[0, 0])) + 180) % 360 - 180)
