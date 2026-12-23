"""Relative flips in simulated 3D reconstruction, after removing the common reference frame.

Example: is_reflected(relative_transform.q)
"""
import numpy as np


def is_reflected(q):
    """Test the parity of the fitted 2D orthogonal matrix."""
    return bool(np.linalg.det(q) < 0)
