"""Prepare a pitch-4 tifxyz for the pitch-20 joint fit. Keep the original."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from .mesh import read, write


def thin(points, valid, pitch):
    if not np.isclose(pitch, 4):
        raise ValueError("Only use this conversion for a four-voxel grid.")
    intact = minimum_filter(valid, size=5)
    q = points[::5, ::5].copy()
    keep = intact[::5, ::5]
    if not keep.any():
        raise ValueError("No intact five-by-five neighbourhoods.")
    q[~keep] = -1
    return q, keep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", help="local folder or public URL")
    parser.add_argument("--um", type=float, required=True, help="voxel size in micrometres")
    parser.add_argument("-o", "--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or not (0 < a.um < np.inf):
        parser.error("Use a new output directory and positive voxel size.")
    q, keep = thin(*read(a.mesh))
    write(a.out, q, keep, 20, keep.astype("f"), keep, a.um,
          dict(mesh=a.mesh, mode="thin", um=a.um))
    print(f"Retained {keep.sum()} points at pitch 20. Check the edge before extension.")
