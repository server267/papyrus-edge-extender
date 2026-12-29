"""Prune each ray at the first discrepancy. No dependence on reference data."""

import numpy as np
from scipy import ndimage as ndi

DEFAULT = 3.5


def normals(p):
    u, v = np.gradient(p.astype("d"), axis=(0, 1))
    n = np.cross(u, v)
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-8)


def risk(q, ct_only, k, pitch=20):
    n = normals(q)
    valid = np.isfinite(ct_only).all(-1) & (ct_only > 0).all(-1)
    delta = q - ct_only
    discrepancy = np.abs(np.sum(n * delta, -1)) + 0.15 * np.linalg.norm(delta, axis=-1)
    discrepancy = ndi.gaussian_filter(
        np.minimum(discrepancy, 16.0), (0.55, 1.05), mode="nearest"
    )
    bend = np.linalg.norm(np.diff(n, axis=0), axis=-1)
    entry = np.percentile(bend[: k - 1], 80, axis=0)
    entry = ndi.gaussian_filter1d(entry, 2.0)
    depth = np.arange(1, len(q) - k + 1)[:, None] * pitch
    length = np.linalg.norm(np.diff(q, axis=0), axis=-1)[k - 1 :] / pitch
    geom = np.maximum(0, np.abs(length - 1) - 0.10) * 10
    penalty = 2.5 * entry[None] + depth / 160 + 1.5 * bend[k - 1 :] + geom
    r = discrepancy[k:] + penalty
    r[~valid[k:]] = np.inf
    return np.maximum.accumulate(r, axis=0).astype("f")


def cut(q, r, limit):
    k = len(q) - len(r)
    ok = r <= limit
    # Delete one-node tendrils, then retain only uninterrupted paths.
    ok &= ndi.convolve1d(ok.astype("i"), [1, 0, 1], axis=1, mode="constant") > 0
    ok = np.logical_and.accumulate(ok, axis=0)
    m = np.ones(q.shape[:2], bool)
    m[k:] = ok
    return np.where(m[..., None], q, -1).astype("f")
