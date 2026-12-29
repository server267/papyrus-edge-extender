"""Reject invalid connectivity and implausible geometry at the output pitch."""

import numpy as np
from scipy import ndimage as ndi


def screen(points, valid, known, conf, step, sub=1):
    """For each damaged edge or quad drop its least reliable new vertex.
    A valid output quad must also be present on the denser tracking grid.
    """
    valid = ndi.binary_propagation(known, mask=valid)
    P = points[::sub, ::sub]
    K = known[::sub, ::sub]
    V = valid[::sub, ::sub].copy()
    C = conf[::sub, ::sub].copy()
    H, W = V.shape
    reject = np.zeros_like(V)

    def veto(bad, offsets):
        if not bad.any():
            return
        r, c = np.where(bad)
        y, x = np.array(offsets).T
        a, b = r[:, None] + y, c[:, None] + x
        idx = np.argmin(np.where(K[a, b], np.inf, C[a, b]), axis=1)
        reject[r + y[idx], c + x[idx]] = True

    # Prefer integral checks on each segment over nearest-node decimation.
    for ax, delta in enumerate(((1, 0), (0, 1))):
        I, J = ([slice(None)] * 2 for _ in range(2))
        I[ax] = slice(None, -1)
        J[ax] = slice(1, None)
        I, J = tuple(I), tuple(J)
        length = np.linalg.norm(P[I] - P[J], axis=-1) / step
        bad = (length > 1.8) | (length < 0.45)
        if sub > 1:
            dense = valid[::sub, :] if ax else valid[:, ::sub]
            bad |= ~np.logical_and.reduceat(
                dense, np.arange(0, dense.shape[ax], sub), axis=ax
            )[I]
        veto(bad & V[I] & V[J] & ~(K[I] & K[J]), [(0, 0), delta])
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[:-1, 1:], P[1:, 1:]
    u = np.cross(b - a, c - a)
    v = np.cross(c - d, b - d)
    bad = np.sum(u * v, axis=-1) < 0.05 * step**4
    if sub > 1:
        inside = valid[1:, 1:].reshape(H - 1, sub, W - 1, sub)
        bad |= ~inside[:, :-1, :, :-1].all((1, 3))

    def quads(m):
        return m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]

    veto(bad & quads(V) & ~quads(K), [(0, 0), (1, 0), (0, 1), (1, 1)])
    V = ndi.binary_propagation(K, mask=K | (V & ~reject))
    C[~V] = 0
    return V, C
