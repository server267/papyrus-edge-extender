"""Grow a nested sequence of domains. Re-fit all existing unknowns each step."""

import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation, binary_propagation
from scipy.sparse.linalg import MatrixRankWarning
import warnings

from scipy import sparse
from .chart import Chart
from .registration import fit, better


def fill(ch, qfull, prev):
    # Propagate the fit of the last domain outwards using a regularized plate.
    known = prev[ch.mask]
    q = qfull[ch.mask].copy()
    new = ~known
    q[new] = 0
    H = ch.H[new][:, new]
    rhs = -(ch.H @ q)[new]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MatrixRankWarning)
        q[new] = sparse.linalg.spsolve(H, rhs)
    # A thin collar on the approved side, or an isolated jagged fingertip,
    # can leave the restricted curvature matrix rank-deficient. Add a weak
    # tangent extrapolator only if the plate would escape the local volume.
    dist, near = distance_transform_edt(~prev, return_indices=True)
    loc = tuple(near[:, ch.mask][:, new])
    start = qfull[loc]
    delta = ch.z[new] - np.stack(loc, 1)
    L = np.linalg.norm(q[new] - start, axis=-1)
    if not np.all(L <= ch.cell * (3 * dist[ch.mask][new] + 2)):
        indices = np.zeros_like(prev, int)
        indices[ch.mask] = np.arange(ch.n)
        idx = indices[loc]
        qc = q.copy()
        qc[new] = start
        row, col, _ = ch.frame(qc, 1.3)
        guess = start + ch.cell * (
            row[idx] * delta[:, 0, None] + col[idx] * delta[:, 1, None]
        )
        q[new] = sparse.linalg.spsolve(
            H + 0.0005 * sparse.eye(new.sum()), rhs + 0.0005 * guess
        )
        if not np.all(
            np.linalg.norm(q[new] - start, axis=-1)
            <= ch.cell * (4 * dist[ch.mask][new] + 2)
        ):
            raise ValueError(
                "Unstable extrapolation. Try a shorter or more regular approved edge."
            )
    return q


def reliability(ch, q, peak):
    """Measure template match and local stretching. Values are not probabilities."""
    a, b = [g @ q for g in ch.G]
    scale = np.linalg.norm(np.cross(a, b), axis=-1) / (ch.cell**2)
    error = np.abs(scale - 1)
    strength = np.clip(0.24 + 1.1 * peak, 0, 0.98)
    return strength * np.exp(-4 * error**2) * (scale > 0.2) * (peak > 0)


def grow(
    scan,
    p,
    known,
    target,
    step,
    threshold=0.0,
    *,
    width=14,
    cycles=4,
    lock=1,
    params=None,
    final=3,
    locking=None,
    verbose=False
):
    """Solve all connected requested nodes. With threshold=0, keep all proposals."""
    p = np.asarray(p, dtype=float)
    k = known.astype(bool)
    s = target.astype(bool) & ~k
    s &= binary_propagation(k, mask=k | s)
    if not s.any():
        raise ValueError("Need a connected target and approved collar.")
    if s.sum() > 40000 or (k | s).sum() > 80000:
        raise ValueError(
            "Split the target into narrower extensions for the global solver."
        )
    qfull = p.copy()
    d = distance_transform_edt(~(k & binary_dilation(s)))
    dist = float(d[s].max())
    prev = k.copy()
    hist = []
    opts = dict(
        extent=16,
        reach=4,
        sd=6,
        pool=0.5,
        pen=0.004,
        ridge=0.001,
        bend=0.2,
        gain=0.8,
        radius=1.2,
        elastic=0.025,
    )
    opts.update(params or {})
    for i in np.linspace(0, dist, int(np.ceil(dist / width)) + 1)[1:]:
        m = s & (d <= i)
        if not (m & ~prev).any():
            continue
        ch = Chart(p, k, m, step)
        q = fill(ch, qfull, prev)
        for t in range(cycles):
            terms = fit(ch, q, scan, **opts)
        for t in range(lock + (final if i == dist else 0)):
            peak, template = better(ch, q, scan, **(locking or {}))
        qfull[ch.mask] = q
        r = reliability(ch, q, peak) if lock or i == dist else np.ones(ch.n)
        new = (m & ~prev)[ch.mask]
        hist.append([round(i, 2), int(new.sum()), round(float(r[new].mean()), 3)])
        prev = ch.mask
        if verbose:
            print(
                round(i, 1),
                len(scan.seen),
                *terms,
                "pitch",
                np.percentile(np.linalg.norm(ch.D @ q, axis=1), [1, 50, 99]).round(2),
                flush=True
            )
    confidence = k.astype("f")
    confidence[s] = r[ch.select]
    valid = k | (
        s
        & (confidence >= threshold)
        & np.all(qfull >= 0, axis=-1)
        & np.isfinite(qfull).all(-1)
    )
    valid &= binary_propagation(k, mask=valid)
    confidence[~valid] = 0
    sign = (
        1 if template[len(template) // 2 - 4] > template[len(template) // 2 + 4] else -1
    )
    return qfull, valid, confidence, dict(strips=hist, normal_sign=sign)
