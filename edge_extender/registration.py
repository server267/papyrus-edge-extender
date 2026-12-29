"""Neighboring CT profile alignment and signed template alignment."""

import numpy as np
from scipy import sparse
from numba import njit


@njit(cache=True)
def ncc(profs, idx, w):
    c = profs.shape[1] // 2 - len(w) // 2
    corr = np.empty((len(idx), 2 * c + 1))
    for edge in range(len(idx)):
        i, j = idx[edge]
        for ds in range(-c, c + 1):
            p = c - (ds // 2)
            ax = ay = xx = xy = yy = 0.0
            for k in range(len(w)):
                x, y = profs[i, p + k], profs[j, p + ds + k]
                ax += w[k] * x
                ay += w[k] * y
                xx += w[k] * x * x
                xy += w[k] * x * y
                yy += w[k] * y * y
            corr[edge, ds + c] = (xy - ax * ay) / np.sqrt(
                (xx - ax * ax + 72.0) * (yy - ay * ay + 72.0)
            )
    return corr


def measurement(ch, prof, extent, sd=17, pool=1, pen=0.009):
    d = np.arange(-extent, extent + 1)
    w = np.exp(-d * d / (2 * sd**2))
    w /= w.sum()
    corr = ncc(prof, ch.idx, w)
    if pool > 0:
        pooled = []
        start = 0
        for pair in ch.st:
            m = len(pair[0])
            p = np.zeros((ch.n, corr.shape[1] + 1))
            p[pair[0], :-1] = corr[start : start + m]
            start += m
            p[pair[0], -1] = 1
            q = ch.smooth(p, pool)[pair[0]]
            pooled.append(q[:, :-1] / q[:, -1:])
        corr = np.vstack(pooled)
    h = corr.shape[1] // 2
    corr -= pen * np.arange(-h, h + 1) ** 2
    b = corr.argmax(1)
    k = b.clip(1, corr.shape[1] - 2)
    a = np.arange(len(b))
    m = corr[a, b]
    left, center, right = [corr[a, k + j] for j in (-1, 0, 1)]
    offset = 0.5 * (right - left) / np.maximum(0.002, 2 * center - left - right)
    shift = b - h + np.where(k == b, np.clip(offset, -0.5, 0.5), 0.0)
    return shift, np.maximum(0.1, m)


def fit(
    ch,
    q,
    ct,
    extent=25,
    reach=5,
    sd=16,
    pool=1,
    pen=0.008,
    ridge=0.0004,
    bend=0.15,
    gain=0.75,
    radius=2.0,
    elastic=0.1,
    matcher=measurement,
):
    a, b, n = ch.frame(q, radius)
    nh = extent + reach
    pos = q[:, None, :] + n[:, None, :] * np.arange(-nh, nh + 1)[None, :, None]
    p = np.zeros(pos.shape[:2], dtype=np.float32)
    p[ch.active] = ct(pos[ch.active])
    shift, w = matcher(ch, p, extent, sd, pool, pen)
    unknown = ch.select
    D = ch.Du
    B = D.T @ sparse.diags(w)
    matrix = B @ D + bend * ch.Hu + ridge * sparse.eye(unknown.sum())
    # Regularize curvature of actual XYZ, not just of the offsets.
    rhs = B @ shift - bend * ((ch.H @ q)[unknown] * n[unknown]).sum(1)
    h = sparse.linalg.spsolve(matrix, rhs)
    q[unknown] += gain * np.clip(h, -50, 50)[:, None] * n[unknown]
    if elastic:
        ch.elastic(q, mu=0.08, target=elastic, rounds=2)
    return (
        np.percentile(np.abs(shift), [50, 90]).round(3),
        np.percentile(np.abs(h), [50, 90]).round(3),
        round(w.mean(), 3),
    )


def better(
    ch,
    q,
    ct,
    reach=5,
    extent=8,
    sigma=1.35,
    pen=0.009,
    lam=0.9,
    bend=0.24,
    gain=0.82,
    print_scores=False,
    reference=None,
):
    a, b, n = ch.frame(q, 1.3)
    nh = extent + reach
    pos = q[:, None, :] + n[:, None, :] * np.arange(-nh, nh + 1)[None, :, None]
    p = np.zeros(pos.shape[:2], dtype=np.float32)
    p[ch.active] = ct(pos[ch.active])
    physical = p[(~ch.select) & ch.active]
    template = (
        physical[:, reach : reach + 2 * extent + 1].mean(0)
        if reference is None
        else reference
    )
    w = np.exp(-0.5 * ((np.arange(-extent, extent + 1) - 1) / 4) ** 2)
    w /= w.sum()
    t = template - np.dot(w, template)
    t /= np.sqrt(max(1.0e-6, np.dot(t * t, w)))
    scores = []
    for j in range(2 * reach + 1):
        v = p[:, j : j + len(w)]
        u = v @ w
        h = (v @ (w * t)) / np.sqrt(300.0 + np.maximum(0, (v * v) @ w - u * u))
        scores.append(h)
    corr = ch.smooth(np.stack(scores, -1), sigma)
    d = np.arange(-reach, reach + 1)
    corr -= pen * d * d
    best = corr.argmax(1)
    x = best.clip(1, len(d) - 2)
    i = np.arange(ch.n)
    l, c, r = [corr[i, x + k] for k in (-1, 0, 1)]
    shift = (
        best
        - reach
        + np.where(x == best, 0.5 * (r - l) / np.maximum(0.002, 2 * c - l - r), 0.0)
    )
    confidence = np.maximum(0.02, corr[i, best])
    if print_scores:
        print(
            "template",
            template.round().astype(int),
            "shift",
            np.percentile(shift[ch.select], [10, 50, 90]),
            "reliability",
            confidence[ch.select].mean(),
        )
    D = ch.Du
    rhs = (
        (shift * confidence)[:, None] - bend * ((ch.H @ q) * n).sum(1, keepdims=True)
    )[ch.select]
    A = lam * (D.T @ D) + bend * ch.Hu + sparse.diags(confidence[ch.select] + 0.01)
    h = sparse.linalg.spsolve(A, rhs)
    q[ch.select] += gain * h[:, None] * n[ch.select]
    confidence[np.ptp(p, axis=1) < 8] = 0
    return confidence, template
