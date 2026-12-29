"""One-sided growth. Coordinates in XYZ voxels and rows in direction of growth."""

import numpy as np
from scipy import ndimage as ndi


def interpolate(seed, sub):
    return ndi.zoom(
        seed.astype(float),
        [(1 + (d - 1) * sub) / d for d in seed.shape[:2]] + [1],
        order=1,
        prefilter=False,
    )


def shift_estimate(c, penalty):
    d = np.arange(c.shape[1]) - c.shape[1] // 2
    z = c - penalty * d * d
    j = z.argmax(1).clip(1, len(d) - 2)
    i = np.arange(len(j))
    a, b, e = [z[i, j + k] for k in (-1, 0, 1)]
    f = (0.5 * (e - a) / np.maximum(0.0001, 2 * b - a - e)).clip(-0.5, 0.5)
    return d[j] + f, c[i, j]


def profiles(vol, q, n, depth):
    return vol(q[:, None] + n[:, None] * np.arange(-depth, depth + 1)[None, :, None])


def grow_band(ct, m7, seed, steps, pitch=20, sub=4, force=1.0, band=8):
    """Refit a sliding patch after every new band, including a signed m7
    displacement measured *during* extension rather than on the final plate."""
    from .phase import Chart, fit, better, fill
    from scipy import sparse

    seed0 = interpolate(seed, sub)
    h, w = seed0.shape[:2]
    step = pitch / sub
    q = np.pad(seed0, ((0, steps * sub), (0, 0), (0, 0)))
    template = None
    start = h
    for end in range(h + band, h + steps * sub + band, band):
        end = min(end, len(q))
        cut = max(h, start - band)
        begin = cut - 6
        region = q[begin:end]
        known = np.zeros(region.shape[:2], bool)
        known[:6] = True
        ch = Chart(region, known, ~known, step)
        prev = known.copy()
        prev[: start - begin] = True
        xyz = fill(ch, region, prev)
        for t in range(4):
            fit(
                ch,
                xyz,
                ct,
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
            if force and t in (0, 2, 3):
                n = ch.frame(xyz, 1.15)[2]
                prob = profiles(m7, xyz, n, 6) / 255.0
                prob = ndi.gaussian_filter1d(ch.smooth(prob, 0.72), 0.7, axis=1)
                shift, peak = shift_estimate(prob, 0.012)
                weight = force * np.clip((peak - 0.12) * 1.8, 0, 1)
                u = ch.select
                D = ch.Du
                A = 0.66 * (D.T @ D) + 0.15 * ch.Hu + sparse.diags(weight[u] + 0.06)
                dr = sparse.linalg.spsolve(A, (shift * weight)[u])
                xyz[u] += 0.9 * dr[:, None] * n[u]
        for j in range(1 if end < len(q) else 2):
            peak, template = better(
                ch, xyz, ct, reference=template, gain=0.56 if force else 0.82
            )
        region[:] = xyz.reshape(region.shape)
        start = end
    result = q[::sub, ::sub].astype("f")
    result[: len(seed)] = seed
    return result


def joint(ct, m7, seed, steps):
    return grow_band(ct, m7, seed, steps)
