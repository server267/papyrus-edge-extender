"""Bound the working area of the phase solver on centimetre-scale runs."""

import numpy as np
from scipy import ndimage as ndi
from .phase import Chart, fit, better, fill, reliability


def grow(scan, p, known, target, step, threshold=0.2):
    s = target & ~known & ndi.binary_propagation(known, mask=known | target)
    if not s.any():
        raise ValueError("Need a connected target and approved collar.")
    q = p.astype(float)
    ready = known.copy()
    d = ndi.distance_transform_edt(~(known & ndi.binary_dilation(s)))
    dist = d[s].max()
    conf = known.astype("f")
    template = None
    hist = []
    for end in np.linspace(0, dist, int(np.ceil(dist / 14)) + 1)[1:]:
        # Refit the last 2 strips, freezing everything further behind. A thin
        # ring of frozen coordinates supplies position and orientation, never
        # the template: that stays fixed to the real, original approved margin.
        m = s & (d <= end) & (d > end - 28)
        added = m & ~ready
        if not added.any():
            continue
        pin = ndi.binary_dilation(m, iterations=6) & ready & ~m
        if m.sum() > 40000 or not pin.any():
            raise ValueError("Use a smaller --span for rolling phase.")
        roi = ndi.find_objects((m | pin).astype("u1"))[0]
        ch = Chart(q[roi], pin[roi], m[roi], step)
        xyz = fill(ch, q[roi], ready[roi])
        for _ in range(4):
            fit(
                ch,
                xyz,
                scan,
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
        for _ in range(2 if end < dist else 4):
            peak, template = better(ch, xyz, scan, reference=template)
        q[roi][ch.mask] = xyz
        r = reliability(ch, xyz, peak)
        conf[m] = r[ch.select]
        hist.append(
            [
                round(float(end), 2),
                int(added.sum()),
                round(float(conf[added].mean()), 3),
            ]
        )
        ready |= m
    v = known | (s & (conf >= threshold) & (q >= 0).all(-1) & np.isfinite(q).all(-1))
    v &= ndi.binary_propagation(known, mask=v)
    conf[~v] = 0
    return (
        q,
        v,
        conf,
        dict(strips=hist, normal_sign=1 if template[4] > template[-5] else -1),
    )
