"""One trusted straight edge. Compare two paths, return only a connected prefix."""

import numpy as np
from .hybrid import joint
from .stop import risk, cut


def guarded(widen, ct, m7, points, valid, pitch, steps, rot, span, limit, full):
    if abs(pitch - 20) > 0.01:
        raise ValueError(
            "The guarded mode needs a 20-voxel chart. Use --ct-only for other grids."
        )
    p = np.rot90(points, rot)
    k = np.rot90(valid, rot)
    lo, hi = span or (0, k.shape[1])
    if rot in (2, 3):
        lo, hi = k.shape[1] - hi, k.shape[1] - lo
    if hi - lo > 160 or steps > 200 or (hi - lo) * steps > 16000:
        raise ValueError(
            "Choose a shorter --span or fewer --steps (160 columns, 200 rows, 16000 new nodes maximum)."
        )
    last = np.where(k[:, lo:hi], np.arange(len(k))[:, None], -1).max(0)
    end = int(last.max()) + 1
    if end < 6 or not k[end - 6 : end, lo:hi].all():
        raise ValueError(
            "Choose a --span with six complete rows ending at the same edge, or use --ct-only."
        )
    seed = p[end - 6 : end, lo:hi]
    old, v, *_ = widen(ct, seed, np.ones(seed.shape[:2], bool), pitch, steps, 0, 0.20)
    old[~v] = -1
    q = joint(ct, m7, seed, steps)
    if not np.isfinite(q).all() or not (q > 0).all():
        raise ValueError("Invalid projection. Use a smaller region.")
    r = risk(q, old, 6)
    if not full:
        q = cut(q, r, limit)
    extra = max(0, end + steps - len(k))
    target = np.s_[end : end + steps, lo:hi]
    out = np.pad(p, ((0, extra), (0, 0), (0, 0)), constant_values=-1.0)
    known = np.pad(k, ((0, extra), (0, 0)))
    assert not known[target].any()
    out[target] = q[6:]
    ok = (out > 0).all(-1)
    conf = known.astype("f")
    conf[target] = np.where(ok[target], 1 / (1 + r / 5), 0)
    abstain = np.zeros_like(ok)
    abstain[target] = ~ok[target]
    review = np.zeros_like(ok)
    review[target] = ok[target] & (cut(q, r, limit)[6:, :, 0] <= 0)
    info = dict(
        mode="joint-full" if full else "joint-stopped",
        risk_limit=limit,
        pitch_vox=float(pitch),
        substeps=4,
        proposed=int(r.size),
        origin_rc=[extra if rot == 2 else 0, extra if rot == 1 else 0],
        review_nodes=int(review.sum()),
        abstained=int(abstain.sum()),
        _review=np.rot90(review, -rot),
        _abstained=np.rot90(abstain, -rot),
    )
    return *(np.rot90(a, -rot) for a in (out, ok, conf, known)), info
