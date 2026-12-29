"""Common, ink-independent tifxyz input/output. Coordinates XYZ in L0 voxels."""

import io, json
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile


def read(path):
    if str(path).startswith(("https://", "http://")):
        import requests

        def get(f):
            with requests.Session() as session:
                session.trust_env = False
                r = session.get(str(path).rstrip("/") + "/" + f, timeout=30)
                r.raise_for_status()
                return r.content

    else:

        def get(f):
            return (Path(path) / f).read_bytes()

    meta = json.loads(get("meta.json"))

    def load(f):
        raw = get(f)
        try:
            return tifffile.imread(io.BytesIO(raw))
        except (ValueError, KeyError):
            return np.array(Image.open(io.BytesIO(raw)))

    p = np.stack([load(x + ".tif") for x in "xyz"], -1).astype("f")
    valid = np.isfinite(p).all(-1) & (p > 0).all(-1)
    p[~valid] = -1
    scale = np.array(meta["scale"]).reshape(-1)
    if np.ptp(scale) > 1e-5 or scale[0] <= 0:
        raise ValueError("Expected isotropic chart")
    return p, valid, 1.0 / scale[0]


def area(p, k):
    good = k[:-1, :-1] & k[1:, :-1] & k[:-1, 1:] & k[1:, 1:]
    a, b, c, d = [x[good] for x in (p[:-1, :-1], p[1:, :-1], p[:-1, 1:], p[1:, 1:])]
    return float(
        (
            np.linalg.norm(np.cross(b - a, c - a), axis=1).sum(dtype="d")
            + np.linalg.norm(np.cross(b - d, c - d), axis=1).sum(dtype="d")
        )
        / 2
    )


def write(folder, p, valid, pitch, confidence, known, um, details):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    p = np.where(valid[..., None], p, -1.0).astype("f")
    assert np.isfinite(p).all() and (p[valid] >= 0).all()
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(folder / (axis + ".tif"), p[..., i], metadata=None)
    tifffile.imwrite(
        folder / "confidence.tif",
        np.where(valid, confidence, 0).astype("f"),
        metadata=None,
    )
    Image.fromarray((known * 255).astype("u1")).save(folder / "approved.png")
    q = p[valid]
    a = area(p, valid)
    meta = dict(
        format="tifxyz",
        type="seg",
        name=folder.name,
        uuid=folder.name,
        scale=[1.0 / float(pitch)] * 2,
        bbox=[q.min(0).tolist(), q.max(0).tolist()],
        area_vx2=a,
        area_cm2=a * (um / 1e4) ** 2,
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    details.update(
        valid=int(valid.sum()),
        known=int(known.sum()),
        added=int((valid & ~known).sum()),
        added_cm2=(a - area(p, known)) * (um / 1e4) ** 2,
    )
    # Apply on trim as well, including drafts made by older releases.
    for key in ("mesh", "scan", "m7"):
        value = details.get(key)
        if value and not str(value).startswith(("http://", "https://")):
            details[key] = Path(value).name
    (folder / "run.json").write_text(json.dumps(details, indent=2) + "\n")
    return details
