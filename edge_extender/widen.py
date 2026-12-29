#!/usr/bin/env python3
"""Extend a tifxyz edge on CPU. Review the full draft before accepting it."""

import argparse, sys, re, time, json, math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from .mesh import read, write
from .bricks import Volume


def solve(scan, p, k, s, pitch, threshold, mode):
    if mode == "rolling":
        from .rolling import grow
    else:
        from .phase import grow
    return grow(scan, p, k, s, pitch, threshold)


def edge_band(k, rows):
    # Work in the chart rotated so the specified edge is at the bottom.
    last = np.where(k, np.arange(len(k))[:, None], -1).max(0)
    y = np.arange(len(k) + rows)[:, None]
    return (last >= 0) & (y > last) & (y <= last + rows)


def subdivide(p, k, target, m):
    if m == 1:
        return p, k, target
    # Subdivide quads and chart edges without contributing any invalid vertex.
    H, W = k.shape
    shape = ((H - 1) * m + 1, (W - 1) * m + 1)
    if np.prod(shape) > 5000000:
        raise ValueError("Use a smaller input patch or extension")

    def fine(a):
        return ndi.zoom(
            a.astype("f"), np.array(shape) / k.shape, order=1, prefilter=False
        )

    mask = fine(k) > 0.99999
    pts = np.stack([fine(a) for a in p.transpose(2, 0, 1)], -1)
    pts[~mask] = -1
    return pts, mask, (fine(k | target) > 0.99999) & ~mask


def widen(scan, p, k, pitch, steps, rot, threshold, mode="auto", span=None):
    p, k = np.rot90(p, rot), np.rot90(k, rot)
    if (len(k) + steps) * k.shape[1] > 8000000:
        raise ValueError("Mesh too large. Crop around the selected edge first.")
    target = edge_band(k, steps)
    if span is not None:
        # span in original chart indices, half open, orthogonal to growth.
        a, b = span
        if rot in (2, 3):
            a, b = k.shape[1] - b, k.shape[1] - a
        target[:, :a] = False
        target[:, b:] = False
    if not target.any():
        raise ValueError("No valid edge in requested range")
    extra = max(0, int(np.where(target)[0].max()) + 1 - len(k))
    target = target[: len(k) + extra]
    pad = np.pad(p, ((0, extra), (0, 0), (0, 0)), constant_values=-1.0)
    known = np.pad(k, ((0, extra), (0, 0)))
    sub = max(1, int(round(pitch / 5)))
    if sub > 16:
        raise ValueError("Expected step <= 80 L0 voxels")
    # Preserve the full chart for short fine-grid runs. Limit remote CT
    # access and memory on coarser/larger surfaces to an approved collar.
    if sub == 1 and k.sum() <= 18000 and target.size < 150000:
        collar = known
    else:
        collar = ndi.binary_dilation(target, iterations=6) & known
    y, x = np.where(collar | target)
    roi = (
        np.s_[:, :]
        if collar is known
        else np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    )
    patch = pad[roi].copy()
    patch[~collar[roi]] = -1
    f, v, s = subdivide(patch, collar[roi], target[roi], sub)
    if not s.any() or not v.any():
        raise ValueError("Edge has no connected mesh")
    if mode == "auto":
        mode = "phase" if s.sum() <= 16000 and (s | v).sum() <= 60000 else "rolling"
    if s.size > 2000000 or s.shape[1] > 4096:
        raise ValueError("Narrow the extension using --span or --steps")
    q, valid, conf, diag = solve(scan, f, v, s, pitch / sub, threshold, mode)
    from .safety import screen

    safe, coarse_conf = screen(q, valid, v, conf, pitch, sub)
    new = safe & target[roi]
    diag["coarse_vetoes"] = int(np.sum(valid[::sub, ::sub] & ~safe))
    # Require a connected path to an approved node at both resolutions.
    new &= ndi.binary_propagation(collar[roi], mask=collar[roi] | new)
    diag.update(mode=mode, dense_targets=int(s.sum()))
    pad[roi][new] = q[::sub, ::sub][new]
    added = np.zeros_like(known)
    added[roi] = new
    ok = known | added
    confidence = known.astype("f")
    confidence[roi][new] = coarse_conf[new]
    # In search mode keep a connected sheet for rendering and separately
    # mark all nodes that would be lost under stricter evidence screening.
    review = np.zeros_like(known)
    if threshold < 0.30:
        strict, _ = screen(q, valid & (conf >= 0.30), v, conf, pitch, sub)
        review[roi] = new & ~strict
    diag.update(
        _review=np.rot90(review, -rot),
        review_nodes=int(review.sum()),
        _abstained=np.rot90(target & ~added, -rot),
        abstained=int((target & ~added).sum()),
    )
    diag.update(
        origin_rc=[extra if rot == 2 else 0, extra if rot == 1 else 0],
        substeps=sub,
        proposed=int(target.sum()),
        pitch_vox=float(pitch),
    )
    return *(np.rot90(x, -rot) for x in (pad, ok, confidence, known)), diag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", help="local directory or HTTP(S) tifxyz root")
    parser.add_argument(
        "scan",
        help="public CT Zarr URL ending in .zarr or .zarr/0, or local z.y.x cache directory",
    )
    parser.add_argument(
        "--direction",
        "-d",
        choices=["up", "down", "left", "right"],
        default="right",
        help="as seen in the input TIFF grid",
    )
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--mm", type=float, help="nominal distance (default 3 mm)")
    length.add_argument(
        "--area-cm2", type=float, help="target additional area before abstention"
    )
    length.add_argument("--steps", type=int, help="number of new coarse cells")
    parser.add_argument(
        "--um",
        type=float,
        help="voxel pitch in micrometres, inferred from scan name if present",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.20,
        help="CT-only evidence threshold, default 0.20",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "phase", "rolling"],
        default="auto",
        help="CT-only fit, auto chooses a moving window for large targets",
    )
    parser.add_argument(
        "--span",
        nargs=2,
        type=int,
        metavar=("START", "STOP"),
        help="zero-based half-open input rows (left/right) or columns (up/down)",
    )
    parser.add_argument("--cache", type=Path, help="deduplicated remote cache parent")
    parser.add_argument(
        "--max-mb",
        type=float,
        default=950,
        help="nominal uncached raw brick limit per run",
    )
    parser.add_argument(
        "--out", "-o", required=True, type=Path, help="new output folder"
    )
    from .stop import DEFAULT

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--m7", help="co-registered m7 Zarr URL or local chunk cache")
    group.add_argument(
        "--ct-only",
        action="store_true",
        help="original CT solver without the agreement stop",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--full", action="store_true", help="full draft with editable preview (default)"
    )
    output.add_argument(
        "--stopped", action="store_true", help="automatically discard flagged points"
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=None,
        help="stop at this risk, or flag it with --full (default 3.5)",
    )
    a = parser.parse_args()
    if not a.ct_only and not a.m7:
        match = re.fullmatch(
            r"(https://[^/]+/(?:[^/]+/)*PHerc[0-9A-Za-z]+)/volumes/(\d{14})-[^/]+\.zarr(?:/0)?/?",
            a.scan,
        )
        if not match:
            parser.error(
                "Supply --m7 with the matching prediction URL or use --ct-only"
            )
        a.m7 = (
            match[1]
            + "/representations/predictions/surfaces/"
            + match[2]
            + "-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
        )
    if a.ct_only and (a.full or a.stopped or a.risk is not None):
        parser.error("--full, --stopped and --risk apply to joint mode")
    # Keep explicit --risk invocations compatible with the earlier CLI.
    if not a.ct_only and not a.stopped and a.risk is None:
        a.full = True
    if a.risk is None:
        a.risk = DEFAULT
    if a.m7 and (a.mode != "auto" or a.min_confidence != 0.2):
        parser.error("--mode and --min-confidence apply to --ct-only")
    if not 0 < a.risk < 100:
        parser.error("Invalid risk threshold")
    if a.out.exists():
        parser.error("Use a new --out path. Overwriting is disabled.")
    m = re.search(r"(\d+\.\d+)um", a.scan)
    um = a.um if a.um else (float(m[1]) if m else None)
    if not um or not math.isfinite(um) or um <= 0:
        parser.error("Specify --um in micrometres")
    if not math.isfinite(a.max_mb) or a.max_mb <= 0:
        parser.error("Choose a positive download budget")
    if any(
        v is not None and (not math.isfinite(v) or v <= 0) for v in (a.mm, a.area_cm2)
    ):
        parser.error("Choose a positive size")
    if not 0 <= a.min_confidence <= 1:
        parser.error("Invalid confidence")
    start = time.perf_counter()
    p, k, step = read(a.mesh)
    if not k.any():
        parser.error("No valid input")
    # np.rot90 sends right to top, left to bottom.
    rot = {"down": 0, "left": 1, "up": 2, "right": 3}[a.direction]
    present = k.any(0 if rot % 2 == 0 else 1)
    if a.span:
        i, j = a.span
        if not (0 <= i < j <= len(present)):
            parser.error("Invalid --span")
        present = present[i:j]
    width = int(np.count_nonzero(present[1:] & present[:-1]))
    if width < 2:
        parser.error("Insufficient edge length")
    rows = a.steps
    if rows is None:
        rows = (
            math.ceil(a.area_cm2 / (width * (step * um / 1e4) ** 2))
            if a.area_cm2 is not None
            else math.ceil((a.mm if a.mm is not None else 3.0) * 1000 / (step * um))
        )
    if rows < 1 or rows > 5000:
        parser.error("Choose an extension of 1–5000 nodes")
    scan = (
        Volume(a.scan, a.cache, limit_mb=a.max_mb)
        if a.scan.startswith(("http://", "https://"))
        else Volume(folder=a.scan)
    )
    m7 = None
    try:
        if a.m7:
            from .guarded import guarded

            m7 = (
                Volume(a.m7, a.cache, limit_mb=a.max_mb)
                if a.m7.startswith(("http://", "https://"))
                else Volume(folder=a.m7)
            )
            if scan.ct and m7.ct:
                if scan.ct.shape != m7.ct.shape:
                    parser.error("CT and m7 shapes differ")
                scan.partner = m7
                m7.partner = scan
            q, valid, conf, known, info = guarded(
                widen, scan, m7, p, k, step, rows, rot, a.span, a.risk, a.full
            )
            info.update(
                m7=a.m7,
                m7_bricks=len(m7.seen),
                m7_bytes=int(m7.ct.bytes) if m7.ct else 0,
            )
        else:
            q, valid, conf, known, info = widen(
                scan, p, k, step, rows, rot, a.min_confidence, a.mode, a.span
            )
        dr, dc = info["origin_rc"]
        assert np.array_equal(q[dr : dr + len(k), dc : dc + k.shape[1]][k], p[k])
        info.update(
            mesh=a.mesh,
            scan=a.scan,
            direction=a.direction,
            span=a.span,
            steps=rows,
            um=um,
            threshold=a.min_confidence,
            elapsed_s=round(time.perf_counter() - start, 3),
            bricks=len(scan.seen),
            bytes_fetched=int(scan.ct.bytes) if scan.ct else 0,
        )
        masks = {name: info.pop("_" + name) for name in ("review", "abstained")}
        if a.full:
            from .trim import preview, save_view

            rgb = preview(scan, q, valid, known, masks["review"], info)
            info["elapsed_s"] = round(time.perf_counter() - start, 3)
            info["bricks"] = len(scan.seen)
            info["bytes_fetched"] = int(scan.ct.bytes) if scan.ct else 0
        write(a.out, q, valid, step, conf, known, um, info)
        if a.full:
            save_view(a.out / "preview.png", rgb)
            print(
                "Full draft. Check the CT across the join and trim before reuse.",
                file=sys.stderr,
            )
            if info["preview_missing_chunks"]:
                print(
                    "Some CT chunks were missing from the preview cache.",
                    file=sys.stderr,
                )
        for name, mask in masks.items():
            Image.fromarray(mask.astype("u1") * 255).save(a.out / (name + ".png"))
        print(json.dumps({k: v for k, v in info.items() if k != "strips"}, indent=2))
        if not info["added"]:
            return 2
    finally:
        if m7 is not None:
            m7.close()
        scan.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
