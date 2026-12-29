"""Inspect the draft in neighbouring level-zero CT slices before trimming."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CYAN, GOLD = "#39f1f6", "#ffb62e"


def segments(q, z, known=None):
    """Intersect complete quads with the XY plane. Return trusted and new lines."""
    a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
    heights = [t[..., 2] for t in (a, b, c, d)]
    active = (np.minimum.reduce(heights) < z) & (np.maximum.reduce(heights) >= z)
    for corner in (a, b, c, d):
        active &= (corner > 0).all(-1) & np.isfinite(corner).all(-1)
    tri = np.stack([p[active] for p in (a, b, c, a, d, c)], 1).reshape(-1, 3, 3)
    trusted = np.zeros(len(tri), bool)
    if known is not None:
        trusted = np.stack([p[active] for p in
                            (known[:-1, :-1], known[:-1, 1:], known[1:, 1:],
                             known[:-1, :-1], known[1:, :-1], known[1:, 1:])],
                           1).reshape(-1, 3).all(1)
    other = np.roll(tri, -1, axis=1)
    crossing = (tri[..., 2] < z) != (other[..., 2] < z)
    t = trusted[crossing.any(1)]
    x, y = tri[crossing], other[crossing]
    lines = (x + (y - x) * ((z - x[:, 2]) / (y[:, 2] - x[:, 2]))[:, None])
    lines = lines[:, :2].reshape(-1, 2, 2)
    return lines[t], lines[~t]


def frame(lines, pad=40):
    pts = lines.reshape(-1, 2)
    if not len(pts):
        raise ValueError("No complete mesh cells cross this z. Try a neighbouring slice.")
    center = np.round((pts.max(0) + pts.min(0)) / 2).astype(int)
    size = np.maximum([192, 128], np.ceil(np.ptp(pts, axis=0)).astype(int) + 2 * pad)
    return center - size // 2, size


def section(scan, z, corner, size):
    w, h = size
    if w > 2048 or h > 2048:
        raise ValueError("Section too wide. Select a smaller span or crop the seed.")
    gray = np.empty((h, w), "u1")
    for start in range(0, h, 64):
        y, x = np.mgrid[start:min(h, start+64), :w]
        ct = scan(np.stack([x + corner[0], y + corner[1], x * 0 + z], -1))
        gray[start:start + len(y)] = np.clip((ct.astype("f") - 42) * 1.6, 0, 255)
    return Image.fromarray(gray).convert("RGB")


def overlay(raw, corner, size, layers):
    im = raw.resize(tuple(size), Image.Resampling.BICUBIC)
    pen = ImageDraw.Draw(im)
    scale = np.asarray(size) / raw.size
    for lines, colour, width in layers:
        for edge in lines:
            pts = np.rint((edge - corner + 0.5) * scale - 0.5).astype(int)
            pen.line(pts.ravel().tolist(), fill=colour, width=width)
    pen.line((10, size[1]-10, 10 + round(100 * scale[0]), size[1]-10),
             fill="white", width=3)
    return im


def caption(image, x, y, text, height=18, colour="#f4faff"):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=height)
    except TypeError:  # Pillow 10.0
        font = ImageFont.load_default()
    draw.text((x, y), text, fill=colour, font=font)


def render(scan, q, known, z):
    seed, draft = segments(q, z, known)
    corner, size = frame(draft, pad=64)
    raw = section(scan, z, corner, size)
    if raw.getbbox() is None:
        raise ValueError(f"No visible CT at z = {z}. Check the mask and scan.")
    w, h = (size * min(1000 / size[0], 920 / size[1], 4)).round().astype(int)
    result = Image.new("RGB", (2*w+36, h+102), "#101b26")
    caption(result, 12, 10, f"XY   z = {z}     |     Raw CT")
    caption(result, w+24, 10, "Cyan = seed     Amber = new cells")
    result.paste(overlay(raw, corner, (w, h), []), (12, 42))
    result.paste(overlay(raw, corner, (w, h), [(seed, CYAN, 2), (draft, GOLD, 2)]),
                 (w+24, 42))
    caption(result, 12, h+50, f"Top left (x, y) = {tuple(map(int, corner))}     |     White bar = 100 voxels", 15)
    caption(result, 12, h+73, "Vesuvius Challenge CT   /   CC BY-NC 4.0", 14)
    return result


def main():
    from .bricks import Volume
    from .mesh import read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="extension or manual trim directory")
    parser.add_argument("scan", help="same CT URL or local brick folder as extend")
    parser.add_argument("--z", nargs="+", type=int, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    a = parser.parse_args()
    q, valid, _ = read(a.mesh)
    known = np.asarray(Image.open(a.mesh / "approved.png")) > 0
    if known.shape != valid.shape or not (valid & ~known).any():
        parser.error("Check approved.png and that the mesh contains new points.")
    v = q[valid & ~known, 2]
    print(f"New point z range {v.min():.1f} to {v.max():.1f}")
    scan = (Volume(a.scan, a.cache) if a.scan.startswith(("http://", "https://"))
            else Volume(folder=a.scan))
    try:
        a.out.mkdir(parents=True, exist_ok=True)
        for z in a.z:
            target = a.out / f"xy-{z}.png"
            if target.exists():
                parser.error(f"Choose a new output. {target.name} exists.")
            render(scan, q, known, z).save(target)
            print(target.name)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        scan.close()


if __name__ == "__main__":
    main()
