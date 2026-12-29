"""Trim a full draft using a red stroke on a copy of preview.png. No refit."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
from scipy import ndimage as ndi
import tifffile

from .mesh import read, write

ROT = {"down": 0, "left": 1, "up": 2, "right": 3}


def window(added, direction):
    """Cover only the extension and the last three rows of the seed."""
    y, x = np.where(added)
    i, j, h, w = y.min(), x.min(), y.max() + 1, x.max() + 1
    i -= 3 * (direction == "down")
    j -= 3 * (direction == "right")
    h += 3 * (direction == "up")
    w += 3 * (direction == "left")
    return np.s_[i:h, j:w]


def cells(nodes, scale):
    # Every block is centered on its control. Outside half-cells have no CT.
    pad = scale // 2
    return nodes.repeat(scale, 0).repeat(scale, 1)[pad:-pad, pad:-pad]


def render(cache, q, known, review, scale):
    """Sample an aligned, local-contrast fibre view from CT."""
    h, w = known.shape
    dy, dx = np.gradient(ndi.gaussian_filter(q, (0.8, 0.8, 0)), axis=(0, 1))
    n = np.cross(dy, dx)
    tex = np.empty(((h - 1) * scale, (w - 1) * scale), dtype="f")
    for start in range(0, len(tex), 48):
        part = tex[start : start + 48]
        r, c = np.indices(part.shape, dtype="f")
        ij = ((r + start + 0.5) / scale, (c + 0.5) / scale)

        def sample(grid):
            return np.stack(
                [
                    ndi.map_coordinates(g, ij, order=1, mode="nearest")
                    for g in grid.transpose(2, 0, 1)
                ],
                axis=2,
            )

        xyz, normal = sample(q), sample(n)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
        intensities = np.stack([cache(xyz + d * normal) for d in range(-3, 4)])
        part[:] = np.sort(intensities, axis=0)[-3:].mean(0)

    detail = tex - ndi.gaussian_filter(tex, max(1, scale * 0.3))
    gray = np.clip(128 + detail * 3.2, 5, 245)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for nodes, tint in [(known, (24, 210, 228)), (review, (255, 171, 44))]:
        pixels = cells(nodes, scale)
        rgb[pixels] = rgb[pixels] * 0.64 + np.array(tint) * 0.36
    rgb[tex == 0] = 0
    return rgb.astype("u1")


def save_view(path, rgb):
    meta = PngImagePlugin.PngInfo()
    meta.add_text(
        "Description",
        "Vesuvius Challenge CT data, CC BY-NC 4.0. "
        "Cropped surface projection with local contrast and review overlay.",
    )
    Image.fromarray(rgb).save(path, pnginfo=meta)


def preview(scan, xyz, valid, known, review, info):
    from .bricks import Volume
    from requests import RequestException

    box = window(valid & ~known, info["direction"])
    scale = 2 * min(10, 800 // max(known[box].shape))
    info["preview_scale"] = scale
    info["preview_missing_chunks"] = 0
    try:
        return render(scan, xyz[box], known[box], review[box], scale)
    except (FileNotFoundError, RuntimeError, RequestException) as exc:
        # A missing preview block must not cost the user the completed draft.
        if isinstance(exc, RuntimeError) and "Download limit" not in str(exc):
            raise
        cache = Volume(folder=scan.root, strict=False)
        try:
            rgb = render(cache, xyz[box], known[box], review[box], scale)
            info["preview_missing_chunks"] = len(cache.missing)
            return rgb
        finally:
            cache.close()


def red_cut(source, marked, added, direction, scale):
    """Remove a touched node and everything farther out along its growth ray."""
    h, w = added.shape
    if marked.shape != source.shape or marked.shape != (
        (h - 1) * scale,
        (w - 1) * scale,
        3,
    ):
        raise ValueError("Use the original preview size and orientation.")
    r, g, b = marked.transpose(2, 0, 1)
    red = (r > 220) & (g < 55) & (b < 55)
    if np.mean((~red) & (source != marked).any(-1)) > 0.05:
        raise ValueError("Use the matching preview and save a PNG without resizing.")
    hit = np.pad(red, scale // 2).reshape(h, scale, w, scale).any((1, 3)) & added
    if not hit.any():
        raise ValueError(
            "Draw a solid red line on the new area to mark the first points to drop."
        )
    rot = ROT[direction]
    return np.rot90(np.logical_or.accumulate(np.rot90(hit, rot), axis=0), -rot) & added


def trim(folder, marked, out):
    if out.exists():
        raise ValueError("Choose a new output directory.")
    info = json.loads((folder / "run.json").read_text())
    if info["mode"] != "joint-full" or "preview_scale" not in info:
        raise ValueError("Use an untrimmed full draft with preview.png.")
    xyz, valid, pitch = read(folder)
    conf = tifffile.imread(folder / "confidence.tif")
    known = np.asarray(Image.open(folder / "approved.png")) > 0
    review = np.asarray(Image.open(folder / "review.png")) > 0
    box = window(valid & ~known, info["direction"])
    source = np.asarray(Image.open(folder / "preview.png").convert("RGB"))
    marked = np.asarray(Image.open(marked).convert("RGB"))
    scale = info["preview_scale"]
    removed = np.zeros_like(known)
    removed[box] = red_cut(
        source, marked, (valid & ~known)[box], info["direction"], scale
    )
    valid &= ~removed
    review &= valid
    info.update(
        mode="manual-trim",
        removed=int(removed.sum()),
        review_nodes=int(review.sum()),
        abstained=int(removed.sum()),
    )
    write(out, xyz, valid, pitch, conf, known, info["um"], info)
    for name, mask in (("review", review), ("abstained", removed)):
        Image.fromarray(mask.astype("u1") * 255).save(out / (name + ".png"))
    after = source.copy()
    after[cells(removed[box], scale)] = 0
    save_view(out / "preview.png", after)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument(
        "marked", type=Path, help="copy of preview.png marked in solid red"
    )
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        info = trim(args.draft, args.marked, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        f"Removed {info['removed']} points. Kept {info['added']} new points "
        f"covering {info['added_cm2']:.4f} cm²."
    )
