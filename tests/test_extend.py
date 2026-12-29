"""Small offline checks for the CLI's geometry, file format and stopping rule."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from edge_extender import sections
from edge_extender.bricks import Volume
from edge_extender.guarded import guarded
from edge_extender.mesh import read, write
from edge_extender.stop import DEFAULT, cut, risk
from edge_extender.thin import thin
from edge_extender.trim import cells, red_cut, render, trim, save_view
from edge_extender.widen import widen


def grid(h=6, w=8):
    y, x = np.indices((h, w), dtype="f")
    return np.stack((100 + 20 * x, 100 + 20 * y, 80 + x * 0), axis=-1)


def ct(p):
    z = p[..., 2] - 80
    return (
        35 + 145 * np.exp(-0.15 * z**2) + 60 * np.exp(-0.5 * (z + 5) ** 2)
    ).astype("f")


def m7(p):
    return (255 * np.exp(-0.5 * (p[..., 2] - 80) ** 2)).astype("f")


class ExtendTests(unittest.TestCase):
    def test_local_inputs_are_private(self):
        p = grid()
        valid = np.ones(p.shape[:2], bool)
        url = "https://example.org/ct.zarr/0"
        with TemporaryDirectory() as d:
            info = dict(mesh=str(Path(d)/"mesh.tifxyz"), scan=url, m7="data/blocks/")
            write(d, p, valid, 20, valid.astype("f"), valid, 9.362, info)
            saved = json.loads((Path(d)/"run.json").read_text())
            self.assertEqual(saved["mesh"], "mesh.tifxyz")
            self.assertEqual(saved["scan"], url)
            self.assertEqual(saved["m7"], "blocks")

    def test_xy_slices(self):
        p = grid()
        p[..., 2] += np.arange(p.shape[1]) * 2
        known = np.ones(p.shape[:2], bool)
        known[3:] = False
        seed, draft = sections.segments(p, 85, known)
        self.assertEqual((len(seed), len(draft)), (4, 6))
        np.testing.assert_allclose(np.concatenate([seed, draft])[..., 0], 150)
        with self.assertRaisesRegex(ValueError, "No visible CT"):
            sections.render(ct, p, known, 85)
        view = sections.render(lambda points: ct(points - [0, 0, 5]), p, known, 85)
        self.assertEqual(view.mode, "RGB")
        p[3, 2] = -1
        self.assertEqual(len(sections.segments(p, 85, known)[1]), 2)
        with self.assertRaises(ValueError):
            sections.render(ct, p, known, 200)

    def test_thin_keeps_native_coordinates(self):
        p = grid(16,16) / 5
        ok = np.ones(p.shape[:2], bool)
        ok[4, 6] = False
        q, kept = thin(p, ok, 4)
        self.assertEqual(kept.sum(), 15)
        self.assertFalse(kept[1,1])
        np.testing.assert_array_equal(q[kept], p[::5, ::5][kept])
        with self.assertRaises(ValueError):
            thin(p, ok, 20)

    def test_public_seed_round_trip(self):
        p, valid, pitch = read(ROOT / "seed.tifxyz")
        self.assertEqual(p.shape, (6, 25, 3))
        self.assertTrue(valid.all())
        with TemporaryDirectory() as d:
            meta = write(d, p, valid, pitch, valid.astype("f"), valid, 9.362, {})
            q, mask, scale = read(d)
            np.testing.assert_array_equal(q, p)
            np.testing.assert_array_equal(mask, valid)
            self.assertAlmostEqual(scale, pitch)
            self.assertEqual(meta["added"], 0)
            np.testing.assert_array_equal(
                tifffile.imread(Path(d) / "confidence.tif"), valid
            )
            with Image.open(Path(d) / "approved.png") as im:
                np.testing.assert_array_equal(np.asarray(im) > 0, valid)

    def test_xyz_across_chunk_boundary(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder / ".chunk-edge").write_text("4")
            z, y, x = np.indices((4, 4, 8))
            a = (x + 10 * y + 40 * z).astype("u1")
            for i, block in enumerate(np.split(a, 2, axis=2)):
                block.tofile(folder / f"0.0.{i}")
            v = Volume(folder=folder)
            try:
                self.assertAlmostEqual(float(v(np.array([[3.5, 1.5, 1.25]]))[0]), 68.5)
            finally:
                v.close()

    def test_stop_never_restarts(self):
        q = grid(11, 6)
        other = q.copy()
        other[8, :, 2] += 18
        r = risk(q, other, 6)
        self.assertTrue((r[1:] >= r[:-1]).all())
        short = cut(q, r, DEFAULT)
        np.testing.assert_array_equal(short[:6], q[:6])
        self.assertTrue((short[8:] == -1).all())
        self.assertTrue((short[6] > 0).all())

    def test_four_edges_and_span(self):
        for rot in range(4):
            with self.subTest(rotation=rot):
                p = np.rot90(grid(), -rot)
                valid = np.ones(p.shape[:2], bool)
                q, ok, conf, known, info = guarded(
                    widen, ct, m7, p, valid, 20, 2, rot, (1, 6), DEFAULT, False
                )
                i, j = info["origin_rc"]
                np.testing.assert_array_equal(q[i : i + len(p), j : j + p.shape[1]], p)
                self.assertTrue((conf[known] == 1).all())
                self.assertTrue((conf[~ok] == 0).all())
                added = ok & ~known
                self.assertEqual(added.sum(), 10)
                np.testing.assert_allclose(q[added, 2], 80, atol=0.1)
                edge = added if rot % 2 == 0 else added.T
                np.testing.assert_array_equal(
                    edge.any(0), [False] + [True] * 5 + [False] * 2
                )

    def test_cut_all_directions(self):
        for direction, rot in (("down", 0), ("left", 1), ("up", 2), ("right", 3)):
            with self.subTest(direction=direction):
                added = np.zeros((8, 6), bool)
                added[3:] = True
                hit = np.zeros_like(added)
                hit[4, 1:4] = True
                hit[0, 0] = True  # a stroke on the seed has no effect
                expected = np.zeros_like(added)
                expected[4:, 1:4] = True
                turn = lambda a: np.rot90(a, -rot)
                ink = cells(turn(hit), 10)
                source = np.zeros((*ink.shape, 3), "u1")
                marked = source.copy()
                marked[ink] = (255, 0, 0)
                cut_mask = red_cut(source, marked, turn(added), direction, 10)
                np.testing.assert_array_equal(cut_mask, turn(expected))
                for bad in (source, marked[1:]):
                    with self.assertRaises(ValueError):
                        red_cut(source, bad, turn(added), direction, 10)

    def test_edit_preserves_seed_and_geometry(self):
        p = grid(10, 8)
        valid = np.ones(p.shape[:2], bool)
        known = valid.copy()
        known[6:] = False
        flags = ~known
        rgb = render(ct, p[3:], known[3:], flags[3:], 10)
        with TemporaryDirectory() as d:
            folder, out = Path(d) / "full", Path(d) / "trimmed"
            meta = dict(um=9.362, mode="joint-full", direction="down", preview_scale=10)
            write(folder, p, valid, 20, valid.astype("f"), known, meta["um"], meta)
            save_view(folder / "preview.png", rgb)
            Image.fromarray(flags.astype("u1") * 255).save(folder / "review.png")
            marked = Path(d) / "marked.png"
            rgb[50, :] = (255, 0, 0)
            Image.fromarray(rgb).save(marked)
            # A legacy draft may still contain a local path.
            meta["scan"] = str(folder / "bricks")
            (folder / "run.json").write_text(json.dumps(meta))
            info = trim(folder, marked, out)
            self.assertEqual(json.loads((out/"run.json").read_text())["scan"], "bricks")
            q, mask, _ = read(out)
            self.assertEqual(info["removed"], 16)
            np.testing.assert_array_equal(q[:8], p[:8])
            self.assertFalse(mask[8:].any())
            np.testing.assert_array_equal(read(folder)[0], p)
            with self.assertRaises(ValueError):
                trim(folder, marked, out)

    def test_incomplete_collar_rejected(self):
        p = grid()
        valid = np.ones(p.shape[:2], bool)
        valid[1, 3] = False
        with self.assertRaisesRegex(ValueError, "six complete rows"):
            guarded(widen, ct, m7, p, valid, 20, 2, 0, None, DEFAULT, False)


if __name__ == "__main__":
    unittest.main()
