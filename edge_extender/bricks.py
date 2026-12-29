"""Trilinear XYZ sampling from sparse uint8 ZYX chunks in CT or m7."""

from pathlib import Path
import numpy as np
from numba import njit
import numba
from collections import OrderedDict
import hashlib, os


@njit(cache=True)
def need(p, b):
    keys = set()
    for x, y, z in p:
        i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
        for a in range(k // b, (k + 1) // b + 1):
            for c in range(j // b, (j + 1) // b + 1):
                for d in range(i // b, (i + 1) // b + 1):
                    keys.add((a, c, d))
    return keys


@njit(cache=True)
def interp(p, buf, index, b, lo):
    out = np.empty(len(p), np.float32)
    for l in range(len(p)):
        x, y, z = p[l]
        i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
        u, v, w = x - i, y - j, z - k
        a, c, d = k // b, j // b, i // b
        h, r, t = k % b, j % b, i % b
        if max(h, r, t) < b - 1:
            block = buf[index[a - lo[0], c - lo[1], d - lo[2]]]
            out[l] = (1 - w) * (
                (1 - v) * ((1 - u) * block[h, r, t] + u * block[h, r, t + 1])
                + v * ((1 - u) * block[h, r + 1, t] + u * block[h, r + 1, t + 1])
            ) + w * (
                (1 - v) * ((1 - u) * block[h + 1, r, t] + u * block[h + 1, r, t + 1])
                + v
                * ((1 - u) * block[h + 1, r + 1, t] + u * block[h + 1, r + 1, t + 1])
            )
        else:
            val = 0.0
            for dz in range(2):
                for dy in range(2):
                    for dx in range(2):
                        a, c, d = (k + dz) // b, (j + dy) // b, (i + dx) // b
                        val += (
                            buf[index[a - lo[0], c - lo[1], d - lo[2]]][
                                (k + dz) % b, (j + dy) % b, (i + dx) % b
                            ]
                            * (u if dx else 1 - u)
                            * (v if dy else 1 - v)
                            * (w if dz else 1 - w)
                        )
            out[l] = val
    return out


class Volume:
    def __init__(self, url=None, folder=None, strict=True, limit_mb=1000):
        self.ct = None
        self.partner = None
        self.b = 128
        if url:
            from . import zarr_http

            url = url.rstrip("/")
            if url.endswith(".zarr"):
                url += "/0"
            self.ct = zarr_http.Array(url)
            self.b = self.ct.b
            folder = (
                Path(folder or Path(__file__).resolve().parent.parent / "cache")
                / hashlib.sha256(url.encode()).hexdigest()[:16]
            )
            Path(folder).mkdir(parents=True, exist_ok=True)
        self.root = Path(folder or Path(__file__).resolve().parent.parent / "cache")
        # Offline directories may also be reused from remote compressed scans.
        layout = self.root / ".chunk-edge"
        if url:
            layout.write_text(str(self.b))
        elif layout.exists():
            self.b = int(layout.read_text())
        if self.b < 1 or self.b > 512:
            raise ValueError("Unsupported CT chunk edge")
        self.empty = np.zeros((self.b,) * 3, "u1")
        self.strict = strict
        self.lru = OrderedDict()
        self.missing = set()
        self.seen = set()
        self.limit = limit_mb * 1000000
        self.last = None

    def close(self):
        if self.ct:
            self.ct.pool.shutdown()
            self.ct.s.close()

    def read(self, k):
        f = self.root / ".".join(map(str, k))
        if f.is_file():
            if f.stat().st_size != self.b**3:
                raise ValueError(f"Bad CT block length at {f}")
            return np.memmap(f, mode="r", dtype="u1", shape=(self.b,) * 3)
        if self.ct:
            if any(v < 0 or v * self.b >= n for v, n in zip(k, self.ct.shape)):
                return None
            b = self.ct.brick(k)
            if b is not None:
                tmp = f.with_name(f.name + f".{os.getpid()}.part")
                b.tofile(tmp)
                tmp.replace(f)
                return np.memmap(f, mode="r", dtype="u1", shape=b.shape)
        return None

    def __call__(self, xyz):
        xyz = np.asarray(xyz)
        p = np.ascontiguousarray(xyz.reshape(-1, 3), np.float32)
        if not len(p):
            return np.empty(xyz.shape[:-1], "f")
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite coordinate")
        keys = need(p, self.b)
        self.seen.update(keys)
        missing = [k for k in keys if k not in self.lru]
        if (
            self.ct
            and self.ct.bytes
            + (self.partner.ct.bytes if self.partner else 0)
            + sum(not (self.root / ".".join(map(str, k))).exists() for k in missing)
            * self.b**3
            > self.limit
        ):
            raise RuntimeError(
                "Download limit. Re-run from cache with a larger --max-mb, or use a shorter strip."
            )
        loads = (
            map(self.read, missing)
            if self.ct is None
            else self.ct.pool.map(self.read, missing)
        )
        for k, br in zip(missing, loads):
            if br is None:
                self.missing.add(k)
                if self.strict:
                    raise FileNotFoundError(f"Missing CT brick {k} in {self.root}")
            else:
                self.lru[k] = br
        # Keep a bounded working set of read-only memmaps.
        for k in keys:
            if k in self.lru:
                self.lru.move_to_end(k)
        while len(self.lru) > max(len(keys), 128000000 // self.b**3):
            self.lru.popitem(last=False)
        grid = np.array(list(keys))
        lo = grid.min(0)
        size = grid.max(0) + 1 - lo
        if size.prod() > 30000000:
            raise ValueError("Check XYZ coordinates")
        if self.last is None or self.last[0] != keys or missing:
            index = np.zeros(tuple(size), "i")
            buf = numba.typed.List()
            self.empty.flags.writeable = False
            buf.append(self.empty)
            for k in keys:
                if k in self.lru:
                    index[tuple(k - lo)] = len(buf)
                    buf.append(np.asarray(self.lru[k]))
            self.last = (keys, buf, index)
        _, buf, index = self.last
        return interp(p, buf, index, self.b, lo).reshape(xyz.shape[:-1])
