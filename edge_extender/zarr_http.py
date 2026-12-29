"""Public level-zero Zarr v2 CT access. The caller caches decoded bricks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numcodecs
import numpy as np
import requests
from requests.adapters import HTTPAdapter


class Array:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        self.s.trust_env = False
        self.s.mount("https://", HTTPAdapter(max_retries=2))
        response = self.s.get(self.url + "/.zarray", timeout=30)
        response.raise_for_status()
        info = response.json()
        self.b = b = info["chunks"][0]
        if (
            info["dtype"] != "|u1"
            or info["chunks"] != [b, b, b]
            or info.get("filters")
            or info["order"] != "C"
            or info.get("zarr_format") != 2
        ):
            raise ValueError(
                "Expected unsigned byte Zarr v2, C order with cubic chunks"
            )
        self.shape = tuple(info["shape"])
        self.codec = info["compressor"]
        self.fill = info["fill_value"]
        self.sep = info.get("dimension_separator", ".")
        self.bytes = 0
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(5)

    def brick(self, index):
        response = self.s.get(
            self.url + "/" + self.sep.join(map(str, index)), timeout=40
        )
        if response.status_code == 404 and self.fill == 0:
            return np.zeros((self.b,) * 3, "u1")
        response.raise_for_status()
        payload = response.content
        with self.lock:
            self.bytes += len(payload)
        if self.codec:
            payload = numcodecs.get_codec(self.codec).decode(payload)
        return np.frombuffer(payload, dtype="u1").reshape((self.b,) * 3)
