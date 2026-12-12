"""Cache packed colour evidence at original resolution; never train on these masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from native_data import Archive, CACHE, split_ids
from jpeg_grid import evidence, valid_colours


def load_grid(split, key):
    path = CACHE / split / (key+".npz")
    with np.load(path) as z:
        h, w = z["shape"]
        x = np.unpackbits(z["x"], count=h*w).reshape(h,w)
        y = None if split == "public" else np.unpackbits(z["y"], count=h*w).reshape(h,w)
    return x, y


def build(split):
    public = split == "public"
    archive = Archive(public)
    keys = list(archive.rows) if public else split_ids("val")
    (CACHE/split).mkdir(exist_ok=True, parents=True)
    valid_colours()

    def cache(key):
        dest = CACHE/split/(key+".npz")
        if dest.exists():
            return
        rgb, mask = archive.load(key)
        x = evidence(rgb)
        data = dict(shape=x.shape, x=np.packbits(x))
        if mask is not None:
            data["y"] = np.packbits(mask)
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **data)
        dest.with_suffix(".tmp").replace(dest)

    t = time.perf_counter()
    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(cache, keys), 1):
            if i % 100 == 0 or i == len(keys):
                print(split, i, round(time.perf_counter()-t,1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["val","public"])
    for s in p.parse_args().splits:
        build(s)

