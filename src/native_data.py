"""Native RGB patches. No re-encoding, interpolation or external labels."""
import csv
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "native"
CACHE = ROOT / ".native_cache"
ARCHIVE = ROOT.parent / "AIGC Detection Dataset 2026.zip"
csv.field_size_limit(20_000_000)


def read_csv(stream):
    return list(csv.DictReader(stream))


def decode(rle, h, w):
    runs = np.fromstring(rle, sep=" ", dtype=np.int64).reshape(-1, 2)
    start = runs[:, 0] - 1
    stop = start + runs[:, 1]
    if (np.any(start < 0) or np.any(stop > h*w) or np.any(stop <= start)
            or np.any(start[1:] < stop[:-1])):
        raise ValueError("Invalid RLE")
    flags = np.zeros(h*w+1, dtype=np.uint8)
    np.bitwise_xor.at(flags, start, 1)
    np.bitwise_xor.at(flags, stop, 1)
    return np.bitwise_xor.accumulate(flags, dtype=np.uint8)[:-1].reshape(w, h).T


def encode(mask):
    pix = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    changes = np.flatnonzero(np.diff(np.pad(pix, (1, 1))))
    changes[1::2] -= changes[::2]
    changes[::2] += 1
    return " ".join(map(str, changes.tolist()))


def split_ids(name, seed=42):
    if name not in ("train", "val"):
        raise ValueError("Only train and val splits are used")
    with open(ROOT / "data_split" / (name + "_split.csv"), encoding="utf-8-sig") as f:
        rows = read_csv(f)
    assert all(r["split"] == name for r in rows)
    return np.random.default_rng(seed).permutation([r["ID"] for r in rows]).tolist()


class Archive:
    def __init__(self, public=False):
        self.z = zipfile.ZipFile(ARCHIVE)
        group = "test" if public else "train"
        files = [n for n in self.z.namelist() if not n.startswith("__MACOSX/")]
        self.names = {Path(n).stem: n for n in files if f"/{group}/images/" in n and n.endswith(".webp")}
        csv_name, = [n for n in files if Path(n).name == group + ".csv"]
        with io.TextIOWrapper(self.z.open(csv_name), encoding="utf-8-sig") as f:
            self.rows = {r["ID"]: r for r in read_csv(f)}
        assert set(self.rows) == set(self.names)
        self.public = public

    def load(self, key):
        r = self.rows[key]
        h, w = int(r["height"]), int(r["width"])
        with Image.open(io.BytesIO(self.z.read(self.names[key]))) as im:
            assert im.size == (w, h)
            rgb = np.asarray(im.convert("RGB"))
        mask = None if self.public else decode(r["annotation"], h, w)
        return rgb, mask


def extract(archive, key):
    path = CACHE / (key + ".npy")
    if path.exists():
        return
    rgb, mask = archive.load(key)
    h, w = mask.shape
    rng = np.random.default_rng(int(key) + 427)
    size = 320
    if min(h, w) < size:
        pad = [(0, max(0, size-h)), (0, max(0, size-w))]
        rgb = np.pad(rgb, pad+[(0, 0)], mode="reflect")
        mask = np.pad(mask, pad, mode="reflect")
        h, w = mask.shape
    edge = (mask[1:, 1:] != mask[:-1, 1:]) | (mask[1:, 1:] != mask[1:, :-1])
    by, bx = np.where(edge)
    py, px = np.where(mask[::4, ::4])
    patches = np.empty((3, size, size, 4), dtype=np.uint8)
    for i in range(3):
        if i == 0 and len(py):
            j = rng.integers(len(py))
            center = np.array([py[j], px[j]]) * 4
        elif i == 1 and len(by):
            j = rng.integers(len(by))
            center = np.array([by[j], bx[j]]) + 1
        else:
            center = None
        limit = np.array([h-size, w-size])
        offset = rng.integers(limit+1) if center is None else center - rng.integers(48, size-48, 2)
        y, x = np.clip(offset, 0, limit) // 8 * 8
        patches[i, :, :, :3] = rgb[y:y+size, x:x+size]
        patches[i, :, :, 3] = mask[y:y+size, x:x+size]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, patches)
    tmp.replace(path)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    archive = Archive()
    keys = split_ids("train")
    assert not set(keys).intersection(split_ids("val"))
    t = time.perf_counter()
    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(lambda key: extract(archive, key), keys), 1):
            if i % 250 == 0 or i == 10:
                print(i, round(time.perf_counter()-t, 1), flush=True)

