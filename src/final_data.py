"""Cache high-resolution RGB and RLE labels for fast crop training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import threading
from zipfile import ZipFile

import numpy as np
from PIL import Image

from baseline_data import read_archive, resized_mask, resized_shape
from train_baseline import load_split


_worker = threading.local()


def scaled_shape(height, width, limit):
    if max(height, width) <= limit:
        return height, width
    return resized_shape(height, width, limit)


def image_array(image, limit):
    height, width = scaled_shape(image.height, image.width, limit)
    return np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR))


def put_sample(archive_path, destination, path, row, limit):
    if not hasattr(_worker, "archive"):
        _worker.archive = ZipFile(archive_path)
    with Image.open(io.BytesIO(_worker.archive.read(path))) as image:
        height, width = int(row["height"]), int(row["width"])
        if image.size != (width, height):
            raise ValueError(f'Dimensions differ for {row["ID"]}')
        rgb = image_array(image, limit)
    mask = resized_mask(row["annotation"], height, width, *rgb.shape[:2])
    sample = np.empty((*rgb.shape[:2], 4), dtype=np.uint8)
    sample[..., :3] = rgb
    sample[..., 3] = mask
    partial = destination.with_suffix(".tmp")
    with partial.open("wb") as stream:
        np.save(stream, sample, allow_pickle=False)
    partial.replace(destination)


def prepare(archive, splits, directory, limit, workers):
    labels, images = read_archive(archive)
    manifests = [splits / name for name in ("train_split.csv", "val_split.csv")]
    rows = [row for path in manifests for row in load_split(path)]
    wanted = {row["ID"] for row in rows}
    if len(wanted) != len(rows) or not wanted <= labels.keys():
        raise ValueError("Training and tuning manifests must be disjoint and match the archive")
    stat = archive.stat()
    identity = {
        "archive_bytes": stat.st_size,
        "archive_modified_ns": stat.st_mtime_ns,
        "limit": limit,
        "split_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in manifests},
    }
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory / "source.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise ValueError(f"Cache source differs. Use a new cache directory instead of {directory}")
    if not stamp.exists():
        stamp.write_text(json.dumps(identity, indent=2) + "\n")
    work = [(key, name) for key, name in images if key in wanted and not (directory / f"{key}.npy").exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(work), 64):
            futures = [
                pool.submit(put_sample, archive, directory / f"{key}.npy", name, labels[key], limit)
                for key, name in work[start:start + 64]
            ]
            for future in futures:
                future.result()
            if start % 256 == 0 or start + 64 >= len(work):
                print(f"Prepared {min(start + 64, len(work))}/{len(work)} remaining images", flush=True)
    return identity


def letterbox(rgb, size, mask=None):
    height, width = resized_shape(*rgb.shape[:2], size)
    box = np.zeros((size, size, 3), dtype=np.uint8)
    box[:height, :width] = Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
    if mask is None:
        return box, (height, width)
    target = np.zeros((size, size), dtype=np.uint8)
    valid = np.zeros_like(target)
    target[:height, :width] = Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)
    valid[:height, :width] = 1
    return box, target, valid


class Crops:
    def __init__(self, directory, rows, size):
        self.files = [directory / f'{row["ID"]}.npy' for row in rows]
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = np.load(self.files[index], mmap_mode="r", allow_pickle=False)
        height, width = sample.shape[:2]
        size = self.size
        if random.random() < 0.25:
            rgb, target, valid = letterbox(sample[..., :3], size, sample[..., 3])
        else:
            top = random.randint(0, max(0, height - size))
            left = random.randint(0, max(0, width - size))
            if random.random() < 0.65:
                candidates = np.argwhere(sample[::16, ::16, 3])
                step = 16
                if not len(candidates):
                    candidates = np.argwhere(sample[..., 3])
                    step = 1
                if len(candidates):
                    center_y, center_x = candidates[random.randrange(len(candidates))] * step
                    top = min(max(0, int(center_y) - random.randrange(size)), max(0, height - size))
                    left = min(max(0, int(center_x) - random.randrange(size)), max(0, width - size))
            crop = sample[top:top + size, left:left + size]
            h, w = crop.shape[:2]
            rgb = np.zeros((size, size, 3), dtype=np.uint8)
            target = np.zeros((size, size), dtype=np.uint8)
            valid = np.zeros_like(target)
            rgb[:h, :w] = crop[..., :3]
            target[:h, :w] = crop[..., 3]
            valid[:h, :w] = 1
        if random.random() < 0.5:
            rgb, target, valid = rgb[:, ::-1], target[:, ::-1], valid[:, ::-1]
        return rgb.copy(), target.copy(), valid.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("data_split"))
    parser.add_argument("--limit", type=int, default=1280)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(args.archive, args.splits, args.cache, args.limit, args.workers)
