"""Create a reusable letterboxed training cache from the course ZIP."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path, PurePosixPath
import threading
from zipfile import ZipFile

import numpy as np
from PIL import Image

_worker = threading.local()


def resized_shape(height, width, size):
    if min(height, width, size) <= 0:
        raise ValueError("Image and input dimensions must be positive")
    scale = size / max(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


def rle_runs(annotation, height, width):
    values = np.array(annotation.split(), dtype=np.int64)
    if values.size % 2:
        raise ValueError("Incomplete RLE pair")
    starts = values[::2] - 1
    ends = starts + values[1::2]
    if np.any(starts < 0) or np.any(ends <= starts) or np.any(ends > height * width):
        raise ValueError("Out-of-range RLE")
    if np.any(ends[:-1] > starts[1:]):
        raise ValueError("RLE runs overlap or are out of order")
    return starts, ends


def resized_mask(annotation, height, width, new_height, new_width):
    starts, ends = rle_runs(annotation, height, width)
    source_y = (2 * np.arange(new_height) + 1) * height // (2 * new_height)
    source_x = (2 * np.arange(new_width) + 1) * width // (2 * new_width)
    offsets = source_y[:, None] + height * source_x[None, :]
    return np.searchsorted(starts, offsets, side="right") > np.searchsorted(ends, offsets, side="right")


def cache_sample(zip_path, name, row, size):
    if not hasattr(_worker, "archive"):
        _worker.archive = ZipFile(zip_path)
    h, w = int(row["height"]), int(row["width"])
    nh, nw = resized_shape(h, w, size)
    with Image.open(io.BytesIO(_worker.archive.read(name))) as image:
        if image.size != (w, h):
            raise ValueError(f'{row["ID"]}: annotation dimensions differ from image')
        rgb = image.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    sample = np.zeros((4, size, size), dtype=np.uint8)
    sample[:3, :nh, :nw] = np.asarray(rgb).transpose(2, 0, 1)
    sample[3, :nh, :nw] = resized_mask(row["annotation"], h, w, nh, nw)
    return sample


def read_archive(zip_path):
    csv.field_size_limit(10_000_000)
    with ZipFile(zip_path) as archive:
        labels, = [
            name for name in archive.namelist()
            if PurePosixPath(name).name == "train.csv" and not name.startswith("__MACOSX/")
        ]
        parent = str(PurePosixPath(labels).parent)
        with io.TextIOWrapper(archive.open(labels), encoding="utf-8-sig", newline="") as stream:
            rows = {}
            for row in csv.DictReader(stream):
                image_id = row["ID"]
                if image_id in rows:
                    raise ValueError(f"Repeated training annotation ID: {image_id}")
                rows[image_id] = row
        images = [
            (PurePosixPath(name).stem, name)
            for name in archive.namelist()
            if name.startswith(f"{parent}/train/images/") and name.lower().endswith(".webp")
        ]
        image_ids = {image_id for image_id, _ in images}
        if len(image_ids) != len(images) or image_ids != set(rows):
            raise ValueError("Training images and annotation IDs differ")
    return rows, images


def prepare(zip_path, output, size, workers):
    rows, images = read_archive(zip_path)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "index.json").exists():
        raise FileExistsError(f"Cache already exists at {output}")
    cache = np.lib.format.open_memmap(output / "samples.npy.partial", mode="w+", dtype=np.uint8,
                                      shape=(len(images), 4, size, size))
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(images), 32):
            block = images[offset:offset + 32]
            futures = [pool.submit(cache_sample, zip_path, name, rows[image_id], size)
                       for image_id, name in block]
            for index, ((image_id, _), future) in enumerate(zip(block, futures), offset):
                cache[index] = future.result()
                row = rows[image_id]
                results.append([image_id, *resized_shape(int(row["height"]), int(row["width"]), size)])
            if offset % 256 == 0:
                print(f"Prepared {len(results)}/{len(images)}", flush=True)
    cache.flush()
    del cache
    (output / "samples.npy.partial").replace(output / "samples.npy")
    index_path = output / "index.json.partial"
    index_path.write_text(json.dumps({"size": size, "samples": results}), encoding="utf-8")
    index_path.replace(output / "index.json")
    print(f"Prepared {len(results)} training images at {size}px", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", default=384, type=int)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.size, args.workers)
