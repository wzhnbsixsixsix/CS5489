"""Export baseline predictions from the public images in the course ZIP."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image
import torch

from baseline_data import rle_runs
from baseline_model import ResNet34UNet, predict_binary_mask
from data_processing import mask_to_rle
from train_baseline import device_for


SAMPLE_COLUMNS = ["ID", "annotation", "height", "width", "Usage"]
NOTEBOOK_COLUMNS = ["ID", "Predicted"]


def read_csv(archive, path):
    with io.TextIOWrapper(archive.open(path), encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != SAMPLE_COLUMNS:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def public_images(archive):
    sample_path, = [
        name for name in archive.namelist()
        if PurePosixPath(name).name == "sample_submission.csv" and not name.startswith("__MACOSX/")
    ]
    root = PurePosixPath(sample_path).parent
    rows = read_csv(archive, sample_path)
    metadata = read_csv(archive, str(root / "test.csv"))
    key_fields = ["ID", "height", "width", "Usage"]
    metadata_by_id = {
        row["ID"]: [row[key] for key in key_fields] for row in metadata
    }
    if len(metadata_by_id) != len(metadata):
        raise ValueError("Repeated ID in test.csv")
    public_rows = {row["ID"]: row for row in rows}
    if not rows or len(public_rows) != len(rows) or set(public_rows) != set(metadata_by_id):
        raise ValueError("Sample submission IDs differ from test.csv")
    for row in rows:
        if row["Usage"] != "Public" or [row[key] for key in key_fields] != metadata_by_id[row["ID"]]:
            raise ValueError(f"Sample metadata differs for {row['ID']}")

    member_paths = [
        name for name in archive.namelist()
        if name.startswith(f"{root / 'test' / 'images'}/") and name.lower().endswith(".webp")
    ]
    image_paths = {PurePosixPath(name).stem: name for name in member_paths}
    if len(image_paths) != len(member_paths) or set(image_paths) != set(public_rows):
        raise ValueError("Public image paths do not match sample submission IDs")
    return rows, image_paths


def write_csv(path, columns, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def export(archive_path, weights, output, threshold, size, device):
    torch.set_num_threads(4)
    model = ResNet34UNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(device).eval()

    notebook_rows = []
    coverages = []
    with ZipFile(archive_path) as archive:
        kaggle_rows, image_paths = public_images(archive)
        for index, row in enumerate(kaggle_rows, 1):
            image_id = row["ID"]
            height, width = int(row["height"]), int(row["width"])
            with Image.open(io.BytesIO(archive.read(image_paths[image_id]))) as image:
                if image.size != (width, height):
                    raise ValueError(f"Unexpected image dimensions for {image_id}")
                mask = predict_binary_mask(model, image, device, size=size, threshold=threshold)
            if mask.shape != (height, width):
                raise ValueError(f"Unexpected mask dimensions for {image_id}")
            encoded = mask_to_rle(mask)
            starts, ends = rle_runs(encoded, height, width)
            edited_pixels = int(mask.sum())
            if int((ends - starts).sum()) != edited_pixels:
                raise ValueError(f"RLE area mismatch for {image_id}")
            coverages.append(edited_pixels / (height * width))
            row["annotation"] = encoded
            notebook_rows.append({"ID": image_id, "Predicted": encoded})
            if index % 100 == 0:
                print(f"Predicted {index}/{len(kaggle_rows)}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "kaggle_submission.csv", SAMPLE_COLUMNS, kaggle_rows)
    write_csv(output / "notebook_submission.csv", NOTEBOOK_COLUMNS, notebook_rows)
    report = {
        "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "input_size": size,
        "threshold": threshold,
        "device": str(device),
        "images": len(kaggle_rows),
        "empty_masks": sum(coverage == 0 for coverage in coverages),
        "full_masks": sum(coverage == 1 for coverage in coverages),
        "mean_predicted_coverage": sum(coverages) / len(coverages),
    }
    (output / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    export(args.archive, args.weights, args.output, args.threshold, args.size, device_for(args.device))
