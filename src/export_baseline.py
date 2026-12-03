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


SUBMISSION_COLUMNS = ["ID", "Predicted"]


def read_csv(archive, path, required_columns):
    with io.TextIOWrapper(archive.open(path), encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(required_columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing required columns in {path}: {reader.fieldnames}")
        return list(reader)


def public_images(archive):
    sample_path, = [
        name for name in archive.namelist()
        if PurePosixPath(name).name == "sample_submission.csv" and not name.startswith("__MACOSX/")
    ]
    root = PurePosixPath(sample_path).parent
    sample = read_csv(archive, sample_path, ["ID"])
    metadata_fields = ["height", "width", "Usage"]
    metadata = read_csv(archive, str(root / "test.csv"), ["ID", *metadata_fields])
    metadata_by_id = {row["ID"]: row for row in metadata}
    if len(metadata_by_id) != len(metadata):
        raise ValueError("Repeated ID in test.csv")
    sample_ids = [row["ID"] for row in sample]
    if not sample_ids or len(set(sample_ids)) != len(sample_ids) or set(sample_ids) != set(metadata_by_id):
        raise ValueError("Sample submission IDs differ from test.csv")
    rows = []
    for sample_row in sample:
        row = metadata_by_id[sample_row["ID"]]
        if row["Usage"] != "Public" or any(
            key in sample_row and sample_row[key] != row[key] for key in metadata_fields
        ):
            raise ValueError(f"Sample metadata differs for {row['ID']}")
        rows.append(row)

    member_paths = [
        name for name in archive.namelist()
        if name.startswith(f"{root / 'test' / 'images'}/") and name.lower().endswith(".webp")
    ]
    image_paths = {PurePosixPath(name).stem: name for name in member_paths}
    if len(image_paths) != len(member_paths) or set(image_paths) != set(sample_ids):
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

    submission_rows = []
    coverages = []
    with ZipFile(archive_path) as archive:
        rows, image_paths = public_images(archive)
        for index, row in enumerate(rows, 1):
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
            submission_rows.append({"ID": image_id, "Predicted": encoded})
            if index % 100 == 0:
                print(f"Predicted {index}/{len(rows)}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "kaggle_submission.csv", SUBMISSION_COLUMNS, submission_rows)
    report = {
        "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "columns": SUBMISSION_COLUMNS,
        "input_size": size,
        "threshold": threshold,
        "device": str(device),
        "images": len(submission_rows),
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
