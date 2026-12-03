"""Run the official FUSED checkpoint on the CS5489 tuning split."""
import argparse
import csv
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms

from baseline_data import read_archive
from data_processing import decode_rle
from evaluate_baseline import mask_metrics
from export_baseline import write_csv
from train_baseline import load_split

THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
UNUSED_OPENSDI_KEYS = {"dinov2_mean", "dinov2_std", "seg_bridge.weight", "seg_bridge.bias"}


def load_model(upstream, checkpoint, backbone, device):
    sys.path.insert(0, str(upstream.resolve()))
    from fused.model.model import FUSED
    import timm

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["cfg"]["model"]
    accepted = inspect.signature(FUSED).parameters
    settings = {name: value for name, value in config.items() if name in accepted}
    settings["pretrained_path"] = None

    create = timm.create_model

    def build_local(*args, **kwargs):
        return create(*args, pretrained_cfg_overlay={"file": str(backbone.resolve())}, **kwargs)

    with patch.object(timm, "create_model", side_effect=build_local):
        model = FUSED(**settings)

    weights = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    info = model.load_state_dict(weights, strict=False)
    missing = [key for key in info.missing_keys if not key.startswith("convnext.") and
               not key.endswith("num_batches_tracked")]
    unexpected = sorted(set(info.unexpected_keys) - UNUSED_OPENSDI_KEYS)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {missing[:10]}. Unexpected: {unexpected[:10]}.")
    if info.unexpected_keys:
        print(f"Skipped unused OpenSDI checkpoint tensors: {', '.join(sorted(info.unexpected_keys))}")
    return model.to(device).eval(), settings.get("img_size", 512)


def select_rows(rows, limit):
    if limit is None or limit >= len(rows):
        return rows
    ordered = sorted(rows, key=lambda row: (float(row["area_ratio"]), row["ID"]))
    return [ordered[int(i)] for i in np.linspace(0, len(ordered) - 1, limit, dtype=int)]


def score_mask(probability, target, threshold):
    prediction = probability >= threshold
    iou, recall = mask_metrics(prediction, target)
    return iou, recall, 0.7 * iou + 0.3 * recall, float(prediction.mean())


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rows = select_rows(load_split(args.split), args.limit)
    labels, images = read_archive(args.archive)
    images = dict(images)
    model, size = load_model(args.upstream, args.checkpoint, args.backbone, device)
    preprocess = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    values = np.empty((len(rows), len(THRESHOLDS), 4), dtype=np.float64)
    with ZipFile(args.archive) as archive:
        for index, row in enumerate(rows):
            image_id = row["ID"]
            height, width = int(row["height"]), int(row["width"])
            with Image.open(io.BytesIO(archive.read(images[image_id]))) as image:
                if image.size != (width, height):
                    raise ValueError(f"Original dimensions differ for {image_id}")
                tensor = preprocess(image.convert("RGB"))[None].to(device)
            probability = model(tensor)["logits"].float().sigmoid().cpu()
            probability = F.interpolate(probability, (height, width), mode="bilinear",
                                        align_corners=False)[0, 0].numpy()
            if not np.isfinite(probability).all():
                raise RuntimeError(f"Non-finite predictions for {image_id}")
            target = decode_rle(labels[image_id]["annotation"], height, width).astype(bool)
            values[index] = [score_mask(probability, target, t) for t in THRESHOLDS]
            if (index + 1) % 8 == 0 or index + 1 == len(rows):
                print(f"Evaluated {index + 1}/{len(rows)} images", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    metric_names = ["miou", "mrecall", "score", "mean_predicted_coverage"]
    scores = [
        dict(threshold=t, **dict(zip(metric_names, means.tolist())))
        for t, means in zip(THRESHOLDS, values.mean(axis=0))
    ]
    best = max(scores, key=lambda row: row["score"])
    default_index = THRESHOLDS.index(0.5)
    best_index = THRESHOLDS.index(best["threshold"])
    write_csv(args.output / "thresholds.csv", list(best), scores)
    name_columns = [f"{metric}_{kind}" for kind in ("default", "best") for metric in
                    ("iou", "recall", "score", "predicted_coverage")]
    per_image = [
        {"ID": row["ID"], "area_ratio": row["area_ratio"], **dict(zip(
            name_columns, [*values[index, default_index], *values[index, best_index]]))}
        for index, row in enumerate(rows)
    ]
    write_csv(args.output / "per_image.csv", ["ID", "area_ratio", *name_columns], per_image)
    summary = {"images": len(rows), "split": args.split.name,
               "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
               "checkpoint": args.checkpoint.name, "backbone": args.backbone.name,
               "device": str(device), "input_size": size,
               "default_threshold": scores[default_index], "best_threshold": best}
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data_split/val_split.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
