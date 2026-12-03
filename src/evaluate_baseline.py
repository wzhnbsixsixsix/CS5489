"""Evaluate a Member B checkpoint at the original image resolution."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from baseline_data import read_archive
from baseline_model import ResNet34UNet, normalize_rgb
from data_processing import decode_rle
from train_baseline import CachedMasks, device_for, load_split


def mask_metrics(predicted, real):
    predicted_count = np.count_nonzero(predicted)
    real_count = np.count_nonzero(real)
    intersection = np.count_nonzero(predicted & real)
    union = predicted_count + real_count - intersection
    if union == 0:
        return 1.0, 1.0
    return intersection / union, intersection / real_count if real_count else 0.0


@torch.inference_mode()
def evaluate(archive, cache, split, weights, output, threshold, device, batch_size, sweep=()):
    thresholds = (threshold, *sorted(set(sweep) - {threshold}))
    if any(not 0 < value < 1 for value in thresholds):
        raise ValueError("Thresholds must be between 0 and 1")
    torch.set_num_threads(4)
    rows = load_split(split)
    labels, _ = read_archive(archive)
    dataset = CachedMasks(cache, rows)
    model = ResNet34UNet().to(device).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    logit_thresholds = [math.log(value / (1 - value)) for value in thresholds]
    output.mkdir(parents=True, exist_ok=True)
    batch_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    offset = 0
    evaluations = []
    sums = np.zeros((len(thresholds), 2), dtype=np.float64)
    for batch, heights, widths in batch_loader:
        rgb = normalize_rgb(batch[:, :3].to(device=device, dtype=torch.float32))
        logits = model(rgb).float().cpu()
        for logit, scaled_h, scaled_w in zip(logits, heights.tolist(), widths.tolist()):
            row = rows[offset]
            image_id = row["ID"]
            h, w = int(row["height"]), int(row["width"])
            raw = labels[image_id]
            if (raw["height"], raw["width"]) != (row["height"], row["width"]):
                raise ValueError(f"Original dimensions differ for {image_id}")
            original_logit = F.interpolate(
                logit[None, :, :scaled_h, :scaled_w],
                size=(h, w), mode="bilinear", align_corners=False,
            )[0, 0]
            real = decode_rle(raw["annotation"], h, w).astype(bool)
            original_logit = original_logit.numpy()
            values = [mask_metrics(original_logit >= cutoff, real) for cutoff in logit_thresholds]
            sums += values
            iou, recall = values[0]
            evaluations.append((image_id, iou, recall, 0.7 * iou + 0.3 * recall))
            offset += 1
            if offset % 100 == 0:
                print(f"Evaluated {offset}/{len(rows)}", flush=True)

    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("ID", "iou", "recall", "score"))
        writer.writerows(evaluations)
    iou, recall, score = np.array([entry[1:] for entry in evaluations]).mean(axis=0).tolist()
    result = dict(images=len(rows), split=split.name, threshold=threshold,
                  miou=iou, mrecall=recall, score=score)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if sweep:
        with (output / "thresholds.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("threshold", "miou", "mrecall", "score"))
            for value, (mean_iou, mean_recall) in zip(thresholds, sums / len(rows)):
                writer.writerow((value, mean_iou, mean_recall, 0.7 * mean_iou + 0.3 * mean_recall))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--split", default=Path("data_split/val_split.csv"), type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sweep", type=float, nargs="+", default=())
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    evaluate(args.archive, args.cache, args.split, args.weights, args.output, args.threshold,
             device_for(args.device), args.batch_size, args.sweep)
