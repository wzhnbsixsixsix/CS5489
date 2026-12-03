"""Train and checkpoint the Member B ResNet-34 U-Net baseline."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baseline_model import ResNet34UNet, normalize_rgb


def load_split(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["ID"] for row in rows}) != len(rows):
        raise ValueError(f"Missing or repeated IDs in {path}")
    return rows


class CachedMasks(Dataset):
    def __init__(self, cache, rows, augment=False):
        index = json.loads((cache / "index.json").read_text())
        self.size = index["size"]
        self.data = np.load(cache / "samples.npy", mmap_mode="r")
        by_id = {entry[0]: (index, *entry[1:]) for index, entry in enumerate(index["samples"])}
        self.rows = [by_id[row["ID"]] for row in rows]
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        position, height, width = self.rows[index]
        sample = self.data[position].copy()
        if self.augment and random.random() < 0.5:
            sample[:, :height, :width] = sample[:, :height, :width][:, :, ::-1].copy()
        return sample, height, width


bce_logits = nn.BCEWithLogitsLoss(reduction="none")


def segmentation_loss(logits, target, valid):
    logits = logits.float()
    bce = (bce_logits(logits, target) * valid).sum() / valid.sum().clamp_min(1)
    positives = (target * valid).sum(dim=(1, 2, 3))
    probs = logits.sigmoid() * valid
    intersection = (probs * target).sum(dim=(1, 2, 3))
    dice_loss = 1 - (2 * intersection + 1e-6) / (probs.sum(dim=(1, 2, 3)) + positives + 1e-6)
    nonempty = positives > 0
    count = nonempty.sum()
    mean_dice_loss = (dice_loss * nonempty).sum() / count.clamp_min(1)
    return torch.where(count > 0, (bce + mean_dice_loss) / 2, bce)


def image_metrics(logits, target, valid, threshold):
    pred = (logits >= math.log(threshold / (1 - threshold))) & valid
    real = target.bool() & valid
    dims = (1, 2, 3)
    tp = (pred & real).float().sum(dims)
    union = (pred | real).float().sum(dims)
    positive = real.float().sum(dims)
    iou = torch.where(union == 0, 1.0, tp / union.clamp_min(1))
    recall = torch.where(union == 0, 1.0, tp / positive.clamp_min(1))
    return torch.stack((iou, recall), dim=1)


def run_epoch(model, loader, device, threshold, optimizer=None, progress=0, amp=False):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros(3, device=device)
    length = 0
    for step, (sample, heights, widths) in enumerate(loader, 1):
        sample = sample.to(device=device, dtype=torch.float32)
        rgb, target = normalize_rgb(sample[:, :3]), sample[:, 3:]
        coordinates = torch.arange(sample.shape[-1], device=device)
        valid_y = coordinates[None, :, None] < heights.to(device)[:, None, None]
        valid_x = coordinates[None, None, :] < widths.to(device)[:, None, None]
        valid = (valid_y & valid_x).unsqueeze(1)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(rgb)
            loss = segmentation_loss(logits, target, valid)
            if training:
                loss.backward()
                optimizer.step()

        count = sample.shape[0]
        total[0] += loss.detach() * count
        length += count
        if not training:
            total[1:] += image_metrics(logits, target, valid, threshold).sum(0)
        if progress and step % progress == 0:
            print(f"  batch {step}/{len(loader)} running loss {total[0].item()/length:.4f}", flush=True)
    loss, iou, recall = (total / length).tolist()
    return {"loss": loss, "miou": iou, "mrecall": recall, "score": 0.7 * iou + 0.3 * recall}


def device_for(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_weights(model, path):
    temporary = path.with_suffix(".pth.partial")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)


def fit(cfg, cache, splits, output, device, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "history.csv").exists():
        raise FileExistsError(f"Use a fresh run directory: {output}")
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    train_path, val_path = (splits / f"{part}_split.csv" for part in ("train", "val"))
    train, val = map(load_split, (train_path, val_path))
    held_out = load_split(splits / "test_split.csv")
    partitions = [train, val, held_out]
    for key in ("ID", "group"):
        if sum(len({row[key] for row in split}) for split in partitions) != len({
            row[key] for split in partitions for row in split
        }):
            raise ValueError(f"Found overlapping {key} across splits")

    if smoke:
        train = val = [row for row in train if float(row["area_ratio"]) >= 0.05][:12]
    training_set = CachedMasks(cache, train, augment=not smoke)
    validation_set = CachedMasks(cache, val)
    if training_set.size != cfg["input_size"]:
        raise ValueError("Cache size differs from the model config")

    batch_size = cfg["batch_size"]
    train_batches = DataLoader(training_set, batch_size=batch_size, shuffle=True)
    val_batches = DataLoader(validation_set, batch_size=batch_size)

    model = ResNet34UNet(imagenet=cfg["imagenet"]).to(device, memory_format=torch.channels_last)
    encoder = list(model.encoder.parameters())
    decoder = [parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": cfg["encoder_lr"]},
                                   {"params": decoder, "lr": cfg["decoder_lr"]}],
                                  weight_decay=cfg["weight_decay"], foreach=False)
    epochs = cfg["smoke_epochs"] if smoke else cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg["min_lr"])
    if smoke:
        for group in optimizer.param_groups:
            group["lr"] = cfg["smoke_lr"]
        scheduler = None
    settings = dict(cfg, device=str(device), torch_version=torch.__version__, smoke=smoke,
                    training_images=len(train), validation_images=len(val),
                    held_out_images=len(held_out), split_sha256={
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (train_path, val_path, splits / "test_split.csv")
    })
    (output / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"{len(train)} train / {len(val)} val on {device}, {epochs} epochs", flush=True)
    best_score = -1
    with (output / "history.csv").open("w", newline="") as history:
        writer = csv.writer(history, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "val_loss", "miou", "mrecall", "score", "seconds"])
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            print(f"Epoch {epoch}/{epochs}", flush=True)
            train_metrics = run_epoch(model, train_batches, device, cfg["threshold"], optimizer, cfg["log_every"], cfg["amp"])
            val_metrics = run_epoch(model, val_batches, device, cfg["threshold"], amp=cfg["amp"])
            if scheduler is not None:
                scheduler.step()
            row = [epoch, train_metrics["loss"], val_metrics["loss"], val_metrics["miou"],
                   val_metrics["mrecall"], val_metrics["score"], perf_counter() - started]
            writer.writerow(row)
            history.flush()
            print(f"  loss {row[1]:.4f} val_loss {row[2]:.4f} mIoU {row[3]:.4f} "
                  f"mRecall {row[4]:.4f} score {row[5]:.4f} ({row[6]:.1f}s)", flush=True)
            if row[5] > best_score:
                best_score = row[5]
                save_weights(model, output / "model.pth")
                record = dict(epoch=epoch, threshold=cfg["threshold"], miou=row[3], mrecall=row[4], score=best_score)
                (output / "best.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--splits", default=Path("data_split"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    fit(json.loads(args.config.read_text()), args.cache, args.splits, args.output,
        device_for(args.device), args.smoke)
