"""Train, calibrate and export the RTX 5080 competition model."""
import argparse
import csv
import io
import math
from pathlib import Path
import random
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from baseline_data import read_archive, rle_runs
from data_processing import decode_rle, mask_to_rle
from evaluate_baseline import mask_metrics
from export_baseline import public_images, write_csv
from final_data import Crops, prepare
from final_model import FinalSegmenter, load_checkpoint, normalized, predict_mask, probability_map, upsample
from train_baseline import load_split, segmentation_loss


THRESHOLDS = (0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.32, 0.40, 0.48, 0.55, 0.65, 0.75)


def save_checkpoint(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def evaluate(model, rows, cache, settings, device, labels=None):
    scores = np.zeros((len(THRESHOLDS), 2), dtype=np.float64)
    model.eval()
    for index, row in enumerate(rows, 1):
        image_id = row["ID"]
        sample = np.load(cache / f"{image_id}.npy", allow_pickle=False)
        probability = probability_map(model, sample[..., :3], settings["size"], device,
                                      settings["infer_batch"], settings["tta"])
        if labels is None:
            target = sample[..., 3].astype(bool)
        else:
            height, width = int(row["height"]), int(row["width"])
            probability = upsample(probability, (height, width))
            target = decode_rle(labels[image_id]["annotation"], height, width).astype(bool)
        probabilities = probability.numpy()
        for i, threshold in enumerate(THRESHOLDS):
            scores[i] += mask_metrics(probabilities >= threshold, target)
        if index % 100 == 0:
            print(f"Evaluated {index}/{len(rows)}", flush=True)
    scores /= len(rows)
    return [
        {"threshold": threshold, "miou": float(iou), "mrecall": float(recall),
         "score": float(0.7 * iou + 0.3 * recall)}
        for threshold, (iou, recall) in zip(THRESHOLDS, scores)
    ]


def train(args, device):
    torch.manual_seed(42)
    random.seed(42)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    cache = args.output / "cache"
    source = prepare(args.archive, args.splits, cache, args.limit, max(1, args.workers))
    train_rows = load_split(args.splits / "train_split.csv")
    val = load_split(args.splits / "val_split.csv")
    val.sort(key=lambda row: float(row["area_ratio"]))
    indices = np.linspace(0, len(val) - 1, min(args.dev_images, len(val)), dtype=int)
    probe_rows = [val[index] for index in indices]
    loader_options = dict(batch_size=args.batch, shuffle=True, num_workers=args.workers,
                          persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    loader = DataLoader(Crops(cache, train_rows, args.size), **loader_options)

    latest = args.output / "last.pth"
    state = torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else None
    best_path = args.output / "model.pth"
    settings = dict(size=args.size, limit=args.limit, infer_batch=args.infer_batch, tta=False)
    pretrained = args.imagenet or args.imagenet_weights is not None
    run_config = dict(settings=settings, source=source, batch=args.batch, epochs=args.epochs,
                      pretrained=pretrained, dev_images=args.dev_images)
    if state is not None and state["run_config"] != run_config:
        raise ValueError("Training options changed. Use a different --output directory.")
    model = FinalSegmenter(pretrained=args.imagenet and state is None,
                           pretrained_path=args.imagenet_weights if state is None else None)
    model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 6e-5 if pretrained else 3e-4},
        {"params": [p for key, p in model.named_parameters() if not key.startswith("encoder.")], "lr": 3e-4},
    ], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    best_score, start_epoch = -1.0, 1
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_score, start_epoch = state["best_score"], state["epoch"] + 1
        del state

    started = monotonic()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for step, (rgb, target, valid) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            images = normalized(rgb, device)
            target = target[:, None].to(device=device, dtype=torch.float32, non_blocking=True)
            valid = valid[:, None].to(device=device, dtype=torch.bool, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(images)
            loss = segmentation_loss(logits, target, valid)
            loss.backward()
            optimizer.step()
            total += loss.detach()
            if step % 50 == 0:
                print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(loader)} loss {total.item()/step:.4f}",
                      flush=True)
        mean_loss = total.item() / len(loader)
        if not math.isfinite(mean_loss):
            raise RuntimeError("Non-finite training loss")
        scheduler.step()
        probe = evaluate(model, probe_rows, cache, settings, device)
        winner = max(probe, key=lambda row: row["score"])
        epoch_summary = dict(epoch=epoch, train_loss=mean_loss, **winner)
        print(epoch_summary, flush=True)
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if winner["score"] > best_score:
            best_score = winner["score"]
            save_checkpoint(dict(model=weights, settings=dict(settings, threshold=winner["threshold"]),
                                 epoch=epoch, tuned_images=len(probe_rows)), best_path)
        save_checkpoint(dict(model=weights, run_config=run_config, epoch=epoch, best_score=best_score,
                             optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), latest)
        history_path = args.output / "history.csv"
        with history_path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=epoch_summary)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(epoch_summary)
        if args.minutes and (monotonic() - started) / 60 >= args.minutes:
            print("Training time budget reached at an epoch boundary.", flush=True)
            break


def calibrate(args, device):
    output = args.output
    path = output / "model.pth"
    model, settings = load_checkpoint(path, device)
    rows = load_split(args.splits / "val_split.csv")
    labels, _ = read_archive(args.archive)
    settings["tta"] = args.tta
    scores = evaluate(model, rows, output / "cache", settings, device, labels)
    best = max(scores, key=lambda row: row["score"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    name = "model_tta.pth" if args.tta else "model_final.pth"
    table = "thresholds_tta.csv" if args.tta else "thresholds.csv"
    checkpoint.update(settings=dict(settings, threshold=best["threshold"]), tuned_images=len(rows))
    save_checkpoint(checkpoint, output / name)
    write_csv(output / table, list(best), scores)
    print(f"Original-size validation ({len(rows)} images): {best}", flush=True)


def submit(args, device):
    path = args.weights or args.output / "model_final.pth"
    if args.weights is None and not path.exists():
        path = args.output / "model.pth"
    model, settings = load_checkpoint(path, device)
    results = []
    with ZipFile(args.archive) as archive:
        rows, paths = public_images(archive)
        for index, row in enumerate(rows, 1):
            key = row["ID"]
            with Image.open(io.BytesIO(archive.read(paths[key]))) as image:
                if image.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Dimension mismatch for {key}")
                mask = predict_mask(model, image, settings, device, args.infer_batch)
            rle = mask_to_rle(mask)
            starts, ends = rle_runs(rle, *mask.shape)
            if int((ends - starts).sum()) != int(mask.sum()):
                raise ValueError(f"RLE area mismatch for {key}")
            results.append({"ID": key, "Predicted": rle})
            if index % 100 == 0:
                print(f"Predicted {index}/{len(rows)}", flush=True)
    filename = "submission_tta.csv" if settings["tta"] else "submission.csv"
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / filename, ["ID", "Predicted"], results)
    print(f"Saved {len(results)} rows to {args.output / filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all", "train", "calibrate", "submit"], default="all", nargs="?")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(".baseline/final-5080"))
    parser.add_argument("--splits", type=Path, default=Path("data_split"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--imagenet", action="store_true")
    initialization.add_argument("--imagenet-weights", type=Path,
                                help="Load a local TorchVision ConvNeXt-Tiny ImageNet checkpoint")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=1280)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--minutes", type=float, default=0)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--infer-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dev-images", type=int, default=128)
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()
    if args.size < 64 or args.size % 32 or args.limit < args.size:
        parser.error("--size must be a multiple of 32 at least 64, and --limit must be at least --size")
    if min(args.batch, args.infer_batch, args.epochs, args.dev_images) <= 0 or args.workers < 0:
        parser.error("Batch sizes, epochs and validation count must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install a Blackwell-compatible PyTorch build and check the driver.")
    if args.mode in ("all", "train") and args.imagenet_weights is not None:
        if not args.imagenet_weights.is_file():
            parser.error(f"Local ImageNet checkpoint not found: {args.imagenet_weights}")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.mode in ("all", "train"):
        train(args, device)
    if args.mode in ("all", "calibrate"):
        calibrate(args, device)
    if args.mode in ("all", "submit"):
        if args.mode == "all" and args.tta and args.weights is None:
            args.weights = args.output / "model_tta.pth"
        submit(args, device)


if __name__ == "__main__":
    main()
