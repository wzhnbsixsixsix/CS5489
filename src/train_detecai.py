"""Zero-shot evaluation, 8GB-VRAM-safe fine-tuning, and submission export for DetecAI (DINOv2-Base)."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter
from typing import Any
from zipfile import ZipFile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs5489_mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .baseline_data import resized_mask, rle_runs
    from .export_baseline import SUBMISSION_COLUMNS, public_images, write_csv
    from .member_d_metrics import (
        compute_mask_metrics_from_counts,
        decode_rle,
        mask_to_rle,
        read_archive_labels_and_images,
    )
except ImportError:
    from baseline_data import resized_mask, rle_runs
    from export_baseline import SUBMISSION_COLUMNS, public_images, write_csv
    from member_d_metrics import (
        compute_mask_metrics_from_counts,
        decode_rle,
        mask_to_rle,
        read_archive_labels_and_images,
    )

DEFAULT_PREDICT_SCRIPT = Path("artifacts/detecai/pretrained/detecai_predict.py")
DEFAULT_PRETRAINED_CKPT = Path("artifacts/detecai/pretrained/inference.pt")
VAL_THRESHOLDS_FAST = [0.15, 0.25, 0.35, 0.45, 0.50, 0.60, 0.70]


def load_detecai_module(predict_script: Path = DEFAULT_PREDICT_SCRIPT):
    """Dynamically load DetecAI's detecai_predict.py without relying on package layout."""
    script_path = predict_script.resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"DetecAI loader script not found: {script_path}")
    spec = importlib.util.spec_from_file_location("detecai_predict", str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_seed(seed: int) -> None:
    """Set deterministic random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_not_test_split(split_path: Path) -> pd.DataFrame:
    """Load split CSV with string IDs and block any accidental use of test_split.csv."""
    df = pd.read_csv(split_path, dtype={"ID": str, "group": str}, keep_default_na=False)
    if df.empty or "ID" not in df.columns:
        raise ValueError(f"Invalid split CSV: {split_path}")
    split_names = set(df["split"].astype(str).str.lower()) if "split" in df.columns else set()
    if ("test" in split_path.name.lower()) or ("test" in split_names):
        raise PermissionError(
            f"Refusing to use held-out split '{split_path}' in DetecAI training/tuning."
        )
    return df


class DetecAIArchiveDataset(Dataset):
    """Windows-spawn-safe dataset reading CS5489 WebP images & RLE masks lazily from ZIP."""

    def __init__(
        self,
        archive_path: Path,
        records: list[dict[str, Any]],
        input_size: int = 644,
        augment: bool = False,
        return_mask: bool = True,
    ) -> None:
        self.archive_path = str(archive_path)
        self.records = records
        self.input_size = int(input_size)
        self.augment = augment
        self.return_mask = return_mask
        self._archive: ZipFile | None = None

    def _get_archive(self) -> ZipFile:
        if self._archive is None:
            self._archive = ZipFile(self.archive_path)
        return self._archive

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        image_id = rec["ID"]
        h, w = int(rec["height"]), int(rec["width"])
        zf = self._get_archive()
        with Image.open(io.BytesIO(zf.read(rec["member_name"]))) as opened:
            rgb = opened.convert("RGB")
            if rgb.size != (w, h):
                raise ValueError(f"Dimension mismatch for {image_id}: image={rgb.size}, csv={(w, h)}")
            resized = rgb.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)

        img_np = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0

        if not self.return_mask:
            return torch.from_numpy(img_np.copy()), image_id, h, w

        mask_np = resized_mask(rec["annotation"], h, w, self.input_size, self.input_size).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                img_np = img_np[:, :, ::-1]
                mask_np = mask_np[:, ::-1]
            if random.random() < 0.2:
                img_np = img_np[:, ::-1, :]
                mask_np = mask_np[::-1, :]
            if random.random() < 0.3:
                contrast = random.uniform(0.90, 1.10)
                brightness = random.uniform(-0.05, 0.05)
                img_np = np.clip((img_np - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

        return (
            torch.from_numpy(img_np.copy()),
            torch.from_numpy(mask_np.copy()).unsqueeze(0),
            image_id,
            h,
            w,
        )


def build_records(split_df: pd.DataFrame, archive_path: Path) -> list[dict[str, Any]]:
    """Join split dataframe with archive train.csv annotations and WebP member paths."""
    labels, image_map = read_archive_labels_and_images(archive_path)
    records = []
    for row in split_df.to_dict("records"):
        image_id = row["ID"]
        raw = labels[image_id]
        h, w = int(row["height"]), int(row["width"])
        if (int(raw["height"]), int(raw["width"])) != (h, w):
            raise ValueError(f"Split vs archive dimension mismatch for {image_id}")
        records.append({
            "ID": image_id,
            "height": h,
            "width": w,
            "annotation": raw["annotation"],
            "member_name": image_map[image_id],
        })
    return records


def segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Combined BCE + Binary Focal (gamma=2.0) + per-image Soft Dice loss."""
    logits_f = logits.float()
    targets_f = targets.float()
    bce_map = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    pt = torch.exp(-bce_map)
    focal = ((1.0 - pt) ** 2.0 * bce_map).mean()
    bce = bce_map.mean()

    probs = logits_f.sigmoid()
    inter = (probs * targets_f).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets_f.sum(dim=(1, 2, 3))
    dice = (1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
    return 0.35 * bce + 0.15 * focal + 0.50 * dice


def autocast_ctx(device: torch.device):
    """Return bfloat16 autocast on CUDA or no-op context on CPU."""
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return torch.amp.autocast("cpu", enabled=False)


@torch.inference_mode()
def evaluate_model_native(
    model: nn.Module,
    val_loader: DataLoader,
    val_records_by_id: dict[str, dict[str, Any]],
    thresholds: list[float],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate DetecAI model on val_split.csv at native resolution across thresholds."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    per_t_sums = {t: [0.0, 0.0, 0.0] for t in thresholds}
    total_images = 0
    t0 = perf_counter()

    for batch_x, batch_ids, batch_hs, batch_ws in val_loader:
        batch_x = batch_x.to(device, non_blocking=True)
        with autocast_ctx(device):
            logits = model(batch_x)

        for idx, image_id in enumerate(batch_ids):
            h, w = int(batch_hs[idx]), int(batch_ws[idx])
            prob = F.interpolate(
                logits[idx : idx + 1].float(),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )[0, 0].sigmoid()
            gt_np = decode_rle(val_records_by_id[image_id]["annotation"], h, w)
            gt_t = torch.from_numpy(gt_np).to(device=device, dtype=torch.bool)
            gt_count = int(gt_t.sum().item())
            total_pixels = h * w

            tp_list = []
            pred_list = []
            for t in thresholds:
                pred = prob >= t
                tp_list.append((pred & gt_t).sum())
                pred_list.append(pred.sum())
            tps = torch.stack(tp_list).cpu().tolist()
            preds = torch.stack(pred_list).cpu().tolist()

            for t, tp, pred_count in zip(thresholds, tps, preds):
                m = compute_mask_metrics_from_counts(int(tp), int(pred_count), gt_count, total_pixels)
                per_t_sums[t][0] += m["iou"]
                per_t_sums[t][1] += m["recall"]
                per_t_sums[t][2] += m["score"]
            total_images += 1
            del prob, gt_t

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    best_t = thresholds[0]
    best_metrics = None
    sweep = []
    for t in thresholds:
        miou = per_t_sums[t][0] / total_images
        mrecall = per_t_sums[t][1] / total_images
        score = per_t_sums[t][2] / total_images
        row = {"threshold": t, "miou": miou, "mrecall": mrecall, "score": score}
        sweep.append(row)
        if best_metrics is None or score > best_metrics["score"]:
            best_t = t
            best_metrics = row

    return {
        "images": total_images,
        "best_threshold": best_t,
        "best_miou": best_metrics["miou"],
        "best_mrecall": best_metrics["mrecall"],
        "best_score": best_metrics["score"],
        "sweep": sweep,
        "elapsed_sec": elapsed,
        "ms_per_image": (elapsed / max(1, total_images)) * 1000.0,
        "peak_vram_mb": peak_vram_mb,
    }


def cmd_infer_val(args: argparse.Namespace) -> None:
    """Export compressed float16 native-resolution probability maps (.npz) on val_split.csv."""
    split_df = assert_not_test_split(args.split)
    records = build_records(split_df, args.archive)
    mod = load_detecai_module(args.predict_script)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    model, bundle = mod.load_detector(args.checkpoint, device=str(device))
    input_size = int(bundle.get("input_size", 644))

    dataset = DetecAIArchiveDataset(
        args.archive, records, input_size=input_size, augment=False, return_mask=False
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    args.probs_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = perf_counter()
    done = 0
    with torch.inference_mode():
        for batch_x, batch_ids, batch_hs, batch_ws in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            with autocast_ctx(device):
                logits = model(batch_x)
            for idx, image_id in enumerate(batch_ids):
                h, w = int(batch_hs[idx]), int(batch_ws[idx])
                prob = F.interpolate(
                    logits[idx : idx + 1].float(),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].sigmoid()
                prob_fp16 = prob.cpu().numpy().astype(np.float16)
                np.savez_compressed(args.probs_dir / f"{image_id}.npz", prob=prob_fp16)
                done += 1
            if done % 100 < args.batch_size or done == len(records):
                print(f"[infer-val] Saved {done}/{len(records)} probability maps", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    stats = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "split": str(args.split),
        "images": done,
        "input_size": input_size,
        "device": str(device),
        "elapsed_sec": elapsed,
        "ms_per_image": (elapsed / max(1, done)) * 1000.0,
        "peak_vram_mb": peak_vram_mb,
        "probs_dir": str(args.probs_dir),
    }
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def plot_training_history(history: list[dict[str, Any]], output_path: Path) -> None:
    """Plot training loss and validation metrics across epochs."""
    df = pd.DataFrame(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

    ax1.plot(df["epoch"], df["train_loss"], marker="o", linewidth=2.0, color="#1f4e79", label="Train Loss")
    ax1.set_title("Training Loss (BCE + Focal + Dice)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.plot(df["epoch"], df["val_score"], marker="o", linewidth=2.2, color="#1f4e79", label="Val Best Score")
    ax2.plot(df["epoch"], df["val_miou"], marker="s", linewidth=1.8, color="#2e8b57", label="Val mIoU")
    ax2.plot(df["epoch"], df["val_mrecall"], marker="^", linewidth=1.8, color="#d95f02", label="Val mRecall")
    ax2.axhline(0.3803, color="#b22222", linestyle="--", linewidth=1.3, label="All-FG Ref (0.3803)")
    ax2.set_title("Validation Native-Res Metrics", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Metric")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def cmd_train(args: argparse.Namespace) -> None:
    """Fine-tune DetecAI DINOv2-Base safely within 8GB VRAM."""
    set_seed(args.seed)
    train_df = assert_not_test_split(args.train_split)
    val_df = assert_not_test_split(args.val_split)
    train_records = build_records(train_df, args.archive)
    val_records = build_records(val_df, args.archive)
    val_records_by_id = {r["ID"]: r for r in val_records}

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    mod = load_detecai_module(args.predict_script)
    model, base_bundle = mod.load_detector(args.pretrained, device=str(device))
    input_size = int(args.input_size or base_bundle.get("input_size", 644))

    model.freeze_early_backbone(unfrozen_last_blocks=args.unfrozen_blocks)

    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("dinov2."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Loaded {args.pretrained} on {device} | total_params={total_params:,} | "
        f"trainable_params={trainable_params:,} ({trainable_params / total_params * 100:.1f}%) | "
        f"unfrozen_blocks={args.unfrozen_blocks} | batch={args.batch_size}x{args.grad_accum}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )

    train_dataset = DetecAIArchiveDataset(
        args.archive, train_records, input_size=input_size, augment=True, return_mask=True
    )
    val_dataset = DetecAIArchiveDataset(
        args.archive, val_records, input_size=input_size, augment=False, return_mask=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.5 * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.output.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.output / "model_best.pth"
    best_score = -1.0
    best_epoch = -1
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        num_batches = 0
        t_epoch = perf_counter()

        for step_idx, (batch_x, batch_y, _ids, _hs, _ws) in enumerate(train_loader, 1):
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with autocast_ctx(device):
                logits = model(batch_x)
                loss = segmentation_loss(logits, batch_y) / args.grad_accum

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            num_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % 200 == 0 or step_idx == len(train_loader):
                print(
                    f"Epoch {epoch}/{args.epochs} step {step_idx}/{len(train_loader)} "
                    f"loss={running_loss / num_batches:.4f}",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_sec = perf_counter() - t_epoch
        train_peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        )

        val_res = evaluate_model_native(model, val_loader, val_records_by_id, VAL_THRESHOLDS_FAST, device)
        avg_loss = running_loss / max(1, num_batches)
        row = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_sec": train_sec,
            "train_ms_per_image": (train_sec / len(train_dataset)) * 1000.0,
            "train_peak_vram_mb": train_peak_vram_mb,
            "val_score": val_res["best_score"],
            "val_miou": val_res["best_miou"],
            "val_mrecall": val_res["best_mrecall"],
            "val_best_threshold": val_res["best_threshold"],
            "val_ms_per_image": val_res["ms_per_image"],
            "val_peak_vram_mb": val_res["peak_vram_mb"],
            "lr_head": optimizer.param_groups[1]["lr"],
        }
        history.append(row)
        print(
            f"[Epoch {epoch}] train_loss={avg_loss:.4f} ({train_sec:.1f}s, {train_peak_vram_mb:.0f}MB) | "
            f"val_score={val_res['best_score']:.4f} (mIoU={val_res['best_miou']:.4f}, "
            f"mRecall={val_res['best_mrecall']:.4f} @ t={val_res['best_threshold']:.2f}, "
            f"{val_res['ms_per_image']:.1f}ms/img)",
            flush=True,
        )

        if val_res["best_score"] > best_score:
            best_score = float(val_res["best_score"])
            best_epoch = epoch
            bundle_out = {
                "config": copy.deepcopy(base_bundle["config"]),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_id": str(base_bundle.get("model_id", "facebook/dinov2-base")),
                "input_size": int(input_size),
                "threshold": float(val_res["best_threshold"]),
                "real_area_threshold": float(base_bundle.get("real_area_threshold", 0.01)),
                "epoch": int(epoch),
                "fine_tune_epoch": int(epoch),
                "score": float(best_score),
                "metrics": {
                    "miou": float(val_res["best_miou"]),
                    "mrecall": float(val_res["best_mrecall"]),
                    "score": float(best_score),
                    "best_threshold": float(val_res["best_threshold"]),
                },
                "settings": {
                    "unfrozen_last_blocks": int(args.unfrozen_blocks),
                    "batch_size": int(args.batch_size),
                    "grad_accum": int(args.grad_accum),
                    "backbone_lr": float(args.backbone_lr),
                    "head_lr": float(args.head_lr),
                    "seed": int(args.seed),
                },
            }
            tmp_path = best_ckpt_path.with_suffix(".tmp")
            torch.save(bundle_out, tmp_path)
            tmp_path.replace(best_ckpt_path)
            print(f"Saved new best checkpoint -> {best_ckpt_path} (score={best_score:.4f})", flush=True)

    pd.DataFrame(history).to_csv(args.output / "train_history.csv", index=False, lineterminator="\n")
    plot_training_history(history, args.output / "training_curve.png")

    summary = {
        "pretrained": str(args.pretrained),
        "best_checkpoint": str(best_ckpt_path),
        "best_checkpoint_sha256": hashlib.sha256(best_ckpt_path.read_bytes()).hexdigest(),
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "max_train_peak_vram_mb": max(r["train_peak_vram_mb"] for r in history),
        "mean_train_ms_per_image": float(np.mean([r["train_ms_per_image"] for r in history])),
        "mean_val_ms_per_image": float(np.mean([r["val_ms_per_image"] for r in history])),
        "history": history,
    }
    (args.output / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_export_submission(args: argparse.Namespace) -> None:
    """Export and validate Kaggle public test CSV using the selected checkpoint & threshold."""
    if not 0.0 < args.threshold < 1.0:
        raise ValueError(f"Threshold must lie in (0, 1), got {args.threshold}")

    mod = load_detecai_module(args.predict_script)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    model, bundle = mod.load_detector(args.checkpoint, device=str(device))
    input_size = int(bundle.get("input_size", 644))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    submission_rows = []
    coverages = []
    expected_ids = []
    t0 = perf_counter()

    with ZipFile(args.archive) as archive:
        rows, image_paths = public_images(archive)
        expected_ids = [r["ID"] for r in rows]

        with torch.inference_mode():
            for idx, row in enumerate(rows, 1):
                image_id = row["ID"]
                h, w = int(row["height"]), int(row["width"])
                with Image.open(io.BytesIO(archive.read(image_paths[image_id]))) as opened:
                    rgb = opened.convert("RGB")
                    if rgb.size != (w, h):
                        raise ValueError(f"Unexpected dimensions for {image_id}: {rgb.size} vs {(w, h)}")
                    resized = rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)

                x_np = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
                x_t = torch.from_numpy(x_np).unsqueeze(0).to(device)
                with autocast_ctx(device):
                    logits = model(x_t)
                prob = F.interpolate(
                    logits.float(), size=(h, w), mode="bilinear", align_corners=False
                )[0, 0].sigmoid()
                mask_np = (prob >= args.threshold).cpu().numpy().astype(np.uint8)

                if mask_np.shape != (h, w):
                    raise ValueError(f"Mask shape mismatch for {image_id}: {mask_np.shape} vs {(h, w)}")
                encoded = mask_to_rle(mask_np)
                starts, ends = rle_runs(encoded, h, w)
                edited_pixels = int(mask_np.sum())
                if int((ends - starts).sum()) != edited_pixels:
                    raise ValueError(f"RLE round-trip pixel count mismatch for {image_id}")

                coverages.append(edited_pixels / (h * w))
                submission_rows.append({"ID": image_id, "Predicted": encoded})
                if idx % 100 == 0 or idx == len(rows):
                    print(f"[export-submission] Predicted {idx}/{len(rows)}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, SUBMISSION_COLUMNS, submission_rows)

    # Strict format validation on written CSV
    df_check = pd.read_csv(args.output, dtype={"ID": str, "Predicted": str}, keep_default_na=False)
    if list(df_check.columns) != SUBMISSION_COLUMNS:
        raise AssertionError(f"Unexpected CSV header: {list(df_check.columns)}")
    if len(df_check) != 500:
        raise AssertionError(f"Expected 500 rows, got {len(df_check)}")
    if df_check["ID"].tolist() != expected_ids:
        raise AssertionError("Submission ID order or leading zeros do not match sample_submission.csv")
    if df_check["ID"].isna().any() or df_check["Predicted"].isna().any():
        raise AssertionError("Submission CSV contains NaN/null entries")

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "output_csv": str(args.output),
        "columns": list(df_check.columns),
        "rows": len(df_check),
        "id_order_matches_sample_submission": True,
        "null_count": int(df_check.isna().sum().sum()),
        "input_size": input_size,
        "threshold": float(args.threshold),
        "empty_masks": int(sum(c == 0.0 for c in coverages)),
        "full_masks": int(sum(c == 1.0 for c in coverages)),
        "mean_predicted_coverage": float(np.mean(coverages)),
        "median_predicted_coverage": float(np.median(coverages)),
        "min_predicted_coverage": float(np.min(coverages)),
        "max_predicted_coverage": float(np.max(coverages)),
        "elapsed_sec": elapsed,
        "ms_per_image": (elapsed / len(df_check)) * 1000.0,
        "peak_vram_mb": peak_vram_mb,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_infer = subparsers.add_parser("infer-val", help="Export compressed float16 val probability maps")
    p_infer.add_argument("--archive", required=True, type=Path)
    p_infer.add_argument("--split", default=Path("data_split/val_split.csv"), type=Path)
    p_infer.add_argument("--checkpoint", default=DEFAULT_PRETRAINED_CKPT, type=Path)
    p_infer.add_argument("--predict-script", default=DEFAULT_PREDICT_SCRIPT, type=Path)
    p_infer.add_argument("--probs-dir", required=True, type=Path)
    p_infer.add_argument("--stats-out", default=None, type=Path)
    p_infer.add_argument("--batch-size", default=8, type=int)
    p_infer.add_argument("--workers", default=4, type=int)
    p_infer.add_argument("--device", default="auto")
    p_infer.set_defaults(func=cmd_infer_val)

    p_train = subparsers.add_parser("train", help="Fine-tune DetecAI safely on 8GB VRAM")
    p_train.add_argument("--archive", required=True, type=Path)
    p_train.add_argument("--train-split", default=Path("data_split/train_split.csv"), type=Path)
    p_train.add_argument("--val-split", default=Path("data_split/val_split.csv"), type=Path)
    p_train.add_argument("--pretrained", default=DEFAULT_PRETRAINED_CKPT, type=Path)
    p_train.add_argument("--predict-script", default=DEFAULT_PREDICT_SCRIPT, type=Path)
    p_train.add_argument("--output", default=Path("artifacts/detecai"), type=Path)
    p_train.add_argument("--epochs", default=6, type=int)
    p_train.add_argument("--batch-size", default=4, type=int)
    p_train.add_argument("--val-batch-size", default=8, type=int)
    p_train.add_argument("--grad-accum", default=4, type=int)
    p_train.add_argument("--unfrozen-blocks", default=4, type=int)
    p_train.add_argument("--backbone-lr", default=1.5e-5, type=float)
    p_train.add_argument("--head-lr", default=1.0e-4, type=float)
    p_train.add_argument("--weight-decay", default=1e-2, type=float)
    p_train.add_argument("--input-size", default=None, type=int)
    p_train.add_argument("--workers", default=4, type=int)
    p_train.add_argument("--seed", default=42, type=int)
    p_train.add_argument("--device", default="auto")
    p_train.set_defaults(func=cmd_train)

    p_exp = subparsers.add_parser("export-submission", help="Export validated Kaggle public test CSV")
    p_exp.add_argument("--archive", required=True, type=Path)
    p_exp.add_argument("--checkpoint", required=True, type=Path)
    p_exp.add_argument("--predict-script", default=DEFAULT_PREDICT_SCRIPT, type=Path)
    p_exp.add_argument("--threshold", required=True, type=float)
    p_exp.add_argument("--output", default=Path("artifacts/detecai/submission_detecai.csv"), type=Path)
    p_exp.add_argument("--report", default=Path("artifacts/detecai/submission_report.json"), type=Path)
    p_exp.add_argument("--device", default="auto")
    p_exp.set_defaults(func=cmd_export_submission)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
