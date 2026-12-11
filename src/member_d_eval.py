"""Member D unified evaluation, threshold calibration, failure visualization, and dual-model fusion CLI."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Callable, Iterable
from zipfile import ZipFile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs5489_mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F

try:
    from .baseline_data import resized_shape
    from .baseline_model import ResNet34UNet, normalize_rgb
    from .member_d_metrics import (
        SCORE_IOU_WEIGHT,
        SCORE_RECALL_WEIGHT,
        SMALL_AREA_THRESHOLD,
        aggregate_records,
        compute_mask_metrics_from_counts,
        decode_rle,
        read_archive_labels_and_images,
        run_metric_unit_tests,
        verify_splits,
    )
except ImportError:
    from baseline_data import resized_shape
    from baseline_model import ResNet34UNet, normalize_rgb
    from member_d_metrics import (
        SCORE_IOU_WEIGHT,
        SCORE_RECALL_WEIGHT,
        SMALL_AREA_THRESHOLD,
        aggregate_records,
        compute_mask_metrics_from_counts,
        decode_rle,
        read_archive_labels_and_images,
        run_metric_unit_tests,
        verify_splits,
    )

DEFAULT_THRESHOLDS = [
    0.005, 0.01, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20,
    0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
})


def resolve_device(device_arg: str) -> torch.device:
    """Resolve torch device from CLI flag ('auto', 'cuda', 'mps', 'cpu')."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_and_guard_split(
    split_path: Path,
    allow_test_split: bool = False,
    confirm_locked_solution: bool = False,
) -> pd.DataFrame:
    """Load split CSV with string IDs and block accidental use of test_split.csv."""
    df = pd.read_csv(split_path, dtype={"ID": str, "group": str}, keep_default_na=False)
    if df.empty or "ID" not in df.columns:
        raise ValueError(f"Invalid split file: {split_path}")
    if df["ID"].nunique() != len(df):
        raise ValueError(f"Duplicate IDs in split file: {split_path}")

    split_names = set(df["split"].astype(str).str.lower()) if "split" in df.columns else set()
    is_test = ("test" in split_path.name.lower()) or ("test" in split_names)
    if is_test and not (allow_test_split and confirm_locked_solution):
        raise PermissionError(
            f"Refusing to evaluate on held-out test split '{split_path}' during tuning/diagnostics. "
            "Pass BOTH --allow-test-split and --confirm-locked-solution only after locking the final solution."
        )
    if is_test:
        print(
            f"[WARNING] Running final locked-solution verification on held-out split: {split_path}",
            flush=True,
        )
    return df


def load_probability_map(prob_dir: Path, image_id: str, expected_hw: tuple[int, int]) -> np.ndarray:
    """Load a native-resolution [0, 1] probability map from <ID>.npy or <ID>.npz."""
    npy_path = prob_dir / f"{image_id}.npy"
    npz_path = prob_dir / f"{image_id}.npz"
    if npy_path.is_file():
        arr = np.load(npy_path)
    elif npz_path.is_file():
        with np.load(npz_path) as data:
            key = "prob" if "prob" in data else ("probs" if "probs" in data else data.files[0])
            arr = data[key]
    else:
        raise FileNotFoundError(f"Probability map not found for ID={image_id} in {prob_dir}")

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.shape != expected_hw:
        raise ValueError(f"Probability map shape mismatch for {image_id}: got {arr.shape}, expected {expected_hw}")
    return np.clip(arr, 0.0, 1.0)


def compute_threshold_sweep_counts(
    prob_tensor: torch.Tensor,
    gt_tensor: torch.Tensor,
    thresholds: list[float],
) -> tuple[list[int], list[int], int]:
    """Compute (tp_list, pred_count_list, gt_count) across all thresholds with one GPU sync."""
    gt_count = int(gt_tensor.sum().item())
    tp_tensors = []
    pred_tensors = []
    for t in thresholds:
        pred = prob_tensor >= t
        tp_tensors.append((pred & gt_tensor).sum())
        pred_tensors.append(pred.sum())
    tp_list = torch.stack(tp_tensors).cpu().tolist()
    pred_list = torch.stack(pred_tensors).cpu().tolist()
    return [int(v) for v in tp_list], [int(v) for v in pred_list], gt_count


def plot_threshold_curve(
    sweep_df: pd.DataFrame,
    all_fg_score: float,
    output_path: Path,
    title: str,
    primary_threshold: float = 0.50,
    reference_threshold: float | None = 0.05,
) -> None:
    """Plot threshold sweep curves (mIoU, mRecall, Score, Small-Area mIoU, Pred Coverage)."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=200)

    t = sweep_df["threshold"].to_numpy()
    miou = sweep_df["miou"].to_numpy()
    mrecall = sweep_df["mrecall"].to_numpy()
    score = sweep_df["score"].to_numpy()
    small_miou = sweep_df["small_miou"].to_numpy()
    cov = sweep_df["mean_pred_coverage"].to_numpy()

    ax.plot(t, score, color="#1f4e79", linewidth=2.5, marker="o", markersize=4.5,
            label="Composite Score (0.7*mIoU + 0.3*mRecall)")
    ax.plot(t, miou, color="#2e8b57", linewidth=2.0, marker="s", markersize=4,
            label="Overall mIoU")
    ax.plot(t, mrecall, color="#d95f02", linewidth=2.0, marker="^", markersize=4,
            label="Overall mRecall")
    ax.plot(t, small_miou, color="#7570b3", linewidth=1.8, linestyle="-.", marker="d", markersize=3.8,
            label="Small-Region (<1% Area) mIoU")
    ax.plot(t, cov, color="#666666", linewidth=1.5, linestyle=":",
            label="Mean Predicted Coverage")

    ax.axhline(all_fg_score, color="#b22222", linestyle="--", linewidth=1.5,
               label=f"All-Foreground Reference ({all_fg_score:.4f})")

    best_idx = int(np.argmax(score))
    best_t, best_s = float(t[best_idx]), float(score[best_idx])
    ax.scatter([best_t], [best_s], color="#1f4e79", s=95, zorder=6, edgecolors="white", linewidth=1.2)
    ax.annotate(
        f"Best Score\nt={best_t:.3g}, Score={best_s:.4f}",
        xy=(best_t, best_s),
        xytext=(min(best_t + 0.07, 0.55), min(best_s + 0.11, 0.94)),
        fontsize=8.5,
        fontweight="bold",
        color="#1f4e79",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1f4e79", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.1),
    )

    best_iou_idx = int(np.argmax(miou))
    best_iou_t, best_iou_v = float(t[best_iou_idx]), float(miou[best_iou_idx])
    ax.scatter([best_iou_t], [best_iou_v], color="#2e8b57", s=80, zorder=6, edgecolors="white", linewidth=1.1)
    ax.annotate(
        f"Peak mIoU\nt={best_iou_t:.3g}, mIoU={best_iou_v:.4f}",
        xy=(best_iou_t, best_iou_v),
        xytext=(min(best_iou_t + 0.05, 0.62), max(best_iou_v - 0.13, 0.03)),
        fontsize=8.5,
        color="#2e8b57",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#2e8b57", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#2e8b57", lw=1.1),
    )

    for ref_t, ref_color, ref_name in [
        (primary_threshold, "#555555", f"t={primary_threshold:.2f}"),
        (reference_threshold, "#8c564b", f"t={reference_threshold:.2f}" if reference_threshold else ""),
    ]:
        if ref_t is None:
            continue
        match = sweep_df.loc[np.isclose(sweep_df["threshold"], ref_t)]
        if not match.empty:
            row = match.iloc[0]
            ax.axvline(ref_t, color=ref_color, linestyle="--", linewidth=1.0, alpha=0.6)
            ax.text(
                ref_t + 0.008,
                0.96,
                f"{ref_name}\nScore={row['score']:.4f}\nmIoU={row['miou']:.4f}",
                va="top",
                fontsize=7.8,
                color=ref_color,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ref_color, alpha=0.85),
            )

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Probability Threshold", fontsize=11)
    ax.set_ylabel("Metric Value", fontsize=11)
    ax.set_xlim(0.0, float(max(t)) + 0.02)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def render_failure_grid(
    cases: list[dict],
    archive_path: Path,
    image_map: dict[str, str],
    labels: dict[str, dict[str, str]],
    prob_loader: Callable[[str, tuple[int, int]], np.ndarray],
    threshold: float,
    output_path: Path,
    suptitle: str,
) -> None:
    """Render a 3-column (Original | Ground Truth Mask | Predicted Mask) figure for failure cases."""
    if not cases:
        return
    n_rows = len(cases)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.2, 3.55 * n_rows), dpi=180)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = [
        "Original RGB Image",
        "Ground Truth Mask (White = Edited)",
        f"Predicted Mask (Threshold = {threshold:.2f})",
    ]
    with ZipFile(archive_path) as archive:
        for row_idx, case in enumerate(cases):
            image_id = case["ID"]
            h, w = int(case["height"]), int(case["width"])
            with Image.open(io.BytesIO(archive.read(image_map[image_id]))) as im:
                rgb = np.asarray(im.convert("RGB"))
            gt = decode_rle(labels[image_id]["annotation"], h, w)
            prob = prob_loader(image_id, (h, w))
            pred = (prob >= threshold).astype(np.uint8)

            panels = [rgb, gt, pred]
            cmaps = [None, "gray", "gray"]
            for col_idx, (panel, cmap) in enumerate(zip(panels, cmaps)):
                ax = axes[row_idx, col_idx]
                if cmap is None:
                    ax.imshow(panel)
                else:
                    ax.imshow(panel, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#888888")
                    spine.set_linewidth(0.8)

                if row_idx == 0:
                    ax.set_title(col_headers[col_idx], fontsize=10.5, fontweight="bold", pad=8)

                if col_idx == 1:
                    ax.set_xlabel(
                        f"ID: {image_id} ({w}x{h}) | GT Area: {case['gt_area_ratio'] * 100:.2f}% | "
                        f"Pred Area: {case['pred_area_ratio'] * 100:.2f}% | "
                        f"IoU: {case['iou']:.4f} | Recall: {case['recall']:.4f} | FP Area: {case['fp_area_ratio'] * 100:.2f}%",
                        fontsize=8.6,
                        labelpad=6,
                    )

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def evaluate_probability_source(
    split_df: pd.DataFrame,
    archive_path: Path,
    prob_fn: Callable[[str, Image.Image, tuple[int, int]], np.ndarray],
    thresholds: list[float],
    primary_threshold: float,
    output_dir: Path,
    prefix: str,
    model_label: str,
    device: torch.device,
    save_failure_viz: bool = True,
    save_probs_dir: Path | None = None,
) -> dict:
    """Run unified native-resolution threshold sweep, summary, and failure-case rendering."""
    thresholds = sorted(set(float(t) for t in thresholds) | {float(primary_threshold)})
    if any(not 0 < t < 1 for t in thresholds):
        raise ValueError("All thresholds must lie strictly in (0, 1)")
    primary_idx = thresholds.index(float(primary_threshold))

    labels, image_map = read_archive_labels_and_images(archive_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_probs_dir is not None:
        save_probs_dir.mkdir(parents=True, exist_ok=True)

    per_threshold_records: list[list[dict]] = [[] for _ in thresholds]
    rows = split_df.to_dict("records")

    with ZipFile(archive_path) as archive:
        for idx, row in enumerate(rows, 1):
            image_id = row["ID"]
            h, w = int(row["height"]), int(row["width"])
            raw = labels[image_id]
            if (int(raw["height"]), int(raw["width"])) != (h, w):
                raise ValueError(f"Dimension mismatch for {image_id}: split={(h, w)}, archive={(raw['height'], raw['width'])}")

            with Image.open(io.BytesIO(archive.read(image_map[image_id]))) as im:
                rgb = im.convert("RGB")
                if rgb.size != (w, h):
                    raise ValueError(f"Decoded image size mismatch for {image_id}: {rgb.size} vs {(w, h)}")
                prob_np = prob_fn(image_id, rgb, (h, w))

            if save_probs_dir is not None:
                np.save(save_probs_dir / f"{image_id}.npy", prob_np.astype(np.float16))

            gt_np = decode_rle(raw["annotation"], h, w)
            prob_t = torch.from_numpy(prob_np).to(device=device, dtype=torch.float32)
            gt_t = torch.from_numpy(gt_np).to(device=device, dtype=torch.bool)
            tp_list, pred_list, gt_count = compute_threshold_sweep_counts(prob_t, gt_t, thresholds)
            del prob_t, gt_t

            total_pixels = h * w
            for t_idx, (tp, pred_count) in enumerate(zip(tp_list, pred_list)):
                m = compute_mask_metrics_from_counts(tp, pred_count, gt_count, total_pixels)
                m["ID"] = image_id
                m["height"] = h
                m["width"] = w
                per_threshold_records[t_idx].append(m)

            if idx % 100 == 0 or idx == len(rows):
                print(f"[{model_label}] Evaluated {idx}/{len(rows)}", flush=True)

    primary_records = per_threshold_records[primary_idx]
    per_image_df = pd.DataFrame(primary_records)[
        ["ID", "height", "width", "gt_area_ratio", "pred_area_ratio", "iou", "recall", "score", "fp_area_ratio", "bg_fpr", "tp", "fp", "fn", "tn"]
    ]
    per_image_path = output_dir / f"{prefix}_per_image.csv"
    per_image_df.to_csv(per_image_path, index=False, lineterminator="\n")

    sweep_rows = []
    summaries_by_t: dict[float, dict] = {}
    for thresh, recs in zip(thresholds, per_threshold_records):
        agg = aggregate_records(recs, small_area_threshold=SMALL_AREA_THRESHOLD)
        summaries_by_t[thresh] = agg
        small = agg["small_region"]
        sweep_rows.append({
            "threshold": thresh,
            "miou": agg["miou"],
            "mrecall": agg["mrecall"],
            "score": agg["score"],
            "mean_pred_coverage": agg["mean_pred_coverage"],
            "mean_fp_area_ratio": agg["mean_fp_area_ratio"],
            "mean_bg_fpr": agg["mean_bg_fpr"],
            "small_count": small["count"],
            "small_miou": small.get("miou", 0.0),
            "small_mrecall": small.get("mrecall", 0.0),
            "small_score": small.get("score", 0.0),
            "small_zero_recall_count": small.get("zero_recall_count", 0),
        })

    sweep_df = pd.DataFrame(sweep_rows)
    thresholds_path = output_dir / f"{prefix}_thresholds.csv"
    sweep_df.to_csv(thresholds_path, index=False, lineterminator="\n")

    best_score_row = sweep_df.loc[sweep_df["score"].idxmax()]
    best_miou_row = sweep_df.loc[sweep_df["miou"].idxmax()]
    best_t = float(best_score_row["threshold"])
    best_miou_t = float(best_miou_row["threshold"])

    all_fg_ref = summaries_by_t[primary_threshold]["all_foreground_reference"]
    curve_path = output_dir / f"{prefix}_threshold_curve.png"
    ref_005 = 0.05 if any(np.isclose(thresholds, 0.05)) else None
    plot_threshold_curve(
        sweep_df=sweep_df,
        all_fg_score=all_fg_ref["score"],
        output_path=curve_path,
        title=f"{model_label} — Native-Resolution Threshold Sweep ({len(rows)} Val Images)",
        primary_threshold=primary_threshold,
        reference_threshold=ref_005,
    )

    failure_meta = {}
    if save_failure_viz:
        small_candidates = [r for r in primary_records if r["gt_area_ratio"] < SMALL_AREA_THRESHOLD]
        small_misses = sorted(
            small_candidates,
            key=lambda r: (r["recall"], r["iou"], -r["gt_area_ratio"]),
        )[:4]
        fp_candidates = [r for r in primary_records if r["gt_area_ratio"] < 0.50]
        bg_fps = sorted(
            fp_candidates,
            key=lambda r: (-r["fp_area_ratio"], -r["bg_fpr"], r["iou"]),
        )[:4]

        needed_ids = {c["ID"] for c in (small_misses + bg_fps)}
        cached_probs: dict[str, np.ndarray] = {}
        with ZipFile(archive_path) as archive:
            for image_id in needed_ids:
                if save_probs_dir is not None and (save_probs_dir / f"{image_id}.npy").is_file():
                    raw_row = labels[image_id]
                    cached_probs[image_id] = load_probability_map(
                        save_probs_dir, image_id, (int(raw_row["height"]), int(raw_row["width"]))
                    )
                else:
                    raw_row = labels[image_id]
                    hw = (int(raw_row["height"]), int(raw_row["width"]))
                    with Image.open(io.BytesIO(archive.read(image_map[image_id]))) as im:
                        cached_probs[image_id] = prob_fn(image_id, im.convert("RGB"), hw)

        misses_path = output_dir / f"{prefix}_failure_small_region_misses.png"
        fps_path = output_dir / f"{prefix}_failure_background_fp.png"
        render_failure_grid(
            cases=small_misses,
            archive_path=archive_path,
            image_map=image_map,
            labels=labels,
            prob_loader=lambda img_id, _hw: cached_probs[img_id],
            threshold=primary_threshold,
            output_path=misses_path,
            suptitle=f"{model_label} — Top 4 Small-Region (<1%) Missed Detections (Threshold = {primary_threshold:.2f})",
        )
        render_failure_grid(
            cases=bg_fps,
            archive_path=archive_path,
            image_map=image_map,
            labels=labels,
            prob_loader=lambda img_id, _hw: cached_probs[img_id],
            threshold=primary_threshold,
            output_path=fps_path,
            suptitle=f"{model_label} — Top 4 Background False Positive Cases (Threshold = {primary_threshold:.2f})",
        )
        failure_meta = {
            "threshold": primary_threshold,
            "small_region_misses": small_misses,
            "background_false_positives": bg_fps,
            "small_region_misses_plot": str(misses_path),
            "background_fp_plot": str(fps_path),
        }
        (output_dir / f"{prefix}_failure_cases.json").write_text(
            json.dumps(failure_meta, indent=2) + "\n", encoding="utf-8"
        )

    summary = {
        "model": model_label,
        "images": len(rows),
        "primary_threshold": primary_threshold,
        "best_score_threshold": best_t,
        "best_miou_threshold": best_miou_t,
        "all_foreground_reference": all_fg_ref,
        "at_primary_threshold": summaries_by_t[primary_threshold],
        "at_best_score_threshold": summaries_by_t[best_t],
        "at_best_miou_threshold": summaries_by_t[best_miou_t],
        "artifacts": {
            "per_image_csv": str(per_image_path),
            "thresholds_csv": str(thresholds_path),
            "threshold_curve_png": str(curve_path),
        },
    }
    if ref_005 is not None:
        summary["at_threshold_0_05"] = summaries_by_t[0.05]
    if failure_meta:
        summary["artifacts"]["failure_cases_json"] = str(output_dir / f"{prefix}_failure_cases.json")
        summary["artifacts"]["small_region_misses_png"] = failure_meta["small_region_misses_plot"]
        summary["artifacts"]["background_fp_png"] = failure_meta["background_fp_plot"]

    summary_path = output_dir / f"{prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_baseline_prob_fn(
    weights_path: Path,
    input_size: int,
    device: torch.device,
) -> Callable[[str, Image.Image, tuple[int, int]], np.ndarray]:
    """Build native-resolution probability predictor for Member B's ResNet-34 U-Net."""
    model = ResNet34UNet().to(device).eval()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    @torch.inference_mode()
    def predict_prob(_image_id: str, rgb: Image.Image, hw: tuple[int, int]) -> np.ndarray:
        h, w = hw
        scaled_h, scaled_w = resized_shape(h, w, input_size)
        pixels = np.asarray(rgb.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR))
        padded = np.zeros((3, input_size, input_size), dtype=np.uint8)
        padded[:, :scaled_h, :scaled_w] = pixels.transpose(2, 0, 1)
        batch = torch.from_numpy(padded).unsqueeze(0).to(device=device, dtype=torch.float32)
        logits = model(normalize_rgb(batch))[..., :scaled_h, :scaled_w]
        probs = F.interpolate(
            logits.float().sigmoid(),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return probs.cpu().numpy().astype(np.float32)

    return predict_prob


def cmd_verify(args: argparse.Namespace) -> None:
    """Run split integrity checks and scoring/RLE boundary unit tests."""
    split_report = verify_splits(args.split_dir, archive_path=args.archive)
    unit_report = run_metric_unit_tests()
    report = {"split_verification": split_report, "metric_unit_tests": unit_report}
    args.output.mkdir(parents=True, exist_ok=True)
    out_path = args.output / "unit_tests_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved verification report to {out_path}")


def cmd_eval_baseline(args: argparse.Namespace) -> None:
    """Evaluate Member B ResNet-34 U-Net baseline with full threshold sweep and failure diagnostics."""
    split_df = load_and_guard_split(args.split, args.allow_test_split, args.confirm_locked_solution)
    device = resolve_device(args.device)
    print(f"Using device: {device}", flush=True)
    prob_fn = build_baseline_prob_fn(args.weights, args.input_size, device)
    summary = evaluate_probability_source(
        split_df=split_df,
        archive_path=args.archive,
        prob_fn=prob_fn,
        thresholds=args.thresholds,
        primary_threshold=args.threshold,
        output_dir=args.output,
        prefix=args.prefix,
        model_label="ResNet-34 U-Net Baseline (Epoch 5)",
        device=device,
        save_failure_viz=not args.no_failure_viz,
        save_probs_dir=args.save_probs_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_eval_probs(args: argparse.Namespace) -> None:
    """Evaluate any model's saved native-resolution probability maps (<ID>.npy or <ID>.npz)."""
    split_df = load_and_guard_split(args.split, args.allow_test_split, args.confirm_locked_solution)
    device = resolve_device(args.device)
    summary = evaluate_probability_source(
        split_df=split_df,
        archive_path=args.archive,
        prob_fn=lambda img_id, _rgb, hw: load_probability_map(args.probs_dir, img_id, hw),
        thresholds=args.thresholds,
        primary_threshold=args.threshold,
        output_dir=args.output,
        prefix=args.prefix,
        model_label=args.model_name,
        device=device,
        save_failure_viz=not args.no_failure_viz,
        save_probs_dir=None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_model_specs(specs: list[str]) -> list[tuple[str, Path]]:
    """Parse --models arguments of the form name=probs_dir."""
    parsed = []
    for item in specs:
        if "=" not in item:
            raise ValueError(f"Expected model spec 'name=probs_dir', got '{item}'")
        name, path_str = item.split("=", 1)
        path = Path(path_str)
        if not path.is_dir():
            raise FileNotFoundError(f"Probability directory not found for {name}: {path}")
        parsed.append((name.strip(), path))
    if len(parsed) < 2:
        raise ValueError("compare-fuse requires at least two models")
    return parsed


def cmd_compare_fuse(args: argparse.Namespace) -> None:
    """Compare multiple models and run equal/weighted probability fusion threshold optimization."""
    split_df = load_and_guard_split(args.split, args.allow_test_split, args.confirm_locked_solution)
    model_specs = parse_model_specs(args.models)
    if len(model_specs) != 2:
        raise NotImplementedError("Currently supports pairwise model comparison and weighted fusion (2 models)")

    (name_a, dir_a), (name_b, dir_b) = model_specs
    thresholds = sorted(set(float(t) for t in args.thresholds))
    weights = sorted(set(float(w) for w in args.weights) | {0.0, 0.5, 1.0})
    if any(not 0 <= w <= 1 for w in weights):
        raise ValueError("Fusion weights must lie in [0, 1]")

    device = resolve_device(args.device)
    labels, _ = read_archive_labels_and_images(args.archive)
    rows = split_df.to_dict("records")

    grid_records: dict[tuple[float, float], list[dict]] = {
        (w, t): [] for w in weights for t in thresholds
    }

    for idx, row in enumerate(rows, 1):
        image_id = row["ID"]
        h, w_px = int(row["height"]), int(row["width"])
        hw = (h, w_px)
        prob_a = torch.from_numpy(load_probability_map(dir_a, image_id, hw)).to(device=device, dtype=torch.float32)
        prob_b = torch.from_numpy(load_probability_map(dir_b, image_id, hw)).to(device=device, dtype=torch.float32)
        gt_t = torch.from_numpy(decode_rle(labels[image_id]["annotation"], h, w_px)).to(device=device, dtype=torch.bool)
        total_pixels = h * w_px

        for weight_a in weights:
            fused = prob_a if weight_a == 1.0 else (prob_b if weight_a == 0.0 else weight_a * prob_a + (1.0 - weight_a) * prob_b)
            tp_list, pred_list, gt_count = compute_threshold_sweep_counts(fused, gt_t, thresholds)
            for thresh, tp, pred_count in zip(thresholds, tp_list, pred_list):
                m = compute_mask_metrics_from_counts(tp, pred_count, gt_count, total_pixels)
                m["ID"] = image_id
                grid_records[(weight_a, thresh)].append(m)

        del prob_a, prob_b, gt_t
        if idx % 100 == 0 or idx == len(rows):
            print(f"[compare-fuse] Evaluated {idx}/{len(rows)}", flush=True)

    grid_rows = []
    for weight_a in weights:
        for thresh in thresholds:
            agg = aggregate_records(grid_records[(weight_a, thresh)], small_area_threshold=SMALL_AREA_THRESHOLD)
            small = agg["small_region"]
            grid_rows.append({
                "weight_model_a": weight_a,
                "weight_model_b": round(1.0 - weight_a, 6),
                "threshold": thresh,
                "miou": agg["miou"],
                "mrecall": agg["mrecall"],
                "score": agg["score"],
                "mean_pred_coverage": agg["mean_pred_coverage"],
                "mean_bg_fpr": agg["mean_bg_fpr"],
                "small_miou": small.get("miou", 0.0),
                "small_mrecall": small.get("mrecall", 0.0),
                "small_score": small.get("score", 0.0),
            })

    grid_df = pd.DataFrame(grid_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    grid_path = args.output / "fusion_grid.csv"
    grid_df.to_csv(grid_path, index=False, lineterminator="\n")

    model_a_best = grid_df[grid_df["weight_model_a"] == 1.0].sort_values("score", ascending=False).iloc[0].to_dict()
    model_b_best = grid_df[grid_df["weight_model_a"] == 0.0].sort_values("score", ascending=False).iloc[0].to_dict()
    equal_fuse_best = grid_df[grid_df["weight_model_a"] == 0.5].sort_values("score", ascending=False).iloc[0].to_dict()
    overall_best = grid_df.sort_values("score", ascending=False).iloc[0].to_dict()

    fig, ax = plt.subplots(figsize=(10.0, 5.8), dpi=200)
    curves = [
        (1.0, f"{name_a} only (w=1.0)", "#2e8b57", "--"),
        (0.0, f"{name_b} only (w=0.0)", "#d95f02", "-."),
        (0.5, "Equal Fusion (w=0.5)", "#7570b3", ":"),
        (float(overall_best["weight_model_a"]), f"Best Fusion (w={overall_best['weight_model_a']:.2f})", "#1f4e79", "-"),
    ]
    seen_w = set()
    for w_val, label, color, ls in curves:
        if w_val in seen_w and w_val == float(overall_best["weight_model_a"]):
            continue
        seen_w.add(w_val)
        sub = grid_df[np.isclose(grid_df["weight_model_a"], w_val)].sort_values("threshold")
        ax.plot(sub["threshold"], sub["score"], label=label, color=color, linestyle=ls, linewidth=2.1, marker="o", markersize=3.5)

    ax.set_title(f"Single Model vs Probability Fusion ({name_a} + {name_b})", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Probability Threshold", fontsize=11)
    ax.set_ylabel("Composite Score (0.7*mIoU + 0.3*mRecall)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)
    fig.tight_layout()
    plot_path = args.output / "model_comparison_curve.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    summary = {
        "model_a": name_a,
        "model_b": name_b,
        "images": len(rows),
        "best_model_a": model_a_best,
        "best_model_b": model_b_best,
        "best_equal_fusion": equal_fuse_best,
        "best_weighted_fusion": overall_best,
        "artifacts": {
            "fusion_grid_csv": str(grid_path),
            "comparison_curve_png": str(plot_path),
        },
    }
    summary_path = args.output / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared archive/split/guard/threshold flags to evaluation subcommands."""
    parser.add_argument("--archive", required=True, type=Path, help="Path to AIGC Detection Dataset 2026.zip")
    parser.add_argument("--split", default=Path("data_split/val_split.csv"), type=Path, help="Split CSV path")
    parser.add_argument("--output", default=Path("artifacts/member_d"), type=Path, help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.50, help="Primary threshold for per-image & failure diagnostics")
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS, help="Threshold sweep list")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, mps, or cpu")
    parser.add_argument("--no-failure-viz", action="store_true", help="Skip generating failure-case PNG figures")
    parser.add_argument("--allow-test-split", action="store_true", help="Required flag 1/2 to unlock test_split.csv")
    parser.add_argument("--confirm-locked-solution", action="store_true", help="Required flag 2/2 confirming final solution is locked")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_verify = subparsers.add_parser("verify", help="Verify data_split integrity and run metric/RLE boundary unit tests")
    p_verify.add_argument("--split-dir", default=Path("data_split"), type=Path)
    p_verify.add_argument("--archive", default=None, type=Path)
    p_verify.add_argument("--output", default=Path("artifacts/member_d"), type=Path)
    p_verify.set_defaults(func=cmd_verify)

    p_base = subparsers.add_parser("eval-baseline", help="Evaluate Member B ResNet-34 U-Net baseline")
    add_common_eval_args(p_base)
    p_base.add_argument("--weights", default=Path("artifacts/baseline/model.pth"), type=Path)
    p_base.add_argument("--input-size", default=384, type=int)
    p_base.add_argument("--prefix", default="baseline_val")
    p_base.add_argument("--save-probs-dir", default=None, type=Path, help="Optional dir to save float16 native-res probability maps")
    p_base.set_defaults(func=cmd_eval_baseline)

    p_probs = subparsers.add_parser("eval-probs", help="Evaluate any model's saved native-resolution probability maps")
    add_common_eval_args(p_probs)
    p_probs.add_argument("--probs-dir", required=True, type=Path, help="Directory with <ID>.npy or <ID>.npz probability maps")
    p_probs.add_argument("--model-name", required=True, type=str, help="Display label for plots and reports")
    p_probs.add_argument("--prefix", default="model_val", help="Filename prefix for outputs")
    p_probs.set_defaults(func=cmd_eval_probs)

    p_fuse = subparsers.add_parser("compare-fuse", help="Compare two models and optimize fusion weights & thresholds")
    p_fuse.add_argument("--models", required=True, nargs="+", help="Model specs as name=probs_dir (2 models)")
    p_fuse.add_argument("--archive", required=True, type=Path)
    p_fuse.add_argument("--split", default=Path("data_split/val_split.csv"), type=Path)
    p_fuse.add_argument("--output", default=Path("artifacts/member_d/fusion"), type=Path)
    p_fuse.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    p_fuse.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    p_fuse.add_argument("--device", default="auto")
    p_fuse.add_argument("--allow-test-split", action="store_true")
    p_fuse.add_argument("--confirm-locked-solution", action="store_true")
    p_fuse.set_defaults(func=cmd_compare_fuse)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
