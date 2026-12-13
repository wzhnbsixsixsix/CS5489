"""Evaluation metrics, RLE codec, mask geometry, and explainable error taxonomy."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy import ndimage

SCORE_IOU_WEIGHT = 0.7
SCORE_RECALL_WEIGHT = 0.3

ERROR_CATEGORIES = [
    "Complete Miss",
    "Empty Mask False Positive",
    "Small Region Miss",
    "Hole Error",
    "Saturation Error",
    "Fragmented Prediction",
    "Over-segmentation",
    "Under-segmentation",
    "Boundary Error",
    "Other Error",
]


def decode_rle(rle_str: str | None, height: int, width: int) -> np.ndarray:
    """Decode column-major (Fortran order), 1-based RLE string into (height, width) uint8 mask."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid shape {(height, width)}")
    total = height * width
    s = "" if rle_str is None else str(rle_str).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return np.zeros((height, width), dtype=np.uint8)
    nums = np.fromstring(s.replace(",", " ").replace(";", " "), sep=" ", dtype=np.int64)
    if nums.size % 2 != 0:
        tokens = [int(t) for t in re.split(r"[\s,;]+", s) if t]
        nums = np.asarray(tokens, dtype=np.int64)
        if nums.size % 2 != 0:
            raise ValueError("RLE string has odd number of tokens")
    if nums.size == 0:
        return np.zeros((height, width), dtype=np.uint8)
    runs = nums.reshape(-1, 2)
    starts = runs[:, 0] - 1
    stops = starts + runs[:, 1]
    if np.any(starts < 0) or np.any(stops > total) or np.any(stops <= starts):
        raise ValueError(f"Out-of-range RLE runs for shape {(height, width)}")
    flags = np.zeros(total + 1, dtype=np.uint8)
    np.bitwise_xor.at(flags, starts, 1)
    np.bitwise_xor.at(flags, stops, 1)
    return np.bitwise_xor.accumulate(flags, dtype=np.uint8)[:-1].reshape((width, height)).T


def mask_to_rle(mask: np.ndarray) -> str:
    """Encode a 2D binary (0/1) mask into a column-major, 1-based RLE string."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got {arr.shape}")
    pix = (arr != 0).astype(np.uint8).ravel(order="F")
    changes = np.flatnonzero(np.diff(np.pad(pix, (1, 1))))
    changes[1::2] -= changes[::2]
    changes[::2] += 1
    return " ".join(map(str, changes.tolist()))


def compute_counts(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, int]:
    """Compute pixel confusion counts (TP, FP, FN, TN) for boolean/binary 2D masks."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")
    tp = int(np.count_nonzero(pred & gt))
    pred_count = int(np.count_nonzero(pred))
    gt_count = int(np.count_nonzero(gt))
    total = int(gt.size)
    fp = pred_count - tp
    fn = gt_count - tp
    tn = total - tp - fp - fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pred_pixels": pred_count,
        "gt_pixels": gt_count,
        "total_pixels": total,
    }


def metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, float | int]:
    """Compute competition metrics with official empty-mask rules."""
    pred_count = tp + fp
    gt_count = tp + fn
    total = tp + fp + fn + tn
    union = tp + fp + fn

    if gt_count == 0 and pred_count == 0:
        iou = 1.0
        recall = 1.0
        precision = 1.0
        f1 = 1.0
    elif gt_count == 0 or pred_count == 0:
        iou = 0.0
        recall = 0.0
        precision = 0.0
        f1 = 0.0
    else:
        iou = tp / union
        recall = tp / gt_count
        precision = tp / pred_count
        f1 = (2.0 * tp) / (pred_count + gt_count)

    score = SCORE_IOU_WEIGHT * iou + SCORE_RECALL_WEIGHT * recall
    score_loss = 1.0 - score
    negatives = fp + tn
    return {
        "iou": float(iou),
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "score": float(score),
        "score_loss": float(score_loss),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "gt_area_ratio": float(gt_count / total) if total else 0.0,
        "pred_area_ratio": float(pred_count / total) if total else 0.0,
        "fp_area_ratio": float(fp / total) if total else 0.0,
        "fn_area_ratio": float(fn / total) if total else 0.0,
        "bg_fpr": float(fp / negatives) if negatives > 0 else 0.0,
    }


def compute_per_image_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    image_id: str | None = None,
) -> dict[str, Any]:
    """Compute all required per-image metrics for Chapter 3 evaluation."""
    counts = compute_counts(pred_mask, gt_mask)
    m = metrics_from_counts(counts["tp"], counts["fp"], counts["fn"], counts["tn"])
    h, w = gt_mask.shape
    out: dict[str, Any] = {}
    if image_id is not None:
        out["ID"] = str(image_id)
    out["height"] = int(h)
    out["width"] = int(w)
    out["total_pixels"] = counts["total_pixels"]
    out["gt_pixels"] = counts["gt_pixels"]
    out["pred_pixels"] = counts["pred_pixels"]
    out.update(m)
    return out


def compute_mask_geometry(mask: np.ndarray, downsample_max: int = 1024) -> dict[str, float | int]:
    """Compute connected components, holes, perimeter, and boundary complexity of a binary mask."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    scale = 1.0
    if max(h, w) > downsample_max:
        step = int(np.ceil(max(h, w) / downsample_max))
        m_small = m[::step, ::step]
        scale = float(step)
    else:
        m_small = m

    area_small = int(np.count_nonzero(m_small))
    if area_small == 0:
        return {
            "cc_count": 0,
            "largest_cc_ratio": 0.0,
            "hole_count": 0,
            "hole_area_ratio": 0.0,
            "perimeter": 0.0,
            "boundary_complexity": 0.0,
            "isoperimetric": 0.0,
            "bbox_fill_ratio": 0.0,
        }

    _, cc_count = ndimage.label(m_small, structure=np.ones((3, 3), dtype=int))
    counts = np.bincount(_.ravel())[1:]
    largest_cc_ratio = float(counts.max() / area_small) if counts.size else 0.0

    filled = ndimage.binary_fill_holes(m_small)
    holes_mask = filled & (~m_small)
    hole_area = int(np.count_nonzero(holes_mask))
    _, hole_count = ndimage.label(holes_mask)

    # 4-connected perimeter via edge transitions
    pad = np.pad(m_small.astype(np.uint8), 1, constant_values=0)
    perim_small = float(
        np.count_nonzero(pad[1:, :] != pad[:-1, :]) + np.count_nonzero(pad[:, 1:] != pad[:, :-1])
    )
    perimeter = perim_small * scale
    complexity = float(perim_small / max(1.0, np.sqrt(area_small)))
    isoperimetric = float((4.0 * np.pi * area_small) / max(1.0, perim_small ** 2))

    ys, xs = np.where(m_small)
    bbox_area = max(1, (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1))
    bbox_fill = float(area_small / bbox_area)

    return {
        "cc_count": int(cc_count),
        "largest_cc_ratio": largest_cc_ratio,
        "hole_count": int(hole_count),
        "hole_area_ratio": float(hole_area / max(1, area_small)),
        "perimeter": float(perimeter),
        "boundary_complexity": complexity,
        "isoperimetric": isoperimetric,
        "bbox_fill_ratio": bbox_fill,
    }


def _boundary_band_ratio(
    gt_mask: np.ndarray,
    err_mask: np.ndarray,
    radius: int = 6,
) -> float:
    """Fraction of error pixels (FP | FN) located within `radius` pixels of the GT boundary."""
    total_err = int(np.count_nonzero(err_mask))
    if total_err == 0:
        return 1.0
    h, w = gt_mask.shape
    step = max(1, int(np.ceil(max(h, w) / 1024)))
    g = gt_mask[::step, ::step]
    e = err_mask[::step, ::step]
    if not np.any(e):
        return 1.0
    # Boundary of GT: foreground pixels adjacent to background or vice versa
    eroded = ndimage.binary_erosion(g, structure=np.ones((3, 3), dtype=bool), border_value=0)
    dilated = ndimage.binary_dilation(g, structure=np.ones((3, 3), dtype=bool), border_value=0)
    edge = dilated ^ eroded
    r_scaled = max(1, int(round(radius / step)))
    band = ndimage.binary_dilation(edge, structure=np.ones((2 * r_scaled + 1, 2 * r_scaled + 1), dtype=bool))
    return float(np.count_nonzero(e & band) / max(1, np.count_nonzero(e)))


def _interior_hole_fn_ratio(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Fraction of FN pixels sitting inside enclosed holes of the predicted mask."""
    fn_mask = gt_mask & (~pred_mask)
    fn_total = int(np.count_nonzero(fn_mask))
    if fn_total == 0:
        return 0.0
    h, w = pred_mask.shape
    step = max(1, int(np.ceil(max(h, w) / 1024)))
    p = pred_mask[::step, ::step]
    f = fn_mask[::step, ::step]
    if not np.any(f):
        return 0.0
    filled = ndimage.binary_fill_holes(p)
    holes = filled & (~p)
    return float(np.count_nonzero(f & holes) / max(1, np.count_nonzero(f)))


def classify_error_rules(
    metrics_row: dict[str, Any],
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    sat_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Classify an image into a mutually exclusive primary error category AND non-exclusive tags.

    Rules are ordered from most specific / severe structural failures to boundary errors so that
    each image contributes once to `score_loss = 1 - score`.
    """
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    tp = int(metrics_row["tp"])
    fp = int(metrics_row["fp"])
    fn = int(metrics_row["fn"])
    iou = float(metrics_row["iou"])
    recall = float(metrics_row["recall"])
    precision = float(metrics_row["precision"])
    score = float(metrics_row["score"])
    gt_ratio = float(metrics_row["gt_area_ratio"])
    pred_ratio = float(metrics_row["pred_area_ratio"])

    err_mask = pred ^ gt
    total_err = fp + fn

    # Diagnostic signals used by rules
    sat_err_ratio = 0.0
    if sat_mask is not None and total_err > 0:
        sat_err = int(np.count_nonzero(err_mask & np.asarray(sat_mask, dtype=bool)))
        sat_err_ratio = sat_err / total_err

    hole_fn_ratio = _interior_hole_fn_ratio(pred, gt) if fn > 0 else 0.0
    boundary_ratio = _boundary_band_ratio(gt, err_mask, radius=6) if total_err > 0 else 1.0

    pred_geom = compute_mask_geometry(pred)
    gt_geom = compute_mask_geometry(gt)
    pred_cc = int(pred_geom["cc_count"])
    gt_cc = int(gt_geom["cc_count"])

    # Non-exclusive diagnostic tags (allow multi-cause inspection without double-counting loss)
    tags: list[str] = []
    if gt_ratio == 0 and pred_ratio > 0:
        tags.append("empty_mask_fp")
    if gt_ratio > 0 and (tp == 0 or recall < 0.05):
        tags.append("complete_miss")
    if gt_ratio < 0.01 and recall < 0.85:
        tags.append("small_region_miss")
    if fn > 0 and hole_fn_ratio >= 0.15:
        tags.append("hole_error")
    if sat_err_ratio >= 0.20 and total_err > 0:
        tags.append("saturation_error")
    if pred_cc >= max(4, 3 * max(1, gt_cc)) and iou < 0.92:
        tags.append("fragmented_prediction")
    if fp > 1.8 * max(1, fn) and precision < 0.96:
        tags.append("over_segmentation")
    if fn > 1.8 * max(1, fp) and recall < 0.96:
        tags.append("under_segmentation")
    if total_err > 0 and boundary_ratio >= 0.70:
        tags.append("boundary_error")

    # Mutually exclusive primary error category (priority order)
    if gt_ratio == 0 and pred_ratio > 0:
        primary = "Empty Mask False Positive"
    elif gt_ratio > 0 and (tp == 0 or recall < 0.05):
        primary = "Complete Miss"
    elif gt_ratio < 0.01 and recall < 0.85:
        primary = "Small Region Miss"
    elif fn > 0 and hole_fn_ratio >= 0.25 and (fn / max(1, total_err)) >= 0.30 and iou < 0.985:
        primary = "Hole Error"
    elif sat_err_ratio >= 0.25 and iou < 0.985:
        primary = "Saturation Error"
    elif pred_cc >= max(5, 3 * max(1, gt_cc)) and iou < 0.92:
        primary = "Fragmented Prediction"
    elif fp > 2.0 * max(1, fn) and precision < 0.95 and pred_ratio > gt_ratio * 1.05:
        primary = "Over-segmentation"
    elif fn > 2.0 * max(1, fp) and recall < 0.95 and pred_ratio < gt_ratio * 0.95:
        primary = "Under-segmentation"
    elif total_err == 0 or (iou >= 0.85 and boundary_ratio >= 0.65):
        primary = "Boundary Error"
    elif score >= 0.99 and boundary_ratio >= 0.50:
        primary = "Boundary Error"
    else:
        primary = "Other Error"

    return {
        "error_type": primary,
        "error_tags": "|".join(tags) if tags else "none",
        "pred_cc": pred_cc,
        "gt_cc": gt_cc,
        "gt_hole_count": int(gt_geom["hole_count"]),
        "pred_hole_count": int(pred_geom["hole_count"]),
        "gt_boundary_complexity": float(gt_geom["boundary_complexity"]),
        "hole_fn_ratio": float(hole_fn_ratio),
        "sat_err_ratio": float(sat_err_ratio),
        "boundary_err_ratio": float(boundary_ratio),
    }


def normalize_error_filter(error_type: str | None) -> str | None:
    """Map user-friendly filter strings (Chapter 4/5) to canonical filter mode."""
    if error_type is None:
        return None
    key = error_type.strip().lower().replace("-", "_").replace(" ", "_")
    alias = {
        "false_positive": "alias:false_positive",
        "fp": "alias:false_positive",
        "false_negative": "alias:false_negative",
        "fn": "alias:false_negative",
        "empty_mask_error": "alias:empty_mask_error",
        "boundary_error": "Boundary Error",
        "complete_miss": "Complete Miss",
        "empty_mask_false_positive": "Empty Mask False Positive",
        "over_segmentation": "Over-segmentation",
        "under_segmentation": "Under-segmentation",
        "small_region_miss": "Small Region Miss",
        "fragmented_prediction": "Fragmented Prediction",
        "hole_error": "Hole Error",
        "saturation_error": "Saturation Error",
        "other_error": "Other Error",
    }
    return alias.get(key, error_type)
