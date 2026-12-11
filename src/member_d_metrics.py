"""Member D unified evaluation metrics, RLE helpers, and split verification."""
from __future__ import annotations

import csv
import io
from pathlib import Path, PurePosixPath
import re
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

SCORE_IOU_WEIGHT = 0.7
SCORE_RECALL_WEIGHT = 0.3
SMALL_AREA_THRESHOLD = 0.01
EXPECTED_SPLIT_COUNTS = {"train": 3750, "val": 750, "test": 500}


def decode_rle(rle_str: str | None, height: int, width: int) -> np.ndarray:
    """Decode a column-major, 1-based RLE string into a (height, width) uint8 mask."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Height and width must be positive, got {(height, width)}")
    total = height * width
    mask = np.zeros(total, dtype=np.uint8)
    s = "" if rle_str is None else str(rle_str).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return mask.reshape((height, width), order="F")
    nums = [int(t) for t in re.split(r"[\s,;]+", s) if t != ""]
    if len(nums) % 2 != 0:
        raise ValueError("RLE string has an odd number of tokens")
    for start, length in zip(nums[0::2], nums[1::2]):
        if start < 1 or length <= 0 or (start - 1 + length) > total:
            raise ValueError(f"Out-of-range RLE run ({start}, {length}) for size {(height, width)}")
        mask[start - 1 : start - 1 + length] = 1
    return mask.reshape((height, width), order="F")


def mask_to_rle(mask: np.ndarray) -> str:
    """Encode a 2D binary (0/1) mask into a column-major, 1-based RLE string."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or not np.isin(arr, [0, 1]).all():
        raise ValueError("Predicted mask must be 2D and contain only 0/1")
    pixels = arr.astype(np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(v) for pair in zip(starts, lengths) for v in pair)


def compute_mask_metrics_from_counts(
    tp: int,
    pred_count: int,
    gt_count: int,
    total_pixels: int,
) -> dict[str, float | int]:
    """Compute per-image IoU, Recall, composite score, and background FP stats from pixel counts."""
    if total_pixels <= 0:
        raise ValueError(f"total_pixels must be positive, got {total_pixels}")
    union = pred_count + gt_count - tp
    if pred_count == 0 and gt_count == 0:
        iou = 1.0
        recall = 1.0
    elif pred_count == 0 or gt_count == 0:
        iou = 0.0
        recall = 0.0
    else:
        iou = tp / union
        recall = tp / gt_count

    score = SCORE_IOU_WEIGHT * iou + SCORE_RECALL_WEIGHT * recall
    fp = pred_count - tp
    fn = gt_count - tp
    tn = total_pixels - tp - fp - fn
    negatives = fp + tn
    return {
        "iou": float(iou),
        "recall": float(recall),
        "score": float(score),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "gt_area_ratio": float(gt_count / total_pixels),
        "pred_area_ratio": float(pred_count / total_pixels),
        "fp_area_ratio": float(fp / total_pixels),
        "bg_fpr": float(fp / negatives) if negatives > 0 else 0.0,
    }


def compute_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float | int]:
    """Compute per-image evaluation metrics for two 2D binary masks of identical shape."""
    pred = np.asarray(pred_mask).astype(bool)
    gt = np.asarray(gt_mask).astype(bool)
    if pred.ndim != 2 or gt.ndim != 2 or pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")
    tp = int(np.count_nonzero(pred & gt))
    pred_count = int(np.count_nonzero(pred))
    gt_count = int(np.count_nonzero(gt))
    return compute_mask_metrics_from_counts(tp, pred_count, gt_count, int(gt.size))


def run_metric_unit_tests() -> dict[str, Any]:
    """Run boundary unit tests for the scoring function and RLE round-trip encoding."""
    cases: list[dict[str, Any]] = []

    def check_case(name: str, pred: np.ndarray, gt: np.ndarray, expected_iou: float, expected_recall: float) -> None:
        m = compute_mask_metrics(pred, gt)
        expected_score = SCORE_IOU_WEIGHT * expected_iou + SCORE_RECALL_WEIGHT * expected_recall
        passed = (
            abs(m["iou"] - expected_iou) < 1e-12
            and abs(m["recall"] - expected_recall) < 1e-12
            and abs(m["score"] - expected_score) < 1e-12
        )
        cases.append({
            "name": name,
            "expected": {"iou": expected_iou, "recall": expected_recall, "score": expected_score},
            "actual": {"iou": m["iou"], "recall": m["recall"], "score": m["score"]},
            "passed": passed,
        })
        if not passed:
            raise AssertionError(f"Unit test failed for {name}: {cases[-1]}")

    # 1. Perfect overlap
    gt_nonempty = np.array([[0, 1, 1], [0, 1, 0]], dtype=np.uint8)
    check_case("perfect_overlap", gt_nonempty.copy(), gt_nonempty, 1.0, 1.0)

    # 2. Completely disjoint non-empty
    pred_disjoint = np.array([[1, 0, 0], [1, 0, 1]], dtype=np.uint8)
    check_case("completely_disjoint", pred_disjoint, gt_nonempty, 0.0, 0.0)

    # 3. Both empty
    empty = np.zeros((4, 5), dtype=np.uint8)
    check_case("both_empty", empty, empty, 1.0, 1.0)

    # 4a. Only prediction empty
    check_case("only_pred_empty", np.zeros_like(gt_nonempty), gt_nonempty, 0.0, 0.0)

    # 4b. Only ground truth empty
    check_case("only_gt_empty", gt_nonempty, np.zeros_like(gt_nonempty), 0.0, 0.0)

    # 5. RLE checks (including TestTemplate check and non-square round-trip)
    template_mask = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.uint8)
    template_rle = mask_to_rle(template_mask)
    template_decoded = decode_rle(template_rle, 2, 5)
    rle_cases = [
        ("template_example", template_rle == "5 1 7 1 9 2" and np.array_equal(template_decoded, template_mask)),
        ("empty_mask_rle", mask_to_rle(empty) == "" and np.array_equal(decode_rle("", 4, 5), empty)),
        ("nonsquare_roundtrip", np.array_equal(decode_rle(mask_to_rle(pred_disjoint), 2, 3), pred_disjoint)),
    ]
    for name, ok in rle_cases:
        cases.append({"name": name, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"RLE unit test failed: {name}")

    return {"all_passed": all(c["passed"] for c in cases), "cases": cases}


def read_archive_labels_and_images(archive_path: Path) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Read train.csv rows and train/images/*.webp ZIP member paths from the course ZIP."""
    csv.field_size_limit(10_000_000)
    with ZipFile(archive_path) as archive:
        labels_members = [
            name for name in archive.namelist()
            if PurePosixPath(name).name == "train.csv" and not name.startswith("__MACOSX/")
        ]
        if len(labels_members) != 1:
            raise ValueError(f"Expected 1 train.csv in archive, found {labels_members}")
        labels_member = labels_members[0]
        parent = str(PurePosixPath(labels_member).parent)
        prefix = "" if parent == "." else f"{parent}/"
        img_prefix = f"{prefix}train/images/"

        rows: dict[str, dict[str, str]] = {}
        with io.TextIOWrapper(archive.open(labels_member), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                image_id = row["ID"]
                if image_id in rows:
                    raise ValueError(f"Repeated ID in archive train.csv: {image_id}")
                rows[image_id] = row

        image_map: dict[str, str] = {}
        for name in archive.namelist():
            if name.startswith(img_prefix) and name.lower().endswith(".webp") and not name.startswith("__MACOSX/"):
                stem = PurePosixPath(name).stem
                if stem in image_map:
                    raise ValueError(f"Repeated image stem in archive: {stem}")
                image_map[stem] = name

        if set(rows) != set(image_map):
            raise ValueError("Mismatch between train.csv IDs and train/images/*.webp in archive")
    return rows, image_map


def verify_splits(split_dir: Path, archive_path: Path | None = None) -> dict[str, Any]:
    """Verify split sizes, zero ID/group overlap, leading-zero preservation, and archive alignment."""
    splits: dict[str, pd.DataFrame] = {}
    id_sets: dict[str, set[str]] = {}
    group_sets: dict[str, set[str]] = {}
    summary: dict[str, Any] = {"split_dir": str(split_dir), "splits": {}, "overlaps": {}}

    for name, expected_count in EXPECTED_SPLIT_COUNTS.items():
        path = split_dir / f"{name}_split.csv"
        df = pd.read_csv(path, dtype={"ID": str, "group": str}, keep_default_na=False)
        if len(df) != expected_count:
            raise AssertionError(f"{path} has {len(df)} rows, expected {expected_count}")
        if list(df["split"].unique()) != [name]:
            raise AssertionError(f"{path} has unexpected split column values: {df['split'].unique()}")
        if not df["ID"].str.fullmatch(r"\d{6}").all():
            bad = df.loc[~df["ID"].str.fullmatch(r"\d{6}"), "ID"].head(5).tolist()
            raise AssertionError(f"{path} has IDs without 6-digit leading zeros: {bad}")
        if df["ID"].nunique() != expected_count:
            raise AssertionError(f"{path} has duplicate IDs")
        if df["group"].isna().any() or (df["group"] == "").any():
            raise AssertionError(f"{path} has empty group values")

        splits[name] = df
        id_sets[name] = set(df["ID"])
        group_sets[name] = set(df["group"])
        summary["splits"][name] = {
            "count": int(len(df)),
            "id_min": min(id_sets[name]),
            "id_max": max(id_sets[name]),
            "unique_groups": int(df["group"].nunique()),
            "small_lt1pct_count": int((df["area_ratio"] < SMALL_AREA_THRESHOLD).sum()),
            "mean_area_ratio": float(df["area_ratio"].mean()),
        }

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for left, right in pairs:
        id_overlap = sorted(id_sets[left] & id_sets[right])
        group_overlap = sorted(group_sets[left] & group_sets[right])
        summary["overlaps"][f"{left}_vs_{right}"] = {
            "id_overlap_count": len(id_overlap),
            "group_overlap_count": len(group_overlap),
        }
        if id_overlap or group_overlap:
            raise AssertionError(
                f"Overlap detected for {left} vs {right}: ids={id_overlap[:5]}, groups={group_overlap[:5]}"
            )

    all_split_ids = id_sets["train"] | id_sets["val"] | id_sets["test"]
    if len(all_split_ids) != 5000:
        raise AssertionError(f"Expected 5000 total unique IDs across splits, got {len(all_split_ids)}")

    if archive_path is not None:
        labels, _ = read_archive_labels_and_images(archive_path)
        if set(labels) != all_split_ids:
            raise AssertionError("Combined split IDs do not match archive train.csv IDs")
        dim_mismatches = 0
        for name, df in splits.items():
            for row in df.itertuples(index=False):
                raw = labels[row.ID]
                if (int(raw["height"]), int(raw["width"])) != (int(row.height), int(row.width)):
                    dim_mismatches += 1
        if dim_mismatches > 0:
            raise AssertionError(f"Found {dim_mismatches} dimension mismatches between splits and archive train.csv")
        summary["archive_alignment"] = {
            "archive_path": str(archive_path),
            "archive_train_count": len(labels),
            "dimension_mismatches": dim_mismatches,
            "aligned": True,
        }

    summary["passed"] = True
    return summary


def aggregate_records(
    records: list[dict[str, Any]],
    small_area_threshold: float = SMALL_AREA_THRESHOLD,
) -> dict[str, Any]:
    """Aggregate per-image metrics into overall, all-foreground reference, <1% small-region, and area buckets."""
    if not records:
        raise ValueError("Cannot aggregate empty record list")

    ious = np.array([r["iou"] for r in records], dtype=np.float64)
    recalls = np.array([r["recall"] for r in records], dtype=np.float64)
    scores = np.array([r["score"] for r in records], dtype=np.float64)
    gt_areas = np.array([r["gt_area_ratio"] for r in records], dtype=np.float64)
    pred_areas = np.array([r["pred_area_ratio"] for r in records], dtype=np.float64)
    fp_areas = np.array([r["fp_area_ratio"] for r in records], dtype=np.float64)
    bg_fprs = np.array([r["bg_fpr"] for r in records], dtype=np.float64)

    all_fg_miou = float(gt_areas.mean())
    all_fg_mrecall = 1.0
    all_fg_score = float(SCORE_IOU_WEIGHT * all_fg_miou + SCORE_RECALL_WEIGHT * all_fg_mrecall)

    small_mask = gt_areas < small_area_threshold
    if np.any(small_mask):
        small_summary = {
            "threshold_area_ratio": small_area_threshold,
            "count": int(small_mask.sum()),
            "miou": float(ious[small_mask].mean()),
            "mrecall": float(recalls[small_mask].mean()),
            "score": float(scores[small_mask].mean()),
            "mean_pred_coverage": float(pred_areas[small_mask].mean()),
            "mean_gt_coverage": float(gt_areas[small_mask].mean()),
            "mean_fp_area_ratio": float(fp_areas[small_mask].mean()),
            "mean_bg_fpr": float(bg_fprs[small_mask].mean()),
            "zero_recall_count": int((recalls[small_mask] == 0).sum()),
            "low_iou_lt005_count": int((ious[small_mask] < 0.05).sum()),
        }
    else:
        small_summary = {"threshold_area_ratio": small_area_threshold, "count": 0}

    buckets = [
        ("<1%", gt_areas < 0.01),
        ("1%-5%", (gt_areas >= 0.01) & (gt_areas < 0.05)),
        ("5%-20%", (gt_areas >= 0.05) & (gt_areas < 0.20)),
        (">=20%", gt_areas >= 0.20),
    ]
    bucket_rows = []
    for label, mask in buckets:
        if np.any(mask):
            bucket_rows.append({
                "bucket": label,
                "count": int(mask.sum()),
                "miou": float(ious[mask].mean()),
                "mrecall": float(recalls[mask].mean()),
                "score": float(scores[mask].mean()),
                "mean_pred_coverage": float(pred_areas[mask].mean()),
                "mean_fp_area_ratio": float(fp_areas[mask].mean()),
                "mean_bg_fpr": float(bg_fprs[mask].mean()),
            })

    overall_score = float(scores.mean())
    return {
        "count": len(records),
        "miou": float(ious.mean()),
        "mrecall": float(recalls.mean()),
        "score": overall_score,
        "mean_pred_coverage": float(pred_areas.mean()),
        "mean_gt_coverage": float(gt_areas.mean()),
        "mean_fp_area_ratio": float(fp_areas.mean()),
        "mean_bg_fpr": float(bg_fprs.mean()),
        "high_fp_gt10pct_count": int((fp_areas > 0.10).sum()),
        "high_fp_gt10pct_rate": float((fp_areas > 0.10).mean()),
        "all_foreground_reference": {
            "miou": all_fg_miou,
            "mrecall": all_fg_mrecall,
            "score": all_fg_score,
            "delta_score": float(overall_score - all_fg_score),
        },
        "small_region": small_summary,
        "area_buckets": bucket_rows,
    }
