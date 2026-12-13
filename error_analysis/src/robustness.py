"""Controlled perturbation experiments (Chapter 9) and ablation studies (Chapter 10)."""
from __future__ import annotations

import io
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn.functional as F

from .features import (
    ArchiveIndex,
    jpeg_evidence,
    load_v4_detail_model,
    load_v4_phase_model,
    rgb_to_ycbcr_bt601,
    tiled_predict,
    v4_postprocess,
)
from .metrics import classify_error_rules, compute_per_image_metrics


def _ycbcr_to_rgb_uint8(ycbcr: np.ndarray) -> np.ndarray:
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.round(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def apply_jpeg_recompress(rgb: np.ndarray, gt: np.ndarray, quality: int = 90) -> tuple[np.ndarray, np.ndarray]:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return out_rgb, gt


def apply_pixel_shift(rgb: np.ndarray, gt: np.ndarray, dy: int = 1, dx: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Shift both image and GT synchronously using reflect padding to test 8x8 phase dependence."""
    h, w = gt.shape
    pad_y = abs(dy)
    pad_x = abs(dx)
    r_p = np.pad(rgb, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    g_p = np.pad(gt, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
    sy = pad_y - dy
    sx = pad_x - dx
    return r_p[sy : sy + h, sx : sx + w].copy(), g_p[sy : sy + h, sx : sx + w].copy()


def apply_gaussian_blur(rgb: np.ndarray, gt: np.ndarray, sigma: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    out = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.uint8)
    return out, gt


def apply_resize_roundtrip(rgb: np.ndarray, gt: np.ndarray, scale: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    h, w = gt.shape
    nh, nw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
    im_small = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
    im_back = np.asarray(im_small.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    return im_back, gt


def apply_brightness(rgb: np.ndarray, gt: np.ndarray, factor: float = 1.1) -> tuple[np.ndarray, np.ndarray]:
    out = np.asarray(ImageEnhance.Brightness(Image.fromarray(rgb)).enhance(factor), dtype=np.uint8)
    return out, gt


def apply_color_adjust(rgb: np.ndarray, gt: np.ndarray, factor: float = 1.15) -> tuple[np.ndarray, np.ndarray]:
    out = np.asarray(ImageEnhance.Color(Image.fromarray(rgb)).enhance(factor), dtype=np.uint8)
    return out, gt


def apply_horizontal_flip(rgb: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rgb[:, ::-1].copy(), gt[:, ::-1].copy()


def apply_chroma_perturbation(
    rgb: np.ndarray, gt: np.ndarray, sigma: float = 1.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ycbcr = rgb_to_ycbcr_bt601(rgb)
    noise = rng.normal(0.0, sigma, size=(rgb.shape[0], rgb.shape[1], 2)).astype(np.float32)
    ycbcr[..., 1:] += noise
    return _ycbcr_to_rgb_uint8(ycbcr), gt


def apply_noise_injection(
    rgb: np.ndarray, gt: np.ndarray, sigma: float = 1.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=rgb.shape).astype(np.float32)
    out = np.clip(np.round(rgb.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    return out, gt


def select_stratified_subset(val_df: pd.DataFrame, n: int = 60, seed: int = 42) -> list[str]:
    """Deterministic area-stratified subset of val_split.csv for costly robustness perturbations."""
    df = val_df.sort_values(["area_ratio", "ID"]).reset_index(drop=True)
    idx = np.linspace(0, len(df) - 1, min(n, len(df)), dtype=int)
    return df.iloc[idx]["ID"].astype(str).str.zfill(6).tolist()


def run_perturbation_suite(
    reader: ArchiveIndex,
    image_ids: list[str],
    phase_model: Any | None = None,
    cut: int = 105,
    experiments: dict[str, Callable[[np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]]] | None = None,
) -> pd.DataFrame:
    """Evaluate V4 Phase under controlled image perturbations on `image_ids`."""
    if phase_model is None:
        phase_model = load_v4_phase_model()

    if experiments is None:
        experiments = {
            "Clean (Baseline)": lambda r, g, s: (r, g),
            "JPEG Recompress (Q=95)": lambda r, g, s: apply_jpeg_recompress(r, g, 95),
            "JPEG Recompress (Q=85)": lambda r, g, s: apply_jpeg_recompress(r, g, 85),
            "Pixel Shift (dy=1, dx=1)": lambda r, g, s: apply_pixel_shift(r, g, 1, 1),
            "Pixel Shift (dy=4, dx=4)": lambda r, g, s: apply_pixel_shift(r, g, 4, 4),
            "Pixel Shift (dy=8, dx=8)": lambda r, g, s: apply_pixel_shift(r, g, 8, 8),
            "Gaussian Blur (sigma=0.6)": lambda r, g, s: apply_gaussian_blur(r, g, 0.6),
            "Resize Roundtrip (0.75x)": lambda r, g, s: apply_resize_roundtrip(r, g, 0.75),
            "Brightness (+10%)": lambda r, g, s: apply_brightness(r, g, 1.10),
            "Color Saturation (+15%)": lambda r, g, s: apply_color_adjust(r, g, 1.15),
            "Horizontal Flip": lambda r, g, s: apply_horizontal_flip(r, g),
            "Chroma Noise (sigma=1.5)": lambda r, g, s: apply_chroma_perturbation(r, g, 1.5, seed=s),
            "RGB Noise (sigma=1.5)": lambda r, g, s: apply_noise_injection(r, g, 1.5, seed=s),
        }

    records: list[dict[str, Any]] = []
    # Preload clean images & masks into list per ID (streaming one image across all experiments saves disk reads)
    per_exp: dict[str, list[dict[str, Any]]] = {name: [] for name in experiments}
    for idx, image_id in enumerate(image_ids):
        rgb, gt = reader.load_image_and_mask(image_id, split="val")
        seed = 1000 + int(image_id)
        for name, fn in experiments.items():
            rgb_p, gt_p = fn(rgb, gt, seed)
            ev_p = jpeg_evidence(rgb_p)
            raw_p = tiled_predict(phase_model, ev_p, tta=False, rgb=rgb_p)
            _, mask_p = v4_postprocess(raw_p, rgb_p, evidence=ev_p, near_size=8, support_cut=90, cut=cut)
            m = compute_per_image_metrics(mask_p, gt_p, image_id=image_id)
            sat = ((rgb_p == 0) | (rgb_p == 255)).any(axis=2)
            cls_info = classify_error_rules(m, mask_p, gt_p, sat_mask=sat)
            m["error_type"] = cls_info["error_type"]
            m["ev_density_in_gt"] = float(ev_p[gt_p.astype(bool)].mean()) if np.any(gt_p) else 0.0
            m["ev_density_in_bg"] = float(ev_p[~gt_p.astype(bool)].mean()) if np.any(~gt_p.astype(bool)) else 0.0
            per_exp[name].append(m)

    clean_df = pd.DataFrame(per_exp["Clean (Baseline)"])
    clean_score = float(clean_df["score"].mean())

    summary_rows: list[dict[str, Any]] = []
    for name, rows in per_exp.items():
        df_e = pd.DataFrame(rows)
        miou = float(df_e["iou"].mean())
        mrecall = float(df_e["recall"].mean())
        score = float(df_e["score"].mean())
        top_err = df_e["error_type"].value_counts().index[0]
        summary_rows.append(
            {
                "experiment": name,
                "n_images": len(df_e),
                "miou": miou,
                "mrecall": mrecall,
                "score": score,
                "score_drop": clean_score - score,
                "mean_ev_in_gt": float(df_e["ev_density_in_gt"].mean()),
                "mean_ev_in_bg": float(df_e["ev_density_in_bg"].mean()),
                "top_error_type": top_err,
                "miss_or_under_count": int(
                    df_e["error_type"].isin(["Complete Miss", "Small Region Miss", "Under-segmentation"]).sum()
                ),
                "over_seg_count": int((df_e["error_type"] == "Over-segmentation").sum()),
            }
        )
    return pd.DataFrame(summary_rows)


@torch.inference_mode()
def predict_phase_with_zeroed_channels(
    phase_model: Any,
    rgb: np.ndarray,
    evidence: np.ndarray,
    zero_slice: slice | None = None,
    disable_hard_evidence_override: bool = False,
    tile: int = 192,
    halo: int = 16,
) -> np.ndarray:
    """Inference-time ablation helper: zero out specific channels of Phase's 40-ch input."""
    h, w = evidence.shape
    t, m = tile, halo
    h1, w1 = h + (-h) % t, w + (-w) % t
    padded_ev = np.pad(evidence, ((m, m + h1 - h), (m, m + w1 - w)), mode="symmetric")
    tiles = np.lib.stride_tricks.sliding_window_view(padded_ev, (t + 2 * m, t + 2 * m))[::t, ::t]
    rows, cols = np.nonzero(tiles.any(axis=(-1, -2)))

    colour = np.pad(rgb, ((m, m + h1 - h), (m, m + w1 - w), (0, 0)), mode="symmetric")
    colours = np.lib.stride_tricks.sliding_window_view(colour, (t + 2 * m, t + 2 * m), axis=(0, 1))[::t, ::t]
    output = np.zeros((h1, w1), np.uint8)
    dev = next(phase_model.parameters()).device
    dtype = next(phase_model.parameters()).dtype

    for off in range(0, len(rows), 32):
        ys, xs = rows[off : off + 32], cols[off : off + 32]
        arr = np.concatenate((colours[ys, xs], tiles[ys, xs, None]), axis=1)
        x = torch.from_numpy(arr).to(device=dev, dtype=dtype, memory_format=torch.channels_last)
        rgb_t = x[:, :3]
        d = F.conv2d(rgb_t, phase_model.diff, padding=1)
        sat = ((rgb_t == 0) | (rgb_t == 255)).to(d.dtype)
        strength = d[:, 4:8].abs() + d[:, 8:12].abs()
        with torch.autocast("cuda", enabled=False):
            uv = F.conv2d(rgb_t.float(), phase_model.uv.float()).round().to(d.dtype)
        c = F.conv2d(uv, phase_model.uvdiff, padding=1, groups=2)
        f = torch.cat(
            [
                x[:, 3:4].to(d.dtype) * 3,
                sat,
                d.clamp(-6, 6) / 3,
                d.clamp(-60, 60) / 30,
                (strength == 0).to(d.dtype),
                c.clamp(-3, 3),
            ],
            dim=1,
        )
        if zero_slice is not None:
            f[:, zero_slice] = 0
        f = f.contiguous(memory_format=torch.channels_last)
        a = phase_model.stem(f)
        prob = phase_model.final(torch.cat([a, phase_model.core(a)], dim=1)).float().sigmoid()
        pred = (prob[:, 0, m : m + t, m : m + t] * 255).round().byte().cpu().numpy()
        for y_idx, x_idx, p in zip(ys, xs, pred):
            output[y_idx * t : y_idx * t + t, x_idx * t : x_idx * t + t] = p
    pred_full = output[:h, :w]
    if not disable_hard_evidence_override:
        pred_full[evidence != 0] = 255
    return pred_full
