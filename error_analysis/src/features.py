"""Dataset archive reader, V4 exact forensic feature extraction, and image-level descriptors."""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from . import (
    ARCHIVE_PATH,
    MASK_CACHE_DIR,
    PROB_CACHE_DIR,
    REPO_ROOT,
)
from .metrics import decode_rle

csv.field_size_limit(20_000_000)

# Allow importing existing CS5489 modules without modifying them
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jpeg_grid import evidence as jpeg_evidence, valid_colours  # noqa: E402
from clip_fill import fill as clip_fill_postproc  # noqa: E402
from v4_eval import near as near_evidence_mask, saturation as saturation_mask  # noqa: E402
from phase_v4 import Phase  # noqa: E402
from detail_v4 import Detail  # noqa: E402
from grid_model import GridNet, ColourNet  # noqa: E402
from grid_predict import predict as tiled_predict  # noqa: E402


class ArchiveIndex:
    """Lazy, memory-safe reader for CS5489 ZIP archive and frozen split CSVs."""

    def __init__(self, archive_path: Path = ARCHIVE_PATH) -> None:
        self.archive_path = Path(archive_path)
        self._zip: zipfile.ZipFile | None = None
        self.train_split = pd.read_csv(
            REPO_ROOT / "data_split" / "train_split.csv", dtype={"ID": str, "group": str}, keep_default_na=False
        )
        self.val_split = pd.read_csv(
            REPO_ROOT / "data_split" / "val_split.csv", dtype={"ID": str, "group": str}, keep_default_na=False
        )
        self.test_split = pd.read_csv(
            REPO_ROOT / "data_split" / "test_split.csv", dtype={"ID": str, "group": str}, keep_default_na=False
        )
        self._train_rows: dict[str, dict[str, str]] | None = None
        self._public_rows: dict[str, dict[str, str]] | None = None
        self._train_paths: dict[str, str] | None = None
        self._public_paths: dict[str, str] | None = None

    def _get_zip(self) -> zipfile.ZipFile:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.archive_path)
        return self._zip

    def _ensure_index(self) -> None:
        if self._train_rows is not None:
            return
        z = self._get_zip()
        files = [n for n in z.namelist() if not n.startswith("__MACOSX/")]
        self._train_paths = {
            Path(n).stem: n for n in files if "/train/images/" in n and n.endswith(".webp")
        }
        self._public_paths = {
            Path(n).stem: n for n in files if "/test/images/" in n and n.endswith(".webp")
        }
        train_csv = [n for n in files if Path(n).name == "train.csv"][0]
        test_csv = [n for n in files if Path(n).name == "test.csv"][0]
        with io.TextIOWrapper(z.open(train_csv), encoding="utf-8-sig") as f:
            self._train_rows = {r["ID"]: r for r in csv.DictReader(f)}
        with io.TextIOWrapper(z.open(test_csv), encoding="utf-8-sig") as f:
            self._public_rows = {r["ID"]: r for r in csv.DictReader(f)}

    def public_ids(self) -> list[str]:
        self._ensure_index()
        return sorted(self._public_rows.keys())

    def get_split_df(self, split: str) -> pd.DataFrame:
        if split == "train":
            return self.train_split.copy()
        if split == "val":
            return self.val_split.copy()
        if split == "test":
            return self.test_split.copy()
        if split == "public":
            self._ensure_index()
            rows = [
                {
                    "ID": k,
                    "split": "public",
                    "height": int(v["height"]),
                    "width": int(v["width"]),
                }
                for k, v in sorted(self._public_rows.items())
            ]
            return pd.DataFrame(rows)
        raise ValueError(f"Unknown split: {split}")

    def load_image_and_mask(self, image_id: str, split: str = "train") -> tuple[np.ndarray, np.ndarray | None]:
        """Load native-resolution RGB uint8 image and optional 0/1 GT mask."""
        self._ensure_index()
        z = self._get_zip()
        is_pub = (split == "public") or (image_id in self._public_paths and image_id not in self._train_paths)
        if is_pub:
            row = self._public_rows[image_id]
            h, w = int(row["height"]), int(row["width"])
            with Image.open(io.BytesIO(z.read(self._public_paths[image_id]))) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            assert rgb.shape[:2] == (h, w)
            return rgb, None
        row = self._train_rows[image_id]
        h, w = int(row["height"]), int(row["width"])
        with Image.open(io.BytesIO(z.read(self._train_paths[image_id]))) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert rgb.shape[:2] == (h, w)
        mask = decode_rle(row["annotation"], h, w)
        return rgb, mask

    def load_image_meta(self, image_id: str, split: str = "train") -> dict[str, Any]:
        self._ensure_index()
        if split == "public" or (image_id in self._public_rows and image_id not in self._train_rows):
            r = self._public_rows[image_id]
            return {"ID": image_id, "height": int(r["height"]), "width": int(r["width"]), "split": "public"}
        r = self._train_rows[image_id]
        return {"ID": image_id, "height": int(r["height"]), "width": int(r["width"]), "split": split}

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_v4_phase_model(device: torch.device | None = None) -> Phase:
    """Load the frozen CS5489 V4 Phase model (`artifacts/native/phase_6000.pt`)."""
    dev = device or resolve_device()
    m = Phase()
    ckpt = REPO_ROOT / "artifacts" / "native" / "phase_6000.pt"
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    uv = m.uv.clone()
    if dev.type == "cuda":
        m = m.eval().to(dev, dtype=torch.float16, memory_format=torch.channels_last)
        m.uv = uv.to(dev)
    else:
        m = m.eval().to(dev)
        m.uv = uv.to(dev)
    return m


def load_v4_detail_model(device: torch.device | None = None) -> Detail:
    dev = device or resolve_device()
    m = Detail()
    ckpt = REPO_ROOT / "artifacts" / "native" / "detail_8200.pt"
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    if dev.type == "cuda":
        return m.eval().to(dev, dtype=torch.float16, memory_format=torch.channels_last)
    return m.eval().to(dev)


def v4_postprocess(
    raw_prob: np.ndarray,
    rgb: np.ndarray,
    evidence: np.ndarray | None = None,
    near_size: int = 8,
    support_cut: int = 90,
    cut: int = 105,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply frozen V4 postprocessing (`near(8)` suppression + `clip_fill(90)`) and threshold."""
    ev = jpeg_evidence(rgb) if evidence is None else evidence
    prob = raw_prob
    if near_size and near_size > 0:
        allowed = near_evidence_mask(ev, near_size)
        prob = np.where(allowed, prob, np.uint8(0))
    if support_cut is not None and support_cut <= 100:
        sat = saturation_mask(rgb)
        prob = clip_fill_postproc(prob, sat, support_cut)
    mask = prob >= cut
    return prob, mask


def load_or_compute_v4_val(
    image_id: str,
    reader: ArchiveIndex,
    model: Phase | None = None,
    cut: int = 105,
    save_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(raw_prob, refined_prob, pred_mask, evidence)` for a validation image.

    Reuses `error_analysis/cache/` first, then `.native_cache/phase_val/` and `.native_cache/val/`,
    and only runs Phase GPU inference if no cached map exists.
    """
    PROB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prob_npz = PROB_CACHE_DIR / f"{image_id}.npz"
    mask_npz = MASK_CACHE_DIR / f"{image_id}.npz"

    rgb, _ = reader.load_image_and_mask(image_id, split="val")

    # Evidence lookup (reuse .native_cache/val if present)
    native_val_npz = REPO_ROOT / ".native_cache" / "val" / f"{image_id}.npz"
    if native_val_npz.is_file():
        with np.load(native_val_npz) as z:
            h, w = z["shape"]
            ev = np.unpackbits(z["x"], count=int(h) * int(w)).reshape(int(h), int(w))
    else:
        valid_colours()
        ev = jpeg_evidence(rgb)

    if prob_npz.is_file():
        with np.load(prob_npz) as z:
            raw_prob = z["raw"]
            refined_prob = z["refined"]
    else:
        native_phase = REPO_ROOT / ".native_cache" / "phase_val" / f"{image_id}.npy"
        if native_phase.is_file():
            raw_prob = np.load(native_phase)
        else:
            if model is None:
                model = load_v4_phase_model()
            raw_prob = tiled_predict(model, ev, tta=False, rgb=rgb)
        refined_prob, _ = v4_postprocess(raw_prob, rgb, evidence=ev, near_size=8, support_cut=90, cut=cut)
        if save_cache:
            tmp = prob_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, raw=raw_prob, refined=refined_prob)
            tmp.replace(prob_npz)

    if mask_npz.is_file():
        with np.load(mask_npz) as z:
            h, w = z["shape"]
            pred_mask = np.unpackbits(z["mask"], count=int(h) * int(w)).reshape(int(h), int(w)).astype(bool)
    else:
        pred_mask = refined_prob >= cut
        if save_cache:
            tmp_m = mask_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_m, shape=np.array(pred_mask.shape), mask=np.packbits(pred_mask))
            tmp_m.replace(mask_npz)

    return raw_prob, refined_prob, pred_mask, ev


def rgb_to_ycbcr_bt601(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB [0,255] to float32 YCbCr (BT.601 full-range JPEG)."""
    arr = rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=-1)


def compute_phase_40_channels(
    rgb: np.ndarray,
    evidence: np.ndarray | None = None,
    phase_model: Phase | None = None,
) -> dict[str, np.ndarray]:
    """Compute the exact 40 input channels used by V4 Phase model and interpretable summaries."""
    ev = jpeg_evidence(rgb) if evidence is None else evidence
    if phase_model is None:
        phase_model = Phase()
    t_rgb = torch.from_numpy(np.array(rgb, copy=True).transpose(2, 0, 1)).float().unsqueeze(0)
    t_ev = torch.from_numpy(ev.astype(np.float32))[None, None]
    with torch.no_grad():
        d = F.conv2d(t_rgb, phase_model.diff.float(), padding=1)
        sat = ((t_rgb == 0) | (t_rgb == 255)).float()
        strength = d[:, 4:8].abs() + d[:, 8:12].abs()
        uv = F.conv2d(t_rgb, phase_model.uv.float()).round()
        c = F.conv2d(uv, phase_model.uvdiff.float(), padding=1, groups=2)
        feats = torch.cat(
            [
                t_ev * 3.0,
                sat,
                d.clamp(-6, 6) / 3.0,
                d.clamp(-60, 60) / 30.0,
                (strength == 0).float(),
                c.clamp(-3, 3),
            ],
            dim=1,
        )[0].numpy()

    return {
        "channels_40": feats,
        "evidence": ev,
        "saturation_any": sat[0].any(dim=0).numpy(),
        "lum_grad_fine": np.abs(feats[4:8]).mean(axis=0),
        "chroma_grad_fine": np.abs(feats[8:16]).mean(axis=0),
        "zero_chroma_grad": feats[31],
        "uv_phase_diff": np.abs(feats[32:40]).mean(axis=0),
    }


def extract_phase_cnn_features(
    phase_model: Phase,
    rgb: np.ndarray,
    evidence: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract intermediate CNN feature maps (`stem`, `core`, `prob`) on an RGB+evidence crop."""
    h, w = evidence.shape
    pad_h, pad_w = (-h) % 8, (-w) % 8
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
        evidence = np.pad(evidence, ((0, pad_h), (0, pad_w)), mode="symmetric")
    dev = next(phase_model.parameters()).device
    dtype = next(phase_model.parameters()).dtype
    x_arr = np.concatenate([rgb.transpose(2, 0, 1), evidence[None]], axis=0)[None]
    x = torch.from_numpy(x_arr).to(device=dev, dtype=dtype, memory_format=torch.channels_last)
    with torch.inference_mode():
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
        ).contiguous(memory_format=torch.channels_last)
        stem_act = phase_model.stem(f)
        core_act = phase_model.core(stem_act)
        logits = phase_model.final(torch.cat([stem_act, core_act], dim=1))
        prob = logits.float().sigmoid()[0, 0, :h, :w].cpu().numpy()
    return {
        "stem_l2": np.linalg.norm(stem_act[0].float().cpu().numpy(), axis=0)[:h, :w],
        "core_l2": np.linalg.norm(core_act[0].float().cpu().numpy(), axis=0)[:h, :w],
        "stem_mean": stem_act[0].float().mean(dim=0).cpu().numpy()[:h, :w],
        "core_mean": core_act[0].float().mean(dim=0).cpu().numpy()[:h, :w],
        "prob": prob,
    }


def high_pass_residual(rgb: np.ndarray) -> np.ndarray:
    """3x3 zero-sum high-pass noise residual magnitude."""
    gray = rgb.astype(np.float32).mean(axis=2)
    padded = np.pad(gray, 1, mode="reflect")
    blur = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    ) / 9.0
    return np.abs(gray - blur)


def fft_high_freq_energy(rgb: np.ndarray, crop_size: int = 256) -> tuple[np.ndarray, float]:
    """Compute centered 2D FFT log-magnitude spectrum and high-frequency energy ratio."""
    h, w, _ = rgb.shape
    gray = rgb.astype(np.float32).mean(axis=2)
    if min(h, w) > crop_size:
        y0 = (h - crop_size) // 2
        x0 = (w - crop_size) // 2
        patch = gray[y0 : y0 + crop_size, x0 : x0 + crop_size]
    else:
        patch = gray
    f = np.fft.fftshift(np.fft.fft2(patch - patch.mean()))
    mag = np.abs(f)
    log_mag = np.log1p(mag)
    cy, cx = mag.shape[0] // 2, mag.shape[1] // 2
    yy, xx = np.ogrid[: mag.shape[0], : mag.shape[1]]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_cut = 0.25 * min(mag.shape)
    hf_ratio = float((mag[r >= r_cut] ** 2).sum() / max(1e-12, (mag ** 2).sum()))
    return log_mag, hf_ratio


def jpeg_blockiness_score(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Ratio of 8-pixel JPEG grid boundary gradient to non-boundary gradient."""
    gray = rgb[..., 0].astype(np.int16) + 2 * rgb[..., 1].astype(np.int16) + rgb[..., 2].astype(np.int16)
    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    gx_b = (np.arange(dx.shape[1]) % 8) == 7
    gy_b = (np.arange(dy.shape[0]) % 8) == 7
    if mask is not None:
        mx = mask[:, 1:] & mask[:, :-1]
        my = mask[1:, :] & mask[:-1, :]
        b_sum = int(dx[:, gx_b][mx[:, gx_b]].sum()) + int(dy[gy_b, :][my[gy_b, :]].sum())
        b_cnt = int(np.count_nonzero(mx[:, gx_b])) + int(np.count_nonzero(my[gy_b, :]))
        all_sum = int(dx[mx].sum()) + int(dy[my].sum())
        all_cnt = int(np.count_nonzero(mx)) + int(np.count_nonzero(my))
        n_sum, n_cnt = all_sum - b_sum, all_cnt - b_cnt
        if b_cnt == 0 or n_cnt == 0:
            return 1.0
        return float((b_sum / b_cnt) / max(1e-6, n_sum / n_cnt))
    b_sum = int(dx[:, gx_b].sum()) + int(dy[gy_b, :].sum())
    b_cnt = dx[:, gx_b].size + dy[gy_b, :].size
    all_sum = int(dx.sum()) + int(dy.sum())
    all_cnt = dx.size + dy.size
    n_sum, n_cnt = all_sum - b_sum, all_cnt - b_cnt
    if b_cnt == 0 or n_cnt == 0:
        return 1.0
    return float((b_sum / b_cnt) / max(1e-6, n_sum / n_cnt))


def compute_image_descriptors(
    rgb: np.ndarray,
    gt_mask: np.ndarray | None = None,
    evidence: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute dataset-exploration & forensic descriptors for one image (fast exact+strided)."""
    ev = jpeg_evidence(rgb) if evidence is None else evidence
    sat_clip = ((rgb == 0) | (rgb == 255)).any(axis=2)

    # Single-pass integer blockiness at native resolution using stride-8 slicing
    gray_i = rgb[..., 0].astype(np.int16) + 2 * rgb[..., 1].astype(np.int16) + rgb[..., 2].astype(np.int16)
    dx = np.abs(gray_i[:, 1:] - gray_i[:, :-1])
    dy = np.abs(gray_i[1:, :] - gray_i[:-1, :])
    dx_b, dy_b = dx[:, 7::8], dy[7::8, :]
    b_sum_all = int(dx_b.sum()) + int(dy_b.sum())
    b_cnt_all = dx_b.size + dy_b.size
    n_sum_all = (int(dx.sum()) + int(dy.sum())) - b_sum_all
    n_cnt_all = (dx.size + dy.size) - b_cnt_all
    block_all = float((b_sum_all / max(1, b_cnt_all)) / max(1e-6, n_sum_all / max(1, n_cnt_all)))

    # Stride large images to <=1024px for global color/frequency/noise statistics
    h, w = rgb.shape[:2]
    step = max(1, max(h, w) // 1024)
    rgb_s = rgb[::step, ::step]
    ycbcr = rgb_to_ycbcr_bt601(rgb_s)
    r_s, g_s, b_s = rgb_s[..., 0], rgb_s[..., 1], rgb_s[..., 2]
    max_c = np.maximum(np.maximum(r_s, g_s), b_s).astype(np.float32)
    min_c = np.minimum(np.minimum(r_s, g_s), b_s).astype(np.float32)
    sat_hsv = np.where(max_c > 0, (max_c - min_c) / np.maximum(1.0, max_c), 0.0)

    hp_s = high_pass_residual(rgb_s)
    _, hf_ratio = fft_high_freq_energy(rgb_s, crop_size=256)
    cb_lap = np.abs(ycbcr[1:-1, 1:-1, 1] - 0.25 * (ycbcr[:-2, 1:-1, 1] + ycbcr[2:, 1:-1, 1] + ycbcr[1:-1, :-2, 1] + ycbcr[1:-1, 2:, 1]))
    y_lap = np.abs(ycbcr[1:-1, 1:-1, 0] - 0.25 * (ycbcr[:-2, 1:-1, 0] + ycbcr[2:, 1:-1, 0] + ycbcr[1:-1, :-2, 0] + ycbcr[1:-1, 2:, 0]))
    chroma_y_lap_ratio = float(cb_lap.mean() / max(1e-6, y_lap.mean()))

    out = {
        "mean_r": float(r_s.mean()),
        "mean_g": float(g_s.mean()),
        "mean_b": float(b_s.mean()),
        "mean_y": float(ycbcr[..., 0].mean()),
        "std_y": float(ycbcr[..., 0].std()),
        "mean_cb": float(ycbcr[..., 1].mean()),
        "mean_cr": float(ycbcr[..., 2].mean()),
        "mean_hsv_sat": float(sat_hsv.mean()),
        "clip_sat_ratio": float(sat_clip.mean()),
        "evidence_ratio": float(ev.mean()),
        "hp_residual_mean": float(hp_s.mean()),
        "fft_hf_ratio": float(hf_ratio),
        "jpeg_blockiness": float(block_all),
        "chroma_y_lap_ratio": chroma_y_lap_ratio,
    }

    if gt_mask is not None and np.any(gt_mask):
        gt = gt_mask.astype(bool)
        bg = ~gt
        gt_cnt = int(np.count_nonzero(gt))
        bg_cnt = gt.size - gt_cnt
        ev_gt_cnt = int(np.count_nonzero(ev & gt))
        ev_all_cnt = int(np.count_nonzero(ev))
        sat_gt_cnt = int(np.count_nonzero(sat_clip & gt))
        sat_all_cnt = int(np.count_nonzero(sat_clip))
        out["ev_in_gt"] = float(ev_gt_cnt / max(1, gt_cnt))
        out["ev_in_bg"] = float((ev_all_cnt - ev_gt_cnt) / max(1, bg_cnt)) if bg_cnt > 0 else 0.0
        out["sat_in_gt"] = float(sat_gt_cnt / max(1, gt_cnt))
        out["sat_in_bg"] = float((sat_all_cnt - sat_gt_cnt) / max(1, bg_cnt)) if bg_cnt > 0 else 0.0

        gt_s = gt[::step, ::step]
        bg_s = ~gt_s
        out["hp_in_gt"] = float(hp_s[gt_s].mean()) if np.any(gt_s) else float(hp_s.mean())
        out["hp_in_bg"] = float(hp_s[bg_s].mean()) if np.any(bg_s) else 0.0
        out["y_in_gt"] = float(ycbcr[..., 0][gt_s].mean()) if np.any(gt_s) else float(ycbcr[..., 0].mean())
        out["y_in_bg"] = float(ycbcr[..., 0][bg_s].mean()) if np.any(bg_s) else 0.0

        # Blockiness in GT vs BG via stride-8 boundary slices
        mx = gt[:, 1:] & gt[:, :-1]
        my = gt[1:, :] & gt[:-1, :]
        b_sum_g = int(dx_b[mx[:, 7::8]].sum()) + int(dy_b[my[7::8, :]].sum())
        b_cnt_g = int(np.count_nonzero(mx[:, 7::8])) + int(np.count_nonzero(my[7::8, :]))
        all_sum_g = int(dx[mx].sum()) + int(dy[my].sum())
        all_cnt_g = int(np.count_nonzero(mx)) + int(np.count_nonzero(my))
        n_sum_g, n_cnt_g = all_sum_g - b_sum_g, all_cnt_g - b_cnt_g
        out["blockiness_in_gt"] = float((b_sum_g / b_cnt_g) / max(1e-6, n_sum_g / n_cnt_g)) if (b_cnt_g and n_cnt_g) else 1.0

        mx_b = bg[:, 1:] & bg[:, :-1]
        my_b = bg[1:, :] & bg[:-1, :]
        b_sum_bg = int(dx_b[mx_b[:, 7::8]].sum()) + int(dy_b[my_b[7::8, :]].sum())
        b_cnt_bg = int(np.count_nonzero(mx_b[:, 7::8])) + int(np.count_nonzero(my_b[7::8, :]))
        all_sum_bg = int(dx[mx_b].sum()) + int(dy[my_b].sum())
        all_cnt_bg = int(np.count_nonzero(mx_b)) + int(np.count_nonzero(my_b))
        n_sum_bg, n_cnt_bg = all_sum_bg - b_sum_bg, all_cnt_bg - b_cnt_bg
        out["blockiness_in_bg"] = float((b_sum_bg / b_cnt_bg) / max(1e-6, n_sum_bg / n_cnt_bg)) if (b_cnt_bg and n_cnt_bg) else 1.0
    return out


def compute_dhash64(rgb: np.ndarray) -> int:
    """64-bit difference hash (dHash) for fast duplicate/near-duplicate screening."""
    im = Image.fromarray(rgb).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.ravel()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return val
