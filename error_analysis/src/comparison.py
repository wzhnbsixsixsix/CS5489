"""Cross-version model comparison (Baseline, DetecAI, GridNet V1, ColourNet V2, Context V3, Detail V4, Phase V4)."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from . import REPO_ROOT
from .features import ArchiveIndex, load_or_compute_v4_val, v4_postprocess
from .metrics import compute_per_image_metrics
from .visualization import _downsample_for_display, compute_auto_zoom_box, configure_matplotlib_fonts, make_error_map

import sys
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
from baseline_data import resized_shape  # noqa: E402
from baseline_model import ResNet34UNet, normalize_rgb  # noqa: E402
from clip_fill import fill as clip_fill_postproc  # noqa: E402
from v4_eval import saturation as saturation_mask  # noqa: E402


def load_baseline_model(device: torch.device | None = None) -> ResNet34UNet:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet34UNet()
    ckpt = REPO_ROOT / "artifacts" / "baseline" / "model.pth"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.to(dev).eval()


@torch.inference_mode()
def predict_baseline_prob(model: ResNet34UNet, rgb: np.ndarray, size: int = 384) -> np.ndarray:
    """Return native-resolution float32 probability map [0, 1] for ResNet-34 U-Net."""
    dev = next(model.parameters()).device
    h, w = rgb.shape[:2]
    sh, sw = resized_shape(h, w, size)
    resized = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.Resampling.BILINEAR))
    padded = np.zeros((3, size, size), dtype=np.uint8)
    padded[:, :sh, :sw] = resized.transpose(2, 0, 1)
    x = torch.from_numpy(padded).unsqueeze(0).to(device=dev, dtype=torch.float32)
    logits = model(normalize_rgb(x))[..., :sh, :sw]
    prob = F.interpolate(logits.float().cpu(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid()
    return prob.numpy()


def load_cached_model_prob_and_mask(
    image_id: str,
    version: str,
    reader: ArchiveIndex,
    baseline_model: ResNet34UNet | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load native-resolution `(prob_uint8, binary_mask)` for a given historical model version."""
    image_id = str(image_id).zfill(6)
    rgb, _ = reader.load_image_and_mask(image_id, split="val")

    if version == "Baseline (ResNet-34)":
        if baseline_model is None:
            baseline_model = load_baseline_model()
        p_f = predict_baseline_prob(baseline_model, rgb)
        prob_u8 = np.clip(np.round(p_f * 255.0), 0, 255).astype(np.uint8)
        return prob_u8, p_f >= 0.05  # Best submission threshold 0.05 (or 0.50)

    if version == "V1 GridNet":
        p = np.load(REPO_ROOT / "artifacts" / "native" / "probs_grid" / f"{image_id}.npy")
        return p, p >= 90  # 0.35 * 255 -> 90

    if version == "V2 ColourNet+Fill":
        p = np.load(REPO_ROOT / "artifacts" / "native" / "probs_colour4k" / f"{image_id}.npy")
        q = clip_fill_postproc(p, saturation_mask(rgb), 90)
        return q, q >= 102  # t=0.40

    if version == "V3 Context":
        from adaptive_context import candidates
        gen = candidates(image_id, "val")
        m = None
        for _ in range(4):  # v3_3 (step 3)
            m, _ = next(gen)
        q = np.load(REPO_ROOT / ".native_cache" / "ctx_val" / f"{image_id}.npy")
        return q, m

    if version == "V4 Detail":
        p = np.load(REPO_ROOT / ".native_cache" / "detail_val" / f"{image_id}.npy")
        _, _, _, ev = load_or_compute_v4_val(image_id, reader)
        q, m = v4_postprocess(p, rgb, evidence=ev, near_size=8, support_cut=90, cut=100)
        return q, m

    if version == "V4 Phase (Latest)":
        _, q, m, _ = load_or_compute_v4_val(image_id, reader)
        return q, m

    raise ValueError(f"Unsupported version: {version}")


def compare_two_versions_from_metrics(
    prev_df: pd.DataFrame,
    latest_df: pd.DataFrame,
    prev_name: str,
    latest_name: str,
    tol: float = 1e-4,
) -> pd.DataFrame:
    """Compare per-image scores between `prev_df` and `latest_df` on identical IDs."""
    a = prev_df[["ID", "iou", "recall", "score"]].rename(
        columns={"iou": "prev_iou", "recall": "prev_recall", "score": "prev_score"}
    )
    b = latest_df[["ID", "iou", "recall", "score", "error_type"]].rename(
        columns={"iou": "latest_iou", "recall": "latest_recall", "score": "latest_score"}
    )
    merged = a.merge(b, on="ID", how="inner")
    merged["prev_model"] = prev_name
    merged["latest_model"] = latest_name
    merged["score_delta"] = merged["latest_score"] - merged["prev_score"]
    merged["iou_delta"] = merged["latest_iou"] - merged["prev_iou"]
    merged["recall_delta"] = merged["latest_recall"] - merged["prev_recall"]
    merged["outcome"] = np.where(
        merged["score_delta"] > tol,
        "Improved",
        np.where(merged["score_delta"] < -tol, "Regressed", "Unchanged"),
    )
    return merged.sort_values("score_delta").reset_index(drop=True)


def plot_model_comparison_6panel(
    image_id: str,
    reader: ArchiveIndex,
    baseline_model: ResNet34UNet | None = None,
    prev_version: str = "V2 ColourNet+Fill",
    latest_version: str = "V4 Phase (Latest)",
    zoom_box: tuple[int, int, int, int] | None = None,
    save_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot: Original | Ground Truth | Baseline | Previous Model | Latest Model | Latest Error Map."""
    configure_matplotlib_fonts()
    image_id = str(image_id).zfill(6)
    rgb, gt_mask = reader.load_image_and_mask(image_id, split="val")

    _, base_mask = load_cached_model_prob_and_mask(image_id, "Baseline (ResNet-34)", reader, baseline_model=baseline_model)
    _, prev_mask = load_cached_model_prob_and_mask(image_id, prev_version, reader)
    _, latest_mask = load_cached_model_prob_and_mask(image_id, latest_version, reader)

    m_base = compute_per_image_metrics(base_mask, gt_mask, image_id)
    m_prev = compute_per_image_metrics(prev_mask, gt_mask, image_id)
    m_lat = compute_per_image_metrics(latest_mask, gt_mask, image_id)
    err_latest = make_error_map(latest_mask, gt_mask)

    if zoom_box is None:
        zoom_box = compute_auto_zoom_box(gt_mask, latest_mask)
    y0, y1, x0, x1 = zoom_box

    fig, axes = plt.subplots(2, 6, figsize=(21, 7.4), dpi=130)
    titles = [
        "Original Image",
        "Ground Truth",
        f"Baseline (t=0.05)\nScore={m_base['score']:.4f}",
        f"{prev_version}\nScore={m_prev['score']:.4f}",
        f"{latest_version}\nScore={m_lat['score']:.4f}",
        f"Latest Error Map\nDelta={m_lat['score']-m_prev['score']:+.4f}",
    ]
    top_imgs = [
        (_downsample_for_display(rgb), None),
        (_downsample_for_display(gt_mask.astype(np.uint8) * 255), "gray"),
        (_downsample_for_display(base_mask.astype(np.uint8) * 255), "gray"),
        (_downsample_for_display(prev_mask.astype(np.uint8) * 255), "gray"),
        (_downsample_for_display(latest_mask.astype(np.uint8) * 255), "gray"),
        (_downsample_for_display(err_latest), None),
    ]
    zoom_imgs = [
        (rgb[y0:y1, x0:x1], None),
        (gt_mask[y0:y1, x0:x1].astype(np.uint8) * 255, "gray"),
        (base_mask[y0:y1, x0:x1].astype(np.uint8) * 255, "gray"),
        (prev_mask[y0:y1, x0:x1].astype(np.uint8) * 255, "gray"),
        (latest_mask[y0:y1, x0:x1].astype(np.uint8) * 255, "gray"),
        (err_latest[y0:y1, x0:x1], None),
    ]

    for col, ((img, cmap), title) in enumerate(zip(top_imgs, titles)):
        ax = axes[0, col]
        ax.imshow(img, cmap=cmap) if cmap else ax.imshow(img)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    for col, (img, cmap) in enumerate(zoom_imgs):
        ax = axes[1, col]
        ax.imshow(img, cmap=cmap) if cmap else ax.imshow(img)
        if col == 0:
            ax.set_title(f"Zoom [{y0}:{y1}, {x0}:{x1}]", fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Model Evolution Comparison — ID: {image_id}", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
