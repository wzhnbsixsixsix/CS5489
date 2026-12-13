"""6-panel Bad Case Gallery, Error Map rendering, ROI zoom, and forensic feature visualization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .features import (
    ArchiveIndex,
    compute_phase_40_channels,
    extract_phase_cnn_features,
    fft_high_freq_energy,
    high_pass_residual,
    load_or_compute_v4_val,
    rgb_to_ycbcr_bt601,
)
from .metrics import normalize_error_filter


def configure_matplotlib_fonts() -> None:
    """Configure matplotlib fonts cleanly without missing-glyph warnings where possible."""
    import matplotlib.font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    for name in [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def make_error_map(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """Return RGB uint8 Error Map: Green=TP, Red=FP, Blue=FN, Black=TN."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    h, w = gt.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    tp = pred & gt
    fp = pred & (~gt)
    fn = (~pred) & gt
    out[tp] = (0, 215, 0)
    out[fp] = (235, 45, 45)
    out[fn] = (45, 115, 255)
    return out


def _mask_outline(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return np.zeros_like(m)
    eroded = ndimage.binary_erosion(m, structure=np.ones((2 * thickness + 1, 2 * thickness + 1), dtype=bool), border_value=0)
    return m ^ eroded


def make_overlay(rgb: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """Overlay error colors semi-transparently onto RGB + sharp GT (cyan) and Pred (yellow) outlines."""
    base = rgb.astype(np.float32)
    err = make_error_map(pred_mask, gt_mask).astype(np.float32)
    active = (np.asarray(pred_mask, dtype=bool) | np.asarray(gt_mask, dtype=bool))
    out = base.copy()
    out[active] = 0.58 * base[active] + 0.42 * err[active]

    step = max(1, int(np.ceil(max(rgb.shape[:2]) / 800)))
    gt_edge = _mask_outline(gt_mask, thickness=step)
    pred_edge = _mask_outline(pred_mask, thickness=step)
    out[gt_edge] = (0, 255, 255)
    out[pred_edge] = (255, 230, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_auto_zoom_box(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    pad: int = 48,
    min_size: int = 192,
) -> tuple[int, int, int, int]:
    """Find a tight bounding box (y0, y1, x0, x1) centered on errors or foreground."""
    h, w = gt_mask.shape
    err = np.asarray(pred_mask, dtype=bool) ^ np.asarray(gt_mask, dtype=bool)
    target = err if np.any(err) else (np.asarray(gt_mask, dtype=bool) | np.asarray(pred_mask, dtype=bool))
    if not np.any(target):
        cy, cx = h // 2, w // 2
        half = min(min_size // 2, h // 2, w // 2)
        return max(0, cy - half), min(h, cy + half), max(0, cx - half), min(w, cx + half)

    # Focus on the densest error cluster if errors are spread out
    ys, xs = np.where(target)
    if err.any():
        # Pick median error coordinate when errors are huge, or bbox when localized
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        if (y_max - y_min) > h * 0.65 or (x_max - x_min) > w * 0.65:
            cy, cx = int(np.median(ys)), int(np.median(xs))
            half = max(min_size, min(h, w) // 3) // 2
            y0, y1 = max(0, cy - half), min(h, cy + half)
            x0, x1 = max(0, cx - half), min(w, cx + half)
            return y0, y1, x0, x1
    else:
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

    y0 = max(0, y_min - pad)
    y1 = min(h, y_max + pad + 1)
    x0 = max(0, x_min - pad)
    x1 = min(w, x_max + pad + 1)

    # Ensure minimum crop size for readability
    if (y1 - y0) < min_size and h >= min_size:
        cy = (y0 + y1) // 2
        y0 = max(0, min(h - min_size, cy - min_size // 2))
        y1 = y0 + min_size
    if (x1 - x0) < min_size and w >= min_size:
        cx = (x0 + x1) // 2
        x0 = max(0, min(w - min_size, cx - min_size // 2))
        x1 = x0 + min_size
    return int(y0), int(y1), int(x0), int(x1)


def _downsample_for_display(arr: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = arr.shape[:2]
    if max(h, w) <= max_side:
        return arr
    scale = max_side / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    pil_mode = Image.Resampling.NEAREST if arr.dtype == bool or arr.ndim == 2 and arr.max() <= 1 else Image.Resampling.BILINEAR
    if arr.dtype == bool:
        im = Image.fromarray(arr.astype(np.uint8) * 255)
        return np.asarray(im.resize((nw, nh), Image.Resampling.NEAREST)) > 127
    return np.asarray(Image.fromarray(arr).resize((nw, nh), pil_mode))


def plot_6_panel(
    image_id: str,
    rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    prob_map: np.ndarray,
    metrics_dict: dict[str, Any],
    error_type: str | None = None,
    zoom_box: tuple[int, int, int, int] | None = None,
    include_zoom_row: bool = True,
    save_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot the required 6-panel view (+ optional native-res ROI zoom row)."""
    configure_matplotlib_fonts()
    err_map = make_error_map(pred_mask, gt_mask)
    overlay = make_overlay(rgb, pred_mask, gt_mask)

    if include_zoom_row and zoom_box is None:
        zoom_box = compute_auto_zoom_box(gt_mask, pred_mask)

    n_rows = 2 if (include_zoom_row and zoom_box is not None) else 1
    fig, axes = plt.subplots(n_rows, 6, figsize=(21, 3.8 * n_rows), dpi=130)
    if n_rows == 1:
        axes = axes[None, :]

    rgb_d = _downsample_for_display(rgb)
    gt_d = _downsample_for_display(gt_mask.astype(np.uint8) * 255)
    pred_d = _downsample_for_display(pred_mask.astype(np.uint8) * 255)
    prob_d = _downsample_for_display(prob_map)
    err_d = _downsample_for_display(err_map)
    ov_d = _downsample_for_display(overlay)

    titles = [
        "Original Image",
        "Ground Truth",
        "Prediction",
        "Probability Map",
        "Error Map (G=TP, R=FP, B=FN)",
        "Overlay (GT=Cyan, Pred=Yellow)",
    ]
    panels_top = [
        (rgb_d, None),
        (gt_d, "gray"),
        (pred_d, "gray"),
        (prob_d, "inferno"),
        (err_d, None),
        (ov_d, None),
    ]
    for col, ((img, cmap), title) in enumerate(zip(panels_top, titles)):
        ax = axes[0, col]
        if cmap == "inferno":
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        elif cmap is not None:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(img)
        if col == 0 and zoom_box is not None and include_zoom_row:
            h, w = rgb.shape[:2]
            sy = rgb_d.shape[0] / h
            sx = rgb_d.shape[1] / w
            y0, y1, x0, x1 = zoom_box
            rect = plt.Rectangle(
                (x0 * sx, y0 * sy),
                (x1 - x0) * sx,
                (y1 - y0) * sy,
                fill=False,
                edgecolor="#00ffff",
                linewidth=1.6,
            )
            ax.add_patch(rect)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    if n_rows == 2 and zoom_box is not None:
        y0, y1, x0, x1 = zoom_box
        panels_zoom = [
            (rgb[y0:y1, x0:x1], None),
            (gt_mask[y0:y1, x0:x1].astype(np.uint8) * 255, "gray"),
            (pred_mask[y0:y1, x0:x1].astype(np.uint8) * 255, "gray"),
            (prob_map[y0:y1, x0:x1], "inferno"),
            (err_map[y0:y1, x0:x1], None),
            (overlay[y0:y1, x0:x1], None),
        ]
        for col, (img, cmap) in enumerate(panels_zoom):
            ax = axes[1, col]
            if cmap is not None:
                ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
            else:
                ax.imshow(img)
            if col == 0:
                ax.set_title(f"Native Zoom [{y0}:{y1}, {x0}:{x1}]", fontsize=9)
            ax.axis("off")

    etype = error_type or metrics_dict.get("error_type", "N/A")
    gt_px = int(metrics_dict.get("gt_pixels", np.count_nonzero(gt_mask)))
    pred_px = int(metrics_dict.get("pred_pixels", np.count_nonzero(pred_mask)))
    fp_px = int(metrics_dict.get("fp", 0))
    fn_px = int(metrics_dict.get("fn", 0))
    header = (
        f"ID: {image_id} ({rgb.shape[1]}x{rgb.shape[0]}) | Type: {etype} | "
        f"Score={metrics_dict['score']:.4f}  IoU={metrics_dict['iou']:.4f}  "
        f"Recall={metrics_dict['recall']:.4f}  Prec={metrics_dict['precision']:.4f} | "
        f"GT Area={gt_px:,}px ({metrics_dict['gt_area_ratio']*100:.2f}%)  "
        f"Pred Area={pred_px:,}px ({metrics_dict['pred_area_ratio']*100:.2f}%) | "
        f"FP={fp_px:,}px  FN={fn_px:,}px"
    )
    fig.suptitle(header, fontsize=11, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


class GalleryViewer:
    """Interactive & programmatic Bad Case Gallery supporting Chapter 4 API."""

    def __init__(
        self,
        df_metrics: pd.DataFrame,
        reader: ArchiveIndex | None = None,
        cut: int = 105,
    ) -> None:
        self.df = df_metrics.copy()
        self.df["ID"] = self.df["ID"].astype(str).str.zfill(6)
        self.reader = reader or ArchiveIndex()
        self.cut = cut

    def filter_cases(
        self,
        error_type: str | None = None,
        min_area: float | None = None,
        max_area: float | None = None,
        sort_by: str = "score",
        ascending: bool = True,
    ) -> pd.DataFrame:
        sub = self.df.copy()
        mode = normalize_error_filter(error_type)
        if mode is not None:
            if mode == "alias:false_positive":
                sub = sub[(sub["fp"] > sub["fn"]) | (sub["error_type"].isin(["Over-segmentation", "Empty Mask False Positive"]))]
            elif mode == "alias:false_negative":
                sub = sub[(sub["fn"] > sub["fp"]) | (sub["error_type"].isin(["Under-segmentation", "Complete Miss", "Small Region Miss", "Hole Error"]))]
            elif mode == "alias:empty_mask_error":
                sub = sub[sub["error_type"].isin(["Empty Mask False Positive", "Complete Miss"]) | (sub["pred_pixels"] == 0) | (sub["gt_pixels"] == 0)]
            else:
                sub = sub[
                    (sub["error_type"] == mode)
                    | sub["error_tags"].str.contains(mode.lower().replace(" ", "_").replace("-", "_"), na=False)
                ]
        if min_area is not None:
            sub = sub[sub["gt_area_ratio"] >= min_area]
        if max_area is not None:
            sub = sub[sub["gt_area_ratio"] < max_area]
        return sub.sort_values(sort_by, ascending=ascending).reset_index(drop=True)

    def show_bad_cases(
        self,
        top_k: int = 10,
        error_type: str | None = None,
        min_area: float | None = None,
        max_area: float | None = None,
        sort_by: str = "score",
        ascending: bool = True,
        include_zoom_row: bool = True,
        max_display: int | None = None,
    ) -> pd.DataFrame:
        """Display top_k worst cases (filtered by error_type / area) with 6-panel plots."""
        sub = self.filter_cases(
            error_type=error_type,
            min_area=min_area,
            max_area=max_area,
            sort_by=sort_by,
            ascending=ascending,
        )
        selected = sub.head(top_k)
        if selected.empty:
            print(f"No samples matched error_type={error_type!r}.")
            return selected

        cols = [
            "ID", "error_type", "score", "iou", "recall", "precision",
            "gt_area_ratio", "pred_area_ratio", "fp", "fn", "score_loss",
        ]
        limit_plot = len(selected) if max_display is None else min(len(selected), max_display)
        for i in range(limit_plot):
            row = selected.iloc[i].to_dict()
            self.show_image(row["ID"], include_zoom_row=include_zoom_row)
        if limit_plot < len(selected):
            print(f"Displayed {limit_plot} figures out of {len(selected)} matched rows; full table returned below.")
        return selected[cols]

    def show_image(
        self,
        image_id: str,
        zoom_box: tuple[int, int, int, int] | None = None,
        show_features: bool = False,
        include_zoom_row: bool = True,
        threshold: int | None = None,
    ) -> dict[str, Any]:
        """Inspect a single image by ID with 6 panels (and optional forensic feature panel)."""
        image_id = str(image_id).zfill(6)
        rgb, gt_mask = self.reader.load_image_and_mask(image_id, split="val")
        raw_prob, refined_prob, pred_mask, ev = load_or_compute_v4_val(
            image_id, self.reader, cut=self.cut
        )
        if threshold is not None:
            pred_mask = refined_prob >= threshold
        row_df = self.df[self.df["ID"] == image_id]
        if not row_df.empty:
            metrics_dict = row_df.iloc[0].to_dict()
        else:
            from .metrics import compute_per_image_metrics
            metrics_dict = compute_per_image_metrics(pred_mask, gt_mask, image_id=image_id)
            metrics_dict["error_type"] = "Unknown"

        plot_6_panel(
            image_id=image_id,
            rgb=rgb,
            gt_mask=gt_mask,
            pred_mask=pred_mask,
            prob_map=refined_prob,
            metrics_dict=metrics_dict,
            zoom_box=zoom_box,
            include_zoom_row=include_zoom_row,
            show=True,
        )
        if show_features:
            plot_forensic_features(
                image_id=image_id,
                rgb=rgb,
                gt_mask=gt_mask,
                pred_mask=pred_mask,
                prob_map=refined_prob,
                evidence=ev,
                zoom_box=zoom_box,
            )
        return metrics_dict

    def show_good_cases(self, n: int = 4, min_score: float = 0.995, seed: int = 42) -> pd.DataFrame:
        """Display random high-scoring control samples for comparison."""
        pool = self.df[self.df["score"] >= min_score]
        if pool.empty:
            pool = self.df.sort_values("score", ascending=False).head(max(n, 20))
        sample = pool.sample(n=min(n, len(pool)), random_state=seed)
        for _, r in sample.iterrows():
            self.show_image(r["ID"], include_zoom_row=True)
        return sample[["ID", "error_type", "score", "iou", "recall", "gt_area_ratio", "fp", "fn"]]


def plot_forensic_features(
    image_id: str,
    rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    prob_map: np.ndarray,
    evidence: np.ndarray | None = None,
    phase_model: Any | None = None,
    zoom_box: tuple[int, int, int, int] | None = None,
    save_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Visualize actual V4 Phase model input channels + classical forensic & CNN maps on an ROI."""
    configure_matplotlib_fonts()
    if zoom_box is None:
        zoom_box = compute_auto_zoom_box(gt_mask, pred_mask, pad=48, min_size=192)
    y0, y1, x0, x1 = zoom_box

    # Pad zoom crop to >= 64x64 and multiple of 8 for clean CNN extraction
    rgb_crop = rgb[y0:y1, x0:x1]
    gt_crop = gt_mask[y0:y1, x0:x1]
    pred_crop = pred_mask[y0:y1, x0:x1]
    prob_crop = prob_map[y0:y1, x0:x1]
    err_crop = make_error_map(pred_crop, gt_crop)

    feats = compute_phase_40_channels(rgb_crop, evidence[y0:y1, x0:x1] if evidence is not None else None)
    ycbcr = rgb_to_ycbcr_bt601(rgb_crop)
    hp = high_pass_residual(rgb_crop)
    fft_log, hf_ratio = fft_high_freq_energy(rgb_crop, crop_size=min(256, min(rgb_crop.shape[:2])))

    cnn_maps = None
    if phase_model is not None:
        cnn_maps = extract_phase_cnn_features(phase_model, rgb_crop, feats["evidence"])

    n_rows = 3
    fig, axes = plt.subplots(n_rows, 5, figsize=(20, 11.2), dpi=130)

    items = [
        (rgb_crop, "RGB ROI", None),
        (err_crop, "Error Map (G=TP, R=FP, B=FN)", None),
        (prob_crop, "Phase Prob Map", "inferno"),
        (feats["evidence"], "JPEG Incompatible Evidence", "hot"),
        (feats["saturation_any"], "Clipped Saturation (0/255)", "gray"),
        (ycbcr[..., 0], "Y (Luminance)", "gray"),
        (ycbcr[..., 1], "Cb (Chroma Blue)", "coolwarm"),
        (ycbcr[..., 2], "Cr (Chroma Red)", "coolwarm"),
        (feats["lum_grad_fine"], "Phase Ch4-7: Lum Grad |d|", "magma"),
        (feats["uv_phase_diff"], "Phase Ch32-39: UV Diff", "viridis"),
        (feats["chroma_grad_fine"], "Phase Ch8-15: Chroma Grad", "magma"),
        (feats["zero_chroma_grad"], "Phase Ch31: Zero Chroma Grad", "gray"),
        (np.clip(hp, 0, np.percentile(hp, 99) + 1e-6), "3x3 High-Pass Residual", "inferno"),
        (fft_log, f"2D FFT Log Mag (HF={hf_ratio:.2f})", "magma"),
        (
            cnn_maps["core_l2"] if cnn_maps is not None else (gt_crop.astype(np.uint8) * 255),
            "CNN Core L2 Activation" if cnn_maps is not None else "Ground Truth ROI",
            "viridis" if cnn_maps is not None else "gray",
        ),
    ]

    for idx, (arr, title, cmap) in enumerate(items):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        if cmap is None:
            ax.imshow(arr)
        else:
            ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Forensic & Model Feature Inspection — ID: {image_id} | ROI [{y0}:{y1}, {x0}:{x1}]",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _save_thumb_webp_or_png(arr: np.ndarray, path: Path, max_side: int = 420) -> None:
    """Save compact RGB/gray array as PNG/WebP for offline HTML gallery."""
    path.parent.mkdir(parents=True, exist_ok=True)
    small = _downsample_for_display(arr, max_side=max_side)
    Image.fromarray(small).save(path, format="WEBP", quality=88)


def _colorize_heatmap(arr: np.ndarray, cmap_name: str = "inferno", vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    cmap = plt.get_cmap(cmap_name)
    a = arr.astype(np.float32)
    lo = float(a.min()) if vmin is None else float(vmin)
    hi = float(a.max()) if vmax is None else float(vmax)
    norm = np.clip((a - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    rgba = (cmap(norm) * 255).astype(np.uint8)
    return rgba[..., :3]


def generate_worst_100_html(
    df_metrics: pd.DataFrame,
    reader: ArchiveIndex,
    output_html: Path,
    model_scores_df: pd.DataFrame | None = None,
    top_n: int = 100,
) -> Path:
    """Build self-contained offline HTML report (`worst_100.html`) + relative assets folder."""
    import json

    output_html = Path(output_html)
    assets_dir = output_html.parent / "worst_100_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    worst = df_metrics.sort_values("score", ascending=True).head(top_n).reset_index(drop=True)
    cmp_lookup: dict[str, dict[str, float]] = {}
    if model_scores_df is not None:
        for _, r in model_scores_df.iterrows():
            cmp_lookup[str(r["ID"]).zfill(6)] = {
                k: float(r[k])
                for k in model_scores_df.columns
                if k != "ID" and pd.api.types.is_numeric_dtype(model_scores_df[k]) and pd.notna(r[k])
            }

    from . import REPO_ROOT
    import sys
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    from clip_fill import fill as clip_fill_postproc
    from v4_eval import saturation as saturation_mask

    records = []
    for rank, row in worst.iterrows():
        img_id = str(row["ID"]).zfill(6)
        rgb, gt = reader.load_image_and_mask(img_id, split="val")
        _, ref_prob, pred_mask, ev = load_or_compute_v4_val(img_id, reader, cut=105)
        err_map = make_error_map(pred_mask, gt)
        overlay = make_overlay(rgb, pred_mask, gt)
        y0, y1, x0, x1 = compute_auto_zoom_box(gt, pred_mask, pad=48, min_size=192)

        # Previous version (V2 ColourNet+Fill) mask for visual version comparison
        v2_path = REPO_ROOT / "artifacts" / "native" / "probs_colour4k" / f"{img_id}.npy"
        if v2_path.is_file():
            v2_raw = np.load(v2_path)
            v2_mask = clip_fill_postproc(v2_raw, saturation_mask(rgb), 90) >= 102
        else:
            v2_mask = pred_mask
        v1_path = REPO_ROOT / "artifacts" / "native" / "probs_grid" / f"{img_id}.npy"
        v1_mask = (np.load(v1_path) >= 90) if v1_path.is_file() else pred_mask

        feats = compute_phase_40_channels(rgb[y0:y1, x0:x1], ev[y0:y1, x0:x1])

        rel_prefix = f"worst_100_assets/{img_id}"
        _save_thumb_webp_or_png(rgb, assets_dir / f"{img_id}_orig.webp", max_side=360)
        _save_thumb_webp_or_png(gt.astype(np.uint8) * 255, assets_dir / f"{img_id}_gt.webp", max_side=360)
        _save_thumb_webp_or_png(pred_mask.astype(np.uint8) * 255, assets_dir / f"{img_id}_pred.webp", max_side=360)
        _save_thumb_webp_or_png(_colorize_heatmap(ref_prob, "inferno", 0, 255), assets_dir / f"{img_id}_prob.webp", max_side=360)
        _save_thumb_webp_or_png(err_map, assets_dir / f"{img_id}_err.webp", max_side=360)
        _save_thumb_webp_or_png(overlay, assets_dir / f"{img_id}_ov.webp", max_side=360)
        _save_thumb_webp_or_png(rgb[y0:y1, x0:x1], assets_dir / f"{img_id}_zoom_rgb.webp", max_side=360)
        _save_thumb_webp_or_png(err_map[y0:y1, x0:x1], assets_dir / f"{img_id}_zoom_err.webp", max_side=360)
        _save_thumb_webp_or_png(_colorize_heatmap(feats["evidence"], "hot", 0, 1), assets_dir / f"{img_id}_feat_ev.webp", max_side=360)
        _save_thumb_webp_or_png(_colorize_heatmap(feats["uv_phase_diff"], "viridis"), assets_dir / f"{img_id}_feat_uv.webp", max_side=360)
        _save_thumb_webp_or_png(make_error_map(v1_mask, gt), assets_dir / f"{img_id}_v1_err.webp", max_side=360)
        _save_thumb_webp_or_png(make_error_map(v2_mask, gt), assets_dir / f"{img_id}_v2_err.webp", max_side=360)

        rec = {
            "rank": rank + 1,
            "id": img_id,
            "size": f"{int(row['width'])}x{int(row['height'])}",
            "error_type": str(row["error_type"]),
            "error_tags": str(row.get("error_tags", "")),
            "score": round(float(row["score"]), 5),
            "iou": round(float(row["iou"]), 5),
            "recall": round(float(row["recall"]), 5),
            "precision": round(float(row["precision"]), 5),
            "score_loss": round(float(row["score_loss"]), 5),
            "gt_area_pct": round(float(row["gt_area_ratio"]) * 100.0, 3),
            "pred_area_pct": round(float(row["pred_area_ratio"]) * 100.0, 3),
            "fp": int(row["fp"]),
            "fn": int(row["fn"]),
            "ev_in_gt": round(float(row.get("ev_in_gt", 0.0)), 4),
            "sat_in_err": round(float(row.get("sat_in_err", 0.0)), 4),
            "zoom_box": f"[{y0}:{y1}, {x0}:{x1}]",
            "cmp": cmp_lookup.get(img_id, {}),
            "imgs": {
                "orig": f"{rel_prefix}_orig.webp",
                "gt": f"{rel_prefix}_gt.webp",
                "pred": f"{rel_prefix}_pred.webp",
                "prob": f"{rel_prefix}_prob.webp",
                "err": f"{rel_prefix}_err.webp",
                "ov": f"{rel_prefix}_ov.webp",
                "zoom_rgb": f"{rel_prefix}_zoom_rgb.webp",
                "zoom_err": f"{rel_prefix}_zoom_err.webp",
                "feat_ev": f"{rel_prefix}_feat_ev.webp",
                "feat_uv": f"{rel_prefix}_feat_uv.webp",
                "v1_err": f"{rel_prefix}_v1_err.webp",
                "v2_err": f"{rel_prefix}_v2_err.webp",
            },
        }
        records.append(rec)

    error_types = sorted({r["error_type"] for r in records})
    data_json = json.dumps(records, ensure_ascii=False)
    types_json = json.dumps(error_types, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CS5489 Error Analysis — Worst {len(records)} Cases</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --bad: #f87171; --good: #4ade80; --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }}
  header {{ position: sticky; top: 0; z-index: 20; background: rgba(15,23,42,0.95); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 14px 22px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 20px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .controls input, .controls select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  .legend {{ margin-left: auto; font-size: 12px; color: var(--muted); display: flex; gap: 12px; align-items: center; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; }}
  main {{ padding: 18px 22px; display: flex; flex-direction: column; gap: 18px; }}
  .summary-bar {{ color: var(--muted); font-size: 13px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .card-head {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; margin-bottom: 10px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .id-badge {{ font-size: 16px; font-weight: 700; color: var(--accent); }}
  .etype {{ background: #334155; color: #f8fafc; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .metrics {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12.5px; color: var(--muted); }}
  .metrics b {{ color: var(--text); }}
  .grid-6 {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; }}
  .grid-6.extra {{ margin-top: 8px; }}
  @media (max-width: 1200px) {{ .grid-6 {{ grid-template-columns: repeat(3, 1fr); }} }}
  .panel {{ background: #0b1120; border: 1px solid #263244; border-radius: 6px; overflow: hidden; cursor: zoom-in; }}
  .panel img {{ width: 100%; height: 155px; object-fit: contain; display: block; background: #000; }}
  .panel .cap {{ font-size: 11px; color: var(--muted); padding: 4px 6px; text-align: center; background: #131c2e; }}
  .cmp-bar {{ margin-top: 8px; font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 14px; }}
  .modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 100; align-items: center; justify-content: center; flex-direction: column; padding: 20px; }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 94vw; max-height: 84vh; border: 1px solid var(--border); border-radius: 6px; background: #000; }}
  .modal .mcap {{ margin-top: 10px; font-size: 14px; color: #f8fafc; }}
  .delta-pos {{ color: var(--good); }} .delta-neg {{ color: var(--bad); }}
</style>
</head>
<body>
<header>
  <h1>CS5489 V4 (Phase) Error Analysis — Worst {len(records)} Validation Cases</h1>
  <div class="controls">
    <input id="search" type="text" placeholder="Search Image ID (e.g. 004000)..." />
    <select id="typeFilter"><option value="ALL">All Error Types</option></select>
    <select id="sortBy">
      <option value="score_asc">Sort: Score (Low → High)</option>
      <option value="score_desc">Sort: Score (High → Low)</option>
      <option value="iou_asc">Sort: IoU (Low → High)</option>
      <option value="recall_asc">Sort: Recall (Low → High)</option>
      <option value="area_asc">Sort: GT Area (Small → Large)</option>
      <option value="loss_desc">Sort: Score Loss (High → Low)</option>
    </select>
    <label style="font-size:13px;"><input type="checkbox" id="toggleExtra" checked /> Show Zoom, Features &amp; Version Comparison</label>
    <div class="legend">
      <span><i class="dot" style="background:#00d700"></i>TP</span>
      <span><i class="dot" style="background:#eb2d2d"></i>FP</span>
      <span><i class="dot" style="background:#2d73ff"></i>FN</span>
      <span><i class="dot" style="background:#000;border:1px solid #475569"></i>TN</span>
    </div>
  </div>
</header>
<main>
  <div id="summary" class="summary-bar"></div>
  <div id="gallery"></div>
</main>
<div id="modal" class="modal" onclick="this.classList.remove('open')">
  <img id="modalImg" src="" alt="">
  <div id="modalCap" class="mcap"></div>
</div>
<script>
const DATA = {data_json};
const TYPES = {types_json};
const typeSel = document.getElementById('typeFilter');
TYPES.forEach(t => {{
  const opt = document.createElement('option');
  opt.value = t; opt.textContent = t;
  typeSel.appendChild(opt);
}});

function openModal(src, cap) {{
  document.getElementById('modalImg').src = src;
  document.getElementById('modalCap').textContent = cap;
  document.getElementById('modal').classList.add('open');
}}

function render() {{
  const q = document.getElementById('search').value.trim();
  const tf = typeSel.value;
  const sort = document.getElementById('sortBy').value;
  const showExtra = document.getElementById('toggleExtra').checked;

  let items = DATA.filter(d => (!q || d.id.includes(q)) && (tf === 'ALL' || d.error_type === tf));
  items.sort((a, b) => {{
    if (sort === 'score_asc') return a.score - b.score;
    if (sort === 'score_desc') return b.score - a.score;
    if (sort === 'iou_asc') return a.iou - b.iou;
    if (sort === 'recall_asc') return a.recall - b.recall;
    if (sort === 'area_asc') return a.gt_area_pct - b.gt_area_pct;
    return b.score_loss - a.score_loss;
  }});

  document.getElementById('summary').textContent = `Showing ${{items.length}} / ${{DATA.length}} cases. Click any panel to zoom.`;
  const g = document.getElementById('gallery');
  g.innerHTML = items.map(d => {{
    const c = d.cmp || {{}};
    const v2d = (c.v2_score !== undefined) ? (d.score - c.v2_score) : null;
    const v2dTxt = v2d !== null ? `<span class="${{v2d >= 0 ? 'delta-pos' : 'delta-neg'}}">(${{v2d >= 0 ? '+' : ''}}${{v2d.toFixed(4)}})</span>` : '';
    const cmpHtml = `
      <div class="cmp-bar">
        <span><b>Version Scores:</b></span>
        <span>Baseline(0.05): <b>${{c.base_score !== undefined ? c.base_score.toFixed(4) : 'N/A'}}</b></span>
        <span>DetecAI: <b>${{c.detecai_score !== undefined ? c.detecai_score.toFixed(4) : 'N/A'}}</b></span>
        <span>V1 GridNet: <b>${{c.v1_score !== undefined ? c.v1_score.toFixed(4) : 'N/A'}}</b></span>
        <span>V2 Colour+Fill: <b>${{c.v2_score !== undefined ? c.v2_score.toFixed(4) : 'N/A'}}</b></span>
        <span>V4 Phase: <b>${{d.score.toFixed(4)}}</b> ${{v2dTxt}}</span>
      </div>`;
    const panels = [
      ['orig', 'Original Image'], ['gt', 'Ground Truth'], ['pred', 'V4 Prediction'],
      ['prob', 'Probability Map'], ['err', 'Error Map'], ['ov', 'Overlay']
    ].map(([k, lbl]) => `<div class="panel" onclick="openModal('${{d.imgs[k]}}', 'ID ${{d.id}} — ${{lbl}}')"><img loading="lazy" src="${{d.imgs[k]}}"><div class="cap">${{lbl}}</div></div>`).join('');

    const extraPanels = showExtra ? `<div class="grid-6 extra">` + [
      ['zoom_rgb', `Zoom RGB ${{d.zoom_box}}`], ['zoom_err', `Zoom Error ${{d.zoom_box}}`],
      ['feat_ev', `JPEG Evidence (GT=${{d.ev_in_gt}})`], ['feat_uv', 'UV Chroma Phase Diff'],
      ['v1_err', 'V1 GridNet Error Map'], ['v2_err', 'V2 ColourNet Error Map']
    ].map(([k, lbl]) => `<div class="panel" onclick="openModal('${{d.imgs[k]}}', 'ID ${{d.id}} — ${{lbl}}')"><img loading="lazy" src="${{d.imgs[k]}}"><div class="cap">${{lbl}}</div></div>`).join('') + `</div>` : '';

    return `<div class="card">
      <div class="card-head">
        <div><span class="id-badge">#${{d.rank}} · ID ${{d.id}}</span> <span class="etype">${{d.error_type}}</span> <span style="font-size:12px;color:#94a3b8">${{d.size}} · tags: ${{d.error_tags}}</span></div>
        <div class="metrics">
          <span>Score: <b>${{d.score.toFixed(4)}}</b></span>
          <span>Loss: <b>${{d.score_loss.toFixed(4)}}</b></span>
          <span>IoU: <b>${{d.iou.toFixed(4)}}</b></span>
          <span>Recall: <b>${{d.recall.toFixed(4)}}</b></span>
          <span>Prec: <b>${{d.precision.toFixed(4)}}</b></span>
          <span>GT: <b>${{d.gt_area_pct}}%</b></span>
          <span>Pred: <b>${{d.pred_area_pct}}%</b></span>
          <span>FP: <b>${{d.fp.toLocaleString()}}</b></span>
          <span>FN: <b>${{d.fn.toLocaleString()}}</b></span>
        </div>
      </div>
      <div class="grid-6">${{panels}}</div>
      ${{extraPanels}}
      ${{cmpHtml}}
    </div>`;
  }}).join('');
}}

document.getElementById('search').addEventListener('input', render);
typeSel.addEventListener('change', render);
document.getElementById('sortBy').addEventListener('change', render);
document.getElementById('toggleExtra').addEventListener('change', render);
render();
</script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    return output_html

