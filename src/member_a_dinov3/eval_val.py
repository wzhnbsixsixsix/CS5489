#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 750 张 val 上扫阈值，算 mIoU/mRecall/综合分(0.7*mIoU+0.3*mRecall)。

用法：
    python eval_val.py --dinov3_weights <vitl16.pth> --dinov3_repo <hubconf_dir> \
        --ckpt <best.pth> --train_csv <train.csv> --val_split <val_split.csv> \
        --images_dir <train/images> [--model_type dinov3_vitl16]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd  # Windows 下须在 torch 之前导入，避免 pyarrow/torch DLL 冲突
import torch
import torch.nn.functional as F
from PIL import Image

import train as R  # 同目录 train.py（其内部已配置 DINOv3-IML 路径）


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_type", default="dinov3_vitl16")
    p.add_argument("--dinov3_weights", required=True)
    p.add_argument("--dinov3_repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_split", required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=64.0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class A:
        dinov3_repo = args.dinov3_repo
        dinov3_weights = args.dinov3_weights
        model_type = args.model_type
        image_size = args.image_size
        lora_rank = args.lora_rank
        lora_alpha = args.lora_alpha

    model = R.build_model(A()).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print("model built:", args.model_type)

    rows = R.load_train_rows(args.train_csv, args.val_split)
    img_dir = Path(args.images_dir)
    print("rows loaded:", len(rows))

    S = args.image_size
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ious = {t: [] for t in thresholds}
    recs = {t: [] for t in thresholds}

    with torch.no_grad():
        for i, r in enumerate(rows):
            iid, h, w = r["ID"], int(r["height"]), int(r["width"])
            img = Image.open(img_dir / f"{iid}.webp").convert("RGB")
            img_pad, nh, nw = R.aspect_resize_pad_image(img, S)
            img_t = torch.from_numpy(img_pad.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

            feats = model.backbone.get_intermediate_layers(img_t, n=1, reshape=True, norm=True)[0]
            logits = model.seg_head(feats)
            prob = torch.sigmoid(F.interpolate(logits, size=(S, S), mode="bilinear", align_corners=False))[0, 0]
            prob = F.interpolate(prob[:nh, :nw].unsqueeze(0).unsqueeze(0), size=(h, w),
                                 mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            gt = R.decode_rle(r["annotation"], h, w).astype(bool)

            gt_sum = int(gt.sum())
            for t in thresholds:
                pred = prob > t
                inter = int((pred & gt).sum())
                union = int((pred | gt).sum())
                iou = (inter / union) if union > 0 else 1.0
                rec = (inter / gt_sum) if gt_sum > 0 else 1.0
                ious[t].append(iou)
                recs[t].append(rec)

            if (i + 1) % 100 == 0:
                print(f"  evaluated {i+1}/{len(rows)}", flush=True)

    print("\n阈值   |  mIoU    |  mRecall |  综合分")
    print("-" * 42)
    best_t, best_s = None, -1.0
    for t in thresholds:
        miou = float(np.mean(ious[t]))
        mrec = float(np.mean(recs[t]))
        s = 0.7 * miou + 0.3 * mrec
        mark = ""
        if s > best_s:
            best_s, best_t = s, t
            mark = "  <-- best"
        print(f"{t:.2f}   | {miou:.4f}  | {mrec:.4f}  | {s:.4f}{mark}")
    print(f"\n最佳阈值 = {best_t}，综合分 = {best_s:.4f}")


if __name__ == "__main__":
    main()
