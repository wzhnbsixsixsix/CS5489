#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 750 张 val 上扫阈值，算 mIoU / mRecall / 综合分(0.7*mIoU + 0.3*mRecall)。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd  # 必须在 torch 之前导入，避免 pyarrow 与 torch 的 DLL 冲突
import torch
import torch.nn.functional as F
from PIL import Image

import train as R  # noqa: E402  (同目录 train.py，其内部已配置 DINOv3-IML 路径)


def main():
    print("main start", flush=True)
    device = torch.device("cuda")

    class A:
        dinov3_repo = r"E:\deepseek\dinov3_backbone"
        dinov3_weights = r"E:\deepseek\dinov3\dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
        model_type = "dinov3_vits16"
        image_size = 512
        lora_rank = 32
        lora_alpha = 64.0

    model = R.build_model(A()).to(device)
    ckpt = torch.load(r"E:\deepseek\dinov3_runs\vits_r32_v2\best.pth", map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print("model built", flush=True)

    rows = R.load_train_rows(
        r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train.csv",
        r"E:\deepseek\CS5489_repo\data_split\val_split.csv",
    )
    img_dir = Path(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train\images")
    print("rows loaded:", len(rows), flush=True)

    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ious = {t: [] for t in thresholds}
    recs = {t: [] for t in thresholds}

    with torch.no_grad():
        for i, r in enumerate(rows):
            iid, h, w = r["ID"], int(r["height"]), int(r["width"])
            img = Image.open(img_dir / f"{iid}.webp").convert("RGB")
            img_pad, nh, nw = R.aspect_resize_pad_image(img, 512)
            img_t = torch.from_numpy(img_pad.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

            feats = model.backbone.get_intermediate_layers(img_t, n=1, reshape=True, norm=True)[0]
            logits = model.seg_head(feats)
            prob = torch.sigmoid(F.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False))[0, 0]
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
