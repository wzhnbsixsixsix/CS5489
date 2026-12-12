#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
成员 A：DINOv3-IML + LoRA 轻量微调 + 导出提交 CSV（6GB 适配）

来源     : https://github.com/Irennnne/DINOv3-IML
模型     : 冻结 DINOv3 ViT 主干 + QKV 注入 LoRA + 3 层卷积头（ViT-S/B/L 可选，ViT-L r32 ≈ 9.1M）
本脚本   : 绕开 IMDLBenCo 重型框架，用独立训练循环 + 我们自己的 data_split。

用法:
  python train.py --mode smoke     # 冒烟测试(8张)，验证能跑、loss 下降
  python train.py --mode train     # 全量微调 3750 训练 / 750 选轮次
  python train.py --mode export    # 预测 500 张公开测试 -> submission_dinov3.csv

前置依赖:
  1) CUDA 版 PyTorch (torch.cuda.is_available() == True)
  2) pip install peft pillow numpy pandas
  3) facebookresearch/dinov3 仓库本地克隆（供 torch.hub.load）
     git clone https://github.com/facebookresearch/dinov3.git
  4) DINOv3 ViT-S 权重 dinov3_vits16_pretrain_lvd1689m-08c60483.pth
     （下载地址见 dinov3 仓库 README / HuggingFace Hub）
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# DINOv3-IML 第三方仓库克隆路径（未入库）。改成你机器上的实际路径。
DINOV3_IML_DIR = r"E:\deepseek\DINOv3-IML"
sys.path.insert(0, DINOV3_IML_DIR)  # 让 `from models import ...` 可用
from models import DINOv3ForensicsLoRA  # noqa: E402

IMG_MEAN = [0.485, 0.456, 0.406]   # DINOv3 使用 ImageNet 归一化
IMG_STD = [0.229, 0.224, 0.225]


def aspect_resize_pad_image(img_pil, S):
    """等比缩放(最长边=S)后左上对齐填充到 S×S，返回归一化后的 (S,S,3) 与 (nh,nw)。"""
    W, H = img_pil.size
    scale = S / max(H, W)
    nw = max(1, int(round(W * scale)))
    nh = max(1, int(round(H * scale)))
    img_rs = img_pil.resize((nw, nh), Image.BILINEAR)
    img_np = np.asarray(img_rs, dtype=np.float32) / 255.0
    img_np = (img_np - np.array(IMG_MEAN)) / np.array(IMG_STD)   # 归一化后再填充 0（= 均值色）
    pad = np.zeros((S, S, 3), dtype=np.float32)
    pad[:nh, :nw] = img_np
    return pad, nh, nw


def aspect_resize_pad_mask(mask_np, S, nh, nw):
    """mask(H,W) 等比缩放(NEAREST)并填充到 S×S；返回 (S,S) 掩码 与 (S,S) 有效区。"""
    mask_rs = np.asarray(Image.fromarray(mask_np.astype(np.uint8)).resize((nw, nh), Image.NEAREST),
                         dtype=np.float32)
    pad = np.zeros((S, S), dtype=np.float32)
    pad[:nh, :nw] = mask_rs
    valid = np.zeros((S, S), dtype=np.float32)
    valid[:nh, :nw] = 1.0
    return pad, valid


# =====================================================================
# RLE 编解码（与 src/data_processing.py 完全一致：列优先 + 1-based）
# =====================================================================
def decode_rle(rle_str, height, width):
    total = height * width
    mask = np.zeros(total, dtype=np.uint8)
    if rle_str is None:
        return mask.reshape((height, width), order="F")
    s = str(rle_str).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return mask.reshape((height, width), order="F")
    nums = [int(t) for t in re.split(r"[\s,;]+", s) if t != ""]
    for start, length in zip(nums[0::2], nums[1::2]):
        mask[start - 1 : start - 1 + length] = 1
    return mask.reshape((height, width), order="F")


def mask_to_rle(mask):
    flat = np.asarray(mask).flatten(order="F").astype(np.uint8)
    if flat.sum() == 0:
        return ""
    padded = np.concatenate(([0], flat, [0])).astype(np.int8)
    changes = np.where(np.diff(padded) != 0)[0]
    starts, ends = changes[0::2], changes[1::2]
    tokens = []
    for s, e in zip(starts, ends):
        tokens += [int(s + 1), int(e - s)]
    return " ".join(map(str, tokens))


def dice_loss(pred, target, valid=None, eps=1e-6):
    """
    Tversky loss：alpha 罚假阳性 FP、beta 罚假阴性 FN。
    本任务编辑区只占 ~4.8%，模型容易"圈太大"(FP 多、recall 虚高)，
    用 alpha>beta 压制 FP，提升 IoU。原为普通 Dice（对称，鼓励过预测），故换成 Tversky。
    """
    alpha, beta = 0.7, 0.3   # alpha 罚 FP，beta 罚 FN；可调
    if valid is None:
        valid = torch.ones_like(pred)
    pred = pred * valid
    target = target * valid
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    return 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)


# =====================================================================
# 数据
# =====================================================================
class SegDataset(Dataset):
    """等比缩放(最长边=image_size) + 左上填充到 image_size×image_size；返回 (img, mask, valid)。"""
    def __init__(self, rows, images_dir, image_size):
        self.rows = list(rows)
        self.images_dir = Path(images_dir)
        self.image_size = image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        S = self.image_size
        img = Image.open(self.images_dir / f"{r['ID']}.webp").convert("RGB")
        mask = decode_rle(r["annotation"], int(r["height"]), int(r["width"]))  # (H,W) 0/1

        img_pad, nh, nw = aspect_resize_pad_image(img, S)
        mask_pad, valid = aspect_resize_pad_mask(mask, S, nh, nw)

        img_t = torch.from_numpy(img_pad.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask_pad).unsqueeze(0)
        valid_t = torch.from_numpy(valid).unsqueeze(0)
        return img_t, mask_t, valid_t


def load_train_rows(train_csv, split_csv):
    ann = pd.read_csv(train_csv, dtype={"ID": str}, keep_default_na=False)
    split = pd.read_csv(split_csv, dtype={"ID": str})
    # split 里已含 height/width，只 merge annotation，避免重复列(height_x/height_y)
    df = split.merge(ann[["ID", "annotation"]], on="ID", how="left")
    return df.to_dict("records")


def load_test_rows(test_csv):
    df = pd.read_csv(test_csv, dtype={"ID": str}, keep_default_na=False)
    return df.to_dict("records")


# =====================================================================
# 模型
# =====================================================================
def build_model(args):
    return DINOv3ForensicsLoRA(
        dinov3_repo_path=args.dinov3_repo,
        dinov3_weights_path=args.dinov3_weights,
        dinov3_model_type=args.model_type,
        image_size=args.image_size,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        adaptation="lora",
        decoder_type="conv3",
    )


def forward_logits(model, img, image_size):
    feats = model.backbone.get_intermediate_layers(img, n=1, reshape=True, norm=True)[0]
    logits = model.seg_head(feats)  # (B,1,S/16,S/16)
    return F.interpolate(logits, size=(image_size, image_size), mode="bilinear", align_corners=False)


def save_ckpt(model, args, path):
    """只保存可训练参数(LoRA + 分割头)，体积小。"""
    # 注意：不能用 state_dict()（返回 detach 后的张量，requires_grad 全为 False，会存成空）。
    # 必须用 named_parameters() 才能拿到真实的 requires_grad 标志。
    trainable = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    assert len(trainable) > 0, "save_ckpt: 没有可训练参数，检查模型是否真的可训练"
    torch.save({
        "model": trainable,
        "config": {
            "model_type": args.model_type, "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha, "image_size": args.image_size,
        },
    }, path)
    print("saved checkpoint:", path, f"({len(trainable)} 个张量)")


# =====================================================================
# 训练 / 验证 / 导出
# =====================================================================
def evaluate(model, dl, device, args):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for img, mask, valid in dl:
            img, mask, valid = img.to(device), mask.to(device), valid.to(device)
            logits = forward_logits(model, img, args.image_size)
            bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
            bce = (bce * valid).sum() / valid.sum()
            dice = dice_loss(torch.sigmoid(logits), mask, valid)
            total += float((bce + dice).item())
            n += 1
    return total / max(1, n)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type != "cuda":
        print("[WARN] 未检测到 CUDA，将以 CPU 训练（很慢），请确认已安装 CUDA 版 PyTorch")

    model = build_model(args).to(device)
    train_rows = load_train_rows(args.train_csv, args.train_split)
    val_rows = load_train_rows(args.train_csv, args.val_split)
    if args.mode == "smoke":
        train_rows = train_rows[: args.smoke_n]
        val_rows = val_rows[: 8]
        args.accum_iter = 1   # 冒烟时每步都更新，便于快速看到 loss 下降
    print(f"train={len(train_rows)} val={len(val_rows)}")

    train_dl = DataLoader(SegDataset(train_rows, args.images_dir, args.image_size),
                          batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_dl = DataLoader(SegDataset(val_rows, args.images_dir, args.image_size),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f"trainable params: {n_params/1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(not args.no_amp))

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        running, cnt = 0.0, 0
        opt.zero_grad()
        for bi, (img, mask, valid) in enumerate(train_dl):
            img, mask, valid = img.to(device), mask.to(device), valid.to(device)
            with torch.amp.autocast("cuda", enabled=(not args.no_amp)):
                logits = forward_logits(model, img, args.image_size)
                bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
                bce = (bce * valid).sum() / valid.sum()
                dice = dice_loss(torch.sigmoid(logits), mask, valid)
                loss = (bce + dice) / args.accum_iter
            scaler.scale(loss).backward()
            if (bi + 1) % args.accum_iter == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
            running += float(loss.item()) * args.accum_iter
            cnt += 1
            if bi % 50 == 0:
                print(f"  epoch {epoch} it {bi}/{len(train_dl)} loss {running/max(1,cnt):.4f}", flush=True)

        # flush 该 epoch 末尾不足 accum_iter 的累积梯度
        if (bi + 1) % args.accum_iter != 0:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()

        val_loss = evaluate(model, val_dl, device, args)
        print(f"== epoch {epoch} train_loss {running/max(1,cnt):.4f} val_loss {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            save_ckpt(model, args, out_dir / "best.pth")
    save_ckpt(model, args, out_dir / "last.pth")
    print("done. best_val:", best_val)


def export(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    model.eval()

    rows = load_test_rows(args.test_csv)
    out_rows = []
    with torch.no_grad():
        for i, r in enumerate(rows):
            iid, h, w = r["ID"], int(r["height"]), int(r["width"])
            img = Image.open(Path(args.test_images_dir) / f"{iid}.webp").convert("RGB")
            S = args.image_size
            img_pad, nh, nw = aspect_resize_pad_image(img, S)
            img_t = torch.from_numpy(img_pad.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

            feats = model.backbone.get_intermediate_layers(img_t, n=1, reshape=True, norm=True)[0]
            logits = model.seg_head(feats)
            # 插值到 S×S，裁剪回有效区域(nh,nw)，再插值回原图尺寸(h,w)
            prob = torch.sigmoid(F.interpolate(logits, size=(S, S), mode="bilinear", align_corners=False))[0, 0]
            prob = F.interpolate(prob[:nh, :nw].unsqueeze(0).unsqueeze(0), size=(h, w),
                                 mode="bilinear", align_corners=False)[0, 0]
            pred = (prob > args.threshold).cpu().numpy().astype(np.uint8)
            out_rows.append((iid, mask_to_rle(pred)))
            if (i + 1) % 50 == 0:
                print(f"  exported {i+1}/{len(rows)}", flush=True)

    out = pd.DataFrame(out_rows, columns=["ID", "Predicted"])
    out_path = Path(args.out_dir) / args.tag / "submission_dinov3.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print("saved:", out_path, f"({len(out)} rows)")


# =====================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "train", "export"], required=True)
    # 数据路径
    p.add_argument("--train_csv", default=r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train.csv")
    p.add_argument("--train_split", default=r"E:\deepseek\CS5489_repo\data_split\train_split.csv")
    p.add_argument("--val_split", default=r"E:\deepseek\CS5489_repo\data_split\val_split.csv")
    p.add_argument("--images_dir", default=r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train\images")
    p.add_argument("--test_csv", default=r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\test.csv")
    p.add_argument("--test_images_dir", default=r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\test\images")
    # DINOv3 主干
    p.add_argument("--dinov3_repo", default=r"E:\deepseek\dinov3_backbone")
    p.add_argument("--dinov3_weights", default=r"E:\deepseek\dinov3\dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
    p.add_argument("--model_type", default="dinov3_vits16")
    # 模型 / 训练超参
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=64.0)
    p.add_argument("--image_size", type=int, default=512)   # OOM 就降到 448 或 384（须为 16 的倍数）
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--accum_iter", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=0)    # Windows 建议 0，避免多进程问题
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--smoke_n", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--ckpt", default="")                    # export 用
    p.add_argument("--out_dir", default=r"E:\deepseek\dinov3_runs")
    p.add_argument("--tag", default="vits_r32")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "export":
        export(args)
    else:
        train(args)
