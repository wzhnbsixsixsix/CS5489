# 成员 A：DINOv3-IML + LoRA 轻量路线探索记录（已修正）

> **结论先行**：DINOv3-IML **ViT-L** + LoRA + Tversky loss，在 750 张 val 上综合分 **0.605**（mIoU=0.545, mRecall=0.746, 阈值 0.9）。低于队友 DetecAI 的 0.677，但显著高于基线 0.38。作为「通用基础模型 + 轻量 LoRA」路线的对照，结论仍是：**专项预训练(DetecAI) > 通用语义(DINOv3 ViT-L) > 轻量 ViT-S**。

> ⚠️ **重要更正**：本实验早期版本存在 checkpoint 保存 bug（详见 §6），导致此前报告的 0.29 / 0.31 / 0.345 均为「随机模型」分数，**已作废**。本文为修复后的真实结果。

## 1. 背景与动机

组长推荐的 4 个模型中，DINOv3-IML 被 GPT 定位为「6GB 显存下用 LoRA 省显存」的选项。成员 A 先在 6GB 3060 Laptop 上跑通 ViT-S，后在 RTX 6000 Ada（48GB）上跑 ViT-L 加强版，验证「通用 DINOv3 主干 + LoRA」能否逼近专项模型。

## 2. 环境与依赖

| 项 | 值 |
|---|---|
| 训练卡 | RTX 6000 Ada（48GB） |
| PyTorch | 2.11.0+cu128 |
| peft | 0.22.0 |
| 模型代码 | [Irennnne/DINOv3-IML](https://github.com/Irennnne/DINOv3-IML)（`DINOv3ForensicsLoRA`） |
| 主干 | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) 的 `dinov3_vitl16` |
| 权重 | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`（1.2GB，Meta 授权 / HF 镜像） |

两个工程坑（供复现）：
1. 官方 dinov3 `hubconf.py` 会导入 mmseg/torchmetrics 等重依赖 → 用最小 `hubconf.py`（`src/member_a_dinov3/hubconf.py`）只暴露主干。
2. Windows 下 pyarrow 与 torch 的 DLL 冲突 → 先 import pandas 再 import torch。

## 3. 方法

- **架构**：冻结 DINOv3 **ViT-L/16** 主干 + QKV 注入 LoRA(r=32, α=64) + 3 层卷积头（1024→512→256→1），可训练参数 **9.1M**。
- **损失**：**BCE + Tversky(α=0.7, β=0.3)**，只在有效区（排除填充）计算。Tversky 重罚假阳性，专门解决「预测圈太大、recall 虚高、IoU 低」的问题（此前普通 Dice 对称，会鼓励过预测）。
- **输入**：等比缩放（最长边 512）+ 左上填充；归一化后再填 0。
- **训练**：AdamW lr=3e-4、wd=0.05，batch=4 + 梯度累积 3（有效 batch 12），AMP FP16，seed=42，8 epoch。
- **数据**：`train_split.csv`(3750) 训练、`val_split.csv`(750) 选轮次；**未触碰 `test_split.csv`(500)**。

## 4. 结果（真实，已修复保存 bug）

### 4.1 阈值扫描（750 张 val）

| 阈值 | mIoU | mRecall | 综合分 |
|---|---|---|---|
| 0.50 | 0.536 | 0.761 | 0.603 |
| 0.70 | 0.540 | 0.755 | 0.604 |
| **0.90** | **0.545** | 0.746 | **0.605** |

综合分 = 0.7×mIoU + 0.3×mRecall。分数随阈值单调上升，最优阈值 ≥0.9。

### 4.2 横向对比

| 模型 | 综合分 |
|---|---|
| 全图预测为 AI（下界） | 0.380 |
| ResNet-34 U-Net 基线（队友 B） | 0.38 |
| DINOv3-IML ViT-S LoRA（早期，已作废） | — |
| **DINOv3-IML ViT-L LoRA（本文）** | **0.605** |
| **DetecAI DINOv2-Base（队友）** | **0.677** |

## 5. 结论

1. **ViT-L + Tversky 把 mIoU 从随机模型的 0.11 拉到 0.545**，定位能力真实建立起来，说明「通用主干 + 轻量 LoRA + 抗过预测损失」是可行的。
2. **仍低于 DetecAI 0.677**：DetecAI 专项预训练 + 多尺度 FPN + 高频残差分支，天然更适合本任务；DINOv3 ViT-L 是通用语义主干，上限低一档。
3. 后续提分方向：**ViT-L 与 DetecAI 概率融合**（预期 0.70+），或 ViT-L 加 epoch / 提分辨率（768/896）。

## 6. 早期 bug 说明（透明度记录）

早期版本 `save_ckpt` 误用 `model.state_dict()`（返回 detach 后张量，`requires_grad` 全为 False），导致 checkpoint 只存了 config、**权重为空**，此前报告的 0.29/0.31/0.345 均为随机模型分数，已作废。现已改为 `model.named_parameters()` 并加断言校验，修复已通过验证（ViT-L checkpoint 36MB、9.1M 参数）。

## 7. 复现方法

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install peft pillow numpy pandas
git clone https://github.com/Irennnne/DINOv3-IML.git
git clone https://github.com/facebookresearch/dinov3.git
# 下载 dinov3_vitl16 权重到 dinov3 目录

python train.py --mode train --model_type dinov3_vitl16 \
  --dinov3_weights <vitl16.pth> --dinov3_repo <minimal_hubconf_dir> \
  --train_csv <train.csv> --train_split <train_split.csv> --val_split <val_split.csv> \
  --images_dir <train/images> --test_csv <test.csv> --test_images_dir <test/images> \
  --image_size 512 --epochs 8 --batch_size 4 --accum_iter 3 --num_workers 8 --tag vitl_r32_fix

python eval_val.py --ckpt <best.pth>
python train.py --mode export --ckpt <best.pth> --threshold 0.9 --tag vitl_r32_fix ...
```

## 8. 产物清单

| 产物 | 位置 |
|---|---|
| 训练/导出脚本 | `src/member_a_dinov3/train.py` |
| 阈值扫描脚本 | `src/member_a_dinov3/eval_val.py` |
| 最小 hubconf | `src/member_a_dinov3/hubconf.py` |
| 提交 CSV（500 行，阈值 0.9） | `artifacts/member_a_dinov3/submission_dinov3.csv` |
| 训练好的 checkpoint（ViT-L，36MB） | `artifacts/member_a_dinov3/model_best.pth` |

> DINOv3 主干权重（1.2GB）因体积/许可未入库，按 §7 获取。
