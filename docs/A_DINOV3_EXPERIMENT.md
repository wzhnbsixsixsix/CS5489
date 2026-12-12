# 成员 A：DINOv3-IML + LoRA 轻量路线探索记录

> **结论先行**：冻结 DINOv3 ViT-S 主干 + QKV 注入 LoRA + 3 层卷积头的轻量路线，在 **6GB 笔记本上可完整跑通**（训练/导出/提交门禁全通过），但 val 综合分仅 **0.31**，低于基线(0.38)，更显著低于队友的 **DetecAI DINOv2-Base(0.677)**。本路线**不推荐作为最终提交**，仅作为「极低算力 LoRA 微调」的消融对照。

## 1. 背景与动机

组长推荐的 4 个模型中，DINOv3-IML 在 GPT 的咨询里被定位为「6GB 显存下用 LoRA 省显存」的选项（ViT-S + LoRA rank 32/64，可训练 1.4M/2.0M）。成员 A 用 6GB 的 RTX 3060 Laptop 实测这条路线，回答两个问题：① 6GB 能否跑通；② 轻量 LoRA 能否逼近或超过基线。

## 2. 环境与依赖

| 项 | 值 |
|---|---|
| 硬件 | RTX 3060 Laptop 6GB |
| PyTorch | 2.11.0+cu128（CUDA 12.8） |
| peft | 0.22.0 |
| 模型代码 | [Irennnne/DINOv3-IML](https://github.com/Irennnne/DINOv3-IML)（模型类 `DINOv3ForensicsLoRA`，可脱离 IMDLBenCo 直接 import） |
| 主干 | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) 的 `dinov3_vits16` |
| 权重 | `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`（86.5MB，Meta 授权下载 / HF 镜像） |

**两个工程坑（已解决，供复现参考）**：
1. 官方 dinov3 的 `hubconf.py` 会把分割/检测/深度等重依赖（torchmetrics/mmseg 等）全部导入，而本项目只需要主干 → 用最小 `hubconf.py` 只暴露主干（见 `src/member_a_dinov3/hubconf.py`）。
2. **pyarrow 与 torch 的 DLL 冲突**：Windows 下若先 `import torch` 再 `import pandas`，会触发 pyarrow 访问违规崩溃 → 必须在 torch 之前导入 pandas（`eval_val.py` 顶部已注释）。

## 3. 方法

- **架构**：冻结 DINOv3 ViT-S/16 主干 + QKV 注入 LoRA(r=32, α=64) + 3 层卷积头（384→192→96→1），可训练参数 **1.42M**。
- **损失**：BCE + Dice，只在有效区（排除填充）计算。
- **输入**：等比缩放（最长边 512）+ 左上填充；归一化后再填 0（均值色）。
- **训练**：AdamW lr=3e-4、wd=0.05，batch=1 + 梯度累积 10，AMP FP16，seed=42。
- **数据**：`train_split.csv`(3750) 训练、`val_split.csv`(750) 选轮次；**未触碰 `test_split.csv`(500)**。

## 4. 实验与结果

### 4.1 训练轨迹（val 综合分口径见 4.2）

| 版本 | 预处理 | epochs | 最佳 epoch | val 综合分 |
|---|---|---|---|---|
| v1 | 直接拉伸 512×512 | 5 | 3 | 0.290 |
| **v2** | **等比缩放+填充** | 6 | 4 | **0.313** |

v2 训练 loss 轨迹（BCE+Dice）：epoch0 1.09 → epoch1 0.67 → epoch2 0.56 → epoch3 0.48 → epoch4 0.43 → epoch5 0.40；val_loss 最低 0.566（epoch4），epoch5 回升（0.642），开始过拟合。

### 4.2 阈值扫描（v2，750 张 val）

| 阈值 | mIoU | mRecall | 综合分 |
|---|---|---|---|
| **0.10** | 0.106 | 0.797 | **0.313** |
| 0.20 | 0.103 | 0.745 | 0.296 |
| 0.50 | 0.098 | 0.643 | 0.261 |
| 0.90 | 0.085 | 0.459 | 0.197 |

综合分 = 0.7×mIoU + 0.3×mRecall（团队口径）。

### 4.3 横向对比

| 模型 | 综合分 |
|---|---|
| 全图预测为 AI（下界） | 0.380 |
| ResNet-34 U-Net 基线（队友 B） | 0.38 |
| **DINOv3-IML ViT-S LoRA（本实验）** | **0.31** |
| **DetecAI DINOv2-Base（队友）** | **0.677** |

## 5. 归因分析（为什么弱）

1. **预训练任务不对口**：DINOv3-IML 公开权重在传统篡改数据（CASIA/Columbia/NIST）上训练，迁移到 AI 编辑（修复）数据效果差；DetecAI 直接在 AI 编辑图上预训练，零样本即有 0.167。
2. **特征分辨率太低**：主干输出 32×32（512/16），3 层卷积头无法恢复小编辑区域（本任务中位数 4.8%、<1% 有 622 张），导致严重过预测（覆盖率 61% vs 真值 11.6%，mIoU 仅 0.10）。
3. **参数量与训练量不足**：可训练仅 1.42M、6 epoch（原仓库 100 epoch + 4 GPU）。
4. **ViT-S 是最小配置**：论文中 ViT-L 比 ViT-S 高一大截（F1 0.847 vs 0.704），但 6GB 无法承载 L。

**结论**：本任务「专项预训练(DetecAI) >> 通用语义(ResNet-34 基线) > 轻量 LoRA(DINOv3-IML ViT-S)」。推荐以 DetecAI 为主力，本路线作为消融对照。

## 6. 复现方法

```bash
# 1) 依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA 版
pip install peft pillow numpy pandas

# 2) 第三方仓库 + 权重
git clone https://github.com/Irennnne/DINOv3-IML.git
git clone https://github.com/facebookresearch/dinov3.git
# 下载 dinov3_vits16_pretrain_lvd1689m-08c60483.pth 到 dinov3 目录（Meta 授权 / HF 镜像）

# 3) 改路径（src/member_a_dinov3/train.py 顶部 DINOV3_IML_DIR、--dinov3_weights、--dinov3_repo 等）

# 4) 冒烟 → 训练 → 阈值扫描 → 导出
python train.py --mode smoke
python train.py --mode train --epochs 6 --num_workers 2 --tag vits_r32_v2
python eval_val.py        # 阈值扫描（改 eval_val.py 里的 ckpt 路径）
python train.py --mode export --ckpt <best.pth> --threshold 0.1 --tag vits_r32_v2

# 5) 提交门禁
python ../../src/member_a_submission_check.py -s <submission_dinov3.csv>
```

## 7. 产物清单

| 产物 | 位置 |
|---|---|
| 训练/导出脚本 | `src/member_a_dinov3/train.py` |
| 阈值扫描脚本 | `src/member_a_dinov3/eval_val.py` |
| 最小 hubconf | `src/member_a_dinov3/hubconf.py` |
| 提交 CSV（500 行，阈值 0.1） | `artifacts/member_a_dinov3/submission_dinov3.csv` |

> 权重（dinov3 主干 86.5MB + LoRA checkpoint ~5MB）因体积/许可未入库，按 §6 复现获取。
