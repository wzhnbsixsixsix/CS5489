# FUSED 官方权重零样本实验

首轮用发布的 FUSED 检查点在 CS5489 调参集上做原图尺寸评分。取证分支和语义分支都使用官方权重。先按编辑面积均匀抽取 48 张图确认推理和评分，再跑全部 750 张调参图。500 张独立验证图留给定版方案。

## 依赖与权重

- 上游代码固定在 `e8580ebad33decf0787a96133af4fafee640e024`。[FUSED 上游代码](https://github.com/AntonNuzhdin/FUSED/tree/e8580ebad33decf0787a96133af4fafee640e024)
- 取证检查点为 `fused_opensdi.pth`，SHA-256 为 `7e527d49080a773641cf96915b4b3fa12d571c5b87f35c527f13ab82f148364c`。[FUSED 官方权重](https://huggingface.co/aonuzhdin/FUSED/blob/b7dfe0cb2d2f8fc8fd9e6ebea5f7185cfa8e1af7/fused_opensdi.pth)
- 冻结的 CLIP-ConvNeXt-XXL 语义权重约 3.39 GB，SHA-256 为 `1ddf6dbc7f0753fc4dfec5db5fa474acfd1ac6f67f466d6a976780c30b3a1b23`。[语义骨干官方权重](https://huggingface.co/timm/convnext_xxlarge.clip_laion2b_soup/blob/f25f8c3fd36fa4dc604e47abbd204d815e50a0b9/model.safetensors)
- 权重和上游代码放在本地 `.baseline/fused/`。评估入口可以直接读取这两份本地权重。Python 环境需能导入 PyTorch、TorchVision、timm 及仓库现有依赖。

## 首轮复现

从 CS5489 仓库根目录运行。CUDA、MPS 和 CPU 均可通过 `--device` 指定。要评估完整调参集，去掉 `--limit 48` 并指定另一个输出目录。

```bash
python src/evaluate_fused.py \
  --archive "../AIGC Detection Dataset 2026.zip" \
  --upstream .baseline/fused/pinned \
  --checkpoint .baseline/fused/weights/fused_opensdi.pth \
  --backbone .baseline/fused/weights/convnext_xxlarge.safetensors \
  --device mps --limit 48 \
  --output .baseline/fused/zero-shot-48
```

图像预处理沿用官方的 512 像素整图输入和 ImageNet 归一化。概率图以浮点插值还原到原图尺寸，再按阈值计算前景 IoU、Recall、综合分及预测覆盖率。结果写入 `metrics.json`、`thresholds.csv` 与 `per_image.csv`。把 48 张抽查结果和 750 张正式调参结果各自记录样本数与分数。
