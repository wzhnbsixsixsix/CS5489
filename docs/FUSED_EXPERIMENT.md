# FUSED 官方权重零样本实验

首轮在 Apple M1 的 MPS 上用官方 FUSED 检查点完成了 48 张课内调参图的零样本评估。取证分支和语义分支均加载了官方权重。样本按编辑面积从 750 张调参图中等距抽取，分数以原图尺寸计算。

## 2026-12-03 首轮结果

| 模型 | 阈值 | mIoU | mRecall | 本地综合分 | 平均预测覆盖率 |
|---|---:|---:|---:|---:|---:|
| FUSED 官方权重 | 0.50 | 0.27282 | 0.42525 | 0.31855 | 11.43% |
| ResNet-34 U-Net 第 5 轮 | 0.50 | 0.21103 | 0.33003 | 0.24673 | 8.33% |
| FUSED 官方权重 | 0.05 | 0.20479 | 0.80185 | 0.38391 | 41.82% |
| ResNet-34 U-Net 第 5 轮 | 0.05 | 0.15288 | 0.92251 | 0.38377 | 64.00% |

两模型比较使用同一批 48 张图和同一组 13 个阈值。FUSED 在默认阈值 0.50 的 mIoU 高 0.06179，综合分高 0.07182。阈值 0.05 是两模型在本次扫描中综合分最高的点，分差为 0.00014。真实编辑区域平均覆盖 12.32%，全图都预测为编辑的参考分为 0.38625。在 9 张编辑面积小于 1% 的图上，FUSED 的平均 IoU 在阈值 0.50 和 0.05 时分别为 0.05859 和 0.02555。

这次结果用于确认能运行及观察阈值影响。全量 750 张调参评估、500 张独立验证、课程数据微调和 Kaggle 提交均待进行。[评估摘要](../artifacts/fused/zero-shot-48/metrics.json) · [逐图结果](../artifacts/fused/zero-shot-48/per_image.csv) · [阈值扫描](../artifacts/fused/zero-shot-48/thresholds.csv) · [同图基线](../artifacts/fused/zero-shot-48/resnet_reference.json)

## 依赖与权重

- 上游代码固定在 `e8580ebad33decf0787a96133af4fafee640e024`。[FUSED 上游代码](https://github.com/AntonNuzhdin/FUSED/tree/e8580ebad33decf0787a96133af4fafee640e024)
- 取证检查点为 `fused_opensdi.pth`，SHA-256 为 `7e527d49080a773641cf96915b4b3fa12d571c5b87f35c527f13ab82f148364c`。[FUSED 官方权重](https://huggingface.co/aonuzhdin/FUSED/blob/b7dfe0cb2d2f8fc8fd9e6ebea5f7185cfa8e1af7/fused_opensdi.pth)
- 冻结的 CLIP-ConvNeXt-XXL 语义权重约 3.39 GB，SHA-256 为 `1ddf6dbc7f0753fc4dfec5db5fa474acfd1ac6f67f466d6a976780c30b3a1b23`。[语义骨干官方权重](https://huggingface.co/timm/convnext_xxlarge.clip_laion2b_soup/blob/f25f8c3fd36fa4dc604e47abbd204d815e50a0b9/model.safetensors)
- 权重和上游代码放在本地 `.baseline/fused/`。评估入口可以直接读取这两份本地权重。Python 环境需能导入 PyTorch、TorchVision、timm 及仓库现有依赖。
- 首轮使用 Python 3.11 和 `timm==1.0.24`。按上游加载规则，跳过该检查点中当前模型未引用的四个张量 `dinov2_mean`、`dinov2_std`、`seg_bridge.weight` 和 `seg_bridge.bias`。评估入口仍检查其余键和活跃模型参数的完整性。[上游加载规则](https://github.com/AntonNuzhdin/FUSED/blob/e8580ebad33decf0787a96133af4fafee640e024/fused/checkpoint.py)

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
