# 成员 B 基线训练与交接

从 A 合入 `main` 的固定划分直接训练，数据提交为 `c38a759`。输入为等比缩放并右下填充的 RGB 图，长边 384。ResNet-34 编码器提取多尺度特征，U-Net 解码器通过跳跃连接恢复编辑区域。训练时用 BCE 加 soft Dice，排除填充像素。当前配置随机初始化。课程确认可用 ImageNet 权重后，C 可以在相同划分上把 `imagenet` 设为 `true` 做对照。

## 训练结果

3,750 张训练图完成 6 轮训练，训练损失由 `0.6322` 降至 `0.5730`。第 5 轮的缩放后调参集综合分最高，因此选其作为交接权重。12 张训练图试训的损失由 `0.7601` 降至 `0.5489`，详见[试训记录](../artifacts/baseline/smoke_history.csv)。

| 调参集评估，750 张 | 阈值 | mIoU | mRecall | 综合分 |
|---|---:|---:|---:|---:|
| 缩放后，对应第 5 轮 | 0.50 | 0.1801 | 0.3006 | 0.2162 |
| 原图尺寸，同一权重 | 0.50 | 0.1801 | 0.3005 | 0.2162 |
| 原图尺寸，扫描最高分 | 0.01 | 0.1149 | 0.9999 | 0.3804 |

同一调参集的全前景对照综合分为 `0.3803`。阈值 `0.01` 的掩码接近全前景，得分增益只有 `0.00014`。定位能力仍有限，C 可分别对照原尺寸 mIoU、mRecall 和全前景参考分，D 再校准阈值。

[模型权重](../artifacts/baseline/model.pth) · [实际训练配置](../artifacts/baseline/config.json) · [训练曲线](../artifacts/baseline/training.png) · [逐轮数据](../artifacts/baseline/history.csv) · [原图逐图结果](../artifacts/baseline/val-native/per_image.csv) · [原图阈值扫描](../artifacts/baseline/val-native/thresholds.csv)

权重 SHA-256 为 `e5adb5a9da7456d33c4be3b47a93e345c912c2664f88289cdc061daf59a32b5e`。用不同掩码面积的四张调参图检查了原图尺寸、二值输出和 RLE 往返。另用一张公开测试 WebP 验证了 CPU 推理和原图尺寸输出。

## 公开测试集首次提交

基线提交使用第 5 轮权重、输入长边 384 和阈值 0.05。这个阈值在固定的 750 张调参图上得到 mIoU `0.1462`、mRecall `0.8975`、综合分 `0.3716`。首次提交采用这个设置以保留较高召回。公开测试图的平均预测覆盖率为 63.7%，实际提交分数可作为后续对照。

- [样例格式 CSV](../artifacts/baseline/submission/kaggle_submission.csv) 按数据包 `sample_submission.csv` 的 `ID,annotation,height,width,Usage` 及行顺序写入预测。
- [课程模板格式 CSV](../artifacts/baseline/submission/notebook_submission.csv) 使用课程推理 Notebook 的 `ID,Predicted`。两份 CSV 包含相同的 500 条预测。以 Kaggle 页面显示的样例表头确定上传文件。
- [导出记录](../artifacts/baseline/submission/export.json) 保存权重校验和、阈值、输入尺寸及掩码覆盖率。

将 `ARCHIVE` 指向本地课程 ZIP，即可重新生成提交文件。

```bash
python src/export_baseline.py --archive "$ARCHIVE" \
  --weights artifacts/baseline/model.pth --threshold 0.05 \
  --output .baseline/submission
```

## 用原始数据复现

进入 CS5489 仓库根目录，安装训练依赖，并把 `ARCHIVE` 指向课程 ZIP。准备缓存大约需要 3 GB 磁盘空间。缓存与训练输出写入 `.baseline/`。

```bash
python -m pip install -r requirements-baseline.txt
ARCHIVE="/path/to/AIGC Detection Dataset 2026.zip"
python src/baseline_data.py --archive "$ARCHIVE" --output .baseline/cache-384
python src/train_baseline.py --config configs/baseline.json \
  --cache .baseline/cache-384 --output .baseline/smoke --smoke
python src/train_baseline.py --config configs/baseline.json \
  --cache .baseline/cache-384 --output .baseline/run-384
```

重跑时可复用已有缓存，并为训练选择新的输出目录。脚本会自动选 CUDA、Apple MPS 或 CPU，也可用 `--device` 指定。实际训练使用 Apple M1 的 MPS，Python 3.11.16、PyTorch 2.15.0、Torchvision 0.29.2。配置记录数据清单的 SHA-256、随机种子、设备和超参数。跨硬件复跑的浮点结果可能略有差异。

- **数据接口。** A 的训练集 3,750 张和调参集 750 张用于 B。脚本会核对两个集合和 500 张独立验证图的 ID、分组无交集。独立验证留给 D。
- **权重选择。** 每轮在有效的缩放区域用阈值 0.5 计算每图 IoU、Recall 和综合分，保存综合分最高的权重。另在 750 张调参图的原始分辨率上评估最终交接权重，供 D 对照。
- **训练记录。** `history.csv` 记录每轮损失、mIoU、mRecall、综合分和耗时。最终配置和权重轮次以交付目录的 `config.json` 和 `best.json` 为准。

## C 和 D 如何接手

C 可在同一划分和损失下比较分辨率。修改配置中的 `input_size`，给 `baseline_data.py --size` 传相同尺寸，再生成独立缓存。组内评分公式用 **0.7 × mIoU + 0.3 × mRecall**。已经整理的交付目录可复核阈值 0.5 下每张调参图片的结果，D 仍可用正式评分口径校准阈值。

```bash
python src/evaluate_baseline.py --archive "$ARCHIVE" \
  --cache .baseline/cache-384 --weights artifacts/baseline/model.pth \
  --output .baseline/val-native --threshold 0.5 \
  --sweep 0.005 0.01 0.025 0.05 0.075 0.10 0.125 0.15 0.25 0.35 0.45 0.55 0.65
```

## E 如何加载

`model.pth` 是 PyTorch state dict。先构建随机初始化的结构，再加载本地权重。推理只需要图像、代码和权重。函数对图像等比缩放，预测后去填充，将 logit 插值回原图尺寸，并用阈值生成二维掩码。训练使用的 ImageNet 均值和方差与推理一致。可把下面的接口接进课程推理模板，RLE 使用课程模板的编码函数。

```python
import torch
from src.baseline_model import ResNet34UNet
from src.baseline_model import predict_binary_mask as baseline_mask

def build_model():
    return ResNet34UNet()

def load_model(model_path, device):
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model.to(device).eval()

def predict_binary_mask(model, image, device):
    return baseline_mask(model, image, device, size=384, threshold=0.5)
```

提交阶段采用 D 最终确认的阈值和推理设置。组内说明的评分口径用于这次基线，竞赛页面规则由 D 复核。
