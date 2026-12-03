# CS5489 RTX 5080 训练与提交

## 最终配置

RTX 5080 单卡从 batch 6 起步，最多训练 18 轮。主模型是 ConvNeXt-Tiny U-Net，保留一条输入 RGB 与局部高频残差的浅层分支。课程允许 ImageNet 预训练时使用 `--imagenet`。高分辨率输入长边上限为 1280，较小图保持原始像素，每轮混合 512 像素裁切和缩放整图。裁切同时覆盖前景、边界和背景。BCE 加 soft Dice，AdamW，余弦衰减，CUDA 支持时使用 BF16。[ConvNeXt-Tiny 权重说明](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_tiny.html)

推理用 25% 重叠滑窗，切片的中心权重更高。用 80% 切片图和 20% 整图融合后还原到原始宽高。每轮用 A 的调参集中按编辑面积抽取的 128 张图选权重，最后在全部 750 张调参图的原始尺寸上按 `0.7 × mIoU + 0.3 × mRecall` 选阈值。500 张独立验证图留作最终复核。

## 在 5080 电脑上启动

在新开的 Python 3.11 环境里运行。下列 cu128 版本支持 Blackwell。把课程 ZIP 放在 CS5489 仓库目录，用本地 SSD 存缓存，为缓存和权重预留约 30 GB 可用空间。[PyTorch 官方安装命令](https://pytorch.org/get-started/previous-versions/#v2100) · [NVIDIA 5080 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/)

```text
git pull --ff-only origin main
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy Pillow pandas matplotlib scikit-learn
python -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())"
python src/run_final.py all --archive "AIGC Detection Dataset 2026.zip" --imagenet --minutes 60
```

只有在课程允许使用 ImageNet 权重时才带 `--imagenet`。首次运行会从 ZIP 缓存 3,750 张训练图和 750 张调参图，然后开始计训练时限。`--minutes 60` 在达到时限后的当轮结束时停止训练，随后执行全量校准和导出。缓存、最后一轮、校准和提交另留时间。若显存紧张，从 `--batch 4 --infer-batch 2` 起步。已保存过训练状态的目录使用同一参数续跑。Windows 上如果数据加载进程启动失败，可用 `--workers 0` 重试。

最终上传 **`.baseline/final-5080/submission.csv`**。里面有 500 行预测，表头为 `ID,Predicted`。`history.csv` 记录训练曲线，`thresholds.csv` 是 750 张图的原尺寸评估，`model_final.pth` 是校准后的权重文件。

## Ubuntu 离线搬运

将代码、课程 ZIP 和允许使用的 TorchVision ImageNet 权重复制到 Ubuntu 主机。使用移动 SSD 或获准使用的局域网传输。14 GB 的课程 ZIP 可以原样复制，训练脚本会从 ZIP 读取，不必事先解压。

先在 Ubuntu 上确认驱动、Python 依赖和 CUDA 运算可用。

```bash
nvidia-smi
python3 -c "import torch, torchvision, numpy, PIL, pandas, matplotlib, sklearn; print(torch.cuda.get_device_name(0), torch.version.cuda, torch.ones(1, device='cuda').item())"
```

如果需要离线安装 Python 依赖，在一台可访问下载源、与目标 Ubuntu 的 CPU 架构及 Python 版本相同的 Linux 机器上准备 wheel 目录，然后把它复制过去。

```bash
python3 -m pip download --only-binary=:all: -d wheelhouse torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip download --only-binary=:all: -d wheelhouse numpy Pillow pandas matplotlib scikit-learn
```

在目标 Ubuntu 的 Python 3.11 虚拟环境里安装，并重复上面的 CUDA 检查。

```bash
python3 -m pip install --no-index --find-links wheelhouse torch==2.10.0 torchvision==0.25.0 numpy Pillow pandas matplotlib scikit-learn
```

如果使用离线代码包，解压后进入 `CS5489-5080` 目录，把课程 ZIP 放进该目录。确认课程允许 ImageNet 权重后，按下面的命令训练。`--imagenet-weights` 会直接读取本地权重并微调同一个 ConvNeXt-Tiny 编码器。[TorchVision 权重文件](https://download.pytorch.org/models/convnext_tiny-983f1562.pth)

```bash
python3 src/run_final.py all --archive "AIGC Detection Dataset 2026.zip" \
  --imagenet-weights weights/convnext_tiny-983f1562.pth --minutes 60
```

## 截止前保底

首轮验证之后就会保存 `model.pth`。时间不足时，可中断训练并用已保存的最佳权重直接导出。若全量校准权重已经生成，导出命令会自动优先使用它。

```text
python src/run_final.py submit --archive "AIGC Detection Dataset 2026.zip"
```

有额外时间时，可对同一个最佳权重测翻转推理。比较 `thresholds_tta.csv` 和 `thresholds.csv` 的最佳原尺寸分数，再决定是否提交 `submission_tta.csv`。

```text
python src/run_final.py calibrate --archive "AIGC Detection Dataset 2026.zip" --tta
python src/run_final.py submit --archive "AIGC Detection Dataset 2026.zip" --weights .baseline/final-5080/model_tta.pth
```

已用小型数据包在本机跑通训练、选权重、原尺寸评分和两列 CSV。实际 RTX 5080 训练时间及验证得分以朋友电脑上的结果为准。
