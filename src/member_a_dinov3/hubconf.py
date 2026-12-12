# 最小 hubconf：只暴露 DINOv3 主干，绕开 dinov3 官方 hubconf 里
# segmentors/depthers/detectors/dinotxt 等重依赖（mmseg/torchmetrics 等）。
import sys
from pathlib import Path

_DINOV3_REPO = r"E:\deepseek\dinov3"
if _DINOV3_REPO not in sys.path:
    sys.path.insert(0, _DINOV3_REPO)

from dinov3.hub.backbones import (  # noqa: E402
    dinov3_vits16,
    dinov3_vitb16,
    dinov3_vitl16,
)

dependencies = ["torch", "numpy"]
