"""ResNet-34 U-Net and the preprocessing shared with inference."""
import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34

try:
    from .baseline_data import resized_shape
except ImportError:  # Also support direct execution from src/.
    from baseline_data import resized_shape


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features, skip):
        features = F.interpolate(self.project(features), size=skip.shape[-2:],
                                 mode="bilinear", align_corners=False)
        return self.refine(torch.cat((features, skip), dim=1))


class ResNet34UNet(nn.Module):
    def __init__(self, imagenet=False):
        super().__init__()
        self.encoder = resnet34(weights=ResNet34_Weights.DEFAULT if imagenet else None)
        del self.encoder.fc, self.encoder.avgpool
        self.up4 = UpBlock(512, 256, 128)
        self.up3 = UpBlock(128, 128, 64)
        self.up2 = UpBlock(64, 64, 32)
        self.up1 = UpBlock(32, 64, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        en = self.encoder
        stem = en.relu(en.bn1(en.conv1(image)))
        stage1 = en.layer1(en.maxpool(stem))
        stage2 = en.layer2(stage1)
        stage3 = en.layer3(stage2)
        stage4 = en.layer4(stage3)
        decoded = self.up1(self.up2(self.up3(self.up4(stage4, stage3), stage2), stage1), stem)
        return F.interpolate(self.head(decoded), size=image.shape[-2:],
                             mode="bilinear", align_corners=False)


def normalize_rgb(rgb):
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (rgb / 255 - mean) / std


@torch.inference_mode()
def predict_logits(model, image, size, device):
    width, height = image.size
    scaled_h, scaled_w = resized_shape(height, width, size)
    pixels = np.asarray(image.convert("RGB").resize((scaled_w, scaled_h), Image.Resampling.BILINEAR))
    padded = np.zeros((3, size, size), dtype=np.uint8)
    padded[:, :scaled_h, :scaled_w] = pixels.transpose(2, 0, 1)
    batch = torch.from_numpy(padded).unsqueeze(0).to(device=device, dtype=torch.float32)
    logits = model(normalize_rgb(batch))[..., :scaled_h, :scaled_w]
    return F.interpolate(logits.float().cpu(), size=(height, width), mode="bilinear",
                         align_corners=False)[0, 0]


def predict_binary_mask(model, image, device, size=384, threshold=0.5):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    cutoff = math.log(threshold / (1 - threshold))
    logits = predict_logits(model, image, size, device)
    return (logits >= cutoff).numpy().astype(np.uint8)
