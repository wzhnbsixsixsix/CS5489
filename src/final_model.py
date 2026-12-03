"""ConvNeXt segmentation with original-image detail and tiled inference."""
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from baseline_model import UpBlock, normalize_rgb
from final_data import image_array, letterbox


class FinalSegmenter(nn.Module):
    def __init__(self, pretrained=False, pretrained_path=None):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = convnext_tiny(weights=weights)
        if pretrained_path is not None:
            backbone.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        self.encoder = backbone.features
        self.detail = nn.Sequential(nn.Conv2d(6, 24, 3, stride=2, padding=1),
                                    nn.BatchNorm2d(24), nn.GELU())
        self.up4 = UpBlock(768, 384, 128)
        self.up3 = UpBlock(128, 192, 96)
        self.up2 = UpBlock(96, 96, 48)
        self.up1 = UpBlock(48, 24, 24)
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, image):
        stages = self.encoder
        detail = self.detail(torch.cat((image, image - F.avg_pool2d(
            image, 3, stride=1, padding=1, count_include_pad=False)), dim=1))
        s1 = stages[1](stages[0](image))
        s2 = stages[3](stages[2](s1))
        s3 = stages[5](stages[4](s2))
        s4 = stages[7](stages[6](s3))
        x = self.up4(s4, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, detail)
        return F.interpolate(self.head(x), image.shape[-2:], mode="bilinear", align_corners=False)


def normalized(batch, device):
    tensor = torch.from_numpy(np.stack(batch)) if isinstance(batch, list) else batch
    tensor = tensor.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32, non_blocking=True)
    return normalize_rgb(tensor).contiguous(memory_format=torch.channels_last)


def upsample(plane, shape):
    return F.interpolate(plane[None, None, ...], shape, mode="bilinear", align_corners=False)[0, 0]


def positions(length, tile):
    end = max(0, length - tile)
    return sorted(set(range(0, end + 1, tile * 3 // 4)) | {end})


@torch.inference_mode()
def probability_map(model, rgb, size, device, batch_size=4, tta=False):
    height, width = rgb.shape[:2]
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def forward(tiles):
        inputs = normalized(tiles, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(inputs)
            if tta:
                logits = (logits.float() + model(inputs.flip(-1)).float().flip(-1)) * 0.5
        return logits[:, 0].float().cpu()

    overview, (h, w) = letterbox(rgb, size)
    whole = upsample(forward([overview])[0, :h, :w], (height, width)).sigmoid()
    if max(height, width) <= size:
        return whole

    totals = torch.zeros((height, width))
    weights = torch.zeros_like(totals)
    window = torch.hann_window(size, periodic=False).clamp_min(0.15)
    weight = window[:, None] * window[None, :]
    coords = list(product(positions(height, size), positions(width, size)))
    for start in range(0, len(coords), batch_size):
        group = coords[start:start + batch_size]
        tiles = []
        for top, left in group:
            crop = rgb[top:top + size, left:left + size]
            tile = np.zeros((size, size, 3), dtype=np.uint8)
            tile[:crop.shape[0], :crop.shape[1]] = crop
            tiles.append(tile)
        for (top, left), logit in zip(group, forward(tiles)):
            y, x = min(height - top, size), min(width - left, size)
            area = np.s_[top:top + y, left:left + x]
            totals[area] += logit[:y, :x].sigmoid() * weight[:y, :x]
            weights[area] += weight[:y, :x]
    return 0.8 * (totals / weights) + 0.2 * whole


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FinalSegmenter()
    model.load_state_dict(checkpoint["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    return model, checkpoint["settings"]


def predict_mask(model, image, settings, device, batch_size=4):
    rgb = image_array(image, settings["limit"])
    probability = probability_map(model, rgb, settings["size"], device, batch_size, settings["tta"])
    native = upsample(probability, (image.height, image.width))
    return (native >= settings["threshold"]).numpy().astype(np.uint8)
