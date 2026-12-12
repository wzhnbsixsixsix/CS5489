"""Load DINOv2 inference.pt and localize edited regions in a JPEG/PNG/RAW/HEIC or PIL image.

model, config = load_detector('inference.pt')
result = predict_region(model, config, 'photo.jpg')
Image.fromarray(result['mask']).save('predicted_mask.png')
"""
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model


class MultiScaleContextBlock(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.dw1 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1, groups=channels, bias=False)
        self.dw2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False)
        self.dw4 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, groups=channels, bias=False)
        self.project = nn.Sequential(
            nn.GroupNorm(16, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(16, channels),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.project(self.dw1(x) + self.dw2(x) + self.dw4(x))


class PortableDinov2Detector(nn.Module):
    def __init__(self, config, state=None, pretrained_id=None, block_indices=(2, 5, 8, 11), decoder_dim=256):
        super().__init__()
        if pretrained_id is not None:
            self.dinov2 = Dinov2Model.from_pretrained(pretrained_id)
            self.config_dict = self.dinov2.config.to_dict()
        else:
            cfg_obj = Dinov2Config.from_dict(config) if isinstance(config, dict) else config
            self.dinov2 = Dinov2Model(cfg_obj)
            self.config_dict = cfg_obj.to_dict()

        self.block_indices = tuple(block_indices)  # 0-indexed: (2, 5, 8, 11) буюу 3, 6, 9, 12-р блокууд
        ps = self.dinov2.config.patch_size
        self.patch_size = int(ps if isinstance(ps, int) else ps[0])
        embed_dim = int(self.dinov2.config.hidden_size)

        default_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        default_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", state["mean"].clone() if state and "mean" in state else default_mean)
        self.register_buffer("std", state["std"].clone() if state and "std" in state else default_std)

        # Дундын 3, 6, 9-р давхаргуудад зориулсан тусдаа LayerNorm (12-р давхарга dinov2.layernorm ашиглана)
        self.inter_norms = nn.ModuleList([
            nn.LayerNorm(embed_dim, eps=1e-6) for _ in range(len(self.block_indices) - 1)
        ])
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, decoder_dim, 1, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
            )
            for _ in self.block_indices
        ])
        self.contexts = nn.ModuleList([MultiScaleContextBlock(decoder_dim) for _ in self.block_indices])
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                nn.GroupNorm(16, decoder_dim),
                nn.GELU(),
            )
            for _ in self.block_indices
        ])

        # High-resolution forensic detail stem (RGB + 3x3 high-pass noise residual -> 1/4 scale)
        self.detail_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )

        self.refine_head = nn.Sequential(
            nn.Conv2d(decoder_dim + 64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        # Эхний алхамд 0.5 магадлалаас үүсэх градиент савлагаанаас сэргийлэх prior bias (-2.0 -> ~12%)
        nn.init.constant_(self.refine_head[-1].bias, -2.0)

    def freeze_early_backbone(self, unfrozen_last_blocks=6):
        self.dinov2.embeddings.requires_grad_(False)
        if getattr(self.dinov2, "pooler", None) is not None:
            self.dinov2.pooler.requires_grad_(False)
        total_blocks = len(self.dinov2.encoder.layer)
        freeze_until = max(0, total_blocks - int(unfrozen_last_blocks))
        for idx, block in enumerate(self.dinov2.encoder.layer):
            block.requires_grad_(idx >= freeze_until)
        self.dinov2.layernorm.requires_grad_(True)

    def forward(self, x):
        b, c, h, w = x.shape
        ps = self.patch_size
        if h % ps != 0 or w % ps != 0:
            pad_h = (ps - h % ps) % ps
            pad_w = (ps - w % ps) % ps
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x
        _, _, h_pad, w_pad = x_in.shape
        gh, gw = h_pad // ps, w_pad // ps
        num_patches = gh * gw

        norm_x = (x_in - self.mean) / self.std
        high_pass = norm_x - F.avg_pool2d(norm_x, kernel_size=3, stride=1, padding=1)
        detail = self.detail_stem(torch.cat([norm_x, high_pass], dim=1))

        outputs = self.dinov2(pixel_values=norm_x, output_hidden_states=True)
        # transformers хувилбараас үл хамааран 12 блокийн гаралтыг сүүлээс нь тоолж авна
        num_blocks = len(self.dinov2.encoder.layer)
        block_states = outputs.hidden_states[-num_blocks:]

        projected = []
        for stage_i, (blk_idx, adapter, context) in enumerate(
            zip(self.block_indices, self.adapters, self.contexts)
        ):
            if stage_i == len(self.block_indices) - 1 and blk_idx == num_blocks - 1:
                # Хамгийн сүүлийн 12-р давхарга dinov2.layernorm-оор орсон outputs.last_hidden_state-ийг ашиглана
                tokens = outputs.last_hidden_state
            else:
                tokens = self.inter_norms[stage_i](block_states[blk_idx])
            patch_tokens = tokens[:, -num_patches:, :]
            fmap = patch_tokens.transpose(1, 2).contiguous().view(b, -1, gh, gw)
            projected.append(context(adapter(fmap)))

        # Top-down depth-wise FPN fusion (12 -> 9 -> 6 -> 3)
        fused = None
        for idx in range(len(projected) - 1, -1, -1):
            cur = projected[idx] if fused is None else (projected[idx] + fused)
            fused = self.fpn_convs[idx](cur)

        upsampled = F.interpolate(fused, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        logits_quarter = self.refine_head(torch.cat([upsampled, detail], dim=1))
        logits = F.interpolate(logits_quarter, size=(h, w), mode="bilinear", align_corners=False)
        return logits.float()


def load_detector(checkpoint, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bundle = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model = PortableDinov2Detector(bundle["config"], bundle["model"])
    model.load_state_dict(bundle["model"], strict=True)
    return model.to(device).eval(), bundle


@torch.inference_mode()
def predict_region(model, config, image):
    if isinstance(image, (str, Path)):
        path = Path(image)
        if path.suffix.lower() in {".cr2", ".nef", ".arw", ".dng"}:
            import rawpy
            with rawpy.imread(str(path)) as raw:
                rgb = Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8))
        else:
            with Image.open(path) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
    else:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    size = int(config["input_size"])
    resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    device = next(model.parameters()).device
    amp = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
    with amp:
        logits = model(torch.from_numpy(x).unsqueeze(0).to(device))
    probability = logits.float().sigmoid()[0, 0].cpu().numpy()
    native_mask = probability >= float(config["threshold"])
    fraction = float(native_mask.mean())
    mask = Image.fromarray(native_mask.astype(np.uint8) * 255).resize(rgb.size, Image.Resampling.NEAREST)
    probability_image = Image.fromarray(probability).resize(rgb.size, Image.Resampling.BILINEAR)
    return {
        "image": rgb,
        "mask": np.asarray(mask).copy(),
        "probability": np.asarray(probability_image).copy(),
        "edited_fraction": fraction,
        "image_flag": fraction >= float(config["real_area_threshold"]),
    }
