"""Group 776556 Image2GPS model (leaderboard submission).

Architecture
    torchvision backbone (ImageNet-pretrained during training)
      -> pooled image embedding
      -> linear classifier over K location anchors (k-means centres of the
         training GPS points, stored as a buffer so they ship in model.pth)
      -> prediction = softmax-weighted mean of the anchors, in a local
         metric (east/north metres) frame, converted back to degrees.

The weighted-mean head behaves like classification (robust, multi-modal)
but outputs continuous coordinates, so it is trained with both a soft
cross-entropy over anchors and a direct distance loss in metres.

Contract (course backend): Model() takes no arguments, predict(batch)
returns one [lat, lon] pair in raw degrees per input; inputs are the
224x224 normalized tensors produced by preprocess.prepare_data.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
from torch import nn
from torchvision import models, transforms

# ---- constants shared with training (must match the checkpoint) ----
BACKBONE = "convnext_tiny"
NUM_ANCHORS = 48
# Local tangent-plane origin (centre of the test region).
LAT0 = 39.9516
LON0 = -75.1915
M_PER_DEG_LAT = 111_045.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)


def latlon_to_xy(latlon: torch.Tensor) -> torch.Tensor:
    """[..., (lat, lon)] degrees -> [..., (east, north)] metres from origin."""
    x = (latlon[..., 1] - LON0) * M_PER_DEG_LON
    y = (latlon[..., 0] - LAT0) * M_PER_DEG_LAT
    return torch.stack([x, y], dim=-1)


def xy_to_latlon(xy: torch.Tensor) -> torch.Tensor:
    lat = xy[..., 1] / M_PER_DEG_LAT + LAT0
    lon = xy[..., 0] / M_PER_DEG_LON + LON0
    return torch.stack([lat, lon], dim=-1)


def build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Return (feature extractor producing [B, D], D)."""
    if name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        dim = m.classifier[2].in_features
        m.classifier[2] = nn.Identity()
    elif name == "convnext_small":
        m = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None)
        dim = m.classifier[2].in_features
        m.classifier[2] = nn.Identity()
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None)
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    else:
        raise ValueError(f"unknown backbone {name}")
    return m, dim


class GeoNet(nn.Module):
    """Backbone + anchor head. head_type 'anchors' (default) or 'regress'."""

    def __init__(self, backbone: str = BACKBONE, num_anchors: int = NUM_ANCHORS,
                 pretrained: bool = False, head_type: str = "anchors") -> None:
        super().__init__()
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.head_type = head_type
        self.dropout = nn.Dropout(0.2)
        if head_type == "anchors":
            self.head = nn.Linear(dim, num_anchors)
        else:
            self.head = nn.Linear(dim, 2)
        # Anchor positions (east, north metres); overwritten by the checkpoint.
        self.register_buffer("anchors", torch.zeros(num_anchors, 2))
        # Softmax temperature, learned.
        self.log_temp = nn.Parameter(torch.zeros(()))
        # Regression-head output scale (metres) for head_type='regress'.
        self.register_buffer("xy_scale", torch.tensor([100.0, 100.0]))

    def forward_xy(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (predicted xy metres [B,2], anchor logits [B,K] or None)."""
        feats = self.dropout(self.backbone(x))
        out = self.head(feats)
        if self.head_type == "anchors":
            logits = out / self.log_temp.exp()
            probs = logits.softmax(dim=-1)
            return probs @ self.anchors, logits
        return out * self.xy_scale, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xy, _ = self.forward_xy(x)
        return xy_to_latlon(xy)


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


class Model(nn.Module):
    """Leaderboard entry point. Weights are loaded by the evaluator after
    construction (state dict keys match GeoNet: 'backbone.*', 'head.*',
    'anchors', 'log_temp', 'xy_scale')."""

    def __init__(self, weights_path: str | Path | None = None) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.transform = get_inference_transform()
        self.model = GeoNet(pretrained=False)
        if weights_path is not None and Path(weights_path).exists():
            sd = torch.load(weights_path, map_location="cpu")
            self.model.load_state_dict(sd.get("state_dict", sd))
        self.model.eval()

    def _prepare_tensor(self, sample: Any) -> torch.Tensor:
        if isinstance(sample, torch.Tensor):
            return sample
        from PIL import Image, ImageOps  # local import: only needed for raw inputs
        if isinstance(sample, (str, Path)):
            return self.transform(ImageOps.exif_transpose(Image.open(sample)).convert("RGB"))
        if isinstance(sample, Image.Image):
            return self.transform(ImageOps.exif_transpose(sample).convert("RGB"))
        if isinstance(sample, dict):
            for key in ("image", "input"):
                if key in sample:
                    return self._prepare_tensor(sample[key])
        if isinstance(sample, Sequence) and sample:
            return self._prepare_tensor(sample[0])
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        x = torch.stack([self._prepare_tensor(s) for s in batch]).to(self.device)
        self.model.eval()
        with torch.no_grad():
            latlon = self.model(x.float())
        return latlon.double().cpu().tolist()


def get_model() -> Model:
    return Model()
