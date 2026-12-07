"""Group 776556 Image2GPS preprocessing (leaderboard submission).

prepare_data(csv_path) -> (X, y)
    X: float tensor [N, 3, 224, 224], ImageNet-normalized, one per CSV row
       in CSV order (rows are never dropped or reordered).
    y: float tensor [N, 2] of raw [lat, lon] degrees from the CSV (zeros on
       the hidden test set; never used by the model).

Every image is rotated upright using its EXIF orientation tag before the
resize. iPhone JPEGs are stored sideways with an orientation tag, so
skipping this step (as the course baseline does) feeds sideways images.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)

IMAGE_COLS = ["image_path", "filepath", "image", "path", "file_name"]
LAT_COLS = ["Latitude", "latitude", "lat"]
LON_COLS = ["Longitude", "longitude", "lon"]


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


def load_upright_rgb(path: Path) -> Image.Image:
    """Open an image, apply its EXIF orientation, return RGB."""
    with Image.open(path) as im:
        im.draft("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))  # fast JPEG decode at reduced size
        return ImageOps.exif_transpose(im).convert("RGB")


def _locate_csv(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = sorted(path.glob("*.csv")) or sorted(path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return candidates[0]


def _resolve_column(columns: List[str], aliases: List[str]) -> str | None:
    for alias in aliases:
        if alias in columns:
            return alias
    return None


def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    csv_path = _locate_csv(Path(path))
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    image_col = _resolve_column(cols, IMAGE_COLS)
    if image_col is None:
        raise KeyError(f"Could not find any of the columns {IMAGE_COLS} in {cols}")
    lat_col = _resolve_column(cols, LAT_COLS)
    lon_col = _resolve_column(cols, LON_COLS)

    transform = get_inference_transform()
    root = csv_path.parent
    inputs: List[torch.Tensor] = []
    targets: List[List[float]] = []
    for _, row in df.iterrows():
        image_path = Path(str(row[image_col]))
        if not image_path.is_absolute():
            image_path = root / image_path
        try:
            image = load_upright_rgb(image_path)
        except Exception:
            # Never drop a row: an unreadable image becomes a mid-grey frame.
            image = Image.new("RGB", IMAGE_SIZE, (124, 116, 104))
        inputs.append(transform(image))
        lat = float(row[lat_col]) if lat_col else 0.0
        lon = float(row[lon_col]) if lon_col else 0.0
        targets.append([lat, lon])

    X = torch.stack(inputs) if inputs else torch.empty(0, 3, *IMAGE_SIZE)
    y = torch.tensor(targets, dtype=torch.float32).reshape(-1, 2)
    return X, y
