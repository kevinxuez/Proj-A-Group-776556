"""Reference points for the report, all on our 703 photos.

1. Mean predictor: predict the mean training location (per CV fold).
2. Course baseline (tested baseline/model.pth, trained by the course staff)
   on our raw iPhone JPEGs exactly as the leaderboard feeds them (EXIF
   orientation ignored -> images sideways), and on the same photos rotated
   upright. Shows how much the orientation bug costs.

Usage: python analysis/reference_baselines.py --raw DIR [DIR ...]
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import haversine_np  # noqa: E402


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True)
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "dataset" / "metadata.csv")
    y = meta[["Latitude", "Longitude"]].to_numpy(np.float64)
    out = {}

    # 1. mean predictor, location-grouped folds
    pred = np.zeros_like(y)
    for f in sorted(meta.fold.unique()):
        val = meta.fold.to_numpy() == f
        pred[val] = y[~val].mean(0)
    d = haversine_np(pred, y)
    out["mean_predictor"] = {"mean_m": float(d.mean()), "median_m": float(np.median(d))}
    print("mean predictor:", out["mean_predictor"])

    # 2. course baseline on raw photos
    raw = {}
    for r in args.raw:
        for p in glob.glob(os.path.join(r, "**", "*.jp*g"), recursive=True):
            raw[os.path.splitext(os.path.basename(p))[0] + ".jpg"] = p
    paths = [raw[Path(n).name] for n in meta.file_name]
    base_dir = ROOT / "tested baseline"
    bm = load_module(base_dir / "model.py", "baseline_model")
    # Load exactly as the leaderboard does: construct without weights, then
    # the course evaluator's key-normalizing checkpoint loader.
    ev = load_module(ROOT / "eval_project_a.py", "course_eval")
    model = bm.Model(weights_path="__no_weights__.pth", device="cpu")
    model = ev._load_checkpoint(model, str(base_dir / "model.pth"))
    model.model.eval()
    tf = bm.get_inference_transform()

    for mode in ("as_leaderboard_sideways", "upright"):
        preds = []
        for i in range(0, len(paths), 32):
            batch = []
            for p in paths[i:i + 32]:
                im = Image.open(p)
                im.draft("RGB", (896, 896))
                if mode == "upright":
                    im = ImageOps.exif_transpose(im)
                batch.append(tf(im.convert("RGB")))
            preds += model.predict(torch.stack(batch))
        d = haversine_np(np.asarray(preds, dtype=np.float64), y)
        out[f"course_baseline_{mode}"] = {"mean_m": float(d.mean()), "median_m": float(np.median(d))}
        print(f"course baseline ({mode}):", out[f"course_baseline_{mode}"])

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "reference_baselines.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
